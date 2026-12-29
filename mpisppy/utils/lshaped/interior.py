###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Margin/proximity QPs and economic LPs with distributed recourse certification.

Temporary margin restrictions seek an interior reference, not a formal relative
interior. Neither auxiliary solver objective is a global stochastic bound.
"""

import math
import time

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from mpisppy import global_toc
from mpisppy.spopt import set_instance_retry
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.sputils import not_good_enough_results, translate_solver_options


def _margin_slacks(descriptor):
    """Absolute slack expressions for physical bounds and inequalities.

    Eta bounds and optimality rows approximate cost, not policy feasibility.
    Equalities, fixed variables and fixed row bodies cannot be opened and
    are left unchanged. Original constraints remain active in both solves.
    """
    model = descriptor.model
    etas = {id(v) for v in descriptor.eta_variables.values()}
    slacks = []
    for variable in model.component_data_objects(pyo.Var):
        if variable.fixed or id(variable) in etas:
            continue
        for bound, slack in ((variable.lb, lambda b: variable-b),
                             (variable.ub, lambda b: b-variable)):
            if bound is not None and math.isfinite(bound):
                slacks.append(slack(bound))
    for row in model.component_data_objects(pyo.Constraint, active=True):
        if (row.equality or pyo.is_fixed(row.body)
                or any(id(v) in etas for v in identify_variables(row.body))):
            continue
        if row.has_lb():
            slacks.append(row.body-row.lower)
        if row.has_ub():
            slacks.append(row.upper-row.body)
    return slacks


def propose_reference(data, xbar, options, remaining=None, *, proximity=None,
                      center_xbar=False, margins=None):
    """Solve a continuous margin QP followed by a margin-restricted economic LP.

    With a complete proximity snapshot, the second solve minimizes squared
    physical-variable displacement instead of the economic objective.
    With center_xbar, it minimizes displacement of first-stage variables only.
    Saved margins skip the first QP and reproduce its restrictions after cuts
    from a distributed evaluation have been installed on the ordinary master.
    Use a temporary block on the existing master and a separate solver. Legacy
    persistent interfaces rebuild that scratch instance between the two solves
    to avoid expensive individual deletions. All temporary model changes are
    undone before the ordinary master solver is used again.
    """
    started = time.monotonic()
    data.pop('proposed_snapshot', None)
    data.pop('proposed_margins', None)
    descriptor, cache = data['descriptor'], data['cache']
    timings = {}
    diagnostics = dict(status='unavailable', method='qp', timings=timings)
    if remaining is not None and remaining <= 0:
        return None, dict(diagnostics, status='time_limit')
    if descriptor.validate_candidate is not None:
        return None, dict(diagnostics, status='custom_validation_required')
    if not cache.affine:
        return None, dict(diagnostics, status='non_affine_master')
    name = options['root_solver']
    solver = pyo.SolverFactory(name)
    capability = getattr(solver, 'has_capability', None)
    if not solver.available(exception_flag=False) or (capability is not None
            and not capability('quadratic_objective')):
        raise RuntimeError(f'L-shaped startup reference requires continuous convex QP support '
                           f'from root_solver={name!r}; no fallback solver is used')
    controls = dict(options.get('root_solver_options') or {})
    controls.update(sputils.fold_solver_options_layers(options.get('root_solver_options_layers') or (), 0))
    solver.options.update(translate_solver_options(controls, name))
    persistent = sputils.is_persistent(solver)
    label = 'reference refresh' if proximity is not None else 'warm-up'
    instance_name = 'reference_refresh' if proximity is not None else 'startup_reference'
    model, objective = descriptor.model, cache.objective
    expression, sense = objective.expr, objective.sense
    original_values = tuple(v.value for v in cache.variables)
    integers = [(v, v.domain, v.lb, v.ub) for v in cache.variables if v.is_integer()]
    slacks = _margin_slacks(descriptor) if margins is None else [s for s, _ in margins]
    target = options.get('stabilization_target_distance', DEFAULTS['stabilization_target_distance'])
    tolerance = options.get('feasibility_tolerance', 1e-6)
    block = pyo.Block(concrete=True)
    model.add_component('_lshaped_margin_search', block)
    # Auxiliary shortfalls are fractions of the absolute target. A unit RHS
    # avoids QP feasibility routines dropping a 1e-5 margin during phase I.
    margin_scale = target if target > 0 else 1.
    if margins is None:
        block.shortfall = pyo.Var(range(len(slacks)), domain=pyo.NonNegativeReals)
        block.penalty_rows = pyo.Constraint(range(len(slacks)),
            rule=lambda b, i: slacks[i]/margin_scale + b.shortfall[i] >= target/margin_scale)
    block.preserved_margins = pyo.ConstraintList()

    def solve(phase):
        if remaining is not None:
            left = remaining-(time.monotonic()-started)
            if left <= 0:
                diagnostics['status'] = 'time_limit'
                return False
            cap = translate_solver_options({'time_limit': left}, name)
            for key, value in cap.items():
                configured = dict(solver.options).get(key)
                if configured is not None:
                    if 'xpress' in name:
                        configured = abs(configured) if configured else math.inf
                    value = min(left, configured)
                if 'xpress' in name:
                    value = -max(1, math.ceil(abs(value)))
                solver.options[key] = value
        global_toc(f'L-shaped {label}: {phase} starting', True)
        solve_started = time.monotonic()
        try:
            result = (solver.solve(load_solutions=False) if persistent else
                      solver.solve(model, load_solutions=False))
        except Exception as error:
            raise RuntimeError(f'L-shaped startup reference {phase} failed with root_solver={name!r}; '
                               'continuous convex QP support is required') from error
        finally:
            timings[phase + ' solve'] = time.monotonic()-solve_started
        diagnostics['termination'] = str(result.solver.termination_condition) if result is not None else None
        global_toc(f'L-shaped {label}: {phase} {diagnostics["termination"]}; '
                   f'solver call {timings[phase + " solve"]:.3f}s', True)
        if result is None or not pyo.check_optimal_termination(result) or not_good_enough_results(result):
            diagnostics['status'] = 'solver_failed'
            return False
        load_started = time.monotonic()
        try:
            if persistent:
                solver.load_vars()
            else:
                model.solutions.load_from(result)
        finally:
            timings[phase + ' load'] = time.monotonic()-load_started
        return True

    try:
        for variable, _, lower, upper in integers:
            variable.domain = pyo.Reals
            variable.setlb(lower)
            variable.setub(upper)
        if proximity is not None:
            # Objective-only eta variables may be absent from the auxiliary
            # solver model. Retain their certified values in that case.
            for variable, value in proximity.items():
                if not variable.fixed:
                    variable.set_value(value, skip_validation=True)
        # Seed policy values without claiming that xbar is jointly feasible.
        for variable, value in zip(descriptor.first_stage_variables.values(), xbar):
            if not variable.fixed:
                variable.set_value(value, skip_validation=True)
        if center_xbar:
            # An eta appearing only in the economic objective can be absent
            # from both QPs. Supply a bounded seed for the candidate payload;
            # recourse certification, not this seed, supplies its true value.
            for variable in descriptor.eta_variables.values():
                if variable.value is None and not variable.fixed:
                    value = max(0., variable.lb) if variable.lb is not None else 0.
                    if variable.ub is not None:
                        value = min(value, variable.ub)
                    variable.set_value(value, skip_validation=True)
        if margins is None:
            objective.sense = pyo.minimize
            penalty = pyo.quicksum(u*u for u in block.shortfall.values())
            objective.set_value(penalty)
            if persistent:
                set_instance_retry(model, solver, instance_name)
            timings['initial_setup'] = time.monotonic()-started
            if not solve('margin QP'):
                return None, diagnostics
        phase = ('xbar proximity QP' if center_xbar else
                 'economic LP' if proximity is None else 'proximity QP')
        global_toc(f'L-shaped {label}: preparing {phase}', True)
        transition_started = time.monotonic()
        if margins is None:
            achieved = [float(pyo.value(slack)) for slack in slacks]
            if not all(math.isfinite(value) for value in achieved):
                raise RuntimeError('Nonfinite startup margin')
            diagnostics['margin_shortfall_objective'] = margin_scale**2*float(pyo.value(penalty))
            margins = tuple((slack, max(0., min(target, value)-tolerance))
                            for slack, value in zip(slacks, achieved))
        diagnostics.update(target_distance=target, margin_sides=len(slacks))
        # Give the next solve the feasibility-tolerance allowance of the first;
        # never relax original model rows or bounds.
        for slack, lower in margins:
            block.preserved_margins.add(slack/margin_scale >= lower/margin_scale)
        if center_xbar:
            objective.set_value(pyo.quicksum((v-value)**2 for v, value in
                zip(descriptor.first_stage_variables.values(), xbar) if not v.fixed))
            objective.sense = pyo.minimize
        elif proximity is None:
            objective.set_value(expression)
            objective.sense = sense
        else:
            etas = {id(v) for v in descriptor.eta_variables.values()}
            objective.set_value(pyo.quicksum((v-proximity[v])**2 for v in cache.variables
                                           if not v.fixed and id(v) not in etas))
            objective.sense = pyo.minimize
        # The achieved margins replace the soft rows. Leaving now-costless
        # shortfalls in the second QP introduces unnecessary degeneracy.
        if hasattr(block, 'penalty_rows'):
            block.del_component(block.penalty_rows)
            block.del_component(block.shortfall)
        timings['transition_model'] = time.monotonic()-transition_started
        setup_started = time.monotonic()
        if persistent:
            # Legacy persistent plugins have no public batch deletion API;
            # deleting each row/column can be quadratic in model size. This
            # solver is disposable and does not own the ordinary master basis.
            set_instance_retry(model, solver, instance_name)
        timings['transition_solver'] = time.monotonic()-setup_started
        global_toc(f'L-shaped {label}: {phase} prepared; '
                   f'model edits {timings["transition_model"]:.3f}s, '
                   f'solver setup {timings["transition_solver"]:.3f}s', True)
        # HiGHS' active-set QP initialization can discard tiny hard margins.
        # Prefer its newer IPM for the proximity QP, leaving the soft-margin
        # solve and all explicit user method choices unchanged.
        if (proximity is not None or center_xbar) and name == 'highs' and solver.version()[:2] >= (1, 15):
            solver.options.setdefault('solver', 'ipm')
        if not solve(phase):
            return None, diagnostics
        if not cache.feasible(tolerance, check_integrality=False):
            diagnostics['status'] = 'infeasible_master'
            return None, diagnostics
        values = tuple(float(v.value) for v in descriptor.first_stage_variables.values())
        data['proposed_snapshot'] = pyo.ComponentMap((v, float(v.value)) for v in cache.variables)
        if center_xbar:
            data['proposed_margins'] = margins
        diagnostics.update(status='master_feasible',
            minimum_margin=min((float(pyo.value(s)) for s in slacks), default=None),
            max_xbar_displacement=float(np.max(np.abs(np.asarray(values)-xbar), initial=0.)))
        return values, diagnostics
    finally:
        cleanup_started = time.monotonic()
        objective.set_value(expression)
        objective.sense = sense
        model.del_component(block)
        for variable, domain, lower, upper in integers:
            variable.domain = domain
            variable.setlb(lower)
            variable.setub(upper)
        for variable, value in zip(cache.variables, original_values):
            if not variable.fixed:
                variable.set_value(value, skip_validation=True)
        timings['cleanup'] = time.monotonic()-cleanup_started
        diagnostics['seconds'] = time.monotonic()-started



class ReferenceWarmup:
    """Master-owned reference search; evaluations use the ordinary hub protocol.

    Only one proposal is in flight. Its complete snapshot stays on the master,
    and becomes a stabilization reference only after same-point certification.
    The certified centered point is the default reference. An optional economic
    search follows its cut installation under the saved margin restrictions.
    """

    def __init__(self, owner):
        self.owner = owner
        self.active = bool(owner.options.get('_reference_warmup', False))
        self.started = time.monotonic()
        self.method = owner.options.get('stabilization_initial_reference', 'none')
        self.economic = owner.options.get('stabilization_initial_reference_economic_lp',
                                          DEFAULTS['stabilization_initial_reference_economic_lp'])
        self.stage = 'centered_xbar' if self.method == 'qp' else 'xbar'
        self.margins = None
        self.data = {}
        self.stats = dict(status='pending', method=self.method, rounds=0,
                          recourse_evaluations=0, feasibility_cuts=0, optimality_cuts=0,
                          seconds=0.)
        if self.active:
            self.data.update(descriptor=owner.descriptor, cache=owner.validation_cache)
            owner.lshaped_diagnostics['interior_reference'] = self.stats
            global_toc('L-shaped warm-up: starting reference search in the main loop', True)

    def remaining(self):
        limit = self.owner.options.get('stabilization_initial_reference_time_limit')
        deadline = self.owner.options.get('_solve_deadline', math.inf)
        if limit is not None:
            deadline = min(deadline, self.started + limit)
        return None if math.isinf(deadline) else max(0., deadline-time.monotonic())

    def finish(self, status, *, continuing=True):
        self.active = False
        self.stats.update(status=status, elapsed_seconds=time.monotonic()-self.started)
        self.data.pop('proposed_snapshot', None)
        self.data.pop('proposed_margins', None)
        self.margins = None
        reference = 'centered xbar' if self.stage == 'centered_xbar' else self.stage
        detail = (f'{status}; ending warm-up' if not continuing else
                  f'first reference certified ({reference}); switching to regular L-shaped rounds'
                  if status == 'accepted' else
                  f'{status}; switching to regular L-shaped rounds without a warm-up reference')
        global_toc(f'L-shaped warm-up: {detail}', True)

    def propose(self, candidate_id):
        from mpisppy.utils.lshaped.protocol import MasterCandidate
        owner = self.owner
        remaining = self.remaining()
        if remaining is not None and remaining <= 0:
            self.finish('time_limit')
            return None
        anchor = owner.startup_anchor
        if anchor is None:
            self.finish('unavailable')
            return None
        xbar = anchor[0]
        if self.method == 'qp':
            point, info = propose_reference(self.data, xbar, owner.options, remaining,
                center_xbar=self.stage == 'centered_xbar', margins=self.margins)
            self.margins = None
            self.stats['seconds'] += info.get('seconds', 0.)
            self.stats.update({k: v for k, v in info.items() if k != 'seconds'})
            if point is None:
                self.finish(info['status'])
                return None
            for variable, value in self.data['proposed_snapshot'].items():
                variable.set_value(value, skip_validation=True)
            eligible = True  # propose_reference checked original master rows.
            cost = float(owner.descriptor.actual_cost())
            etas = tuple(float(v.value) for v in owner.descriptor.eta_variables.values())
        else:
            point, cost = xbar, None
            for variable, value in zip(owner.descriptor.first_stage_variables.values(), point):
                if not variable.fixed:
                    variable.set_value(value, skip_validation=True)
            for variable in owner.descriptor.eta_variables.values():
                if not variable.fixed:
                    value = max(0., variable.lb) if variable.lb is not None else 0.
                    if variable.ub is not None:
                        value = min(value, variable.ub)
                    variable.set_value(value)
            etas = tuple(float(v.value) for v in owner.descriptor.eta_variables.values())
            eligible = (owner.descriptor.validate_candidate is None and
                owner.validation_cache.feasible(owner.options.get('feasibility_tolerance', 1e-6),
                                                check_integrality=False))
        self.stats['rounds'] += 1
        self.stats['stage'] = self.stage
        return MasterCandidate(candidate_id, tuple(point), etas, phase='warmup',
            source='startup_centered_xbar' if self.stage == 'centered_xbar' else 'startup_reference',
            master_cost=cost, incumbent_eligible=False,
            reference_eligible=eligible)

    def accept(self, candidate, cuts, statuses, *, continuing=True):
        self.stats['recourse_evaluations'] += len(statuses)
        self.stats['feasibility_cuts'] += sum(not cut.eta_coefficients for cut in cuts)
        self.stats['optimality_cuts'] += sum(bool(cut.eta_coefficients) for cut in cuts)
        feasible = all(status['status'] == 'optimal' for status in statuses)
        if self.stage == 'centered_xbar' and feasible and candidate.reference_eligible:
            self.stats['centered_xbar_rounds'] = self.stats['rounds']
        if self.economic and self.stage == 'centered_xbar' and feasible and candidate.reference_eligible:
            if not continuing:
                # The driver's shutdown supplies the actual termination reason.
                return
            self.margins = self.data.pop('proposed_margins')
            self.data.pop('proposed_snapshot')
            self.stage = 'economic'
            global_toc('L-shaped warm-up: centered xbar evaluated; cuts installed; '
                       'continuing with the margin-restricted economic LP', True)
            return
        if feasible and candidate.reference_eligible:
            owner = self.owner
            costs = {status['scenario_id']: status['objective'] for status in statuses}
            etas = owner.context.aggregate_recourse_costs(costs)
            owner.startup_anchor = (candidate.values, etas)
            if self.method == 'qp':
                self.data['snapshot'] = self.data.pop('proposed_snapshot')
                for variable, value in zip(owner.descriptor.eta_variables.values(), etas):
                    self.data['snapshot'][variable] = value
                owner.startup_reference_data = self.data
            self.stats['reference_recourse_objective'] = sum(costs.values())
            self.finish('accepted', continuing=continuing)
        elif any(status['status'] == 'interrupted' for status in statuses):
            self.finish('interrupted', continuing=continuing)
        elif self.method == 'xbar' or feasible:
            self.finish('infeasible_master' if feasible else 'infeasible_recourse', continuing=continuing)
        elif not any(not cut.eta_coefficients for cut in cuts):
            self.finish('no_progress', continuing=continuing)
