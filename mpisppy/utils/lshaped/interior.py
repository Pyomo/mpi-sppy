###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Margin-QP / economic-LP startup search with distributed recourse certification.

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


def propose_reference(data, xbar, options, remaining=None):
    """Solve a continuous margin QP followed by a margin-restricted economic LP.

    Use a temporary block on the existing master. Persistent interfaces retain
    the same instance between the two solves; all temporary model changes are
    undone before the ordinary master solver is used again.
    """
    started = time.monotonic()
    data.pop('proposed_snapshot', None)
    descriptor, cache = data['descriptor'], data['cache']
    diagnostics = dict(status='unavailable', method='qp')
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
    model, objective = descriptor.model, cache.objective
    expression, sense = objective.expr, objective.sense
    original_values = tuple(v.value for v in cache.variables)
    integers = [(v, v.domain, v.lb, v.ub) for v in cache.variables if v.is_integer()]
    slacks = _margin_slacks(descriptor)
    target = options.get('stabilization_target_distance', DEFAULTS['stabilization_target_distance'])
    tolerance = options.get('feasibility_tolerance', 1e-6)
    block = pyo.Block(concrete=True)
    model.add_component('_lshaped_margin_search', block)
    block.shortfall = pyo.Var(range(len(slacks)), domain=pyo.NonNegativeReals)
    block.penalty_rows = pyo.Constraint(range(len(slacks)),
        rule=lambda b, i: slacks[i] + b.shortfall[i] >= target)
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
        global_toc(f'L-shaped warm-up: {phase} starting', True)
        try:
            result = (solver.solve(load_solutions=False) if persistent else
                      solver.solve(model, load_solutions=False))
        except Exception as error:
            raise RuntimeError(f'L-shaped startup reference {phase} failed with root_solver={name!r}; '
                               'continuous convex QP support is required') from error
        diagnostics['termination'] = str(result.solver.termination_condition) if result is not None else None
        global_toc(f'L-shaped warm-up: {phase} {diagnostics["termination"]}', True)
        if result is None or not pyo.check_optimal_termination(result) or not_good_enough_results(result):
            diagnostics['status'] = 'solver_failed'
            return False
        if persistent:
            solver.load_vars()
        else:
            model.solutions.load_from(result)
        return True

    try:
        for variable, _, lower, upper in integers:
            variable.domain = pyo.Reals
            variable.setlb(lower)
            variable.setub(upper)
        # Seed policy values without claiming that xbar is jointly feasible.
        for variable, value in zip(descriptor.first_stage_variables.values(), xbar):
            if not variable.fixed:
                variable.set_value(value, skip_validation=True)
        objective.sense = pyo.minimize
        objective.set_value(pyo.quicksum(u*u for u in block.shortfall.values()))
        if persistent:
            set_instance_retry(model, solver, 'startup_reference')
        if not solve('margin QP'):
            return None, diagnostics
        achieved = [float(pyo.value(slack)) for slack in slacks]
        if not all(math.isfinite(value) for value in achieved):
            raise RuntimeError('Nonfinite startup margin')
        diagnostics.update(target_distance=target, margin_sides=len(slacks),
            margin_shortfall_objective=float(pyo.value(objective)))
        # Give the next solve the feasibility-tolerance allowance of the first;
        # never relax original model rows or bounds.
        for slack, value in zip(slacks, achieved):
            row = block.preserved_margins.add(slack >= max(0., min(target, value)-tolerance))
            if persistent:
                solver.add_constraint(row)
        objective.set_value(expression)
        objective.sense = sense
        if persistent:
            solver.set_objective(objective)
        if not solve('economic LP'):
            return None, diagnostics
        if not cache.feasible(tolerance, check_integrality=False):
            diagnostics['status'] = 'infeasible_master'
            return None, diagnostics
        values = tuple(float(v.value) for v in descriptor.first_stage_variables.values())
        data['proposed_snapshot'] = pyo.ComponentMap((v, float(v.value)) for v in cache.variables)
        diagnostics.update(status='master_feasible',
            minimum_margin=min((float(pyo.value(s)) for s in slacks), default=None),
            max_xbar_displacement=float(np.max(np.abs(np.asarray(values)-xbar), initial=0.)))
        return values, diagnostics
    finally:
        diagnostics['seconds'] = time.monotonic()-started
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



class ReferenceWarmup:
    """Master-owned reference search; evaluations use the ordinary hub protocol.

    Only one proposal is in flight. Its complete snapshot stays on the master,
    and becomes a stabilization reference only after same-point certification.
    """

    def __init__(self, owner):
        self.owner = owner
        self.active = bool(owner.options.get('_reference_warmup', False))
        self.started = time.monotonic()
        self.method = owner.options.get('stabilization_initial_reference', 'none')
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
        detail = (f'{status}; ending warm-up' if not continuing else
                  'first reference certified; switching to regular L-shaped rounds'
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
            point, info = propose_reference(self.data, xbar, owner.options, remaining)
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
        return MasterCandidate(candidate_id, tuple(point), etas, phase='warmup',
            source='startup_reference', master_cost=cost, incumbent_eligible=False,
            reference_eligible=eligible)

    def accept(self, candidate, cuts, statuses, *, continuing=True):
        self.stats['recourse_evaluations'] += len(statuses)
        self.stats['feasibility_cuts'] += sum(not cut.eta_coefficients for cut in cuts)
        self.stats['optimality_cuts'] += sum(bool(cut.eta_coefficients) for cut in cuts)
        feasible = all(status['status'] == 'optimal' for status in statuses)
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
