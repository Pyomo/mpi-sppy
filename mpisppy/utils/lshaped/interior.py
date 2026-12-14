###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Budgeted master/recourse feasibility search for a startup reference.

This is an interior-point heuristic, not an analytic-center certificate. The
master is prepared once, before its persistent solver and Benders rows exist.
Ipopt reads integer variables as continuous; their Pyomo domains remain intact.
The objective changes temporarily; recourse feasibility rows are added as
needed, without imposing artificial positive slack. The optional ``center`` objective
balances distance to xbar with softened logarithmic penalties on policy bounds.
``proximity`` uses only squared distance; a positive Ipopt mu_target supplies
barrier pressure on bounds and inequality slacks without explicit log terms.
Recourse certification happens on the scenario owners before this point can
seed stabilization.
"""

import math
import time
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
from pyomo.common.errors import ApplicationError

from mpisppy import MPI
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.sputils import not_good_enough_results, translate_solver_options

# A positive shift permits bounds forced active by first-stage constraints.
# This is deliberately not a strict barrier or an analytic-center certificate.
_BOUND_SHIFT = 1e-6
_MARGIN_THRESHOLD = 1e-5


def _policy_geometry(descriptor, xbar):
    """Collect bound scales once; do not traverse the constraint expressions."""
    geometry = []
    for variable, target in zip(descriptor.first_stage_variables.values(), xbar):
        if variable.fixed:
            continue
        lb, ub = variable.lb, variable.ub
        lb = float(lb) if lb is not None and math.isfinite(lb) else None
        ub = float(ub) if ub is not None and math.isfinite(ub) else None
        if lb is not None and ub is not None:
            if lb == ub:
                continue
            scale = ub-lb
        elif lb is not None:
            scale = max(1., abs(target-lb))
        elif ub is not None:
            scale = max(1., abs(ub-target))
        else:
            scale = max(1., abs(target))
        geometry.append((variable, float(target), lb, ub, scale))
    return geometry


def _center_objective(geometry, strength):
    # The diagonal quadratic regularizes unbounded directions and makes xbar
    # the target, independently of the starting point supplied to Ipopt.
    terms = []
    for variable, target, lb, ub, scale in geometry:
        terms.append(.5*((variable-target)/scale)**2)
        if strength and lb is not None:
            terms.append(-strength*pyo.log(_BOUND_SHIFT+(variable-lb)/scale))
        if strength and ub is not None:
            terms.append(-strength*pyo.log(_BOUND_SHIFT+(ub-variable)/scale))
    return pyo.quicksum(terms)


def _margin_diagnostics(geometry):
    initial, final = [], []
    for variable, target, lb, ub, scale in geometry:
        if lb is not None:
            initial.append((target-lb)/scale)
            final.append((variable.value-lb)/scale)
        if ub is not None:
            initial.append((ub-target)/scale)
            final.append((ub-variable.value)/scale)
    initial, final = np.asarray(initial), np.asarray(final)
    return dict(policy_variables=len(geometry), bound_sides=len(initial),
        xbar_near_bound_sides=int(np.count_nonzero(initial <= _MARGIN_THRESHOLD)),
        reference_near_bound_sides=int(np.count_nonzero(final <= _MARGIN_THRESHOLD)),
        opened_bound_sides=int(np.count_nonzero(
            (initial <= _MARGIN_THRESHOLD) & (final > _MARGIN_THRESHOLD))),
        minimum_scaled_margin=float(final.min()) if final.size else None,
        scaled_margin_threshold=_MARGIN_THRESHOLD)


def propose_reference(data, xbar, options, remaining=None):
    """Return proposed nonants and diagnostics, preserving the master's state."""
    descriptor, cache = data['descriptor'], data['cache']
    method = options.get('stabilization_initial_reference',
                         DEFAULTS['stabilization_initial_reference'])
    start = options.get('stabilization_ipopt_start', DEFAULTS['stabilization_ipopt_start'])
    diagnostics = dict(status='unavailable', method=method,
                       initialization='xbar_policy' if start == 'xbar' else 'finite_bound_midpoints')
    if remaining is not None and remaining <= 0:
        diagnostics['status'] = 'time_limit'
        return None, diagnostics
    if descriptor.validate_candidate is not None:
        # Its application-specific completion may require integrality. Match
        # the existing conservative startup-anchor contract.
        diagnostics['status'] = 'custom_validation_required'
        return None, diagnostics
    if not cache.affine:
        diagnostics['status'] = 'non_affine_master'
        return None, diagnostics
    solver = pyo.SolverFactory('ipopt')
    if not solver.available(exception_flag=False):
        raise RuntimeError(
            f'stabilization_initial_reference={method} requires an available Ipopt executable. '
            'Install Ipopt (for example, conda install -c conda-forge ipopt) and ensure '
            'the ipopt executable is on PATH. Installing Ipopt is strongly recommended '
            'to preserve the interior-reference initialization: it is designed to reduce '
            'boundary dual degeneracy and has improved convergence in our benchmarks. '
            'To proceed without Ipopt, explicitly set '
            "stabilization_initial_reference='xbar' and stabilization_initial_reference_weight=0 "
            '(generic cylinders: --lshaped-stabilization-initial-reference xbar '
            '--lshaped-stabilization-initial-reference-weight 0). This uses the '
            'moving-reference policy without interior-reference initialization and may '
            'converge more slowly.')
    solver.options.update(options.get('stabilization_ipopt_options', {}))
    solver.options['bound_relax_factor'] = 0.
    solver.options['honor_original_bounds'] = 'yes'
    solver.options.setdefault('tol', 1e-8)
    if method == 'proximity':
        # Older AMPL drivers do not expose every native Ipopt option as a
        # command-line keyword. Pyomo's OF_ prefix uses a managed options file.
        target = solver.options.pop('mu_target', options.get(
            'stabilization_ipopt_mu_target', DEFAULTS['stabilization_ipopt_mu_target']))
        solver.options.setdefault('OF_mu_target', target)
        diagnostics['mu_target'] = float(solver.options['OF_mu_target'])
    if remaining is not None:
        solver.options['max_cpu_time'] = min(remaining, solver.options.get('max_cpu_time', remaining))
    objective = cache.objective
    original_expression = objective.expr
    original_values = tuple(v.value for v in cache.variables)
    geometry = _policy_geometry(descriptor, xbar)
    started = time.perf_counter()
    try:
        policy_targets = pyo.ComponentMap(zip(descriptor.first_stage_variables.values(), xbar))
        for variable in cache.variables:
            if variable.fixed:
                continue
            lb, ub = variable.lb, variable.ub
            if start == 'xbar' and variable in policy_targets:
                # Supply the actual averaged policy, including bound values;
                # Ipopt applies its own bound_push/bound_frac initialization.
                value = policy_targets[variable]
                if lb is not None:
                    value = max(value, lb)
                if ub is not None:
                    value = min(value, ub)
            elif (lb is not None and ub is not None
                    and math.isfinite(lb) and math.isfinite(ub)):
                value = .5*lb+.5*ub
            else:
                value = policy_targets.get(variable, variable.value)
                if value is None:
                    value = 0.
                if lb is not None:
                    value = max(value, lb)
                if ub is not None:
                    value = min(value, ub)
            variable.set_value(value, skip_validation=True)
        # Etas disappear from the NL problem when used only in the objective.
        # No integer relaxation transformation, row changes, or persistent
        # solver synchronization is needed.
        if method in ('center', 'proximity'):
            strength = (options.get('stabilization_center_strength',
                                    DEFAULTS['stabilization_center_strength'])
                        if method == 'center' else 0.)
            expression = _center_objective(geometry, strength)
            # Centering is always minimization, including an explicit master
            # represented as a maximization objective.
            objective.set_value(expression if objective.is_minimizing() else -expression)
            diagnostics.update(center_strength=strength,
                               bound_shift=_BOUND_SHIFT if strength else None)
        else:
            objective.set_value(0.)
        eta_ids = {id(v) for v in descriptor.eta_variables.values()}
        free = [v for v in cache.variables if not v.fixed and id(v) not in eta_ids]
        if free:
            # Preserve bound-only policy variables in a constant-objective NL
            # file, without dummy objective terms or additional constraints.
            try:
                result = solver.solve(descriptor.model, load_solutions=False,
                                      export_nonlinear_variables=free)
            except ApplicationError as error:
                diagnostics.update(status='solver_failed', error=str(error))
                return None, diagnostics
            diagnostics['termination'] = str(result.solver.termination_condition) if result is not None else None
            if not_good_enough_results(result):
                diagnostics['status'] = 'solver_failed'
                return None, diagnostics
            descriptor.model.solutions.load_from(result)
        else:
            diagnostics['termination'] = 'fixed_policy'
            # With no solve, these initialized values are our constructed point.
            if not cache.feasible(options.get('feasibility_tolerance', 1e-6), check_integrality=False):
                diagnostics['status'] = 'infeasible_master'
                return None, diagnostics
        values = tuple(float(v.value) for v in descriptor.first_stage_variables.values())
        coordinates = dict(zip(descriptor.first_stage_variables, values))
        if not free and any(cut.violation(coordinates, {}) > options.get('feasibility_tolerance', 1e-6)
               for cut in data.get('reference_cuts', {}).values()):
            diagnostics['status'] = 'infeasible_master'
            return None, diagnostics
        data['proposed_snapshot'] = pyo.ComponentMap((v, float(v.value)) for v in cache.variables)
        diagnostics.update(status='master_feasible',
            max_xbar_displacement=float(np.max(np.abs(np.asarray(values)-xbar), initial=0.)))
        diagnostics.update(_margin_diagnostics(geometry))
        return values, diagnostics
    finally:
        diagnostics['seconds'] = time.perf_counter()-started
        objective.set_value(original_expression)
        for variable, value in zip(cache.variables, original_values):
            if not variable.fixed:
                variable.set_value(value, skip_validation=True)


@contextmanager
def reference_solve_budget(oracle, index, remaining):
    """Temporarily cap supported LP solvers, preserving ordinary solve controls.

    Restoring an explicit neutral option is necessary for native persistent
    solvers: merely deleting a Python option leaves the native cap in place.
    Unknown interfaces finish their current solve; the caller checks the clock
    before starting another. SPOpt still owns all extension-managed solves.
    """
    if remaining is None:
        yield
        return
    data = oracle.subproblem_data[index]
    solver, name = data.solver, data.solver_name
    defaults = {'xpress': 0, 'gurobi': math.inf, 'cplex': 1e75, 'highs': math.inf}
    family = next((family for family in defaults if family in name), None)
    if family is None:
        yield
        return
    key = next(iter(translate_solver_options({'time_limit': remaining}, name)))
    owner = oracle.solve_owner
    options = dict(solver.options)
    # ConfigDict.get() returns a mutable ConfigValue (and may declare it),
    # unlike dict.get(). Snapshot scalar values before changing any control.
    old = options.get(key, defaults[family])
    if owner is not None:
        options.update(translate_solver_options(owner.options.get('sp_solver_options') or {}, name))
        options.update(translate_solver_options(owner._effective_solver_options(owner._lshaped_iteration), name))
    options.update(translate_solver_options(
        getattr(data.subproblem, '_lshaped_feasibility_solver_options', None) or {}, name))
    limit = options.get(key, defaults[family])
    if family == 'xpress':
        limit = abs(limit) if limit else math.inf
    cap = min(remaining, limit)
    # MAXTIME is integer seconds; round upward so a subsecond remainder
    # cannot become zero (which would remove the limit entirely).
    cap = -max(1, math.ceil(cap)) if family == 'xpress' else cap
    old_override = getattr(owner, '_lshaped_budget_options', None) if owner is not None else None
    solver.options[key] = cap
    if owner is not None:
        owner._lshaped_budget_options = {key: cap}
    try:
        yield
    finally:
        solver.options[key] = old
        if owner is not None:
            if old_override is None:
                del owner._lshaped_budget_options
            else:
                owner._lshaped_budget_options = old_override


def initialize_reference(comm, oracle, local_models, pools, context, xbar, options,
                         master_builder, hook, remaining_startup, *,
                         initial_proposal=None, started=None):
    """Separate recourse infeasibility until a reference is certified or time ends.

    Transfer at most one feasibility row per scenario per round, through the
    normal numeric codec. Only the master collects the accumulated rows. They
    return as ordinary startup cuts, so both masters inherit them, including
    when initialization times out. Temporary Ipopt rows are removed before the
    persistent master is constructed; no native row deletion is needed.
    """
    from mpisppy.utils.lshaped.master import cut_expression
    from mpisppy.utils.lshaped.numeric import NumericCodec, gather_numeric
    from mpisppy.utils.lshaped.protocol import transport_sizes

    started = time.monotonic() if started is None else started
    budget = options.get('stabilization_initial_reference_time_limit',
                         DEFAULTS['stabilization_initial_reference_time_limit'])
    def remaining():
        limits = [value for value in (remaining_startup(),
                  None if budget is None else budget-(time.monotonic()-started)) if value is not None]
        return max(0., min(limits)) if limits else None
    def expired():
        left = remaining()
        return left is not None and left <= 0.

    root = comm.Get_size()-1
    master = comm.Get_rank() == root
    scenarios = tuple(s for s in context.scenario_names if s not in context.embedded_scenarios)
    positions = {name: i for i, name in enumerate(scenarios)}
    codec = NumericCodec(context)
    _, byte_limit = transport_sizes(context, options)
    candidate = SimpleNamespace(candidate_id=0, values=xbar,
                                eta_values=tuple(0. for _ in context.eta_ids))
    data = None
    accumulated = {}
    rounds, evaluations, generated, solve_seconds = 0, 0, 0, 0.
    diagnostics = dict(status='time_limit', method=options['stabilization_initial_reference'])

    def install(rows):
        if not master:
            return
        for cut in rows:
            if cut.cut_id not in accumulated:
                accumulated[cut.cut_id] = cut
                data['reference_cuts'][cut.cut_id] = cut
                data['descriptor'].model._lshaped_reference_cuts.add(
                    cut_expression(data['descriptor'], cut) <= 0)

    def transfer(rows):
        payload = codec.pack_cuts(rows, candidate)
        gathered = gather_numeric(comm, payload, root, byte_limit+24*comm.Get_size())
        if gathered is not None:
            install(codec.unpack_cuts(codec.merge_cut_packets(gathered, 0), candidate))

    try:
        if master and (initial_proposal is not None or not expired()):
            data = master_builder(context)
            data['descriptor'].model._lshaped_reference_cuts = pyo.ConstraintList()
            data['reference_cuts'] = {}
        while not comm.allreduce(expired(), op=MPI.LOR):
            def propose():
                if not master:
                    return None
                if rounds == 0 and initial_proposal is not None:
                    return initial_proposal
                return propose_reference(data, xbar, options, remaining())
            point, diagnostics = comm.bcast(propose(), root=root)
            rounds += 1
            solve_seconds += diagnostics.get('seconds', 0.)
            if point is None:
                break
            costs = np.zeros(len(scenarios)+3, dtype='d')
            rows = []
            newly_pending = []
            def evaluate():
                for index, name in enumerate(local_models):
                    if expired():
                        break
                    with reference_solve_budget(oracle, index, remaining()):
                        result = oracle.evaluate_recourse(index, 0, point, generate_cut=False)
                    costs[-2] += 1
                    if result.status == EvaluationStatus.NEEDS_FEASIBILITY:
                        if expired():
                            break
                        with reference_solve_budget(oracle, index, remaining()):
                            result = oracle.evaluate_feasibility(index, 0, point,
                                recourse_termination=result.termination_condition)
                    if result.status == EvaluationStatus.OPTIMAL:
                        if result.objective is None or not math.isfinite(result.objective):
                            raise RuntimeError(f'Nonfinite initial reference recourse objective for {name}')
                        costs[positions[name]] = result.objective
                        costs[-3] += 1
                    elif result.status == EvaluationStatus.INFEASIBLE:
                        pool = pools[name]
                        key = pool.add(result.cut)
                        selected = pool.select_bootstrap(key)
                        pool.mark_pending(c.cut_id for c in selected)
                        newly_pending.extend(selected)
                        # A duplicate bootstrap row may still be pending for
                        # ordinary masters; it must also constrain Ipopt here.
                        rows.append(pool.record(key))
                    elif result.status == EvaluationStatus.INTERRUPTED:
                        costs[-1] = 1
                        break
                    else:
                        raise RuntimeError(f'Initial reference recourse failed for {name}: {result.status.value}')
            hook('pre_solve_loop')
            with evaluation_scope(oracle.solve_owner, 'startup_reference', 0):
                evaluate()
            hook('post_solve_loop')
            # Always retain completed certificates before checking the budget.
            old_count = len(accumulated)
            transfer(rows)
            for cut in newly_pending:
                pools[cut.scenario_id].mark_delivered((cut.cut_id,))
            total_rows = comm.allreduce(len(rows), op=MPI.SUM)
            generated += total_rows
            totals = np.empty_like(costs)
            comm.Allreduce(costs, totals, op=MPI.SUM)
            evaluations += int(totals[-2])
            accepted = totals[-3] == len(scenarios)
            stopped = comm.allreduce(expired(), op=MPI.LOR)
            diagnostics.update(status='accepted' if accepted else 'infeasible_recourse',
                               feasible_scenarios=int(totals[-3]))
            if accepted and not stopped:
                diagnostics['reference_recourse_objective'] = float(totals[:-3].sum())
                oracle.startup_average_values = point
                if master:
                    oracle.startup_lp_anchor = (point, context.aggregate_recourse_costs(
                        dict(zip(scenarios, totals[:-3]))))
                    data['snapshot'] = data.pop('proposed_snapshot')
                break
            if stopped or totals[-1]:
                diagnostics['status'] = 'time_limit' if stopped else 'interrupted'
                break
            if not comm.bcast(len(accumulated) > old_count if master else None, root=root):
                diagnostics['status'] = 'no_progress'
                break
        else:
            if rounds == 0:
                # The first proposal may already have run during xbar work.
                # Preserve its diagnostics even if no certification can start.
                proposed = comm.bcast(initial_proposal[1]
                    if master and initial_proposal is not None else None, root=root)
                if proposed is not None:
                    diagnostics = dict(proposed)
                    rounds = 1
                    solve_seconds = diagnostics.get('seconds', 0.)
            diagnostics['status'] = 'time_limit'
    finally:
        if master and data is not None:
            data['descriptor'].model.del_component('_lshaped_reference_cuts')
            data.pop('reference_cuts', None)
            data.pop('proposed_snapshot', None)
            oracle.startup_reference_data = data
    diagnostics.update(rounds=rounds, recourse_evaluations=evaluations,
                       feasibility_cuts=generated, seconds=solve_seconds,
                       elapsed_seconds=time.monotonic()-started, time_limit=budget)
    return tuple(accumulated.values()), diagnostics
