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
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from mpisppy import MPI, global_toc
from mpisppy.spopt import set_instance_retry
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.sputils import not_good_enough_results, translate_solver_options


def _margin_slacks(descriptor):
    """Absolute slack expressions for physical bounds and inequalities.

    Eta bounds and optimality rows approximate cost, not policy feasibility.
    Equalities and fixed variables cannot be opened and are left unchanged.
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
        if row.equality or any(id(v) in etas for v in identify_variables(row.body)):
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
    undone before the ordinary master solver is constructed.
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
        global_toc(f'L-shaped startup reference: {phase} starting', True)
        try:
            result = (solver.solve(load_solutions=False) if persistent else
                      solver.solve(model, load_solutions=False))
        except Exception as error:
            raise RuntimeError(f'L-shaped startup reference {phase} failed with root_solver={name!r}; '
                               'continuous convex QP support is required') from error
        diagnostics['termination'] = str(result.solver.termination_condition) if result is not None else None
        global_toc(f'L-shaped startup reference: {phase} {diagnostics["termination"]}', True)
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
                         initial_cuts=(), started=None):
    """Bank bootstrap/search cuts and certify a common continuous reference.

    Only recourse-certified points seed stabilization. The restricted economic
    master's objective is never published as a global bound or incumbent.
    """
    from mpisppy.utils.lshaped.aggregation import AggregationSelection, FixedAggregation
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
    aggregation = (FixedAggregation(context, pools,
        batch_size=options.get('aggregation_batch_size', DEFAULTS['aggregation_batch_size']))
        if context.aggregation_groups else None)
    data = None
    accumulated = {}
    rounds, evaluations, feasibility_count, optimality_count, solve_seconds = 0, 0, 0, 0, 0.
    method = options['stabilization_initial_reference']
    diagnostics = dict(status='time_limit', method=method)

    def install(rows):
        if not master:
            return
        for cut in rows:
            if cut.cut_id not in accumulated:
                accumulated[cut.cut_id] = cut
                data['descriptor'].model._lshaped_reference_cuts.add(
                    cut_expression(data['descriptor'], cut) <= 0)

    def transfer(rows):
        payload = codec.pack_cuts(rows, candidate)
        gathered = gather_numeric(comm, payload, root, 2*byte_limit+24*comm.Get_size())
        if gathered is not None:
            install(codec.unpack_cuts(codec.merge_cut_packets(gathered, 0), candidate))

    try:
        if master and not expired():
            data = master_builder(context)
            data['descriptor'].model._lshaped_reference_cuts = pyo.ConstraintList()
            install(initial_cuts)
        while not comm.allreduce(expired(), op=MPI.LOR):
            def propose():
                if not master:
                    return None
                if method == 'xbar':
                    return xbar, dict(status='proposed', method='xbar')
                return propose_reference(data, xbar, options, remaining())
            point, diagnostics = comm.bcast(propose(), root=root)
            rounds += 1
            solve_seconds += diagnostics.get('seconds', 0.)
            if point is None:
                break
            candidate.values = point
            costs = np.zeros(len(scenarios)+3, dtype='d')
            rows, pending = [], []
            optimality = {name: (pool.baseline_source_id,) for name, pool in pools.items()}
            local_counts = np.zeros(2, dtype='i')
            def evaluate():
                for index, name in enumerate(local_models):
                    if expired():
                        break
                    with reference_solve_budget(oracle, index, remaining()):
                        result = oracle.evaluate_recourse(index, 0, point)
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
                    elif result.status == EvaluationStatus.INTERRUPTED:
                        costs[-1] = 1
                        break
                    elif result.status != EvaluationStatus.INFEASIBLE:
                        raise RuntimeError(f'Initial reference recourse failed for {name}: {result.status.value}')
                    pool = pools[name]
                    key = pool.add(result.cut)
                    local_counts[int(bool(result.cut.eta_coefficients))] += 1
                    if aggregation is not None and result.cut.eta_coefficients:
                        optimality[name] = (key,)
                    else:
                        selected = pool.select_bootstrap(key)
                        pool.mark_pending(c.cut_id for c in selected)
                        pending.extend(selected)
                        rows.append(pool.record(key))
            hook('pre_solve_loop')
            with evaluation_scope(oracle.solve_owner, 'startup_reference', 0):
                evaluate()
            hook('post_solve_loop')
            old_feasibility = sum(not cut.eta_coefficients for cut in accumulated.values())
            if aggregation is not None:
                rows = aggregation.combine(candidate, AggregationSelection(tuple(rows), optimality),
                    comm, root, force=True, limit=1)
            # Retain completed cuts even if another scenario timed out, and
            # install the final optimality batch before accepting the reference.
            transfer(rows)
            for cut in pending:
                pools[cut.scenario_id].mark_delivered((cut.cut_id,))
            if aggregation is not None:
                aggregation.mark_delivered()
            counts = np.empty_like(local_counts)
            comm.Allreduce(local_counts, counts, op=MPI.SUM)
            feasibility_count += int(counts[0])
            optimality_count += int(counts[1])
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
                    etas = context.aggregate_recourse_costs(dict(zip(scenarios, totals[:-3])))
                    oracle.startup_lp_anchor = (point, etas)
                    if method != 'xbar':
                        data['snapshot'] = data.pop('proposed_snapshot')
                        for variable, value in zip(data['descriptor'].eta_variables.values(), etas):
                            data['snapshot'][variable] = value
                break
            if stopped or totals[-1]:
                diagnostics['status'] = 'time_limit' if stopped else 'interrupted'
                break
            if method == 'xbar':
                break
            progressed = sum(not cut.eta_coefficients for cut in accumulated.values()) > old_feasibility
            if not comm.bcast(progressed if master else None, root=root):
                diagnostics['status'] = 'no_progress'
                break
    finally:
        if master and data is not None:
            data['descriptor'].model.del_component('_lshaped_reference_cuts')
            data.pop('proposed_snapshot', None)
            oracle.startup_reference_data = data
    diagnostics.update(rounds=rounds, recourse_evaluations=evaluations,
                       feasibility_cuts=feasibility_count, optimality_cuts=optimality_count,
                       seconds=solve_seconds, elapsed_seconds=time.monotonic()-started, time_limit=budget)
    return tuple(accumulated.values()), diagnostics
