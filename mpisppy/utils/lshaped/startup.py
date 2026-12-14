###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Relaxed full-scenario initialization, before either cylinder starts solving."""

import math
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pyomo.environ as pyo
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from mpisppy import MPI, global_toc
from mpisppy.spopt import set_instance_retry
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.sputils import (
    find_active_objective,
    not_good_enough_results,
    translate_solver_options,
)


def full_scenario_lp(model, options, fallback_bound, solve_owner=None):
    """Solve the original LP; retain solver state for subsequent recourse work.

    An unbounded relaxation is not a proof about the integer stochastic
    program. With a supplied recourse bound, initialization can continue from
    a bound-compatible arbitrary point; otherwise fail with that distinction.
    Return None on a solver limit: startup requires optimal relaxations and
    publishes no partial bootstrap when one scenario cannot complete.
    """
    objective = find_active_objective(model)
    expression, sense = objective.expr, objective.sense
    all_variables, rows, used = model._lshaped_startup_structure
    integers = tuple((v, v.domain) for v in all_variables
                     if v.is_integer())
    for variable, _ in integers:
        lower, upper = variable.bounds
        variable.domain = pyo.Reals
        variable.setlb(lower)
        variable.setub(upper)
    if sense == pyo.maximize:
        objective.set_value(-expression)
        objective.sense = pyo.minimize
    solver = (model._solver_plugin if solve_owner is not None
              else pyo.SolverFactory(options['sp_solver']))
    solver.options.update(translate_solver_options(options.get('sp_solver_options', {}),
                                                   options['sp_solver']))
    persistent = isinstance(solver, PersistentSolver)
    try:
        if persistent and solve_owner is None:
            set_instance_retry(model, solver, 'wait_and_see')
        elif persistent:
            for variable, _ in integers:
                solver.update_var(variable)
            solver.set_objective(objective)
        if solve_owner is not None:
            for variable in all_variables:
                if not variable.fixed:
                    variable.set_value(None)
            result = solve_owner.solve_scenario_model(model, solver, 'wait_and_see')
        elif persistent:
            result = solver.solve(load_solutions=False)
        else:
            result = solver.solve(model, load_solutions=False)
        if solve_owner is not None and solve_owner.extensions is not None:
            # Refresh once even on the unbounded-with-eta-bound fallback: rows
            # installed by the extension already belong to the native solver.
            rows = tuple(model.component_data_objects(pyo.Constraint, active=True))
            all_variables = tuple(model.component_data_objects(pyo.Var))
        condition = result.solver.termination_condition if result is not None else None
        bound = None
        if result is not None and pyo.check_optimal_termination(result):
            bound = float(result.problem.lower_bound)
            if not math.isfinite(bound):
                raise RuntimeError('Startup LP did not supply a finite certified bound')
            if not_good_enough_results(result):
                raise RuntimeError('Optimal startup LP did not supply a fresh primal solution')
            if solve_owner is None:
                for variable in all_variables:
                    if not variable.fixed:
                        variable.set_value(None)
                if persistent:
                    solver.load_vars()
                else:
                    model.solutions.load_from(result)
            tolerance = options.get('feasibility_tolerance', 1e-6)
            for variable in all_variables:
                if variable.value is None and id(variable) not in used:
                    value = max(0., variable.lb) if variable.lb is not None else 0.
                    if variable.ub is not None:
                        value = min(value, variable.ub)
                    variable.set_value(value, skip_validation=True)
                value = variable.value
                if value is None or not math.isfinite(value):
                    raise RuntimeError('Startup LP returned an incomplete primal solution')
            primal = pyo.value(objective)
            if not math.isfinite(primal) or bound > primal + tolerance * max(1., abs(primal)):
                raise RuntimeError('Startup LP bound exceeds its primal objective or objective is nonfinite')
        elif condition == pyo.TerminationCondition.infeasible:
            bound = math.inf
        elif condition in (pyo.TerminationCondition.unbounded,
                           pyo.TerminationCondition.infeasibleOrUnbounded):
            if fallback_bound is None:
                raise RuntimeError('Unbounded or ambiguous startup LP relaxation; provide a valid '
                                   'weighted recourse eta bound to continue. This does not prove '
                                   'the original stochastic integer program unbounded.')
        else:
            return None
        values = []
        for variable in model._mpisppy_node_list[0].nonant_vardata_list:
            value = variable.value if bound is not None and math.isfinite(bound) else None
            if value is None:
                value = max(0., variable.lb) if variable.lb is not None else 0.
                if variable.ub is not None:
                    value = min(value, variable.ub)
            if not math.isfinite(value):
                raise RuntimeError('Nonfinite startup first-stage solution')
            values.append(float(value))
        return bound, tuple(values), solver, rows
    finally:
        objective.set_value(expression)
        objective.sense = sense
        for variable, domain in integers:
            variable.domain = domain


def initialize(comm, cache, metadata, context, options, split_recourse,
               solve_owner=None, master_builder=None):
    """Return local reusable evaluator state and master-only initial cut rows."""
    started = time.monotonic()
    def expired():
        return options.get('time_limit') is not None and time.monotonic() - started >= options['time_limit']
    if options.get('max_iter', DEFAULTS['max_iter']) == 0:
        options['startup_termination'] = 'iteration_limit'
        return None, ()
    if comm.allreduce(expired(), op=MPI.LOR):
        options['startup_termination'] = 'time_limit'
        return None, ()
    embedded = set(context.embedded_scenarios)
    local_solvers, summaries = {}, {}
    def extension_hook(name):
        if solve_owner is not None and solve_owner.extensions is not None:
            getattr(solve_owner.extobject, name)()

    if solve_owner is not None:
        global_toc('L-shaped initialization: preparing wait-and-see LP solvers', comm.Get_rank() == 0)
        solve_owner._create_solvers()
    extension_hook('iter0_post_solver_creation')
    extension_hook('pre_solve_loop')

    def solve_local():
        for name, model in cache.items():
            if expired():
                break
            # Embedded LPs contribute to xbar but have no decomposed eta.
            fallback = context.eta_lower_bounds.get(name)
            result = full_scenario_lp(model, options, fallback, solve_owner)
            if result is None:
                return True
            bound, values, solver, rows = result
            summaries[name] = (bound, values)
            local_solvers[name] = (solver, rows)
        return False
    global_toc('L-shaped initialization: starting wait-and-see LP solves', comm.Get_rank() == 0)
    with evaluation_scope(solve_owner, 'wait_and_see'):
        limited = solve_local()
    extension_hook('post_solve_loop')
    if comm.allreduce(expired(), op=MPI.LOR):
        options['startup_termination'] = 'time_limit'
        global_toc('L-shaped wait-and-see LP solves: time limit reached', comm.Get_rank() == 0)
        return None, ()
    if comm.allreduce(any(entry[0] == math.inf for entry in summaries.values()), op=MPI.LOR):
        options['startup_termination'] = 'infeasible'
        global_toc('L-shaped wait-and-see LP solves: infeasible scenario', comm.Get_rank() == 0)
        return None, ()
    if comm.allreduce(limited, op=MPI.LOR):
        options['startup_termination'] = 'recourse_limit'
        global_toc('L-shaped wait-and-see LP solves: solver limit reached', comm.Get_rank() == 0)
        return None, ()
    global_toc('L-shaped initialization: wait-and-see LP solves completed', comm.Get_rank() == 0)
    from mpisppy.utils.lshaped.grouping import (
        distributed_solution_groups,
        solution_grouping_requested,
    )
    if solution_grouping_requested(options):
        global_toc('L-shaped initialization: starting solution grouping', comm.Get_rank() == 0)
        groups, diagnostics = distributed_solution_groups(
            comm, summaries, context, options)
        # Singleton groups need no aggregation: use the normal scenario-owned
        # multicut path, including its local admission and direct cut delivery.
        if all(len(members) == 1 for _, members in groups):
            groups = ()
            diagnostics['summary'] += '; using multicut (no scenarios merged)'
        global_toc(diagnostics['summary'], comm.Get_rank() == 0)
        context = replace(context, aggregation_groups=groups)
        options['_solution_grouping'] = diagnostics
        if solve_owner is not None:
            from mpisppy.utils.lshaped.protocol import fingerprint
            solve_owner.context = context
            solve_owner.identity = fingerprint(context, solve_owner.run_id)
            if not hasattr(solve_owner, 'lshaped_diagnostics'):
                solve_owner.lshaped_diagnostics = {}
            solve_owner.lshaped_diagnostics['solution_grouping'] = diagnostics
        if comm.allreduce(expired(), op=MPI.LOR):
            options['startup_termination'] = 'time_limit'
            return None, ()
    local_average = np.zeros(len(context.variable_ids), dtype='d')
    local_bound = 0.
    missing_bound = False
    for name, (bound, values) in summaries.items():
        probability = metadata[name]['probability']
        local_average += probability * np.asarray(values)
        if bound is None:
            missing_bound = True
        else:
            local_bound += probability * bound
    average = np.empty_like(local_average)
    comm.Allreduce(local_average, average, op=MPI.SUM)
    xbar = tuple(average)
    missing_bound = comm.allreduce(missing_bound, op=MPI.LOR)
    outer_bound = comm.allreduce(local_bound, op=MPI.SUM)
    options['startup_outer_bound'] = None if missing_bound else outer_bound
    handles = pyo.ConcreteModel()
    handles.x = pyo.Var(context.variable_ids)
    coordinates = dict(handles.x.items())
    oracle = StandardL1CutGenerator(complete_recourse=options.get('complete_recourse', False))
    if options.get('stabilization_reference') == 'feasible_average':
        oracle.startup_average_values = xbar
    oracle.solve_owner = solve_owner
    oracle.set_input(list(coordinates.values()), comm=MPI.COMM_SELF, variable_ids=context.variable_ids)
    decomposed = tuple(name for name in context.scenario_names if name not in embedded)
    # Reuse the xbar evaluations for a relaxation-only stabilization reference.
    # Reduce scalar costs/counts once; do not gather recourse primals or solve again.
    anchor_costs = (np.zeros(len(decomposed)+1, dtype='d')
                    if options.get('synchronous_stabilization', False) else None)
    scenario_positions = {name: i for i, name in enumerate(decomposed)}
    oracle.set_scenarios(decomposed)
    local_models, cuts = {}, []
    bootstrap_keys = {"baseline": {}, "xbar": {}}
    pools = make_cut_pools(context, (name for name in cache if name not in embedded), options)

    def admit_bootstrap(cut, phase):
        pool = pools[cut.scenario_id]
        key = pool.add(cut)
        if phase == 'baseline':
            pool.baseline_source_id = key
        if context.aggregation_groups:
            bootstrap_keys[phase][cut.scenario_id] = key
            return
        selected = pool.select_bootstrap(key)
        pool.mark_pending(c.cut_id for c in selected)
        cuts.extend(selected)

    def prepare_local():
        for name, model in cache.items():
            if expired():
                break
            if name in embedded:
                continue
            info = metadata[name]
            sign = 1 if context.is_minimizing else -1
            bound, values = summaries[name]
            if bound is not None:
                support = tuple(i for i, c in enumerate(info["coefficients"])
                                if info["probability"] * c != 0)
                # Eta includes the scenario constant: p_s*c(x) + eta_s >= p_s*L_s.
                admit_bootstrap(CutRecord(
                    cut_id=f'{name}:wait-and-see', scenario_id=name, candidate_id=0,
                    constant=info['probability'] * bound,
                    variable_ids=tuple(context.variable_ids[i] for i in support),
                    coefficients=tuple(-sign * info['probability'] * info['coefficients'][i] for i in support),
                    eta_coefficients=((name, -1.),),
                    generating_point=tuple(values[i] for i in support)), 'baseline')
            elif context.aggregation_groups:
                from mpisppy.utils.lshaped.aggregation import baseline_cut
                admit_bootstrap(baseline_cut(name, context.eta_lower_bounds.get(name)), 'baseline')
            solver, rows = local_solvers[name]
            oracle.add_subproblem(
                lambda scenario_name: split_recourse(cache[scenario_name], coordinates),
                {'scenario_name': name}, None, subproblem_solver=solver,
                subproblem_solver_options=options.get('sp_solver_options'),
                initialized_constraints=rows)
            local_models[name] = model
            index = len(local_models)-1
            if expired():
                break
            evaluation = oracle.evaluate_recourse(index, 0, xbar)
            if evaluation.status == EvaluationStatus.NEEDS_FEASIBILITY:
                if expired():
                    break
                evaluation = oracle.evaluate_feasibility(
                    index, 0, xbar, recourse_termination=evaluation.termination_condition)
            if evaluation.status == EvaluationStatus.INTERRUPTED:
                return True
            if evaluation.status not in (EvaluationStatus.OPTIMAL, EvaluationStatus.INFEASIBLE):
                raise RuntimeError(f'Startup xbar recourse failed for {name}: {evaluation.status.value}')
            if anchor_costs is not None and evaluation.status == EvaluationStatus.OPTIMAL:
                if evaluation.objective is None or not math.isfinite(evaluation.objective):
                    raise RuntimeError(f'Nonfinite startup xbar recourse objective for {name}')
                anchor_costs[scenario_positions[name]] = evaluation.objective
                anchor_costs[-1] += 1
            admit_bootstrap(evaluation.cut, 'xbar')
        return False
    # Grouping is now final. Release and finalize all masters while evaluator
    # ranks prepare recourse and generate their startup cuts.
    global_toc('L-shaped initialization: finalizing masters and preparing recourse with initial cuts',
               comm.Get_rank() == 0)
    reference_requested = options.get('stabilization_initial_reference') in ('ipopt', 'center', 'proximity')
    reference_started = time.monotonic() if reference_requested else None
    initial_proposal = reference_data = None
    def remaining_startup():
        return (None if options.get('time_limit') is None else
                options['time_limit']-(time.monotonic()-started))
    if master_builder is not None and comm.Get_rank() == comm.Get_size()-1:
        reference_data = master_builder(context)
        if reference_requested:
            from mpisppy.utils.lshaped.interior import propose_reference
            budget = options.get('stabilization_initial_reference_time_limit',
                                 DEFAULTS['stabilization_initial_reference_time_limit'])
            limits = [value for value in (remaining_startup(),
                      None if budget is None else budget-(time.monotonic()-reference_started))
                      if value is not None]
            global_toc('Ipopt startup reference: starting first proposal alongside xbar evaluation', True)
            initial_proposal = propose_reference(reference_data, xbar, options,
                                                 min(limits) if limits else None)
            global_toc('Ipopt startup reference: first proposal finished; awaiting xbar evaluations', True)
    extension_hook('pre_solve_loop')
    with evaluation_scope(solve_owner, 'startup_xbar', 0):
        limited = prepare_local()
    extension_hook('post_solve_loop')
    if comm.allreduce(expired(), op=MPI.LOR):
        options['startup_termination'] = 'time_limit'
        if reference_data is not None:
            reference_data.pop('proposed_snapshot', None)
        return None, ()
    if comm.allreduce(limited, op=MPI.LOR):
        options['startup_termination'] = 'recourse_limit'
        if reference_data is not None:
            reference_data.pop('proposed_snapshot', None)
        return None, ()
    global_toc('L-shaped initialization: initial recourse evaluations completed',
               comm.Get_rank() == 0)
    if anchor_costs is not None:
        root = comm.Get_size()-1
        totals = np.empty_like(anchor_costs) if comm.Get_rank() == root else None
        comm.Reduce(anchor_costs, totals, op=MPI.SUM, root=root)
        if totals is not None:
            # None costs explicitly record that some scenario rejected xbar.
            oracle.startup_lp_anchor = (xbar, context.aggregate_recourse_costs(dict(zip(decomposed, totals[:-1])))
                                        if totals[-1] == len(decomposed) else None)
    reference_cuts = ()
    if reference_requested:
        from mpisppy.utils.lshaped.interior import initialize_reference
        global_toc('Ipopt startup reference: starting recourse certification', comm.Get_rank() == 0)
        reference_cuts, diagnostics = initialize_reference(
            comm, oracle, local_models, pools, context, xbar, options,
            master_builder, extension_hook, remaining_startup,
            initial_proposal=initial_proposal, started=reference_started)
        options['_interior_reference'] = diagnostics
        global_toc(f"Ipopt startup reference: {diagnostics['status']}; "
                   f"{diagnostics['rounds']} rounds, {diagnostics['feasibility_cuts']} feasibility cuts; "
                   f"elapsed {diagnostics['elapsed_seconds']:.3f}s; "
                   f"maximum xbar displacement {diagnostics.get('max_xbar_displacement', 0.):.6g}",
                   comm.Get_rank() == 0)
        if comm.allreduce(expired(), op=MPI.LOR):
            options['startup_termination'] = 'time_limit'
    global_toc('L-shaped initialization: collecting initial cuts for the master', comm.Get_rank() == 0)
    from mpisppy.utils.lshaped.numeric import NumericCodec, gather_numeric
    from mpisppy.utils.lshaped.protocol import transport_sizes
    codec = NumericCodec(context)
    startup_candidate = SimpleNamespace(candidate_id=0, values=xbar,
                                       eta_values=tuple(0. for _ in context.eta_ids))
    aggregation = None
    if context.aggregation_groups:
        from mpisppy.utils.lshaped.aggregation import (
            AggregationSelection,
            FixedAggregation,
        )
        aggregation = FixedAggregation(context, pools,
            batch_size=options.get('aggregation_batch_size', DEFAULTS['aggregation_batch_size']))
        def select_round(phase):
            optimality, feasibility = {}, []
            for name, pool in pools.items():
                key = bootstrap_keys[phase].get(name)
                if key is None:
                    raise RuntimeError(f'Missing {phase} initialization row for {name}')
                row = pool.numeric_row(key)
                if row.eta_indices.size:
                    optimality[name] = (key,)
                else:
                    chosen = pool.select_bootstrap(key)
                    pool.mark_pending(c.cut_id for c in chosen)
                    feasibility.extend(chosen)
                    optimality[name] = ((bootstrap_keys['baseline'][name],)
                        if options.get('max_cuts_per_scenario', 1) > len(chosen) else ())
            return AggregationSelection(tuple(feasibility), optimality)
        for phase in ('baseline', 'xbar'):
            selection = select_round(phase)
            cuts.extend(aggregation.combine(startup_candidate, selection, comm, comm.Get_size()-1, force=True,
                limit=options.get('max_cuts_per_scenario', 1)))
    payload = codec.pack_cuts(cuts, startup_candidate)
    # This baseline/xbar packet owns at most two rows per scenario. Reference
    # feasibility cuts were already transferred in separate bounded packets.
    _, limit = transport_sizes(context, options)
    gathered = gather_numeric(comm, payload, comm.Get_size()-1,
        2*limit+24*comm.Get_size())
    def decode_initial():
        if gathered is None:
            return ()
        return codec.unpack_cuts(codec.merge_cut_packets(gathered, 0), startup_candidate)
    initial_cuts = decode_initial()
    # Reference rows were transferred in bounded per-round packets. Merge only
    # on the master; bootstrap and reference separation may share pool IDs.
    initial_cuts = tuple({cut.cut_id: cut for cut in (*initial_cuts, *reference_cuts)}.values())
    for name, pool in pools.items():
        pool.mark_delivered(c.cut_id for c in cuts if c.scenario_id == name)
    if aggregation is not None:
        aggregation.mark_delivered()
    global_toc('L-shaped initialization: initial cuts ready', comm.Get_rank() == comm.Get_size()-1)
    return (oracle, handles, local_models, pools), initial_cuts
