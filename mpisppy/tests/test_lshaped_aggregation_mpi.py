###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Three-rank fixed-group solves, including a one-hub-rank subcommunicator."""

import unittest
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.tests.test_lshaped_stage0 import (
    NAMES,
    accounting_scenario,
    explicit_master,
)
from mpisppy.utils import sputils


def incomplete_scenario(name):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 10))
    model.y = pyo.Var(bounds=(0, 1))
    model.row = pyo.Constraint(expr=model.x+model.y >= (0 if name == 'a' else 10))
    model.obj = pyo.Objective(expr=model.x+3*model.y)
    model._mpisppy_probability = .25 if name == 'a' else .75
    sputils.attach_root_node(model, model.x, [model.x])
    return model


def zero_probability_scenario(name):
    model = incomplete_scenario(name)
    model._mpisppy_probability = 0. if name == 'a' else 1.
    return model


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'needs exactly three ranks')
class TestFixedAggregationMPI(unittest.TestCase):
    def test_pool_eviction_prunes_partial_bundles_with_empty_worker(self):
        from mpisppy.tests.test_lshaped_admission import add, owner
        from mpisppy.utils.lshaped.aggregation import FixedAggregation
        from mpisppy.utils.lshaped.pool_eviction import advance_pool_iteration
        comm = MPI.COMM_WORLD
        o = owner(grouped=True)
        names = ('a',) if comm.rank == 0 else ('b',) if comm.rank == 1 else ()
        o.cut_pools = {name: o.cut_pools[name] for name in names}
        o.mpicomm = comm
        o.aggregation = FixedAggregation(o.context, o.cut_pools)
        for name in names:
            add(o, name, 1, 1., -1.)
            add(o, name, 2, 2., -1.)
            # Keep one incomplete bundle and one complete bundle alive.
            pool = o.cut_pools[name]
            if name == 'a':
                pool.mark_pending((f'{name}:1',))
            pool.mark_pending((f'{name}:2',))
        o._evaluation_ids = [1, 2]
        advance_pool_iteration(o, 30)
        self.assertEqual(o._evaluation_ids, [2])
        for name, pool in o.cut_pools.items():
            self.assertEqual(pool.evaluation_rows, {2: f'{name}:2'})
            if name == 'b':
                key = add(o, name, 3, 1.+1e-10, -1.)
                self.assertTrue(pool.numeric_row(key).eviction_protected)
        # A new complete evaluation can reuse a retained row on another rank.
        if 'a' in names:
            add(o, 'a', 3, 1., -1.)
        o._evaluation_ids = [2, 3]
        advance_pool_iteration(o, 40)
        self.assertEqual(o._evaluation_ids, [2, 3])

    def test_ambiguous_extra_with_empty_worker_counts_once_and_keeps_primary(self):
        from mpisppy.tests.test_lshaped_admission import add, owner
        from mpisppy.utils.lshaped.admission import select_grouped, select_local
        from mpisppy.utils.lshaped.aggregation import FixedAggregation
        from mpisppy.utils.lshaped.protocol import MasterCandidate
        comm = MPI.COMM_WORLD
        o = owner(grouped=True)
        local_names = ('a',) if comm.rank == 0 else ('b',) if comm.rank == 1 else ()
        o.cut_pools = {name: o.cut_pools[name] for name in local_names}
        o.mpicomm = comm
        o.aggregation = FixedAggregation(o.context, o.cut_pools)
        for name in local_names:
            add(o, name, 1, .01, -5e-6)
            add(o, name, 2, 2.5e-7, -2.5e-7, fresh=True)
        o._evaluation_ids = [1, 2]
        candidate = MasterCandidate(2, (0.,), (0.,))
        selection = select_local(o, candidate)
        rows = select_grouped(o, candidate, selection)
        if comm.rank == 0:
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(rows[0].constant, 5e-7)
            self.assertAlmostEqual(rows[0].coefficients[0], -1e-6)
        else:
            self.assertEqual(rows, ())
        stats = getattr(o, 'lshaped_diagnostics', {}).get('cut_admission', {})
        self.assertEqual(comm.allreduce(stats.get('ambiguous_extras', 0), op=MPI.SUM), 1)
        self.assertEqual(comm.allreduce(stats.get('primary_uncertain', 0), op=MPI.SUM), 1)

    def test_lp_deadline_counts_startup_with_and_without_neighborhood(self):
        from mpisppy.utils.lshaped import startup as lshaped_startup
        original = lshaped_startup.initialize
        def simulate_startup_time(*args, **kwargs):
            result = original(*args, **kwargs)
            kwargs['solve_owner'].start_time -= 60.
            return result
        for neighborhood in (False, True):
            for overall_limit in (None, 120., 30.):
                with self.subTest(neighborhood=neighborhood, overall_limit=overall_limit):
                    with patch.object(lshaped_startup, 'initialize', simulate_startup_time):
                        result = solve_lshaped(('a', 'b'), incomplete_scenario,
                            self.options(neighborhood_master=neighborhood,
                                         lp_time_limit=30., time_limit=overall_limit))
                    self.assertEqual(result.termination, 'time_limit' if overall_limit == 30. else 'optimal')
                    if overall_limit != 30.:
                        self.assertAlmostEqual(result.inner_bound, 10.)
                    if MPI.COMM_WORLD.rank == (1 if neighborhood else 2):
                        stats = result.local_diagnostics['master_phases']
                        self.assertEqual(stats['lp_solves'], 0)
                        if overall_limit == 30.:
                            self.assertEqual(stats['mip_solves'], 0)
                        else:
                            self.assertGreater(stats['mip_solves'], 0)
                        self.assertEqual(stats['lp_switch_reason'], 'time_limit')

    def options(self, **extra):
        options = dict(root_solver='highs', sp_solver='highs', max_iter=40,
                       lp_max_iter=2, abs_gap=1e-6, rel_gap=0.)
        options.update(extra)
        return options

    def expected(self, kwargs=None):
        ef = sputils.create_EF(NAMES, accounting_scenario, scenario_creator_kwargs=kwargs or {})
        pyo.SolverFactory('highs').solve(ef)
        return pyo.value(sputils.find_active_objective(ef))

    def test_partial_coefficient_batches_nonzero_root_and_empty_worker(self):
        from mpisppy.tests.test_lshaped_aggregation import context, cut
        from mpisppy.utils.lshaped.aggregation import (
            AggregationSelection,
            FixedAggregation,
        )
        from mpisppy.utils.lshaped.cut_pool import make_cut_pools
        from mpisppy.utils.lshaped.protocol import MasterCandidate
        comm = MPI.COMM_WORLD
        names = ('a', 'b', 'c')
        ctx = context(names, n=2, groups=tuple((name, (name,)) for name in names))
        local_names = ('a',) if comm.rank == 0 else () if comm.rank == 1 else ('b', 'c')
        pools = make_cut_pools(ctx, local_names)
        for name in local_names:
            number = names.index(name)+1
            pools[name].add(cut(name, name, float(number), -number/4))
        selection = AggregationSelection((), {name: (name,) for name in local_names})
        candidate = MasterCandidate(1, (0., 0.), (0., 0., 0.))
        baseline = FixedAggregation(ctx, pools, batch_size=1).combine(
            candidate, selection, comm, 1, reserve=False)
        state = FixedAggregation(ctx, pools, batch_size=2)
        batched = state.combine(candidate, selection, comm, 1, reserve=False)
        self.assertEqual(batched, baseline)
        self.assertEqual(state._send.shape, (2, 3))
        if comm.rank == 1:
            self.assertEqual([row.constant for row in batched.cuts], [1., 2., 3.])
            self.assertEqual(state._recv.shape, (2, 3))
        else:
            self.assertIsNone(state._recv)

    def test_batch_option_reaches_startup_runtime_and_neighborhood_recipient(self):
        from mpisppy.utils.lshaped.aggregation import FixedAggregation
        created = []
        original = FixedAggregation.__init__
        def record(instance, *args, **kwargs):
            original(instance, *args, **kwargs)
            created.append(instance.batch_size)
        with patch.object(FixedAggregation, '__init__', record):
            result = solve_lshaped(NAMES, accounting_scenario,
                self.options(cut_aggregation='groups', aggregation_batch_size=2,
                    cut_groups={s: [s] for s in NAMES}, neighborhood_master=True))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, self.expected(), places=6)
        if MPI.COMM_WORLD.rank < 2:
            self.assertTrue(created)
        self.assertTrue(all(size == 2 for size in created))
        if MPI.COMM_WORLD.rank == 0:
            # Startup, runtime, and the independent recipient delivery state.
            self.assertGreaterEqual(len(created), 3)

    def test_distributed_group_batches_and_history_with_empty_owner(self):
        from mpisppy.tests.test_lshaped_aggregation import context, cut
        from mpisppy.utils.lshaped.aggregation import (
            AggregationSelection,
            FixedAggregation,
        )
        from mpisppy.utils.lshaped.cut_pool import make_cut_pools
        from mpisppy.utils.lshaped.protocol import MasterCandidate

        world = MPI.COMM_WORLD
        names = tuple(f's{i}' for i in range(200))
        groups = tuple((f'g{i:03d}', names[2*i:2*i+2]) for i in range(100))
        ctx = context(names, n=2, groups=groups)
        # Every group draws from two ranks; rank one owns no scenarios but
        # must still receive, construct, and remember its assigned aggregates.
        local = tuple(name for i, name in enumerate(names)
                      if world.rank == (0 if i % 2 == 0 else 2))
        pools = make_cut_pools(ctx, local)
        for name in local:
            number = names.index(name)+1
            pools[name].add(cut(name, name, float(number), -number/4))
        selection = AggregationSelection((), {name: (name,) for name in local})
        candidate = MasterCandidate(1, (0., 0.), (0.,)*len(groups))

        class ObservedComm:
            def __init__(self):
                self.reductions = []
            def __getattr__(self, name):
                return getattr(world, name)
            def Reduce(self, send, recv, op, root):
                self.reductions.append((root, send.shape))
                return world.Reduce(send, recv, op=op, root=root)

        comm = ObservedComm()
        state = FixedAggregation(ctx, pools, batch_size=8)
        self.addCleanup(state.close)
        rows = state.combine(candidate, selection, comm)
        expected_groups = {group for i, (group, _) in enumerate(groups)
                           if (i//8) % world.size == world.rank}
        self.assertEqual({row.aggregation_group for row in rows}, expected_groups)
        self.assertEqual(len(comm.reductions), 13)
        self.assertEqual({root for root, _ in comm.reductions}, {0, 1, 2})
        self.assertTrue(all(0 < shape[0] <= 8 and shape[1] == 3
                            for _, shape in comm.reductions))
        self.assertLessEqual(state._send.shape[0], 8)
        self.assertLessEqual(state._recv.shape[0], 8)
        all_rows = [row for batch in world.allgather(rows) for row in batch]
        self.assertEqual(len(all_rows), 100)
        for row in all_rows:
            index = int(row.aggregation_group[1:])
            self.assertEqual(row.constant, 4*index+3)
            self.assertEqual(row.coefficients, (-(4*index+3)/4,))
            self.assertEqual(row.eta_coefficients, ((row.aggregation_group, -1.),))

        local_ids = {row.cut_id for row in rows}
        self.assertEqual(state._pending_ids, local_ids)
        state.mark_delivered()
        self.assertEqual(state._known, local_ids)
        self.assertFalse(state._pending_ids)
        self.assertEqual(state.combine(candidate, selection, comm), ())
        self.assertEqual(len(comm.reductions), 13)
        # Reconstruct owner-local knowledge from constituent histories. The
        # empty owner cannot recover its aggregates from local pools alone.
        restored = FixedAggregation(ctx, pools, batch_size=8)
        self.addCleanup(restored.close)
        self.assertEqual(restored.combine(candidate, selection, comm), ())
        self.assertEqual(restored._known, local_ids)
        self.assertEqual(len(comm.reductions), 13)

    def test_metadata_follows_only_contributor_owner_edges(self):
        from mpisppy.tests.test_lshaped_aggregation import context, cut
        from mpisppy.utils.lshaped.aggregation import (
            AggregationSelection,
            FixedAggregation,
        )
        from mpisppy.utils.lshaped.cut_pool import make_cut_pools
        from mpisppy.utils.lshaped.protocol import MasterCandidate

        world = MPI.COMM_WORLD
        ctx = context(('a', 'b'), groups=(('g0', ('a',)), ('g1', ('b',))))

        class Comm:
            def __getattr__(self, name):
                return getattr(world, name)
            def alltoall(self, *args, **kwargs):
                raise AssertionError('Dense metadata exchange')

        # Self edges, remote edges, and an owner without local scenarios.
        # Rank two is isolated in each layout, but participates in reductions.
        for layout in ((('a',), ('b',), ()), (('b',), ('a',), ()), (('a', 'b'), (), ())):
            with self.subTest(layout=layout):
                names = layout[world.rank]
                pools = make_cut_pools(ctx, names)
                for name in names:
                    pools[name].add(cut(name, name, 1.))
                selection = AggregationSelection((), {name: (name,) for name in names})
                candidate = MasterCandidate(1, (0., 0.), (0., 0.))
                state = FixedAggregation(ctx, pools, batch_size=1)
                self.addCleanup(state.close)
                rows = state.combine(candidate, selection, Comm())
                self.assertEqual([row.aggregation_group for row in rows],
                                 [f'g{world.rank}'] if world.rank < 2 else [])
                self.assertTrue(all(row.constant == 1. for row in rows))
                graph = state._metadata_comm
                sources, destinations, _ = graph.Get_dist_neighbors()
                self.assertEqual(set(destinations), {0 if name == 'a' else 1 for name in names})
                self.assertEqual(len(sources), int(world.rank < 2))
                self.assertEqual(world.allreduce(len(destinations), op=MPI.SUM), 2)
                state.mark_delivered()
                self.assertEqual(state.combine(candidate, selection, Comm()), ())
                self.assertIs(state._metadata_comm, graph)
                state.close()
                self.assertIsNone(state._metadata_comm)
                self.assertFalse(graph)

        # One owner needs only a gather; no topology communicator is created.
        single = context(('a', 'b'), groups=(('all', ('a', 'b')),))
        names = ('a',) if world.rank == 0 else ('b',) if world.rank == 2 else ()
        pools = make_cut_pools(single, names)
        for name in names:
            pools[name].add(cut(name, name, 1.))
        state = FixedAggregation(single, pools)
        rows = state.combine(MasterCandidate(1, (0., 0.), (0.,)),
            AggregationSelection((), {name: (name,) for name in names}), Comm())
        self.assertIsNone(state._metadata_comm)
        self.assertEqual([row.constant for row in rows], [2.] if world.rank == 0 else [])

    def test_group_owners_publish_directly_and_match_extensive_form(self):
        from mpisppy.cylinders.lshaped_transport import EvaluationHubProtocol
        from mpisppy.tests.examples import farmer

        publications = []
        original = EvaluationHubProtocol.submit_evaluations
        names = farmer.scenario_names_creator(3)
        kwargs = {'num_scens': len(names)}
        groups = {f'g{i}': [name] for i, name in enumerate(names)}
        def publish(hub, evaluations, selected_cuts=None):
            result = original(hub, evaluations, selected_cuts)
            publications.extend((hub.cylinder_rank, row.aggregation_group)
                                for row in (selected_cuts or ()) if row.aggregation_group is not None)
            return result
        with patch.object(EvaluationHubProtocol, 'submit_evaluations', publish):
            result = solve_lshaped(names, farmer.scenario_creator,
                self.options(cut_aggregation='groups', cut_groups=groups,
                             display_progress=True, display_timing=True,
                             aggregation_batch_size=1, max_cuts_per_scenario=2,
                             cut_age_limit=1, stabilization_initial_reference='xbar',
                             stabilization_initial_reference_weight=0.),
                scenario_creator_kwargs=kwargs)
        self.assertEqual(result.termination, 'optimal')
        ef = sputils.create_EF(names, farmer.scenario_creator, scenario_creator_kwargs=kwargs)
        self.assertTrue(pyo.check_optimal_termination(pyo.SolverFactory('highs').solve(ef)))
        expected = pyo.value(sputils.find_active_objective(ef))
        self.assertAlmostEqual(result.inner_bound, expected, places=6)
        self.assertAlmostEqual(result.outer_bound, expected, places=6)
        publications = [item for batch in MPI.COMM_WORLD.allgather(publications) for item in batch]
        self.assertTrue(publications)
        self.assertTrue(any(rank == 1 for rank, _ in publications))
        for rank, group in publications:
            self.assertEqual(rank, int(group[1:]) % 2)

    def test_owner_allocates_receive_buffer_when_first_group_becomes_selected(self):
        from mpisppy.tests.test_lshaped_aggregation import context, cut
        from mpisppy.utils.lshaped.aggregation import (
            AggregationSelection,
            FixedAggregation,
        )
        from mpisppy.utils.lshaped.cut_pool import make_cut_pools
        from mpisppy.utils.lshaped.protocol import MasterCandidate

        comm = MPI.COMM_WORLD
        ctx = context(('a', 'b'), groups=(('g0', ('a',)), ('g1', ('b',))))
        names = ('a',) if comm.rank == 0 else ('b',) if comm.rank == 2 else ()
        pools = make_cut_pools(ctx, names)
        for name in names:
            pools[name].add(cut(name, name, 1.))
        state = FixedAggregation(ctx, pools, batch_size=1)
        self.addCleanup(state.close)
        for iteration, selected in enumerate(('a', 'b'), start=1):
            selection = AggregationSelection((), {
                name: (name,) if name == selected else () for name in names})
            rows = state.combine(MasterCandidate(iteration, (0., 0.), (0., 0.)), selection, comm)
            self.assertEqual([row.aggregation_group for row in rows],
                             [f'g{iteration-1}'] if comm.rank == iteration-1 else [])
            self.assertIsNotNone(state._send)
            if comm.rank == 1:
                if iteration == 1:
                    self.assertIsNone(state._recv)
                else:
                    self.assertEqual(state._recv.shape, (1, 3))
            state.mark_delivered()

    def test_modes_groups_and_explicit_master_match_extensive_form(self):
        for maximizing in (False, True):
            expected = self.expected({'maximizing': maximizing})
            for mode in ('multicut', 'single', 'groups'):
                for explicit in (False, True):
                    with self.subTest(maximizing=maximizing, mode=mode, explicit=explicit):
                        extra = {'cut_groups': {'tails': ['high', 'low'], 'middle': ['mid']}} if mode == 'groups' else {}
                        result = solve_lshaped(NAMES, accounting_scenario,
                            self.options(cut_aggregation=mode, max_cuts_per_scenario=2, **extra),
                            scenario_creator_kwargs={'maximizing': maximizing},
                            master_creator=explicit_master if explicit else None,
                            master_creator_kwargs=dict(maximizing=maximizing))
                        self.assertEqual(result.termination, 'optimal')
                        self.assertAlmostEqual(result.inner_bound, expected, places=6)
                        self.assertAlmostEqual(result.outer_bound, expected, places=6)

    def test_count_only_groups_match_explicit_partition_and_extensive_form(self):
        from mpisppy.utils.lshaped.aggregation import normalize_groups
        for embedded in ((), ('low',)):
            for count in (1, len(NAMES)-len(embedded)):
                with self.subTest(embedded=embedded, count=count):
                    options = self.options(cut_group_count=count)
                    automatic = solve_lshaped(NAMES, accounting_scenario, options,
                        root_scenarios=embedded, master_creator=explicit_master if not embedded else None)
                    groups = dict(normalize_groups(NAMES, embedded, options))
                    explicit = solve_lshaped(NAMES, accounting_scenario,
                        self.options(cut_aggregation='groups', cut_groups=groups),
                        root_scenarios=embedded)
                    self.assertEqual(automatic.termination, 'optimal')
                    self.assertEqual(explicit.termination, 'optimal')
                    self.assertAlmostEqual(automatic.inner_bound, self.expected(), places=6)
                    self.assertAlmostEqual(automatic.outer_bound, explicit.outer_bound, places=6)

    def test_grouped_stabilization_anchor_and_adaptive_feedback(self):
        expected = self.expected()
        for adaptive in (False, True):
            for mode in ('single', 'groups'):
                with self.subTest(mode=mode, adaptive=adaptive):
                    extra = ({'cut_groups': {'tails': ['low', 'high'], 'middle': ['mid']}}
                             if mode == 'groups' else {})
                    result = solve_lshaped(NAMES, accounting_scenario,
                        self.options(cut_aggregation=mode, stabilization_adaptive_alpha=adaptive,
                                     max_cuts_per_scenario=2, **extra))
                    self.assertEqual(result.termination, 'optimal')
                    self.assertAlmostEqual(result.inner_bound, expected, places=6)
                    self.assertAlmostEqual(result.outer_bound, expected, places=6)
                    if MPI.COMM_WORLD.rank == 2:
                        stats = result.local_diagnostics['synchronous_stabilization']
                        self.assertTrue(stats['enabled'])
                        self.assertEqual(stats['startup_anchor_status'], 'accepted')
                        self.assertGreater(stats['separation_rounds'], 0)
                        if adaptive:
                            group_count = 1 if mode == 'single' else 2
                            self.assertGreater(sum(row['trials'] for row in stats['adaptive_alpha']), 0)
                            self.assertTrue(all(row['fresh_cuts'] <= group_count*row['trials']
                                                for row in stats['adaptive_alpha']))

    def test_grouped_stabilization_with_neighborhood_master(self):
        result = solve_lshaped(NAMES, accounting_scenario,
            self.options(cut_aggregation='single', neighborhood_master=True))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, self.expected(), places=6)
        if MPI.COMM_WORLD.rank == 1:
            self.assertTrue(result.local_diagnostics['synchronous_stabilization']['enabled'])

    def test_group_eta_fractional_startup_and_neighborhood_incumbent(self):
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        result = solve_lshaped(('a', 'b'), integer_scenario,
            self.options(cut_aggregation='single', neighborhood_master=True,
                         lp_max_iter=None, lp_recourse_rel_tol=.001))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertAlmostEqual(result.outer_bound, 8.75)
        self.assertEqual(result.first_stage, (3.,))
        if MPI.COMM_WORLD.rank == 1:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'accepted')
            self.assertGreater(stats['separation_rounds'], 0)

    def test_embedding_empty_workers_and_all_embedded(self):
        for embedded in (('low', 'mid'), NAMES):
            with self.subTest(embedded=embedded):
                result = solve_lshaped(NAMES, accounting_scenario,
                    self.options(cut_aggregation='single'), root_scenarios=embedded)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, self.expected(), places=6)

    def test_infeasible_xbar_keeps_bootstrap_bound_and_feasibility_progress(self):
        for limit in (1, 2):
            with self.subTest(limit=limit):
                result = solve_lshaped(('a', 'b'), incomplete_scenario,
                    self.options(cut_aggregation='single', max_cuts_per_scenario=limit))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 10.)
                self.assertAlmostEqual(result.outer_bound, 10.)
                self.assertEqual(result.first_stage, (10.,))

    def test_fixed_groups_do_not_depend_on_hub_rank_count(self):
        opts = self.options(cut_group_count=2)
        distributed = solve_lshaped(NAMES, accounting_scenario, opts)
        world = MPI.COMM_WORLD
        subcomm = world.Split(0 if world.Get_rank() != 1 else MPI.UNDEFINED, world.Get_rank())
        summary = None
        if subcomm != MPI.COMM_NULL:
            result = solve_lshaped(NAMES, accounting_scenario, opts, comm=subcomm)
            summary = (result.termination, result.inner_bound, result.outer_bound)
            subcomm.Free()
        summary = world.bcast(summary if world.Get_rank() == 0 else None, root=0)
        self.assertEqual(summary[0], 'optimal')
        self.assertAlmostEqual(summary[1], distributed.inner_bound, places=6)
        self.assertAlmostEqual(summary[2], distributed.outer_bound, places=6)

    def test_zero_probability_and_legacy_persistent_group_rows(self):
        for solver in ('highs', 'gurobi_persistent', 'cplex_persistent', 'xpress_persistent'):
            available = pyo.SolverFactory(solver).available(exception_flag=False)
            if not all(MPI.COMM_WORLD.allgather(available)):
                continue
            with self.subTest(solver=solver):
                result = solve_lshaped(('a', 'b'), zero_probability_scenario,
                    self.options(root_solver=solver, sp_solver=solver, cut_aggregation='single'))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 10.)
                self.assertAlmostEqual(result.outer_bound, 10.)

    def test_invalid_partition_fails_collectively(self):
        for options in ({'cut_group_count': 4},
                        {'cut_group_count': 1, 'cut_aggregation': 'multicut'}):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, 'cut_group_count'):
                solve_lshaped(NAMES, accounting_scenario, self.options(**options))
        with self.assertRaisesRegex(ValueError, 'cover every'):
            solve_lshaped(NAMES, accounting_scenario,
                self.options(cut_aggregation='groups', cut_groups={'missing': ['low']}))
        with self.assertRaisesRegex(ValueError, 'partition'):
            solve_lshaped(NAMES, accounting_scenario,
                self.options(cut_aggregation='groups', cut_groups={'g': list(NAMES)}), root_scenarios=('low',))


if __name__ == '__main__':
    unittest.main()
