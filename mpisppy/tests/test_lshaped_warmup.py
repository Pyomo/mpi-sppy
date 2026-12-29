"""Reference search through ordinary main-loop evaluation and shutdown channels."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.opt.lshaped_driver import Coordinator
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel
from mpisppy.tests.test_lshaped_interior import incomplete_scenario, master_data
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.interior import ReferenceWarmup
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate


class TestReferenceWarmup(unittest.TestCase):
    def owner(self, **options):
        data = master_data()
        context = MasterBuildContext(('s',), ('x', 'y'), {'s': 0.}, (), True, 0.)
        owner = LShapedMasterModel(('s',), context, 'warmup',
            options=dict({'root_solver': 'highs', '_reference_warmup': True,
                          'stabilization_initial_reference': 'qp'}, **options),
            mpicomm=MPI.COMM_SELF, startup_reference_data=data,
            startup_anchor=((.5, .5), None))
        owner.initialize_master()
        return owner

    def test_wire_roundtrip_and_no_bound_or_incumbent(self):
        owner = self.owner()
        warmup = ReferenceWarmup(owner)
        point = warmup.propose(2)
        codec = NumericCodec(owner.context)
        self.assertEqual(codec.unpack_candidate(codec.pack_candidate(point)), point)
        self.assertEqual(point.phase, 'warmup')
        self.assertIsNone(point.outer_bound)
        self.assertFalse(point.incumbent_eligible)
        for change in (dict(outer_bound=1.), dict(incumbent_eligible=True)):
            with self.assertRaisesRegex(LShapedProtocolError, 'Warm-up'):
                replace(point, **change).validate(owner.context)

    def test_certification_retains_full_snapshot_and_true_eta(self):
        owner = self.owner()
        warmup = ReferenceWarmup(owner)
        point = warmup.propose(2)
        self.assertEqual(point.source, 'startup_centered_xbar')
        self.assertAlmostEqual(point.values[0], .5, places=5)
        self.assertNotIn('economic LP solve', warmup.stats['timings'])
        self.assertIsNone(owner.startup_anchor[1])
        warmup.accept(point, (), (dict(scenario_id='s', status='optimal', objective=3.),))
        self.assertFalse(warmup.active)
        self.assertEqual(warmup.stats['status'], 'accepted')
        self.assertEqual(owner.startup_anchor, (point.values, (3.,)))
        snapshot = owner.startup_reference_data['snapshot']
        self.assertEqual(snapshot[owner.descriptor.eta_variables['s']], 3.)
        self.assertAlmostEqual(snapshot[owner.descriptor.model.aux], 2*point.values[0])
        self.assertIsNone(owner.best_master_solution)
        self.assertNotIn('proposed_margins', warmup.data)

    def test_centered_cuts_change_economic_solution_with_same_margins(self):
        for solver in ('highs', 'xpress_persistent', 'gurobi_persistent', 'cplex_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                owner = self.owner(root_solver=solver,
                    stabilization_initial_reference_economic_lp=True,
                    root_solver_options={'threads': 1} if solver != 'highs' else {},
                    stabilization_target_distance=.1, feasibility_tolerance=1e-7)
                warmup = ReferenceWarmup(owner)
                model = owner.descriptor.model
                expression = model.obj.expr
                centered = warmup.propose(2)
                self.assertIsNotNone(centered, warmup.stats)
                self.assertEqual(centered.source, 'startup_centered_xbar')
                self.assertAlmostEqual(centered.values[0], .5, places=5)
                self.assertAlmostEqual(warmup.data['proposed_snapshot'][model.aux], 1., places=5)
                self.assertIs(model.obj.expr, expression)
                self.assertTrue(model.x[0].is_binary())
                self.assertFalse(hasattr(model, '_lshaped_margin_search'))
                # Without this cut, the economic LP chooses x[0] ~= .1.
                # Evaluating q(x)=2-2*x at the centered point supplies this row.
                cut = CutRecord('centered', 's', 2, 2., ('x',), (-2.,), (('s', -1.),))
                owner.apply_cut_update((cut,))
                warmup.accept(centered, (cut,), (dict(scenario_id='s', status='optimal', objective=1.),))
                margins = warmup.margins
                economic = warmup.propose(4)
                self.assertNotIn('margin QP solve', warmup.stats['timings'])
                self.assertAlmostEqual(economic.values[0], .9, places=5)
                self.assertAlmostEqual(economic.eta_values[0], .2, places=5)
                for slack, lower in margins:
                    self.assertGreaterEqual(pyo.value(slack)+1e-7, lower)
                self.assertTrue(owner.validation_cache.feasible(1e-6, check_integrality=False))
                self.assertFalse(hasattr(model, '_lshaped_margin_search'))
                warmup.accept(economic, (), (dict(scenario_id='s', status='optimal', objective=.2),))
                self.assertFalse(warmup.active)
                self.assertEqual(owner.startup_anchor, (economic.values, (.2,)))
                self.assertIsNone(warmup.margins)

    def test_infeasible_centered_point_rebuilds_margins_before_certification(self):
        owner = self.owner(stabilization_target_distance=.1)
        warmup = ReferenceWarmup(owner)
        centered = warmup.propose(2)
        cut = CutRecord('repair', 's', 2, .6, ('x',), (-1.,))
        owner.apply_cut_update((cut,))
        warmup.accept(centered, (cut,), (dict(scenario_id='s', status='infeasible', objective=None),))
        self.assertEqual(warmup.stage, 'centered_xbar')
        centered = warmup.propose(4)
        self.assertAlmostEqual(centered.values[0], .7, places=5)
        warmup.accept(centered, (), (dict(scenario_id='s', status='optimal', objective=0.),))
        self.assertFalse(warmup.active)
        self.assertEqual(owner.startup_anchor, (centered.values, (0.,)))

    def test_interruption_discards_uncertified_snapshot(self):
        owner = self.owner()
        warmup = ReferenceWarmup(owner)
        point = warmup.propose(2)
        warmup.accept(point, (), (dict(scenario_id='s', status='interrupted', objective=None),))
        self.assertEqual(warmup.stats['status'], 'interrupted')
        self.assertNotIn('proposed_snapshot', warmup.data)
        self.assertIsNone(owner.startup_anchor[1])

    def test_deadline_and_zero_budget_skip_proposal(self):
        for options in (dict(stabilization_initial_reference_time_limit=0.),
                        dict(_solve_deadline=0.)):
            with self.subTest(options=options):
                warmup = ReferenceWarmup(self.owner(**options))
                with patch('mpisppy.utils.lshaped.interior.propose_reference',
                           side_effect=AssertionError('expired proposal')):
                    self.assertIsNone(warmup.propose(2))
                self.assertFalse(warmup.active)
                self.assertEqual(warmup.stats['status'], 'time_limit')

    def test_budget_after_centered_evaluation_discards_saved_margins(self):
        owner = self.owner(stabilization_initial_reference_economic_lp=True)
        warmup = ReferenceWarmup(owner)
        point = warmup.propose(2)
        warmup.accept(point, (), (dict(scenario_id='s', status='optimal', objective=3.),))
        self.assertIsNotNone(warmup.margins)
        owner.options['stabilization_initial_reference_time_limit'] = 0.
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   side_effect=AssertionError('expired economic proposal')):
            self.assertIsNone(warmup.propose(4))
        self.assertIsNone(warmup.margins)
        self.assertFalse(warmup.active)
        self.assertIsNone(owner.startup_anchor[1])
        self.assertFalse(hasattr(owner.descriptor.model, '_lshaped_margin_search'))

    def test_xbar_eligibility_respects_eta_bounds(self):
        owner = self.owner()
        owner.options['stabilization_initial_reference'] = 'xbar'
        owner.descriptor.model.aux.set_value(1.)
        owner.descriptor.model.eta.setlb(2.)
        candidate = ReferenceWarmup(owner).propose(2)
        self.assertEqual(candidate.values, (.5, .5))
        self.assertEqual(candidate.eta_values, (2.,))
        self.assertTrue(candidate.reference_eligible)

    def test_warmup_does_not_advance_lp_switch_history(self):
        owner = SimpleNamespace(options=dict(startup_outer_bound=0., lp_max_iter=1),
                                is_minimizing=True)
        coordinator = Coordinator(owner)
        candidate = MasterCandidate(2, (0.,), (0.,), phase='warmup',
            source='startup_reference', incumbent_eligible=False)
        coordinator.observe(candidate, violated=True)
        self.assertEqual(coordinator.iterations, 1)
        self.assertEqual(coordinator.lp_iterations, 0)
        self.assertFalse(coordinator.switch_to_mip)
        self.assertEqual(coordinator.lp_recourse_streak, 0)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestWarmupMPI(unittest.TestCase):
    def options(self, **extra):
        return dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                    display_progress=False, display_timing=False,
                    abs_gap=1e-6, rel_gap=0., **extra)

    def test_reported_rounds_gate_heuristics_and_preserve_bound(self):
        self.check_reported_rounds(economic=False)

    def test_optional_economic_round_gates_heuristics_and_preserves_bound(self):
        self.check_reported_rounds(economic=True)

    def check_reported_rounds(self, *, economic):
        from mpisppy.opt import lshaped_driver
        from mpisppy.utils.lshaped import interior
        observed, heuristics, messages = [], [], []
        observe = Coordinator.observe
        solve = LShapedNeighborhoodModel.solve_neighborhood
        def observing(coordinator, candidate, *args, **kwargs):
            value = observe(coordinator, candidate, *args, **kwargs)
            observed.append((candidate, coordinator.iterations, coordinator.lp_iterations,
                             coordinator.lower, coordinator.upper,
                             kwargs.get('recourse_feasible')))
            return value
        def solving(owner, point, incumbent, candidate_id):
            heuristics.append(point)
            self.assertIsNotNone(point)
            return solve(owner, point, incumbent, candidate_id)
        def report(message, *args, **kwargs):
            messages.append(message)
        with patch.object(Coordinator, 'observe', observing), \
             patch.object(LShapedNeighborhoodModel, 'solve_neighborhood', solving), \
             patch.object(lshaped_driver, 'global_toc', report), \
             patch.object(interior, 'global_toc', report):
            result = solve_lshaped(('a', 'b'), incomplete_scenario,
                self.options(cut_group_max_count=1, lp_max_iter=100, max_iter=40,
                             stabilization_initial_reference_economic_lp=economic,
                             payload_words=4, control_payload_words=4))
        records = MPI.COMM_WORLD.allgather((observed, heuristics, messages))
        warmup = [entry for entry in records[0][0] if entry[0].phase == 'warmup']
        self.assertGreaterEqual(len(warmup), 2)
        self.assertEqual([entry[1] for entry in warmup], list(range(1, len(warmup)+1)))
        for candidate, _, lp_iterations, lower, upper, _ in warmup:
            self.assertEqual(lp_iterations, 0)
            self.assertEqual(lower, 7.5)
            self.assertIsNone(upper)
            self.assertFalse(candidate.incumbent_eligible)
        self.assertTrue(warmup[-1][-1])
        self.assertTrue(records[2][1])
        self.assertGreater(records[2][1][0].candidate_id, warmup[-1][0].candidate_id)
        self.assertEqual(records[2][1][0].phase, 'lp')
        self.assertTrue(all(point.phase != 'warmup' for point in records[2][1]))
        logs = records[0][2] + records[1][2]
        self.assertTrue(any('warmup, startup_centered_xbar, round 1' in line for line in logs))
        self.assertEqual(any('economic LP starting' in line for line in logs), economic)
        self.assertEqual(any('centered xbar evaluated; cuts installed' in line for line in logs), economic)
        source = 'startup_reference' if economic else 'startup_centered_xbar'
        self.assertEqual(warmup[-1][0].source, source)
        self.assertTrue(any('recourse evaluation seconds' in line for line in logs))
        self.assertTrue(any('switching to regular L-shaped rounds' in line for line in logs))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertNotEqual(result.incumbent_source, 'startup_reference')
        if MPI.COMM_WORLD.rank == 0:
            sources = result.local_diagnostics['stabilization_average']['sources']
            self.assertNotIn('startup_centered_xbar' if economic else 'startup_reference', sources)
            self.assertIn(source, sources)

    def test_iteration_limit_stops_during_warmup_without_starting_heuristics(self):
        with patch.object(LShapedNeighborhoodModel, 'solve_neighborhood',
                          side_effect=AssertionError('heuristic before first reference')):
            result = solve_lshaped(('a', 'b'), incomplete_scenario,
                self.options(max_iter=1, lp_max_iter=0, payload_words=4, control_payload_words=4))
        self.assertEqual(result.termination, 'iteration_limit')
        self.assertEqual(result.iterations, 1)
        self.assertAlmostEqual(result.outer_bound, 7.5)
        self.assertIsNone(result.inner_bound)
        if MPI.COMM_WORLD.rank == 1:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'iteration_limit')

    def test_zero_warmup_budget_falls_back_to_regular_separation(self):
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   side_effect=AssertionError('zero warmup budget')):
            result = solve_lshaped(('a', 'b'), incomplete_scenario,
                self.options(stabilization_initial_reference_time_limit=0., max_iter=40))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 1:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'time_limit')

    def test_feasibility_cuts_can_force_a_lower_dimensional_reference(self):
        def forced(name):
            model = incomplete_scenario(name)
            model.x.domain = pyo.Reals
            if name == 'b':
                model.row.set_value(model.x + model.y <= 2.5)
            return model
        # Warm-up must be allowed to bank multiple feasibility cuts even
        # though its restricted objectives cannot improve the global bound.
        result = solve_lshaped(('a', 'b'), forced,
            self.options(max_iter=40, max_stalled_iters=1))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.25)
        if MPI.COMM_WORLD.rank == 1:
            info = result.local_diagnostics['interior_reference']
            self.assertEqual(info['status'], 'accepted')
            self.assertGreaterEqual(info['rounds'], 3)
            self.assertGreaterEqual(info['feasibility_cuts'], 2)
