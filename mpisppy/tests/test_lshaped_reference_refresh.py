"""Gap-triggered margin repair, cut banking and reference certification."""

from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import Coordinator, master_driver
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.tests.test_lshaped_interior import master_data
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.interior import propose_reference
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.protocol import MasterCandidate, LShapedProtocolError
from mpisppy.utils.lshaped.reference_refresh import ReferenceRefresh
from mpisppy.utils.lshaped.stabilization import SynchronousStabilizer, validate_stabilization_options


class TestReferenceRefresh(unittest.TestCase):
    def trigger(self, minimizing=True, **options):
        owner = SimpleNamespace(options=dict(stabilization_refresh_window=2, **options),
            is_minimizing=minimizing, descriptor=None, validation_cache=None,
            lshaped_diagnostics={})
        return ReferenceRefresh(owner, SimpleNamespace(enabled=True, has_reference=True))

    def record(self, refresh, index, lower=100., upper=200., phase='lp', source='master'):
        sign = 1 if refresh.owner.is_minimizing else -1
        candidate = MasterCandidate(index, (0.,), (0.,), phase=phase, source=source)
        result = dict(outer_bound=sign*lower, inner_bound=None if upper is None else sign*upper)
        refresh.observe(candidate, result)

    def test_gap_trigger_counts_improvement_in_either_bound_in_both_senses(self):
        for minimizing in (True, False):
            for kind in ('flat', 'outer', 'inner', 'small_gap'):
                with self.subTest(minimizing=minimizing, kind=kind):
                    refresh = self.trigger(minimizing)
                    for i in range(3):
                        self.record(refresh, i, lower=100.+10*i if kind == 'outer' else 100.,
                            upper=200.-10*i if kind == 'inner' else 100.001 if kind == 'small_gap' else 200.)
                    self.assertEqual(refresh.ready(), kind in ('flat', 'small_gap'))

    def test_bank_advisory_incumbent_improvement_before_starting_refresh(self):
        refresh = self.trigger()
        for i in range(3):
            self.record(refresh, i)
        self.assertTrue(refresh.ready())
        self.record(refresh, 4, upper=180., phase='incumbent', source='master_evaluation')
        self.assertFalse(refresh.ready())
        self.assertEqual(len(refresh.history), 3)

    def test_driver_banks_delivered_incumbent_before_refresh_trigger(self):
        class TriggerChecked(Exception):
            pass

        for minimizing in (True, False):
            with self.subTest(minimizing=minimizing):
                refresh = self.trigger(minimizing)
                for i in range(3):
                    self.record(refresh, i)
                self.assertTrue(refresh.ready())
                owner = refresh.owner
                owner.options['lp_max_iter'] = 0
                owner.initialize_master = lambda: None
                owner.prepare_solver = lambda: SimpleNamespace()
                stabilization = refresh.stabilization
                stabilization.initialize = lambda: None
                stabilization.accept_reference = lambda incumbent: None
                stabilization.accept_average = lambda average: None
                # Candidate costs use internal minimization sense, including
                # when the public problem maximizes. This closes 90% of the gap.
                incumbent = MasterCandidate(9, (0.,), (10.,), master_cost=100.,
                                            phase='incumbent', source='rens')
                channel = SimpleNamespace(opt=owner, reference=(None, incumbent),
                    progress=lambda: None, take_controls=lambda: [])

                def check_trigger():
                    self.assertFalse(refresh.ready())
                    self.assertEqual(refresh.latest, (100., 110.))
                    self.assertEqual(len(refresh.history), 3)
                    raise TriggerChecked

                with patch('mpisppy.opt.lshaped_driver.SynchronousStabilizer', return_value=stabilization), \
                     patch('mpisppy.utils.lshaped.reference_refresh.ReferenceRefresh', return_value=refresh), \
                     patch.object(refresh, 'begin', side_effect=check_trigger):
                    with self.assertRaises(TriggerChecked):
                        master_driver(channel)

    def test_delivered_incumbent_survives_older_results_and_banks_first_incumbent(self):
        for minimizing in (True, False):
            with self.subTest(minimizing=minimizing):
                refresh = self.trigger(minimizing)
                for i in range(3):
                    self.record(refresh, i, upper=None)
                refresh.observe_incumbent(MasterCandidate(9, (0.,), (10.,), master_cost=100.))
                # A result from the independent reply channel can predate the
                # incumbent message. It must not erase that certified progress.
                self.record(refresh, 4, lower=99., upper=None, phase='incumbent')
                self.assertEqual(refresh.latest, (100., 110.))
                self.assertFalse(refresh.ready())
                self.assertEqual(list(refresh.history), [(100., 110.)])
                refresh.observe_incumbent(None)
                refresh.observe_incumbent(MasterCandidate(8, (0.,), (50.,), master_cost=100.))
                self.record(refresh, 5, lower=99., upper=200., phase='incumbent')
                self.assertEqual(refresh.latest, (100., 110.))

    def test_no_incumbent_uses_bound_progress_and_first_incumbent_restarts_window(self):
        refresh = self.trigger()
        for i in range(3):
            self.record(refresh, i, upper=None)
        self.assertTrue(refresh.ready())
        self.record(refresh, 4, phase='incumbent', source='master_evaluation')
        self.assertFalse(refresh.ready())
        self.assertEqual(len(refresh.history), 1)

    def test_auxiliary_rounds_and_phase_switch_do_not_supply_progress_window(self):
        refresh = self.trigger()
        self.record(refresh, 1)
        for i, phase in enumerate(('warmup', 'reference_refresh', 'incumbent')):
            self.record(refresh, i+2, phase=phase)
        self.assertEqual(len(refresh.history), 1)
        self.record(refresh, 5, phase='mip')
        self.assertEqual(len(refresh.history), 1)

    def owner(self, **options):
        data = master_data()
        context = MasterBuildContext(('s',), ('x', 'y'), {'s': 0.}, (), True, 0.)
        settings = dict(root_solver='highs', synchronous_stabilization=True,
            stabilization_refresh_window=1, stabilization_target_distance=.1)
        settings.update(options)
        validate_stabilization_options(settings)
        owner = LShapedMasterModel(('s',), context, 'refresh', options=settings,
            mpicomm=MPI.COMM_SELF, startup_reference_data=data)
        owner.initialize_master()
        stabilization = SynchronousStabilizer(owner)
        model = owner.descriptor.model
        snapshot = pyo.ComponentMap(((model.x[0], 0.), (model.x[1], 1.),
                                     (model.aux, 0.), (model.eta, 3.)))
        stabilization.reference = np.array([snapshot[v] for v in stabilization.variables])
        return owner, stabilization, ReferenceRefresh(owner, stabilization)

    def start(self, refresh, offset=0):
        for i in range(refresh.window+1):
            self.record(refresh, offset+i)
        return refresh.begin()

    def test_proximity_preserves_interior_point_and_includes_new_feasibility_rows(self):
        data = master_data()
        model = data['descriptor'].model
        near = pyo.ComponentMap(((model.x[0], .5), (model.x[1], .5),
                                 (model.aux, 1.), (model.eta, 3.)))
        point, info = propose_reference(data, (.5, .5), dict(root_solver='highs',
            stabilization_target_distance=.1), proximity=near)
        self.assertEqual(info['status'], 'master_feasible')
        self.assertAlmostEqual(point[0], .5, places=5)  # Economic LP would choose .1.
        model.new_feasibility_cut = pyo.Constraint(expr=model.x[0] >= .6)
        point, info = propose_reference(data, (.5, .5), dict(root_solver='highs',
            stabilization_target_distance=.1), proximity=near)
        self.assertAlmostEqual(point[0], .7, places=5)
        self.assertAlmostEqual(data['proposed_snapshot'][model.aux], 1.4, places=5)
        self.assertIsNone(model.x[0].value)
        self.assertTrue(model.x[0].is_binary())

    def test_bank_feasibility_cut_repair_then_install_only_certified_snapshot(self):
        owner, stabilization, refresh = self.owner()
        before = stabilization.reference.copy()
        self.assertTrue(self.start(refresh))
        candidate = refresh.propose(2)
        self.assertAlmostEqual(candidate.values[0], .1, places=5)
        codec = NumericCodec(owner.context)
        self.assertEqual(codec.unpack_candidate(codec.pack_candidate(candidate)), candidate)
        for change in (dict(outer_bound=0.), dict(incumbent_eligible=True)):
            with self.assertRaises(LShapedProtocolError):
                replace(candidate, **change).validate(owner.context)
        cut = CutRecord('new-feasibility', 's', candidate.candidate_id, .6, ('x',), (-1.,))
        owner.apply_cut_update((cut,))
        self.assertIsNone(refresh.accept(candidate, (cut,),
            [dict(scenario_id='s', status='infeasible', objective=None)]))
        np.testing.assert_equal(stabilization.reference, before)
        candidate = refresh.propose(4)
        self.assertAlmostEqual(candidate.values[0], .7, places=5)
        snapshot = refresh.accept(candidate, (), [dict(scenario_id='s', status='optimal', objective=4.)])
        np.testing.assert_equal(stabilization.reference, before)
        stabilization.install_refreshed_reference(snapshot)
        model = owner.descriptor.model
        self.assertEqual(snapshot[model.eta], 4.)
        self.assertAlmostEqual(snapshot[model.aux], 1.4, places=5)
        self.assertFalse(candidate.incumbent_eligible)
        self.assertEqual(refresh.stats['accepted'], 1)
        self.assertFalse(refresh.active)
        self.assertEqual(refresh.stats['feasibility_cuts'], 1)
        # Identical reference and feasibility geometry skip another QP attempt.
        self.assertFalse(self.start(refresh, offset=10))
        self.assertEqual(refresh.stats['skipped_unchanged'], 1)

    def test_failed_bounded_refresh_keeps_old_reference_and_rearms_for_changed_geometry(self):
        owner, stabilization, refresh = self.owner(stabilization_refresh_max_rounds=1)
        before = stabilization.reference.copy()
        self.assertTrue(self.start(refresh))
        candidate = refresh.propose(2)
        cut = CutRecord('new-feasibility', 's', 2, .6, ('x',), (-1.,))
        owner.apply_cut_update((cut,))
        refresh.accept(candidate, (cut,), [dict(scenario_id='s', status='infeasible', objective=None)])
        self.assertFalse(refresh.active)
        self.assertEqual(refresh.stats['status'], 'round_limit')
        np.testing.assert_equal(stabilization.reference, before)
        self.assertTrue(self.start(refresh, offset=10))

    def test_default_small_margin_is_repaired_by_proximity_qp(self):
        owner, stabilization, refresh = self.owner(stabilization_target_distance=1e-5)
        self.assertTrue(self.start(refresh))
        candidate = refresh.propose(2)
        self.assertIsNotNone(candidate, refresh.stats)
        self.assertGreaterEqual(candidate.values[0], 8e-6)
        self.assertLess(candidate.values[0], 2e-5)
        self.assertAlmostEqual(stabilization.reference[0], 0.)

    def test_disabled_and_expired_refresh(self):
        owner, stabilization, refresh = self.owner(stabilization_refresh_window=0)
        self.assertFalse(self.start(refresh))
        owner, stabilization, refresh = self.owner(_solve_deadline=0.)
        self.assertTrue(self.start(refresh))
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', side_effect=AssertionError('expired')):
            self.assertIsNone(refresh.propose(2))
        self.assertEqual(refresh.stats['status'], 'time_limit')

    def test_refresh_counts_global_iteration_but_not_lp_switch_or_incumbent(self):
        owner, _, refresh = self.owner()
        self.start(refresh)
        candidate = refresh.propose(2)
        coordinator = Coordinator(owner)
        coordinator.observe(candidate, violated=True)
        self.assertEqual(coordinator.iterations, 1)
        self.assertEqual(coordinator.lp_iterations, 0)
        self.assertFalse(coordinator.switch_to_mip)
        self.assertIsNone(coordinator.upper)

    def test_options_validate_and_forward(self):
        for key, bad in (('stabilization_refresh_window', -1), ('stabilization_refresh_window', True),
                         ('stabilization_refresh_max_rounds', 0), ('stabilization_refresh_max_rounds', 1.5),
                         ('stabilization_refresh_gap_fraction', 1.1), ('stabilization_refresh_gap_fraction', float('nan'))):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                validate_stabilization_options({key: bad})
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('refresh').parse_args([
            '--lshaped-stabilization-refresh-window', '8',
            '--lshaped-stabilization-refresh-gap-fraction', '.02',
            '--lshaped-stabilization-refresh-max-rounds', '4']))
        options = lshaped_runtime_options(cfg)
        for key, expected in (('window', 8), ('gap_fraction', .02), ('max_rounds', 4)):
            self.assertEqual(options['stabilization_refresh_'+key], expected)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestReferenceRefreshMPI(unittest.TestCase):
    def test_refresh_uses_evaluation_channels_without_seeding_heuristics_or_claiming_bounds(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
        from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel
        from mpisppy.utils.sputils import attach_root_node

        def scenario(name, maximizing=False):
            model = pyo.ConcreteModel()
            model.x = pyo.Var(bounds=(0., 64.), domain=pyo.Integers)
            model.z = pyo.Var(bounds=(0., 5.))
            model.y = pyo.Var(domain=pyo.NonNegativeReals)
            x = model.x/16
            model.policy = pyo.Constraint(expr=model.z >= x)
            demand = 1. if name == 'a' else 3.
            model.rows = pyo.Constraint(range(1, 65), rule=lambda m, k:
                m.y >= 2*(k/16)*(demand-x)-(k/16)**2)
            sign = -1 if maximizing else 1
            stage = .73*x+.01*model.z
            model.obj = pyo.Objective(expr=sign*(stage+model.y),
                                      sense=pyo.maximize if maximizing else pyo.minimize)
            model._mpisppy_probability = .5
            attach_root_node(model, sign*stage, [model.x, model.z])
            return model

        published, installed_counts = [], []
        publish = LShapedMasterSpoke.publish_candidate
        solve = LShapedNeighborhoodModel.solve_neighborhood
        install = SynchronousStabilizer.install_refreshed_reference
        def installing(stabilization, snapshot, *, average_count=0):
            self.assertGreater(average_count, 0)
            installed_counts.append(average_count)
            return install(stabilization, snapshot, average_count=average_count)
        def publishing(master, candidate):
            published.append(candidate)
            return publish(master, candidate)
        def neighborhood(owner, point, incumbent, candidate_id):
            if point is not None:
                self.assertNotEqual(point.source, 'reference_refresh')
            return solve(owner, point, incumbent, candidate_id)
        def first_opportunity(refresh):
            # Exercise certification/delivery deterministically even if a
            # fast heuristic would close the gap before the ordinary window.
            # The real gap trigger and incumbent banking are tested above.
            return (not refresh.active and refresh.stabilization.has_reference
                    and bool(refresh.history) and refresh.stats['attempts'] == 0)
        for mip, maximizing in ((False, False), (True, True)):
            with self.subTest(mip=mip, maximizing=maximizing):
                published.clear()
                installed_counts.clear()
                options = dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                    max_iter=60, abs_gap=1e-7, rel_gap=0., lp_max_iter=0 if mip else 100,
                    lp_recourse_rel_tol=None, cut_group_max_count=1,
                    stabilization_initial_reference='xbar', stabilization_target_distance=.02,
                    stabilization_refresh_window=1, stabilization_refresh_gap_fraction=1.,
                    stabilization_progress_abs_tol=100., stabilization_adaptive_alpha=False,
                    payload_words=4, control_payload_words=4,
                    display_progress=False, display_timing=False)
                with patch.object(LShapedMasterSpoke, 'publish_candidate', publishing), \
                     patch.object(LShapedNeighborhoodModel, 'solve_neighborhood', neighborhood), \
                     patch.object(SynchronousStabilizer, 'install_refreshed_reference', installing), \
                     patch.object(ReferenceRefresh, 'ready', first_opportunity):
                    result = solve_lshaped(('a', 'b'), scenario, options,
                        scenario_creator_kwargs=dict(maximizing=maximizing))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, -1.94625 if maximizing else 1.94625)
                self.assertNotEqual(result.incumbent_source, 'reference_refresh')
                if MPI.COMM_WORLD.rank == 1:
                    proposals = [c for c in published if c.source == 'reference_refresh']
                    self.assertTrue(proposals)
                    for candidate in proposals:
                        self.assertIsNone(candidate.outer_bound)
                        self.assertFalse(candidate.incumbent_eligible)
                        self.assertEqual(candidate.phase, 'reference_refresh')
                    info = result.local_diagnostics['reference_refresh']
                    self.assertGreater(info['accepted'], 0, info)
                    self.assertEqual(len(installed_counts), info['accepted'])
