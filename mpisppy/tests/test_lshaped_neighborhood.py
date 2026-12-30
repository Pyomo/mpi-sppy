"""Secondary-master safety, persistent neighborhood restoration, and MPI integration."""
import time
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.opt.lshaped_driver import NEIGHBORHOOD_SOURCES, Coordinator
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.opt.lshaped_neighborhood import (
    LShapedNeighborhoodModel,
    neighborhood_driver,
)
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.master import MasterBuildContext, MasterModel
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate


def scenario(name):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.Integers, bounds=(0, 5))
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.row = pyo.Constraint(expr=m.x+m.y >= (1.5 if name == 'low' else 3.5))
    m.obj = pyo.Objective(expr=2*m.x+3*m.y)
    m._mpisppy_probability = .5
    sputils.attach_root_node(m, 2*m.x, [m.x])
    return m


def context():
    return MasterBuildContext(('low', 'high'), ('ROOT:0',), {'low': 0., 'high': 0.}, (), True, 0.)


def explicit():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.Integers, bounds=(0, 5))
    m.obj = pyo.Objective(expr=2 * m.x)
    return MasterModel(m, {'ROOT:0': m.x})


class TestNeighborhood(unittest.TestCase):
    def test_mip_notification_stop_or_deadline_skips_solve(self):
        from mpisppy.opt import lshaped_driver
        for cause in ('stop', 'deadline'):
            with self.subTest(cause=cause):
                state = SimpleNamespace(lp_phase=False, has_integers=True, iteration=0)
                owner = SimpleNamespace(options=dict(lp_max_iter=0,
                    neighborhood_master=True, neighborhood_strategy='rens_rins'),
                    initialize_master=lambda: None, prepare_solver=lambda: state,
                    lshaped_diagnostics={})
                incoming, sent = [], []
                stop = dict(kind='stop')
                def send(control):
                    sent.append(control)
                    if control['kind'] == 'master_phase':
                        if cause == 'stop':
                            incoming.extend([stop, dict(kind='hub_drained')])
                        else:
                            owner.options['_solve_deadline'] = 0.
                    else:
                        self.assertEqual(control['kind'], 'master_outcome')
                        incoming.extend([stop, dict(kind='hub_drained')])
                def take():
                    messages = incoming[:]
                    incoming.clear()
                    return messages
                master = SimpleNamespace(opt=owner, progress=lambda: None,
                    take_controls=take,
                    send_control=send)
                with patch.object(lshaped_driver, 'SynchronousStabilizer'), \
                     patch.object(lshaped_driver, 'next_proposal', return_value=None), \
                     patch.object(lshaped_driver, '_control_idle', return_value=True), \
                     patch.object(lshaped_driver, 'solve_master') as solve, \
                     patch.object(lshaped_driver, '_finish_master') as finish:
                    lshaped_driver.master_driver(master)
                solve.assert_not_called()
                finish.assert_called_once_with(master, stop, None, hub_drained=True)
                self.assertEqual(state.iteration, 0)
                self.assertEqual(owner.lshaped_diagnostics['master_phases']['mip_solves'], 0)
                self.assertEqual(sent[0]['kind'], 'master_phase')

    def test_configuration_adds_exactly_one_required_rank(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils import cfg_vanilla
        cfg = configuration()
        self.assertEqual(cfg_vanilla.lshaped_options(cfg)['max_cuts_per_scenario'], 1)
        cfg.lshaped_neighborhood_master = True
        hub = cfg_vanilla.lshaped_hub(cfg, scenario, None, ('low', 'high'))
        self.assertEqual(len(hub['required_spokes']), 2)
        self.assertEqual([s['rank_count'] for s in hub['required_spokes']], [1, 1])
        self.assertIs(hub['required_spokes'][1]['opt_class'], LShapedNeighborhoodModel)
        self.assertEqual(hub['opt_kwargs']['options']['neighborhood_free_fraction'], .2)
        self.assertEqual(hub['opt_kwargs']['options']['max_cuts_per_scenario'], 2)
        cfg.lshaped_max_cuts_per_scenario = 1
        self.assertEqual(cfg_vanilla.lshaped_options(cfg)['max_cuts_per_scenario'], 1)
        self.assertEqual(hub['opt_kwargs']['options']['neighborhood_mipgap'], .05)
        self.assertIsNone(cfg.lshaped_neighborhood_time_limit)
        self.assertIsNone(cfg.lshaped_neighborhood_max_evaluations)
        self.assertNotIn('neighborhood_max_evaluations', hub['opt_kwargs']['options'])
        self.assertNotIn('neighborhood_time_limit', hub['opt_kwargs']['options'])
        cfg.lshaped_neighborhood_mipgap = .1
        cfg.lshaped_neighborhood_time_limit = 12.
        cfg.lshaped_neighborhood_max_evaluations = 4
        configured = cfg_vanilla.lshaped_options(cfg)
        self.assertEqual(configured['neighborhood_mipgap'], .1)
        self.assertEqual(configured['neighborhood_time_limit'], 12.)
        self.assertEqual(configured['neighborhood_max_evaluations'], 4)
        cfg.lshaped_neighborhood_strategy = 'rens_rins'
        cfg.lshaped_neighborhood_lp_refresh_interval = 3
        configured = cfg_vanilla.lshaped_options(cfg)
        self.assertEqual(configured['neighborhood_strategy'], 'rens_rins')
        self.assertEqual(configured['neighborhood_lp_refresh_interval'], 3)
        self.assertEqual(configured['integrality_tolerance'], 1e-5)
        self.assertEqual(configured['master_mipgap_ratio'], .5)
        cfg.lshaped_master_mipgap_ratio = .25
        self.assertEqual(cfg_vanilla.lshaped_options(cfg)['master_mipgap_ratio'], .25)
        cfg.lshaped_integrality_tolerance = 2e-5
        self.assertEqual(cfg_vanilla.lshaped_options(cfg)['integrality_tolerance'], 2e-5)

    def test_driver_optional_attempt_cap_and_reference_reset(self):
        for options, refresh, expected in (({}, False, None),
                ({'neighborhood_max_evaluations': None}, False, None),
                ({'neighborhood_max_evaluations': 3}, False, 3),
                ({'neighborhood_max_evaluations': 3}, True, 6)):
            with self.subTest(options=options, refresh=refresh):
                attempts = []
                owner = SimpleNamespace(options=dict(neighborhood_strategy="rotation", **options),
                    neighborhood_exhausted=False,
                    initialize_master=lambda: None,
                    accept_reference=lambda point, incumbent: True,
                    solve_neighborhood=lambda point, incumbent, cid: attempts.append(cid))
                master = SimpleNamespace(opt=owner, reference=(object(), None), reference_version=1)
                polls = 0
                def progress():
                    nonlocal polls
                    polls += 1
                    if refresh and polls == 10:
                        master.reference_version += 1
                master.progress = progress
                master.take_controls = lambda: [{'kind': 'stop'}] if polls >= 20 else []
                with patch('mpisppy.opt.lshaped_neighborhood._pause'), \
                     patch('mpisppy.opt.lshaped_neighborhood._finish_master') as finish:
                    neighborhood_driver(master)
                finish.assert_called_once()
                if expected is None:
                    self.assertGreater(len(attempts), 3)
                else:
                    self.assertEqual(len(attempts), expected)

    def test_rens_exhaustion_waits_for_new_reference(self):
        ctx = context()
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        point = MasterCandidate(2, (1.5,), (0., 0.))
        self.assertIsNotNone(owner.solve_neighborhood(point, None, 1))
        self.assertIsNone(owner.solve_neighborhood(point, None, 3))  # repeated policy
        self.assertIsNone(owner.solve_neighborhood(point, None, 5))  # spent RENS
        self.assertTrue(owner.neighborhood_exhausted)
        solves = owner.solver_state.iteration
        self.assertIsNone(owner.solve_neighborhood(point, None, 7))
        self.assertEqual(owner.solver_state.iteration, solves)
        owner.reset_neighborhood()
        candidate = owner.solve_neighborhood(replace(point, candidate_id=4, values=(2.5,)), None, 9)
        self.assertEqual(candidate.values, (2.,))
        self.assertFalse(owner.neighborhood_exhausted)

    def test_gap_default_optional_limit_and_global_deadline(self):
        ctx = context()
        cases = (
            ({}, .05, None),
            ({'neighborhood_mipgap': .12, 'neighborhood_time_limit': None}, .12, None),
            ({'neighborhood_time_limit': 5.}, .05, 5.),
            ({'_solve_deadline': 52.}, .05, None),
            ({'neighborhood_time_limit': 5., '_solve_deadline': 52.}, .05, 5.),
        )
        for options, gap, limit in cases:
            with self.subTest(options=options):
                owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
                    options=dict(root_solver='highs', **options), mpicomm=MPI.COMM_SELF)
                owner.initialize_master()
                with patch('mpisppy.opt.lshaped_neighborhood.time.monotonic', return_value=50.):
                    candidate = owner.solve_neighborhood(MasterCandidate(2, (1.5,), (0., 0.)), None, 1)
                self.assertIsNotNone(candidate)
                self.assertIsNone(candidate.outer_bound)
                state = owner.prepare_solver()
                self.assertEqual(state.solver.options['mip_rel_gap'], gap)
                if limit is None:
                    self.assertNotIn('time_limit', state.current_solver_options)
                    self.assertNotIn('time_limit', state.solver.options)
                else:
                    self.assertEqual(state.solver.options['time_limit'], limit)

    def test_heuristic_gap_ratio_controls_solver_independently_of_main_ratio(self):
        ctx = context()
        for ratio in (None, .25, 0.):
            with self.subTest(ratio=ratio):
                options = dict(root_solver='highs', neighborhood_strategy='rotation',
                               master_mipgap_ratio=0., neighborhood_mipgap=.05)
                if ratio is not None:
                    options['heuristic_mipgap_ratio'] = ratio
                owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test',
                    master_creator=explicit, options=options, mpicomm=MPI.COMM_SELF)
                owner.initialize_master()
                owner._certified_result = dict(inner_bound=100.4, outer_bound=100.)
                candidate = owner.solve_neighborhood(MasterCandidate(2, (1.5,), (0., 0.)), None, 1)
                self.assertIsNotNone(candidate)
                controls = owner.prepare_solver().solver.options
                if ratio == 0.:
                    self.assertEqual(controls['mip_rel_gap'], .05)
                    self.assertNotIn('neighborhood_mip_gaps', owner.lshaped_diagnostics)
                else:
                    self.assertEqual(controls['mip_rel_gap'], 0.)
                    self.assertAlmostEqual(controls['mip_abs_gap'], .4*(.5 if ratio is None else ratio))

    def test_heuristic_gap_ratio_cli_and_early_validation(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        from mpisppy.utils.lshaped.prepare import _prepare_lshaped_cylinders, lshaped_cylinders
        for flags, expected in (([], .5), (['--lshaped-heuristic-mipgap-ratio', '.25'], .25),
                                (['--lshaped-heuristic-mipgap-ratio', '0'], 0.)):
            with self.subTest(flags=flags):
                cfg = configuration()
                cfg.import_argparse(cfg.create_parser('heuristic-gap').parse_args(flags))
                self.assertEqual(lshaped_runtime_options(cfg)['heuristic_mipgap_ratio'], expected)
        for invalid in (-.1, 1., float('inf'), float('nan')):
            for override in (False, True):
                with self.subTest(invalid=invalid, override=override):
                    hub, spokes = lshaped_cylinders(('low', 'high'), scenario,
                        dict(root_solver='highs', sp_solver='highs', neighborhood_master=True))
                    target = spokes[1] if override else hub
                    target['opt_kwargs']['options']['heuristic_mipgap_ratio'] = invalid
                    with self.assertRaisesRegex(ValueError, 'heuristic_mipgap_ratio must be finite'):
                        _prepare_lshaped_cylinders(hub, spokes, MPI.COMM_SELF)

    def test_expired_deadline_skips_solve_and_restores_bounds(self):
        ctx = context()
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'highs', '_solve_deadline': 50.}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        variable = owner.descriptor.first_stage_variables['ROOT:0']
        with patch('mpisppy.opt.lshaped_neighborhood.time.monotonic', return_value=50.), \
             patch('mpisppy.opt.lshaped_neighborhood.solve_master') as solve:
            candidate = owner.solve_neighborhood(MasterCandidate(2, (1.5,), (0., 0.)), None, 1)
        self.assertIsNone(candidate)
        solve.assert_not_called()
        self.assertEqual(variable.bounds, (0, 5))

    def test_feedback_refines_same_neighborhood_before_rotation(self):
        ctx = MasterBuildContext(('low',), tuple(f'ROOT:{i}' for i in range(4)),
                                 {'low': 0.}, (), True, 0.)
        def create():
            m = pyo.ConcreteModel()
            m.x = pyo.Var(range(4), domain=pyo.Integers, bounds=(0, 5))
            m.obj = pyo.Objective(expr=sum(m.x.values()))
            return MasterModel(m, dict(zip(ctx.variable_ids, m.x.values())))
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=create,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'highs', 'neighborhood_free_fraction': .25,
                     'lp_max_iter': 0}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        incumbent = MasterCandidate(2, (2.,)*4, (0.,), master_cost=8.)
        first = owner.solve_neighborhood(None, incumbent, 1)
        self.assertEqual(first.values, (0., 2., 2., 2.))
        # Model recourse feedback that eliminates the first policy.
        owner.apply_cut_update((CutRecord('feedback', 'low', 1, 1., ('ROOT:0',), (-1.,), ()),))
        second = owner.solve_neighborhood(None, incumbent, 3)
        self.assertEqual(second.values, (1., 2., 2., 2.))
        self.assertEqual(owner._free_indices, {0})
        owner._restart_neighborhood = True
        third = owner.solve_neighborhood(None, incumbent, 5)
        self.assertEqual(third.values, (2., 0., 2., 2.))
        self.assertEqual(owner._free_indices, {1})
        for cid in (7, 9):
            owner._restart_neighborhood = True
            self.assertIsNotNone(owner.solve_neighborhood(None, incumbent, cid))
        solves = owner.solver_state.iteration
        owner._restart_neighborhood = True
        self.assertIsNone(owner.solve_neighborhood(None, incumbent, 11))
        self.assertTrue(owner.neighborhood_exhausted)
        self.assertEqual(owner.solver_state.iteration, solves)
        owner.reset_neighborhood()
        owner.solve_neighborhood(None, incumbent, 13)
        self.assertEqual(owner.solver_state.iteration, solves+1)

    def test_bounds_cannot_be_published(self):
        self.assertFalse(hasattr(LShapedNeighborhoodModel, 'published_bound'))
        owner = SimpleNamespace(options={}, is_minimizing=True)
        coordinator = Coordinator(owner)
        candidate = MasterCandidate(1, (1.,), (0., 0.), phase='incumbent', outer_bound=100., source='neighborhood')
        with self.assertRaises(LShapedProtocolError):
            coordinator.observe(candidate, heuristic=True)
        self.assertIsNone(coordinator.lower)
        coordinator.observe(replace(candidate, candidate_id=3, outer_bound=None), heuristic=True)
        self.assertEqual(coordinator.iterations, 0)

    def test_lp_rens_ignores_incumbent_fixings_and_mip_restores_neighborhood(self):
        ctx = context()
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        incumbent = MasterCandidate(1, (5.,), (0., 0.), master_cost=10.)
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        candidate = owner.solve_neighborhood(point, incumbent, 3)
        self.assertEqual(candidate.source, 'rens')
        self.assertEqual(candidate.values, (1.,))  # RENS interval [1,2], not free [0,5].
        self.assertEqual(owner.descriptor.first_stage_variables['ROOT:0'].bounds, (0, 5))
        owner.reset_neighborhood()
        candidate = owner.solve_neighborhood(replace(point, values=(3.,)), incumbent, 5)
        self.assertEqual(candidate.values, (3.,))  # Integral LP coordinate is fixed.
        owner.reset_neighborhood()
        candidate = owner.solve_neighborhood(replace(point, phase='mip'), incumbent, 7)
        self.assertEqual(candidate.source, 'local_search')
        self.assertEqual(candidate.values, (0.,))  # MIP neighborhood frees the single coordinate.

    def test_imported_incumbent_waits_for_lp_reference(self):
        ctx = context()
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        incumbent = MasterCandidate(1, (5.,), (0., 0.))
        with patch('mpisppy.opt.lshaped_neighborhood.solve_master') as solve:
            self.assertIsNone(owner.solve_neighborhood(None, incumbent, 3))
        solve.assert_not_called()
        owner.reset_neighborhood()
        self.assertIsNotNone(owner.solve_neighborhood(
            MasterCandidate(2, (1.5,), (0., 0.), phase='lp'), incumbent, 5))

    def test_recipient_delivery_shares_arrays(self):
        pool = make_cut_pools(context(), ('low',))['low']
        pool.add(CutRecord('a', 'low', 2, 1., ('ROOT:0',), (2.,), (('low', -1.),)))
        row = pool.numeric_row('a')
        coefficients = row.coefficients
        pool.mark_pending(('a',))
        pool.mark_delivered(('a',))
        pool.coordinates.recipient = 1
        self.assertEqual(row.delivery, 'available')
        pool.mark_pending(('a',))
        pool.mark_delivered(('a',))
        row.delivery = 'available'
        pool.coordinates.recipient = 0
        self.assertEqual(row.delivery, 'delivered')
        self.assertIs(coefficients, row.coefficients)

    def test_cross_master_origin_and_numeric_reference(self):
        ctx = context()
        candidate = MasterCandidate(1, (1.,), (0., 0.), phase='incumbent')
        cut = CutRecord('later-other-master', 'low', 8, 1., (), (), (('low', -1.),))
        with self.assertRaises(LShapedProtocolError):
            NumericCodec(ctx).pack_cuts((cut,), candidate)
        codec = NumericCodec(ctx, multiple_masters=True)
        self.assertEqual(codec.unpack_cuts(codec.pack_cuts((cut,), candidate), candidate), (cut,))
        self.assertEqual(codec.unpack_reference(codec.pack_reference(candidate, None)), (candidate, None))

    @unittest.skipUnless(pyo.SolverFactory('xpress_persistent').available(exception_flag=False),
                         'requires Xpress persistent')
    def test_persistent_solver_reused_and_bounds_restored_after_failure(self):
        ctx = context()
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'test', master_creator=explicit,
            options={'neighborhood_strategy': 'rotation', 'root_solver': 'xpress_persistent', 'root_solver_options': {'threads': 1},
                     'original_integer_indices': [0]}, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        variable = owner.descriptor.first_stage_variables['ROOT:0']
        state = owner.prepare_solver()
        point = MasterCandidate(2, (1.5,), (0., 0.))
        observed = []
        def fail(model):
            observed.append((variable.lb, variable.ub))
            raise RuntimeError('injected solver failure')
        with patch('mpisppy.opt.lshaped_neighborhood.solve_master', side_effect=fail):
            self.assertIsNone(owner.solve_neighborhood(point, None, 1))
            self.assertIsNone(owner.solve_neighborhood(point, None, 3))
        self.assertEqual(observed, [(1, 2)])
        self.assertEqual((variable.lb, variable.ub), (0, 5))
        self.assertIs(owner.prepare_solver(), state)
        owner.reset_neighborhood()
        candidate = owner.solve_neighborhood(replace(point, candidate_id=4), None, 5)
        self.assertIsNone(candidate.outer_bound)
        self.assertEqual(candidate.values, (1.,))
        self.assertEqual(state.solver.options['miprelstop'], .05)
        self.assertNotIn('maxtime', state.solver.options)
        self.assertEqual((variable.lb, variable.ub), (0, 5))


class TestRelaxationNeighborhood(unittest.TestCase):
    def test_bootstrap_reference_is_stable_until_lp_refresh(self):
        for restart in ('new_reference', 'changed_neighborhood'):
            for strategy in ('rens', 'rens_then_rins'):
                with self.subTest(restart=restart, strategy=strategy):
                    owner = self.owner(incumbent_evaluator=True,
                        neighborhood_strategy=strategy, neighborhood_lp_restart=restart)
                    self.assertIsNotNone(owner.solve_neighborhood(None, None, 1))
                    initial_id = owner._bootstrap_lp_id
                    stats = owner.lshaped_diagnostics['neighborhood']
                    for candidate_id in range(2, 7):
                        owner._restart_neighborhood = True  # No new recourse cuts.
                        self.assertIsNone(owner.solve_neighborhood(None, None, candidate_id))
                    self.assertTrue(owner.neighborhood_exhausted)
                    self.assertEqual((stats['lp_refreshes'], stats['solves'], stats['duplicates']), (1, 1, 0))
                    self.assertEqual(owner._bootstrap_lp_id, initial_id)
                    # A changed recourse model must still permit a fresh search.
                    owner.apply_cut_update((CutRecord('bootstrap-feedback', 'low', 1, 1.,
                                                     ('ROOT:0',), (-1.,), ()),))
                    self.assertIsNotNone(owner.solve_neighborhood(None, None, 7))
                    self.assertNotEqual(owner._bootstrap_lp_id, initial_id)
                    self.assertEqual((stats['lp_refreshes'], stats['solves']), (2, 2))
                    # A real main LP reference supersedes the synthetic point.
                    point = MasterCandidate(8, (2.5,), (0., 0.), phase='lp')
                    owner.accept_reference(point, None)
                    self.assertIsNotNone(owner.solve_neighborhood(point, None, 9))
                    self.assertEqual(owner._lp_reference_id, 8)

    def owner(self, solver='highs', **options):
        ctx = context()
        settings = dict(root_solver=solver, neighborhood_strategy='rens_rins',
                        **({'root_solver_options': {'threads': 1}} if solver == 'xpress_persistent' else {}))
        settings.update(options)
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'lp-reference', master_creator=explicit,
            options=settings, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        return owner

    def test_failed_solve_is_discarded_and_next_rins_can_run(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
        with patch('mpisppy.opt.lshaped_neighborhood.solve_master',
                   side_effect=RuntimeError('solver call failed')):
            self.assertIsNone(owner.solve_neighborhood(point, incumbent, 3))
        self.assertEqual(owner.descriptor.model.x.bounds, (0, 5))
        self.assertEqual(owner._seen_policies, set())
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual(stats['rejected_solves'], 1)
        self.assertIn('solver call failed', stats['last_rejected_solve']['reason'])
        candidate = owner.solve_neighborhood(point, incumbent, 5)
        self.assertEqual(candidate.values, (0.,))
        self.assertIsNone(candidate.outer_bound)
        self.assertEqual(stats['last_method'], 'rins')
        self.assertEqual(stats['candidates'], 1)

    def test_protocol_and_programming_errors_remain_fatal(self):
        for error in (LShapedProtocolError('bad message'), TypeError('bad callback')):
            owner = self.owner()
            with self.subTest(error=type(error)), \
                 patch('mpisppy.opt.lshaped_neighborhood.solve_master', side_effect=error), \
                 self.assertRaises(type(error)):
                owner.solve_neighborhood(MasterCandidate(2, (1.5,), (0., 0.), phase='lp'), None, 1)
            self.assertEqual(owner.descriptor.model.x.bounds, (0, 5))

    def test_unusable_lp_refresh_waits_without_retrying_stale_work(self):
        from pyomo.common.errors import ApplicationError

        from mpisppy.opt.lshaped_driver import MasterOutcome
        for failure in (ApplicationError('solver exited'),
                        MasterOutcome('infeasible', None, False),
                        MasterOutcome('unbounded_relaxation', None, False)):
            owner = self.owner()
            owner.main_mip_started()
            incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
            args = ({'side_effect': failure} if isinstance(failure, Exception)
                    else {'return_value': failure})
            with self.subTest(failure=failure), \
                 patch('mpisppy.opt.lshaped_neighborhood.solve_master', **args) as solve:
                self.assertIsNone(owner.solve_neighborhood(None, incumbent, 3))
                self.assertIsNone(owner.solve_neighborhood(None, incumbent, 5))
                self.assertEqual(solve.call_count, 1)
            self.assertTrue(owner.neighborhood_exhausted)
            self.assertIsNone(owner._lp_reference)
            self.assertFalse(owner.solver_state.lp_phase)
            self.assertTrue(owner.descriptor.model.x.is_integer())
            owner.reset_neighborhood()
            self.assertIsNotNone(owner.solve_neighborhood(None, incumbent, 7))

    def test_driver_waits_after_failure_and_resumes_on_new_reference(self):
        from mpisppy.opt.lshaped_driver import solve_master
        owner = self.owner(neighborhood_strategy='rens')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        attempts, published, messages = [], [], []
        def solving(model):
            attempts.append(model.descriptor.model.x.bounds)
            if len(attempts) == 1:
                raise RuntimeError('Master solver returned an infeasible or incomplete primal solution')
            return solve_master(model)
        polls = 0
        def progress():
            nonlocal polls
            polls += 1
            if polls == 6:
                self.assertEqual(len(attempts), 1)  # no repeated failed solve
                master.reference = (replace(point, candidate_id=4, values=(2.5,)), None)
                master.reference_version = 2
            if polls > 15:
                raise AssertionError('Heuristic did not resume or stop')
        def publish(candidate):
            if candidate.phase == 'cut_refresh':
                messages.append(dict(kind='continue', result=dict(incumbent_id=None)))
                return
            published.append(candidate)
            messages.append(dict(kind='stop', result=dict(incumbent_id=None)))
        def take():
            result = messages[:]
            messages.clear()
            return result
        master = SimpleNamespace(opt=owner, reference_version=1, reference=(point, None),
            progress=progress, take_controls=take,
            publish_candidate=publish, receive_evaluation=lambda: ((), ()))
        with patch('mpisppy.opt.lshaped_neighborhood.solve_master', side_effect=solving), \
             patch('mpisppy.opt.lshaped_neighborhood._pause'), \
             patch('mpisppy.opt.lshaped_neighborhood._finish_master'):
            neighborhood_driver(master)
        self.assertEqual(attempts, [(1, 2), (2, 3)])
        self.assertEqual([c.values for c in published], [(2.,)])

    def test_sequential_infeasible_rens_keeps_refining_without_incumbent(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        messages, candidates = [], []
        stop = dict(kind='stop', result=dict(incumbent_id=None))
        solve = owner.solve_neighborhood
        def solving(*args):
            candidate = solve(*args)
            candidates.append(candidate)
            if len(candidates) == 2:
                messages.append(stop)
            return candidate
        def take():
            pending = messages[:]
            messages.clear()
            return pending
        def feedback():
            messages.append(dict(kind='continue', result=dict(incumbent_id=None,
                inner_bound=6.25, outer_bound=6.)))
            return ((CutRecord('recourse-feasibility', 'low', 1, 2.,
                               ('ROOT:0',), (-1.,), ()),),
                    [dict(objective=None)])
        master = SimpleNamespace(opt=owner, reference_version=1,
            reference=(point, None), progress=lambda: None, take_controls=take,
            publish_candidate=lambda c: None,
            receive_evaluation=feedback)
        with patch.object(owner, 'solve_neighborhood', side_effect=solving), \
             patch.object(owner, 'retain_incumbent'), \
             patch.object(owner, '_refresh_lp', side_effect=AssertionError('extra LP')), \
             patch('mpisppy.opt.lshaped_neighborhood._finish_master'):
            neighborhood_driver(master)
        self.assertEqual([c.values for c in candidates], [(1.,), (2.,)])
        self.assertFalse(owner.neighborhood_exhausted)
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['rens_searches'], 1)
        self.assertEqual(owner.solver_state.solver.options['mip_rel_gap'], 0.)
        self.assertEqual(owner.solver_state.solver.options['mip_abs_gap'], .125)

    def test_all_relaxation_strategies_use_rens_in_lp_mode_without_extra_solve(self):
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
        for strategy in ('rens', 'rens_rins', 'rens_then_rins'):
            for inc in (None, incumbent):
                owner = self.owner(neighborhood_strategy=strategy)
                with patch.object(owner, '_refresh_lp', side_effect=AssertionError('extra LP')):
                    candidate = owner.solve_neighborhood(point, inc, 3)
                self.assertEqual(candidate.values, (1.,))
                self.assertEqual(owner.lshaped_diagnostics['neighborhood']['last_method'], 'rens')
                self.assertIsNone(candidate.outer_bound)
                self.assertEqual(owner.descriptor.model.x.bounds, (0, 5))
        owner = self.owner()
        point = replace(point, values=(4.,))
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 3).values, (4.,))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['fixed_integer_coordinates'], 1)

    def test_refresh_after_changed_cut_budget_or_restart_and_after_retirement(self):
        owner = self.owner(neighborhood_lp_refresh_interval=2)
        self.assertEqual(owner._relaxation_bounds(None, None, False), ((0, 0),))
        state = owner.prepare_solver()
        owner._restart_neighborhood = False
        row = CutRecord('new', 'low', 1, .5, ('ROOT:0',), (-1.,), ())
        owner.apply_cut_update((row,))
        owner._feedback_rounds = 1
        self.assertEqual(owner._relaxation_bounds(None, None, False), ((0, 0),))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 1)
        owner._feedback_rounds = 2
        self.assertEqual(owner._relaxation_bounds(None, None, False), ((0, 1),))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 2)
        self.assertTrue(owner.descriptor.model.x.is_integer())
        self.assertEqual(owner.descriptor.model.x.bounds, (0, 5))
        self.assertFalse(state.lp_phase)
        owner._restart_neighborhood = False
        owner.apply_cut_update((row,))  # duplicate delivery is not a model change
        self.assertFalse(owner._lp_dirty)
        owner._feedback_rounds = 100
        owner._relaxation_bounds(None, None, False)
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 2)
        owner.apply_cut_update((), ('new',))
        owner._restart_neighborhood = True
        self.assertEqual(owner._relaxation_bounds(None, None, False), ((0, 0),))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 3)
        self.assertIs(owner.prepare_solver(), state)

    def test_sequential_lp_reference_runs_rens_then_rins_then_restarts_on_new_point(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
        with patch.object(owner, '_refresh_lp', side_effect=AssertionError('LP warm start must reuse main LP')):
            candidate = owner.solve_neighborhood(point, incumbent, 3)
            self.assertEqual((candidate.values, candidate.source), ((1.,), 'rens'))
            owner._restart_neighborhood = True  # completed RENS feedback
            candidate = owner.solve_neighborhood(point, incumbent, 5)
            self.assertEqual((candidate.values, candidate.source), ((0.,), 'rins'))
            point = replace(point, candidate_id=4, values=(3.5,))
            candidate = owner.solve_neighborhood(point, incumbent, 7)
            self.assertEqual((candidate.values, candidate.source), ((3.,), 'rens'))
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual((stats['lp_rens_searches'], stats['lp_rins_searches'], stats['lp_refreshes']), (2, 1, 0))

    def test_unchanged_lp_neighborhood_preserves_rins_and_cut_refinement(self):
        ctx = replace(context(), variable_ids=('ROOT:0', 'ROOT:1'))
        def mixed_master():
            model = pyo.ConcreteModel()
            model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 5))
            model.z = pyo.Var(bounds=(0, 5))
            model.obj = pyo.Objective(expr=2 * model.x + model.z)
            return MasterModel(model, dict(zip(ctx.variable_ids, (model.x, model.z))))
        owner = LShapedNeighborhoodModel(ctx.scenario_names, ctx, 'mixed',
            master_creator=mixed_master, options=dict(root_solver='highs',
                neighborhood_strategy='rens_then_rins',
                neighborhood_lp_restart='changed_neighborhood'), mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        incumbent = MasterCandidate(1, (4., 4.), (0., 0.), master_cost=12.)
        point = MasterCandidate(2, (1.5, 0.), (0., 0.), phase='lp')
        self.assertTrue(owner.accept_reference(point, incumbent))
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 3).values, (1., 0.))
        owner._restart_neighborhood = True  # RENS feedback permits RINS
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 5).values, (0., 0.))
        stats = owner.lshaped_diagnostics['neighborhood']
        version = owner._lp_version
        # Continuous movement and fractional movement within [1,2] both keep
        # the sequence in RINS; an exhausted unchanged model is not retried.
        owner._restart_neighborhood = True  # no useful feedback on last solve
        for cid, values in ((4, (1.5, 4.)), (6, (1.8, 3.))):
            point = replace(point, candidate_id=cid, values=values)
            self.assertFalse(owner.accept_reference(point, incumbent))
            solves = owner.solver_state.iteration
            self.assertIsNone(owner.solve_neighborhood(point, incumbent, cid+3))
            self.assertEqual(owner.solver_state.iteration, solves)
        self.assertEqual(owner._lp_version, version)
        self.assertEqual((stats['lp_rens_searches'], stats['lp_rins_searches']), (1, 1))
        # A new cut changes the preferred continuous policy in the SAME RINS
        # neighborhood. Duplicate delivery must not revive it again.
        row = CutRecord('z-recourse', 'low', 7, 5., ('ROOT:1',), (-10.,), (('low', -1.),))
        self.assertTrue(owner.apply_cut_update((row,)))
        candidate = owner.solve_neighborhood(point, incumbent, 9)
        self.assertEqual(candidate.values, (0., .5))
        self.assertEqual(stats['last_method'], 'rins')
        self.assertEqual(stats['lp_rens_searches'], 1)
        owner._restart_neighborhood = True
        self.assertFalse(owner.apply_cut_update((row,)))
        solves = owner.solver_state.iteration
        self.assertIsNone(owner.solve_neighborhood(point, incumbent, 11))
        self.assertEqual(owner.solver_state.iteration, solves)
        # A genuinely different RENS domain starts a fresh sequence.
        point = replace(point, candidate_id=8, values=(2.5, 3.))
        self.assertTrue(owner.accept_reference(point, incumbent))
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 13).values, (2., .5))
        self.assertEqual(stats['last_method'], 'rens')
        self.assertEqual(stats['lp_rens_searches'], 2)
        self.assertEqual(stats['lp_same_neighborhood_references'], 2)

    def test_fresh_lp_reference_restarts_rens_by_default(self):
        for policy in (None, 'new_reference', 'changed_neighborhood'):
            with self.subTest(policy=policy):
                options = {} if policy is None else dict(neighborhood_lp_restart=policy)
                owner = self.owner(neighborhood_strategy='rens_then_rins', **options)
                point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
                incumbent = MasterCandidate(100, (4.,), (0., 0.), master_cost=8.)
                owner.accept_reference(point, incumbent)
                self.assertEqual(owner.solve_neighborhood(point, incumbent, 1).values, (1.,))
                owner._restart_neighborhood = True
                self.assertEqual(owner.solve_neighborhood(point, incumbent, 3).values, (0.,))
                owner.apply_cut_update((CutRecord('x-at-least-2', 'low', 3, 2., ('ROOT:0',), (-1.,), ()),))
                version = owner._lp_version
                newer = replace(point, candidate_id=4, values=(1.7,))
                eager = policy != 'changed_neighborhood'
                self.assertEqual(owner.accept_reference(newer, incumbent), eager)
                self.assertEqual(owner._lp_version, version + eager)
                self.assertEqual(owner.solve_neighborhood(newer, incumbent, 5).values, (2.,))
                stats = owner.lshaped_diagnostics['neighborhood']
                self.assertEqual(stats['last_method'], 'rens' if eager else 'rins')
                self.assertEqual(stats['lp_rens_searches'], 2 if eager else 1)
                self.assertEqual(stats['lp_same_neighborhood_references'], 1)
                # Repeated delivery of the same reference is not new work;
                # a fresh ID restarts eagerly even with identical coordinates.
                self.assertFalse(owner.accept_reference(newer, incumbent))
                self.assertEqual(owner.accept_reference(replace(newer, candidate_id=6), incumbent), eager)

    def test_refinement_records_latest_cut_revision_before_exhaustion(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins', neighborhood_lp_restart='changed_neighborhood')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
        owner.accept_reference(point, incumbent)
        owner.solve_neighborhood(point, incumbent, 3)
        owner._restart_neighborhood = True
        owner.solve_neighborhood(point, incumbent, 5)
        owner.apply_cut_update((CutRecord('x-at-least-2', 'low', 5, 2., ('ROOT:0',), (-1.,), ()),))
        point = replace(point, candidate_id=4, values=(1.7,))
        self.assertFalse(owner.accept_reference(point, incumbent))
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 7).values, (2.,))
        owner._restart_neighborhood = True  # next reply supplies no new cuts
        solves = owner.solver_state.iteration
        self.assertIsNone(owner.solve_neighborhood(point, incumbent, 9))
        self.assertEqual(owner.solver_state.iteration, solves)
        # Improving incumbent permits RINS again, without repeating RENS.
        improved = replace(incumbent, candidate_id=7, values=(3.,), master_cost=6.)
        self.assertTrue(owner.accept_reference(point, improved))
        self.assertEqual(owner._relaxation_bounds(point, improved, True), (None,))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_rens_searches'], 1)

    def test_driver_keeps_rins_across_new_lp_references_and_cut_feedback(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins', neighborhood_lp_restart='changed_neighborhood')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(100, (4.,), (0., 0.), master_cost=8.)
        published, methods, messages = [], [], []
        result = dict(incumbent_id=100)
        polls = 0
        def progress():
            nonlocal polls
            polls += 1
            if polls > 30:
                raise AssertionError('Unchanged work did not become exhausted')
            if len(published) == 3 and owner.neighborhood_exhausted:
                messages.append(dict(kind='stop', result=result))
        def take():
            pending = messages[:]
            messages.clear()
            return pending
        def publish(candidate):
            published.append(candidate)
            methods.append(owner.lshaped_diagnostics['neighborhood']['last_method'])
        def feedback():
            number = len(published)
            master.reference = (replace(point, candidate_id=2+2*number,
                                        values=(1.5+.1*number,)), incumbent)
            master.reference_version += 1
            cuts = ((CutRecord('x-at-least-2', 'low', published[-1].candidate_id,
                               2., ('ROOT:0',), (-1.,), ()),) if number == 2 else ())
            messages.append(dict(kind='continue', result=result))
            return cuts, [dict(scenario_id='low', objective=0.), dict(scenario_id='high', objective=0.)]
        master = SimpleNamespace(opt=owner, reference_version=1, reference=(point, incumbent),
            progress=progress, take_controls=take,
            publish_candidate=publish, receive_evaluation=feedback)
        with patch('mpisppy.opt.lshaped_neighborhood._pause'), \
             patch('mpisppy.opt.lshaped_neighborhood._finish_master'):
            neighborhood_driver(master)
        self.assertEqual(methods, ['rens', 'rins', 'rins'])
        self.assertEqual([c.values for c in published], [(1.,), (0.,), (2.,)])
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual((stats['lp_rens_searches'], stats['lp_rins_searches']), (1, 1))
        self.assertEqual(owner.solver_state.iteration, 3)

    def test_exhausted_sequence_refreshes_cuts_then_restarts_rens(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins', neighborhood_lp_restart='changed_neighborhood')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(100, (4.,), (0., 0.), master_cost=8.)
        published, messages, phases, methods = [], [], [], []
        result = dict(incumbent_id=100)
        polls = 0
        def progress():
            nonlocal polls
            polls += 1
            if polls > 60:
                raise AssertionError('Pool refresh did not stop on unchanged work')
            if len(published) == 4 and owner.neighborhood_exhausted:
                # Same RENS domain, new main round: allow one more pool check.
                master.reference = (replace(point, candidate_id=4, values=(1.7,)), incumbent)
                master.reference_version = 2
            if len(published) == 5 and owner.neighborhood_exhausted:
                messages.append(dict(kind='stop', result=result))
        def take():
            pending = messages[:]
            messages.clear()
            return pending
        def publish(candidate):
            published.append(candidate)
            phases.append(candidate.phase)
            if candidate.phase != 'cut_refresh':
                methods.append(owner.lshaped_diagnostics['neighborhood']['last_method'])
        def feedback():
            candidate = published[-1]
            messages.append(dict(kind='continue', result=result))
            if candidate.phase == 'cut_refresh':
                self.assertFalse(candidate.incumbent_eligible)
                self.assertIsNone(candidate.outer_bound)
                self.assertIsNone(candidate.master_cost)
                cuts = ((CutRecord('x-at-least-2', 'low', 4, 2., ('ROOT:0',), (-1.,), ()),)
                        if len(published) == 3 else ())
                return cuts, ()
            return (), [dict(scenario_id='low', objective=0.), dict(scenario_id='high', objective=0.)]
        master = SimpleNamespace(opt=owner, reference_version=1, reference=(point, incumbent),
            progress=progress, take_controls=take,
            publish_candidate=publish, receive_evaluation=feedback)
        with patch('mpisppy.opt.lshaped_neighborhood._pause'), \
             patch('mpisppy.opt.lshaped_neighborhood._finish_master'):
            neighborhood_driver(master)
        self.assertEqual(phases, ['incumbent', 'incumbent', 'cut_refresh', 'incumbent', 'cut_refresh'])
        self.assertEqual(methods, ['rens', 'rins', 'rens'])
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual((stats['lp_rens_searches'], stats['lp_rins_searches']), (2, 2))
        self.assertEqual((stats['pool_refreshes'], stats['pool_refresh_restarts'], stats['pool_refresh_empty']), (2, 1, 1))
        self.assertEqual(len(owner.incumbent_evaluations), 3)
        self.assertIsNone(owner.pool_refresh_candidate(master.reference[0], 101))

    def test_pool_refresh_does_not_retry_proven_infeasible_rens(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(100, (4.,), (0., 0.), master_cost=8.)
        owner.accept_reference(point, incumbent)
        row = CutRecord('x-at-least-3', 'low', 0, 3., ('ROOT:0',), (-1.,), ())
        owner.apply_cut_update((row,))
        self.assertIsNone(owner.solve_neighborhood(point, incumbent, 1))
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 3).values, (3.,))
        owner.neighborhood_exhausted = True
        changed = owner.apply_cut_update((replace(row, cut_id='x-at-least-4', constant=4.),))
        owner.finish_pool_refresh(changed)
        self.assertEqual(owner.solve_neighborhood(point, incumbent, 5).values, (4.,))
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual((stats['lp_rens_searches'], stats['lp_rins_searches']), (1, 2))
        self.assertEqual(stats['rejected_solves'], 1)
        self.assertTrue(owner._infeasible_neighborhoods)
        owner.apply_cut_update((), ('x-at-least-3', 'x-at-least-4'))
        self.assertFalse(owner._infeasible_neighborhoods)

    def test_infeasible_cached_rens_can_refresh_a_dirty_secondary_lp(self):
        owner = self.owner(neighborhood_strategy='rens')
        owner.main_mip_started()
        owner._lp_reference = (1.5,)
        owner._lp_reference_kind = 'secondary'
        owner._lp_version = 1
        row = CutRecord('x-at-least-2.5', 'low', 2, 2.5, ('ROOT:0',), (-1.,), ())
        owner.apply_cut_update((row,))
        self.assertIsNone(owner.solve_neighborhood(None, None, 1))
        self.assertTrue(owner._infeasible_neighborhoods)
        changed = owner.apply_cut_update((replace(row, cut_id='x-at-least-2.75', constant=2.75),))
        owner.finish_pool_refresh(changed)
        # Below the regular refresh interval, exhaustion must still be able
        # to obtain new LP restrictions instead of waiting on cached [1,2].
        self.assertEqual(owner._feedback_rounds, 0)
        candidate = owner.solve_neighborhood(None, None, 3)
        self.assertEqual(candidate.values, (3.,))
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual(stats['lp_refreshes'], 1)
        self.assertEqual(stats['rejected_solves'], 1)

    def test_empty_refresh_preserves_inflight_mip_phase_wakeup(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins')
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        published, messages = [], []
        result = dict(incumbent_id=None)
        original_accept = owner.accept_reference
        def accept(*args):
            changed = original_accept(*args)
            owner.neighborhood_exhausted = True
            return changed
        def take():
            pending = messages[:]
            messages.clear()
            return pending
        def publish(candidate):
            published.append(candidate)
            if candidate.phase != 'cut_refresh':
                messages.append(dict(kind='stop', result=result))
        def feedback():
            if published[-1].phase != 'cut_refresh':
                return None
            messages.extend([dict(kind='master_phase', phase='mip'),
                             dict(kind='continue', result=result)])
            return (), ()
        polls = 0
        def progress():
            nonlocal polls
            polls += 1
            if polls > 20:
                raise AssertionError('Empty refresh lost the MIP-phase wakeup')
        master = SimpleNamespace(opt=owner, reference_version=1, reference=(point, None),
            progress=progress, take_controls=take,
            publish_candidate=publish, receive_evaluation=feedback)
        with patch.object(owner, 'accept_reference', side_effect=accept), \
             patch('mpisppy.opt.lshaped_neighborhood._pause'), \
             patch('mpisppy.opt.lshaped_neighborhood._finish_master'):
            neighborhood_driver(master)
        self.assertEqual([c.phase for c in published], ['cut_refresh', 'incumbent'])
        self.assertEqual(master.reference_version, 1)
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual(stats['pool_refresh_empty'], 1)
        self.assertEqual(stats['lp_refreshes'], 1)

    def test_lp_tolerance_boundary_can_change_rins_without_changing_rens(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins', neighborhood_lp_restart='changed_neighborhood')
        point = MasterCandidate(2, (1.,), (0., 0.), phase='lp')
        incumbent = MasterCandidate(1, (1.-9e-6,), (0., 0.), master_cost=2.)
        owner.accept_reference(point, incumbent)
        owner._relaxation_bounds(point, incumbent, True)
        owner._restart_neighborhood = True
        self.assertEqual(owner._relaxation_bounds(point, incumbent, True), ((1, 1),))
        version = owner._lp_version
        newer = replace(point, candidate_id=4, values=(1.+9e-6,))
        self.assertTrue(owner.accept_reference(newer, incumbent))
        self.assertEqual(owner._lp_version, version)
        self.assertEqual(owner._relaxation_bounds(newer, incumbent, True), (None,))

    def test_neighborhood_rounding_and_agreement_use_integrality_tolerance(self):
        incumbent = MasterCandidate(1, (1.+3e-6,), (0., 0.))
        point = MasterCandidate(2, (1.+4e-6,), (0., 0.), phase='lp')
        for tolerance, expected in ((1e-5, ((1, 1),)), (1e-7, ((1, 2),))):
            owner = self.owner(neighborhood_strategy='rens_then_rins', integrality_tolerance=tolerance)
            self.assertEqual(owner._relaxation_bounds(point, incumbent, True), expected)
            owner._restart_neighborhood = True
            self.assertEqual(owner._relaxation_bounds(point, incumbent, True),
                             ((1, 1),) if tolerance == 1e-5 else (None,))

    def test_incumbent_rebuild_reuses_unchanged_lp(self):
        owner = self.owner()
        owner._relaxation_bounds(None, None, False)
        incumbent = MasterCandidate(1, (4.,), (0., 0.), master_cost=8.)
        owner.accept_incumbent_reference(incumbent)
        owner.reset_neighborhood()
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), (None,))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 1)
        owner.accept_incumbent_reference(replace(incumbent, candidate_id=3, values=(3.,), master_cost=6.))
        self.assertFalse(owner._lp_dirty)

    def test_neighborhood_can_explore_a_point_worse_than_the_incumbent(self):
        incumbent = MasterCandidate(1, (0.,), (2.25, 5.25), master_cost=0.)
        point = MasterCandidate(2, (5.,), (0., 0.), phase='lp')
        for solver in ('highs', 'xpress_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            for use_start in (False, True):
                with self.subTest(solver=solver, use_start=use_start):
                    owner = self.owner(solver=solver, neighborhood_strategy='rens',
                                       incumbent_mip_start=use_start)
                    model = owner.descriptor.model
                    rows = tuple(model.component_data_objects(pyo.Constraint, active=True))
                    owner.accept_reference(point, incumbent)
                    self.assertEqual(tuple(model.component_data_objects(pyo.Constraint, active=True)), rows)
                    self.assertEqual(bool(owner.prepare_solver().incumbent_values), use_start)
                    candidate = owner.solve_neighborhood(point, incumbent, 3)
                    self.assertIsNotNone(candidate)
                    self.assertEqual(candidate.values, (5.,))
                    self.assertGreater(candidate.master_cost, incumbent.master_cost + sum(incumbent.eta_values))
                    self.assertTrue(candidate.incumbent_eligible)

    def test_external_incumbent_releases_rins_fixings_without_lp_refresh(self):
        owner = self.owner()
        incumbent = MasterCandidate(2, (0.,), (0., 0.), phase='incumbent')
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), ((0, 0),))
        owner.reset_neighborhood()
        owner._lp_dirty = True  # New cuts need not force an immediate LP.
        other = replace(incumbent, candidate_id=4, values=(4.,))
        self.assertEqual(owner._relaxation_bounds(None, other, False), (None,))
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 1)
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['rins_cached_lp_searches'], 1)

    def test_rens_ignores_incumbent_and_spent_pattern_does_not_repeat(self):
        owner = self.owner(neighborhood_strategy='rens')
        incumbent = MasterCandidate(2, (4.,), (0., 0.), phase='incumbent')
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), ((0, 0),))
        owner.reset_neighborhood()
        self.assertIsNone(owner._relaxation_bounds(None, replace(incumbent, candidate_id=4), False))
        self.assertTrue(owner.neighborhood_exhausted)
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 1)

    def test_sequential_rens_then_rins_shares_lp_even_at_refresh_budget(self):
        owner = self.owner(neighborhood_strategy='rens_then_rins', neighborhood_lp_refresh_interval=1)
        incumbent = MasterCandidate(2, (4.,), (0., 0.), phase='incumbent')
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), ((0, 0),))
        owner._restart_neighborhood = True
        owner._lp_dirty = True
        owner._feedback_rounds = 1
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), (None,))
        stats = owner.lshaped_diagnostics['neighborhood']
        self.assertEqual((stats['lp_refreshes'], stats['mip_rens_searches'], stats['mip_rins_searches']), (1, 1, 1))
        # Once both stages have run, the same budget permits another LP and RENS.
        owner._restart_neighborhood = False
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), ((0, 0),))
        self.assertEqual((stats['lp_refreshes'], stats['mip_rens_searches']), (2, 2))

    def test_rins_repeated_agreement_pattern_waits_without_dirty_model(self):
        owner = self.owner()
        incumbent = MasterCandidate(2, (4.,), (0., 0.), phase='incumbent')
        self.assertEqual(owner._relaxation_bounds(None, incumbent, False), (None,))
        owner.reset_neighborhood()
        self.assertIsNone(owner._relaxation_bounds(None, incumbent, False))
        self.assertTrue(owner.neighborhood_exhausted)
        owner.reset_neighborhood()
        self.assertEqual(owner._relaxation_bounds(None,
            replace(incumbent, candidate_id=4, values=(3.,)), False), (None,))

    def test_phase_notification_overrides_last_lp_point(self):
        owner = self.owner()
        point = MasterCandidate(2, (1.5,), (0., 0.), phase='lp')
        owner.solve_neighborhood(point, None, 1)
        owner.main_mip_started()
        candidate = owner.solve_neighborhood(point, None, 3)
        self.assertEqual(candidate.values, (0.,))  # new unrestricted LP, not old [1,2]
        self.assertEqual(owner.lshaped_diagnostics['neighborhood']['lp_refreshes'], 1)

    @unittest.skipUnless(pyo.SolverFactory('xpress_persistent').available(exception_flag=False),
                         'requires Xpress persistent')
    def test_persistent_lp_failure_restores_domains_and_reuses_solver(self):
        owner = self.owner('xpress_persistent')
        state = owner.prepare_solver()
        variable = owner.descriptor.model.x
        def failure(model):
            self.assertFalse(variable.is_integer())
            self.assertEqual(variable.bounds, (0, 5))
            raise RuntimeError('injected LP failure')
        with patch('mpisppy.opt.lshaped_neighborhood.solve_master', side_effect=failure):
            self.assertFalse(owner._refresh_lp(None))
            self.assertTrue(owner.neighborhood_exhausted)
        self.assertTrue(variable.is_integer())
        self.assertEqual(variable.bounds, (0, 5))
        self.assertFalse(state.lp_phase)
        self.assertIs(owner.prepare_solver(), state)
        owner.reset_neighborhood()
        self.assertTrue(owner._refresh_lp(None))
        self.assertIsNone(owner.solve_neighborhood(None, None, 1))  # still awaiting an LP-mode reference
        owner.main_mip_started()
        self.assertIsNotNone(owner.solve_neighborhood(None, None, 3))


@unittest.skipUnless(MPI.COMM_WORLD.size in (3, 4), 'requires three or four ranks')
class TestNeighborhoodMPI(unittest.TestCase):
    def test_master_models_are_constructed_before_startup_waits(self):
        from mpisppy.opt import lshaped_models
        from mpisppy.utils.lshaped import master as master_module
        from mpisppy.utils.lshaped import prepare, startup

        comm = MPI.COMM_WORLD
        materialize = prepare._materialize_neighborhood_cylinders
        initialize = startup.initialize
        finalize = master_module.finalize_master
        for heuristics, custom in ((n, c) for n in range(min(2, comm.size-2)+1)
                                   for c in (False, True)):
            with self.subTest(neighborhoods=heuristics, custom=custom):
                events, creations, master_creations = [], [], []
                finalizations = []
                is_master = comm.rank >= comm.size-heuristics-1
                peers = comm.Split(0 if is_master else MPI.UNDEFINED, comm.rank)

                class ObservedComm:
                    def __getattr__(self, name):
                        return getattr(comm, name)

                    def bcast(self, *args, **kwargs):
                        events.append('startup metadata')
                        return comm.bcast(*args, **kwargs)

                def observed_materialize(*args, **kwargs):
                    args = list(args)
                    args[7] = ObservedComm()
                    return materialize(*args, **kwargs)

                def observed_initialize(*args, **kwargs):
                    events.append('startup solves')
                    return initialize(*args, **kwargs)

                def create(name):
                    creations.append((name, tuple(events)))
                    return scenario(name)

                def create_master(cost):
                    master_creations.append(tuple(events))
                    master = explicit()
                    master.model.obj.set_value(cost*master.model.x)
                    return master

                def finalize_together(model, context):
                    # All masters must enter their transformation before any
                    # finishes; deferred heuristic finalization would time out.
                    finalizations.append(True)
                    request = peers.Ibarrier()
                    deadline = time.monotonic()+10.
                    while not request.Test():
                        if time.monotonic() >= deadline:
                            raise RuntimeError('Master finalization was serialized')
                        time.sleep(.001)
                    return finalize(model, context)

                with patch.object(prepare, '_materialize_neighborhood_cylinders', observed_materialize), \
                     patch.object(startup, 'initialize', observed_initialize), \
                     patch.object(master_module, 'finalize_master', finalize_together), \
                     patch.object(lshaped_models, 'finalize_master', finalize_together):
                    result = solve_lshaped(('low', 'high'), create,
                        dict(root_solver='highs', sp_solver='highs',
                             neighborhood_master=bool(heuristics),
                             neighborhood_master_count=max(1, heuristics),
                             cut_group_threshold=0., cut_group_max_count=1,
                             synchronous_stabilization=False, presolve=True,
                             lp_max_iter=2, max_iter=30, abs_gap=1e-7, rel_gap=0.),
                        master_creator=create_master if custom else None,
                        master_creator_kwargs={'cost': 2.})
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 6.25)
                self.assertAlmostEqual(result.outer_bound, 6.25)
                self.assertEqual(result.local_diagnostics['solution_grouping']['group_count'], 1)
                # Every master consumes its early model exactly once,
                # even though grouping and presolve complete after construction.
                if is_master:
                    self.assertEqual(creations, [] if custom else [('low', ())])
                    self.assertEqual(master_creations, [()] if custom else [])
                    self.assertEqual(len(finalizations), 1)
                    peers.Free()

    def test_decayed_average_grouped_over_mpi(self):
        result = self.run_case(aggregation='single',
            stabilization_reference='feasible_average', stabilization_average_half_life=2.,
            synchronous_stabilization=True, neighborhood_max_evaluations=None,
            payload_words=16, control_payload_words=16)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)
        if MPI.COMM_WORLD.rank < MPI.COMM_WORLD.size-2:
            stats = result.local_diagnostics['stabilization_average']
            self.assertGreater(stats['iteration'], 0)
            self.assertLess(stats['weight'], stats['points'])
        elif MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['average_half_life'], 2.)
            self.assertGreater(stats['average_points'], 1)

    def test_lp_restart_policies_preserve_certified_solution(self):
        for policy in ('new_reference', 'changed_neighborhood'):
            with self.subTest(policy=policy):
                result = self.run_case(neighborhood_lp_restart=policy,
                    neighborhood_strategy='rens_then_rins', neighborhood_max_evaluations=None)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 6.25)
                self.assertAlmostEqual(result.outer_bound, 6.25)
                if MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                    self.assertEqual(result.local_diagnostics['neighborhood']['lp_restart_policy'], policy)

    def test_feasible_average_includes_neighborhood_evaluations(self):
        result = self.run_case(stabilization_reference='feasible_average',
                              synchronous_stabilization=True, neighborhood_max_evaluations=None)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)
        if MPI.COMM_WORLD.rank < MPI.COMM_WORLD.size-2:
            stats = result.local_diagnostics['stabilization_average']
            self.assertGreater(sum(stats['sources'].get(source, 0) for source in NEIGHBORHOOD_SOURCES), 0)
        elif MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['strategy'], 'feasible_average')
            self.assertGreater(stats['average_points'], 1)

    def test_exhausted_neighborhood_pool_refresh_over_mpi(self):
        from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
        original_accept = LShapedNeighborhoodModel.accept_reference
        original_evaluate = LShapedEvaluatorModel.evaluate_local
        original_select = LShapedEvaluatorModel.select_cuts
        refreshes = 0
        def accept(owner, point, incumbent):
            changed = original_accept(owner, point, incumbent)
            owner.neighborhood_exhausted = True
            return changed
        def evaluate(owner, candidate, **kwargs):
            self.assertNotEqual(candidate.phase, 'cut_refresh')
            return original_evaluate(owner, candidate, **kwargs)
        def select(owner, candidate):
            nonlocal refreshes
            refreshes += candidate.phase == 'cut_refresh'
            return original_select(owner, candidate)
        for aggregation in ('multicut', 'single'):
            with self.subTest(aggregation=aggregation), \
                 patch.object(LShapedNeighborhoodModel, 'accept_reference', accept), \
                 patch.object(LShapedEvaluatorModel, 'evaluate_local', evaluate), \
                 patch.object(LShapedEvaluatorModel, 'select_cuts', select):
                result = self.run_case(aggregation=aggregation,
                    neighborhood_max_evaluations=None, payload_words=16, control_payload_words=16)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 6.25)
                self.assertAlmostEqual(result.outer_bound, 6.25)
                if MPI.COMM_WORLD.rank < MPI.COMM_WORLD.size-2:
                    self.assertGreater(refreshes, 0)
                elif MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                    stats = result.local_diagnostics['neighborhood']
                    self.assertGreater(stats['pool_refreshes'], 0)
                    self.assertGreater(stats['pool_refresh_empty'] + stats['pool_refresh_restarts'], 0)
                    # This small multicut model can already be tight at its
                    # first reference; grouped admission leaves useful rows.
                    if aggregation == 'single':
                        self.assertGreater(stats['pool_refresh_restarts'], 0, stats)

    def test_heuristic_solver_rejections_do_not_abort_the_wheel(self):
        from mpisppy.opt import lshaped_driver, lshaped_neighborhood
        original = lshaped_driver.solve_master
        comm = MPI.COMM_WORLD.Dup()
        main_rank, heuristic_rank = comm.size-2, comm.size-1
        try:
            for fail_lp in (True, False):
                rejected = False
                def main_solve(owner):
                    if isinstance(owner, LShapedMasterModel) and owner.solver_state.iteration == 1:
                        deadline = time.monotonic()+10.
                        while not comm.Iprobe(source=heuristic_rank, tag=82):
                            if time.monotonic() >= deadline:
                                raise AssertionError('Heuristic failure was not exercised')
                            time.sleep(.001)
                        comm.recv(source=heuristic_rank, tag=82)
                    return original(owner)
                def heuristic_solve(owner):
                    nonlocal rejected
                    if not rejected and bool(owner.solver_state.lp_phase) == fail_lp:
                        rejected = True
                        comm.send('rejected', dest=main_rank, tag=82)
                        raise RuntimeError('Master solver returned an infeasible or incomplete primal solution')
                    return original(owner)
                with self.subTest(fail_lp=fail_lp), \
                     patch.object(lshaped_driver, 'solve_master', main_solve), \
                     patch.object(lshaped_neighborhood, 'solve_master', heuristic_solve):
                    result = solve_lshaped(('low', 'high'), scenario,
                        dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                             neighborhood_strategy='rens_then_rins', lp_max_iter=0,
                             stabilization_initial_reference='none',
                             abs_gap=1e-7, rel_gap=0., max_iter=30,
                             payload_words=16, control_payload_words=16))
                    self.assertEqual(result.termination, 'optimal')
                    self.assertAlmostEqual(result.inner_bound, 6.25)
                    self.assertAlmostEqual(result.outer_bound, 6.25)
                    if comm.rank == heuristic_rank:
                        self.assertTrue(rejected)
                        self.assertEqual(result.local_diagnostics['neighborhood']['rejected_solves'], 1)
        finally:
            comm.Free()

    def run_case(self, aggregation='multicut', solver='highs', **overrides):
        from mpisppy.opt import lshaped_driver
        original = lshaped_driver.solve_master
        def delayed(owner):
            # Give the auxiliary rank an actual main-master solve window.
            if isinstance(owner, LShapedMasterModel) and owner.solver_state.iteration > 1:
                time.sleep(.3)
            return original(owner)
        options = dict(root_solver=solver, sp_solver=solver, neighborhood_master=True,
            synchronous_stabilization=False, cut_aggregation=aggregation, cut_age_limit=1,
            abs_gap=1e-7, rel_gap=0., lp_stall_window=0, lp_max_iter=4, max_iter=30,
            neighborhood_time_limit=.2, neighborhood_max_evaluations=3)
        if solver == 'xpress_persistent':
            options.update(root_solver_options={'threads': 1}, sp_solver_options={'threads': 1})
        options.update(overrides)
        with patch('mpisppy.opt.lshaped_driver.solve_master', side_effect=delayed):
            return solve_lshaped(('low', 'high'), scenario, options)

    def test_optional_time_limit_and_invalid_gap(self):
        with self.assertRaisesRegex(ValueError, 'neighborhood_mipgap must be finite and nonnegative'):
            self.run_case(neighborhood_mipgap=-.1)
        result = self.run_case(neighborhood_time_limit=None, neighborhood_mipgap=.1)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)

    def test_negative_global_gaps_allow_time_budget_runs(self):
        result = self.run_case(abs_gap=-1., rel_gap=-1., time_limit=0.)
        self.assertEqual(result.termination, 'time_limit')
        # Common-option validation runs before all ranks enter data collectives.
        # Failures inside a preparation subgroup are tested in test_lshaped_abort.
        for key in ('abs_gap', 'rel_gap'):
            for invalid in (float('nan'), float('inf')):
                with self.subTest(key=key, value=invalid), self.assertRaises(ValueError):
                    self.run_case(neighborhood_master=False, **{key: invalid})

    @unittest.skipUnless(pyo.SolverFactory('xpress_persistent').available(exception_flag=False),
                         'requires Xpress persistent')
    def test_adaptive_main_gap_uses_coordinator_feedback(self):
        result = solve_lshaped(('low', 'high'), scenario,
            dict(root_solver='xpress_persistent', sp_solver='xpress_persistent',
                 neighborhood_master=True, lp_max_iter=0, synchronous_stabilization=False,
                 abs_gap=-1., rel_gap=-1., max_iter=30,
                 root_solver_options={'threads': 1, 'miprelstop': .1},
                 sp_solver_options={'threads': 1}), incumbent_source=lambda: (5.,))
        self.assertEqual(result.termination, 'no_progress')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)
        if MPI.COMM_WORLD.Get_rank() == MPI.COMM_WORLD.Get_size()-2:
            targets = result.local_diagnostics['master_mip_gaps']
            self.assertTrue(targets)
            for entry in targets:
                self.assertLessEqual(entry['absolute_target'], .5*max(0., entry['certified_absolute_gap']))

    def test_relaxation_strategy_configuration_and_certificates(self):
        for invalid in ({'neighborhood_strategy': 'bad'}, {'neighborhood_lp_refresh_interval': 0},
                        {'neighborhood_lp_restart': 'bad'}, {'neighborhood_lp_restart': True},
                        {'neighborhood_lp_refresh_interval': True},
                        {'master_mipgap_ratio': -1}, {'master_mipgap_ratio': 1},
                        {'master_mipgap_ratio': float('inf')},
                        {'cut_anchor_rel_tol': -1}, {'cut_anchor_rel_tol': float('nan')},
                        {'cut_anchor_rel_tol': float('inf')},
                        {'cut_pool_age_limit': -1}, {'cut_pool_age_limit': True},
                        {'cut_pool_age_limit': 1.5}, {'cut_pool_hash_digits': -1},
                        {'cut_pool_hash_digits': 16}, {'cut_pool_hash_digits': 1.5},
                        {'cut_pool_hash_digits': True},
                        {'cut_cleanup_abs_tol': -1}, {'cut_cleanup_abs_tol': float('nan')},
                        {'cut_cleanup_abs_tol': float('inf')},
                        {'cut_cleanup_max_loss': -1}, {'cut_cleanup_max_loss': float('nan')},
                        {'cut_cleanup_max_loss': float('inf')},
                        {'integrality_tolerance': -1}, {'integrality_tolerance': float('nan')},
                        {'integrality_tolerance': float('inf')}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.run_case(neighborhood_master=any(
                    key.startswith("neighborhood_") for key in invalid), **invalid)
        for aggregation, strategy in (('multicut', 'rens_rins'), ('single', 'rens_rins'),
                                      ('multicut', 'rens'), ('single', 'rens_then_rins')):
            result = self.run_case(aggregation, neighborhood_strategy=strategy,
                neighborhood_lp_refresh_interval=2, payload_words=16, control_payload_words=16)
            self.assertEqual(result.termination, 'optimal')
            self.assertAlmostEqual(result.inner_bound, 6.25)
            self.assertAlmostEqual(result.outer_bound, 6.25)

    def test_first_mip_notification_bootstraps_lp_before_any_main_candidate(self):
        from mpisppy.opt import lshaped_driver
        comm = MPI.COMM_WORLD.Dup()
        original = lshaped_driver.solve_master
        refresh = LShapedNeighborhoodModel._refresh_lp
        main_rank = MPI.COMM_WORLD.Get_size()-2
        heuristic_rank = MPI.COMM_WORLD.Get_size()-1
        observed = False
        def solving(owner):
            nonlocal observed
            if isinstance(owner, LShapedMasterModel) and owner.solver_state.iteration == 1:
                deadline = time.monotonic()+10.
                while not comm.Iprobe(source=heuristic_rank, tag=81):
                    if time.monotonic() > deadline:
                        raise RuntimeError('Heuristic did not receive the MIP transition before main solve')
                    time.sleep(.001)
                comm.recv(source=heuristic_rank, tag=81)
                observed = True
            return original(owner)
        def refreshing(owner, incumbent):
            nonlocal observed
            if not observed:
                self.assertTrue(owner._main_mip_mode)
                self.assertIsNone(incumbent)
                comm.send('LP refresh started', dest=main_rank, tag=81)
                observed = True
            return refresh(owner, incumbent)
        try:
            with patch.object(lshaped_driver, 'solve_master', solving), \
                 patch.object(LShapedNeighborhoodModel, '_refresh_lp', refreshing):
                result = solve_lshaped(('low', 'high'), scenario, dict(root_solver='highs',
                    sp_solver='highs', neighborhood_master=True, neighborhood_strategy='rens_rins',
                    stabilization_initial_reference='none',
                    lp_max_iter=0, abs_gap=1e-7, rel_gap=0., max_iter=30,
                    payload_words=16, control_payload_words=16))
            self.assertEqual(result.termination, 'optimal')
            self.assertAlmostEqual(result.inner_bound, 6.25)
            if MPI.COMM_WORLD.Get_rank() in (main_rank, heuristic_rank):
                self.assertTrue(observed)
        finally:
            comm.Free()

    def test_optional_attempt_limit(self):
        for invalid in (0, -1, True, 1.5):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, 'neighborhood_max_evaluations must be a positive integer'):
                    self.run_case(neighborhood_max_evaluations=invalid)
        result = self.run_case(neighborhood_max_evaluations=None)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)

    def test_rens_during_lp_and_certified_solution(self):
        result = self.run_case()
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)
        self.assertTrue(any(a['source'] in NEIGHBORHOOD_SOURCES for a in result.incumbent_evaluations))

    def test_recourse_switch_options_and_certificates_reach_hub(self):
        for invalid in ({'lp_recourse_window': 0}, {'lp_recourse_window': True},
                        {'lp_recourse_rel_tol': -.1}, {'lp_recourse_rel_tol': float('inf')},
                        {'lp_recourse_abs_tol': -1.}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'lp_recourse_'):
                self.run_case(neighborhood_master=any(
                    key.startswith("neighborhood_") for key in invalid), **invalid)
        result = self.run_case(lp_recourse_rel_tol=1., lp_recourse_window=1)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        if MPI.COMM_WORLD.Get_rank() < MPI.COMM_WORLD.Get_size()-2:
            trace = result.local_diagnostics['lp_recourse']
            self.assertIsNotNone(trace['positive_error'])
            self.assertGreaterEqual(trace['consecutive_rounds'], 1)

    @unittest.skipUnless(pyo.SolverFactory('xpress_persistent').available(exception_flag=False),
                         'requires Xpress persistent')
    def test_grouped_persistent_and_shutdown(self):
        result = self.run_case('single', 'xpress_persistent')
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)

    def test_tiny_chunks_and_explicit_master(self):
        from mpisppy.opt import lshaped_driver
        original = lshaped_driver.solve_master
        def delayed(owner):
            if isinstance(owner, LShapedMasterModel) and owner.solver_state.iteration > 1:
                time.sleep(.3)
            return original(owner)
        with patch('mpisppy.opt.lshaped_driver.solve_master', side_effect=delayed):
            result = solve_lshaped(('low', 'high'), scenario,
                dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                     synchronous_stabilization=False, cut_age_limit=1, payload_words=4,
                     control_payload_words=4, abs_gap=1e-7, rel_gap=0.), master_creator=explicit)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)

    def test_stop_with_heuristic_work_in_flight(self):
        # Stop after the first auxiliary evaluation, before the delayed main
        # solve returns; neither its candidate nor an ACK can strand shutdown.
        from mpisppy.opt.lshaped_driver import Coordinator
        original = Coordinator.certify
        evaluated = []
        def certify(coordinator, candidate, results):
            original(coordinator, candidate, results)
            if candidate.source in NEIGHBORHOOD_SOURCES:
                evaluated.append(candidate.source)
                coordinator.termination = 'time_limit'
        with patch.object(Coordinator, 'certify', certify):
            result = self.run_case(payload_words=4, control_payload_words=4)
        self.assertIn(result.termination, ('time_limit', 'optimal'))
        # Shutdown can precede the heuristic master's receipt of its reply,
        # so certify the evaluation here rather than from its reply log.
        self.assertTrue(MPI.COMM_WORLD.allreduce(bool(evaluated), op=MPI.LOR))
        self.assertIsNotNone(result.inner_bound)

    def test_imported_incumbent_starts_search_before_first_master_point(self):
        from mpisppy.opt import lshaped_driver
        from mpisppy.opt.lshaped_driver import Coordinator
        original_solve, original_certify = lshaped_driver.solve_master, Coordinator.certify
        def delayed(owner):
            if isinstance(owner, LShapedMasterModel) and not owner.solver_state.evaluating_policy:
                time.sleep(.3)
            return original_solve(owner)
        observed = []
        def certify(coordinator, candidate, results):
            if candidate.source in NEIGHBORHOOD_SOURCES:
                observed.append(coordinator.iterations)
            original_certify(coordinator, candidate, results)
        # Imported policy x=5 supplies an incumbent immediately. The heuristic
        # can improve it while the first unrestricted MIP solve is still busy.
        with patch('mpisppy.opt.lshaped_driver.solve_master', side_effect=delayed), \
             patch.object(Coordinator, 'certify', certify):
            result = solve_lshaped(('low', 'high'), scenario,
                dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
                     lp_max_iter=0, synchronous_stabilization=False, abs_gap=1e-7, rel_gap=0.),
                incumbent_source=lambda: (5.,))
        if MPI.COMM_WORLD.rank < MPI.COMM_WORLD.size-2:
            self.assertIn(0, observed)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)

    def abort_bootstrap_decode_failure(self):
        original = NumericCodec.unpack_cuts
        def fail_on_auxiliary(codec, data, candidate):
            if MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                raise MemoryError('injected auxiliary bootstrap decode failure')
            return original(codec, data, candidate)
        with patch.object(NumericCodec, 'unpack_cuts', fail_on_auxiliary):
            self.run_case()

    def abort_bootstrap_allocation_failure(self):
        import numpy as np
        original = np.empty
        def allocate(*args, **kwargs):
            if MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                raise MemoryError('injected auxiliary bootstrap allocation failure')
            return original(*args, **kwargs)
        with patch('mpisppy.utils.lshaped.prepare.np.empty', side_effect=allocate):
            self.run_case()

    def test_zero_iteration_shutdown(self):
        result = self.run_case(max_iter=0)
        self.assertEqual(result.termination, 'iteration_limit')
        self.assertEqual(result.iterations, 0)
