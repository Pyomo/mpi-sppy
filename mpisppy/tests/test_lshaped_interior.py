"""Optional interior startup references preserve master and bound semantics."""

import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyomo.environ as pyo
from pyomo.common.errors import ApplicationError
from pyomo.common.tempfiles import TempfileManager
from pyomo.opt import SolutionStatus, SolverResults

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import MasterOutcome, MasterValidationCache
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.utils.lshaped.interior import (
    initialize_reference,
    propose_reference,
    reference_solve_budget,
)
from mpisppy.utils.lshaped.master import MasterBuildContext, MasterDescriptor
from mpisppy.utils.lshaped.stabilization import (
    SynchronousStabilizer,
    validate_stabilization_options,
)


def master_data():
    model = pyo.ConcreteModel()
    model.x = pyo.Var((0, 1), domain=pyo.Binary)
    model.aux = pyo.Var(bounds=(0, 2))
    model.eta = pyo.Var(bounds=(0, None))
    model.balance = pyo.Constraint(expr=model.x[0]+model.x[1] == 1)
    model.link = pyo.Constraint(expr=model.aux == 2*model.x[0])
    model.obj = pyo.Objective(expr=model.x[0]+model.eta)
    descriptor = MasterDescriptor(model, {'x': model.x[0], 'y': model.x[1]},
                                  {'s': model.eta}, actual_cost=lambda: pyo.value(model.x[0]))
    return dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))


class TestInteriorReference(unittest.TestCase):
    def test_defaults_and_disabled_stabilization(self):
        options = {}
        validate_stabilization_options(options)
        self.assertEqual(options['stabilization_initial_reference'], 'proximity')
        self.assertEqual(options['stabilization_initial_reference_weight'], 1.)
        self.assertEqual(options['stabilization_ipopt_mu_target'], 1e-6)
        self.assertEqual(options['stabilization_ipopt_start'], 'xbar')
        for options, embedded in (({'synchronous_stabilization': False}, ()), ({}, ('s',))):
            validate_stabilization_options(options, embedded)
            self.assertFalse(options['synchronous_stabilization'])
            self.assertEqual(options['stabilization_initial_reference'], 'xbar')

    def test_missing_ipopt_recommends_installation(self):
        solver = Mock()
        solver.available.return_value = False
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            with self.assertRaisesRegex(RuntimeError, 'Install Ipopt.*conda install.*PATH.*strongly recommended') as caught:
                propose_reference(master_data(), (0., 1.),
                                  dict(stabilization_initial_reference='proximity'))
        self.assertIn("stabilization_initial_reference='xbar'", str(caught.exception))
        self.assertIn('stabilization_initial_reference_weight=0', str(caught.exception))
        self.assertIn('--lshaped-stabilization-initial-reference xbar', str(caught.exception))
        self.assertIn('--lshaped-stabilization-initial-reference-weight 0', str(caught.exception))

    def test_solver_process_failure_restores_master_for_fallback(self):
        data = master_data()
        model = data['descriptor'].model
        original = model.obj.expr
        solver = Mock(options={})
        solver.available.return_value = True
        solver.solve.side_effect = ApplicationError('Ipopt process failed')
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            point, info = propose_reference(data, (0., 1.),
                dict(stabilization_initial_reference='proximity'))
        self.assertIsNone(point)
        self.assertEqual(info['status'], 'solver_failed')
        self.assertIn('Ipopt process failed', info['error'])
        self.assertEqual(solver.options['OF_mu_target'], 1e-6)
        self.assertIs(model.obj.expr, original)
        self.assertTrue(all(v.value is None for v in data['cache'].variables))
        self.assertNotIn('proposed_snapshot', data)

    def test_reference_accepts_feasible_limit_but_rejects_unknown_solution(self):
        for status in (SolutionStatus.feasible, SolutionStatus.unknown):
            with self.subTest(status=status):
                data = master_data()
                model = data['descriptor'].model
                result = SolverResults()
                result.solver.termination_condition = pyo.TerminationCondition.maxTimeLimit
                result.solution.add().status = status
                solver = Mock(options={})
                solver.solve.return_value = result
                def load(*args):
                    model.x[0].set_value(.5, skip_validation=True)
                    model.x[1].set_value(.5, skip_validation=True)
                    model.aux.set_value(1.)
                    model.eta.set_value(0.)
                with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
                     patch.object(model.solutions, 'load_from', side_effect=load) as loader:
                    point, info = propose_reference(data, (0., 1.),
                        dict(stabilization_initial_reference='proximity'))
                if status == SolutionStatus.feasible:
                    self.assertEqual(point, (.5, .5))
                    self.assertEqual(info['status'], 'master_feasible')
                    loader.assert_called_once()
                else:
                    self.assertIsNone(point)
                    loader.assert_not_called()
                self.assertTrue(all(v.value is None for v in data['cache'].variables))

    def test_solver_accepted_reference_does_not_rescan_scaled_rows(self):
        data = master_data()
        model = data['descriptor'].model
        model.balance.set_value(1e9*(model.x[0]+model.x[1]) == 1e9)
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.optimal
        result.solution.add().status = SolutionStatus.optimal
        solver = Mock(options={})
        solver.solve.return_value = result
        def load(*args):
            model.x[0].set_value(.5, skip_validation=True)
            model.x[1].set_value(.5+1e-14, skip_validation=True)
            model.aux.set_value(1.)
            model.eta.set_value(0.)
            self.assertGreater(abs(pyo.value(model.balance.body)-1e9), 1e-6)
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
             patch.object(model.solutions, 'load_from', side_effect=load):
            point, info = propose_reference(data, (0., 1.),
                dict(stabilization_initial_reference='proximity'))
        self.assertEqual(info['status'], 'master_feasible')
        np.testing.assert_allclose(point, (.5, .5), atol=1e-12)

    def test_unsolved_fixed_reference_still_checks_constructed_point(self):
        data = master_data()
        model = data['descriptor'].model
        model.x.fix(0.)
        model.aux.fix(0.)
        solver = Mock(options={})
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            point, info = propose_reference(data, (0., 0.),
                dict(stabilization_initial_reference='proximity'))
        solver.solve.assert_not_called()
        self.assertIsNone(point)
        self.assertEqual(info['status'], 'infeasible_master')

    def test_proximity_uses_quadratic_objective_and_positive_barrier_target(self):
        solver = pyo.SolverFactory('ipopt')
        if not solver.available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        data = master_data()
        model = data['descriptor'].model
        # This inequality, rather than a variable bound, limits the target.
        model.limit = pyo.Constraint(expr=model.x[0] <= .8)
        data['cache'] = MasterValidationCache(data['descriptor'])
        original = model.obj.expr
        solve = solver.solve
        def check_objective(*args, **kwargs):
            self.assertEqual(model.obj.expr.polynomial_degree(), 2)
            self.assertEqual(model.x[0].value, .8)
            self.assertEqual(solver.options['OF_mu_target'], 1e-4)
            return solve(*args, **kwargs)
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
                patch.object(solver, 'solve', side_effect=check_objective):
            point, info = propose_reference(data, (.8, .2),
                dict(stabilization_initial_reference='proximity',
                     stabilization_ipopt_mu_target=1e-4))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertGreater(point[0], .77)
        self.assertLess(point[0], .799)
        self.assertAlmostEqual(sum(point), 1.)
        self.assertEqual(info['mu_target'], 1e-4)
        self.assertEqual(info['center_strength'], 0.)
        self.assertIsNone(info['bound_shift'])
        self.assertIs(model.obj.expr, original)
        self.assertTrue(all(v.value is None for v in data['cache'].variables))

    def test_proximity_barrier_target_uses_native_options_file(self):
        for configured, expected in (
                ({}, 1e-6),
                ({'stabilization_ipopt_mu_target': 1e-4}, 1e-4),
                ({'stabilization_ipopt_options': {'mu_target': 2e-4}}, 2e-4),
                ({'stabilization_ipopt_options': {'OF_mu_target': 3e-4}}, 3e-4),
                ({'stabilization_ipopt_options': {'mu_target': 2e-4, 'OF_mu_target': 3e-4}}, 3e-4)):
            with self.subTest(configured=configured):
                solver = pyo.SolverFactory('ipopt')
                def inspect_command(*args, **kwargs):
                    with TempfileManager:
                        command = solver.create_command_line('ipopt', ['reference.nl'])
                        self.assertFalse(any(arg.startswith('mu_target=') for arg in command.cmd))
                        filename = next(arg.split('=', 1)[1] for arg in command.cmd
                                        if arg.startswith('option_file_name='))
                        self.assertEqual(Path(filename).read_text(), f'mu_target {expected}\n')
                    raise ApplicationError('stop after inspecting command')
                with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
                     patch.object(solver, 'available', return_value=True), \
                     patch.object(solver, 'solve', side_effect=inspect_command):
                    _, info = propose_reference(master_data(), (0., 1.),
                        dict(stabilization_initial_reference='proximity', **configured))
                self.assertEqual(info['mu_target'], expected)

    def test_center_opens_bounds_near_xbar_and_restores_model(self):
        solver = pyo.SolverFactory('ipopt')
        if not solver.available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        data = master_data()
        model = data['descriptor'].model
        original = model.obj.expr
        # Initialization is independent of the proximity target (0, 1).
        solve = solver.solve
        def check_midpoints(*args, **kwargs):
            self.assertEqual(model.x[0].value, .5)
            self.assertEqual(model.x[1].value, .5)
            self.assertEqual(model.aux.value, 1.)
            return solve(*args, **kwargs)
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
                patch.object(solver, 'solve', side_effect=check_midpoints):
            point, info = propose_reference(data, (0., 1.),
                dict(stabilization_initial_reference='center', stabilization_ipopt_start='midpoint'))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertGreater(point[0], .05)
        self.assertLess(point[0], .15)
        self.assertAlmostEqual(sum(point), 1.)
        self.assertEqual(info['opened_bound_sides'], 2)
        self.assertEqual(info['reference_near_bound_sides'], 0)
        self.assertIs(model.obj.expr, original)
        self.assertTrue(all(v.value is None for v in data['cache'].variables))
        self.assertAlmostEqual(data['proposed_snapshot'][model.aux], 2*point[0])

    def test_xbar_start_leaves_bound_push_to_ipopt(self):
        data = master_data()
        model = data['descriptor'].model
        solver = Mock(options={})
        solver.available.return_value = True
        def inspect_start(*args, **kwargs):
            self.assertEqual(model.x[0].value, 0.)
            self.assertEqual(model.x[1].value, 1.)
            self.assertEqual(model.aux.value, 1.)
            self.assertEqual(solver.options['bound_relax_factor'], 0.)
            self.assertNotIn('bound_push', solver.options)
            raise ApplicationError('stop after checking solver input')
        solver.solve.side_effect = inspect_start
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            point, info = propose_reference(data, (0., 1.), dict(
                stabilization_initial_reference='proximity'))
        self.assertIsNone(point)
        self.assertEqual(info['initialization'], 'xbar_policy')
        self.assertTrue(all(v.value is None for v in data['cache'].variables))

    def test_center_handles_forced_bounds(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        data = master_data()
        model = data['descriptor'].model
        model.forced = pyo.Constraint(expr=model.x[0] == 0.)
        data['cache'] = MasterValidationCache(data['descriptor'])
        point, info = propose_reference(data, (0., 1.),
            dict(stabilization_initial_reference='center'))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertAlmostEqual(point[0], 0., places=6)
        self.assertEqual(info['opened_bound_sides'], 0)
        self.assertTrue(model.forced.active)

    def test_center_scaled_one_sided_and_unbounded_variables(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        model = pyo.ConcreteModel()
        model.x = pyo.Var(range(5))
        model.x[0].setlb(0.)
        model.x[0].setub(100.)
        model.x[1].setlb(2.)
        model.x[2].setub(4.)
        model.x[4].fix(7.)
        model.eta = pyo.Var(bounds=(0., None))
        model.obj = pyo.Objective(expr=model.eta, sense=pyo.maximize)
        descriptor = MasterDescriptor(model, dict(enumerate(model.x.values())),
                                      {'s': model.eta}, actual_cost=lambda: 0.)
        data = dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))
        point, info = propose_reference(data, (0., 2., 4., 3., 7.),
            dict(stabilization_initial_reference='center'))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertGreater(point[0], 5.)
        self.assertLess(point[0], 15.)
        self.assertAlmostEqual(point[1], 2.1, places=4)
        self.assertAlmostEqual(point[2], 3.9, places=4)
        self.assertAlmostEqual(point[3], 3., places=5)
        self.assertEqual(point[4], 7.)
        self.assertFalse(model.obj.is_minimizing())
        self.assertIsNone(model.x[0].value)

    def test_invalid_center_strength(self):
        for strength in (0., -1., float('inf'), float('nan'), True):
            with self.subTest(strength=strength), self.assertRaisesRegex(ValueError, 'center_strength'):
                validate_stabilization_options(dict(stabilization_center_strength=strength))

    def test_reference_budget_validation(self):
        for limit in (-1., float('inf'), float('nan'), True, '60'):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, 'reference_time_limit'):
                validate_stabilization_options(dict(stabilization_initial_reference_time_limit=limit))
        for limit in (None, 0., 2.):
            validate_stabilization_options(dict(stabilization_initial_reference_time_limit=limit))

    def test_ipopt_preserves_domains_rows_and_objective_and_keeps_auxiliaries(self):
        solver = pyo.SolverFactory('ipopt')
        if not solver.available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        data = master_data()
        model = data['descriptor'].model
        expression = model.obj.expr
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            point, info = propose_reference(data, (0., 1.),
                dict(stabilization_initial_reference='ipopt'))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertEqual(solver.options['bound_relax_factor'], 0.)
        self.assertIs(model.obj.expr, expression)
        self.assertTrue(model.balance.active and model.link.active)
        self.assertTrue(all(v.is_binary() for v in model.x.values()))
        self.assertTrue(all(v.value is None for v in data['cache'].variables))
        self.assertAlmostEqual(sum(point), 1.)
        self.assertTrue(all(0 < value < 1 for value in point))
        self.assertAlmostEqual(data['proposed_snapshot'][model.aux], 2*point[0])

    def test_nonzero_bound_relaxation_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'bound_relax_factor'):
            validate_stabilization_options(dict(stabilization_initial_reference='ipopt',
                stabilization_ipopt_options={'bound_relax_factor': 1e-8}))

    def test_generic_configuration_exposes_reference_and_weight(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('interior').parse_args([
            '--lshaped-stabilization-initial-reference', 'ipopt',
            '--lshaped-stabilization-initial-reference-weight', '0']))
        options = lshaped_runtime_options(cfg)
        self.assertEqual(options['stabilization_initial_reference'], 'ipopt')
        self.assertEqual(options['stabilization_initial_reference_weight'], 0.)
        cfg.import_argparse(cfg.create_parser('center').parse_args([
            '--lshaped-stabilization-initial-reference', 'center',
            '--lshaped-stabilization-center-strength', '.02',
            '--lshaped-stabilization-initial-reference-weight', '1']))
        options = lshaped_runtime_options(cfg)
        self.assertEqual(options['stabilization_initial_reference'], 'center')
        self.assertEqual(options['stabilization_center_strength'], .02)
        self.assertEqual(options['stabilization_initial_reference_weight'], 1.)
        cfg.import_argparse(cfg.create_parser('proximity').parse_args([
            '--lshaped-stabilization-initial-reference', 'proximity']))
        self.assertEqual(lshaped_runtime_options(cfg)['stabilization_initial_reference'], 'proximity')
        cfg.import_argparse(cfg.create_parser('budget').parse_args([
            '--lshaped-stabilization-initial-reference-time-limit', '12.5']))
        self.assertEqual(lshaped_runtime_options(cfg)['stabilization_initial_reference_time_limit'], 12.5)

    def test_complete_snapshot_seeds_fractional_reference_and_retained_weight(self):
        data = master_data()
        model = data['descriptor'].model
        data['snapshot'] = pyo.ComponentMap(((model.x[0], .5), (model.x[1], .5),
                                           (model.aux, 1.), (model.eta, 3.)))
        context = MasterBuildContext(('s',), ('x', 'y'), {'s': 0.}, (), True, 0.)
        options = dict(root_solver='highs', synchronous_stabilization=True,
            stabilization_initial_reference='ipopt', stabilization_initial_reference_weight=.2,
            stabilization_adaptive_alpha=False, stabilization_alpha=.2)
        owner = LShapedMasterModel(('s',), context, 'interior-test', options=options,
            mpicomm=MPI.COMM_SELF, startup_reference_data=data, startup_anchor=((.5, .5), (3.,)))
        owner.initialize_master()
        stabilization = SynchronousStabilizer(owner)
        stabilization.initialize()
        self.assertEqual(stabilization.stats['startup_anchor_status'], 'accepted')
        self.assertIsNone(stabilization.anchor_objective)
        # A later moving reference lies at an extreme point. The fixed seed
        # still contributes, including its matching auxiliary/recourse values.
        values = pyo.ComponentMap(((model.x[0], 0.), (model.x[1], 1.),
                                  (model.aux, 0.), (model.eta, 4.)))
        stabilization.reference = np.array([values[v] for v in stabilization.variables])
        for v in stabilization.variables:
            v.set_value(values[v], skip_validation=True)
        self.assertTrue(stabilization.apply(MasterOutcome('optimal', 0., True)))
        self.assertAlmostEqual(model.x[0].value, .08)
        self.assertAlmostEqual(model.aux.value, .16)
        self.assertTrue(owner.validation_cache.feasible(1e-6, check_integrality=False))

    def test_retained_reference_survives_incomplete_incumbent_snapshot(self):
        from mpisppy.utils.lshaped.protocol import MasterCandidate
        data = master_data()
        model = data['descriptor'].model
        data['snapshot'] = pyo.ComponentMap(((model.x[0], .5), (model.x[1], .5),
                                           (model.aux, 1.), (model.eta, 3.)))
        context = MasterBuildContext(('s',), ('x', 'y'), {'s': 0.}, (), True, 0.)
        owner = LShapedMasterModel(('s',), context, 'fixed-reference', options=dict(
            root_solver='highs', synchronous_stabilization=True,
            stabilization_reference='incumbent', stabilization_initial_reference='proximity',
            stabilization_initial_reference_weight=1., stabilization_alpha=.2,
            stabilization_adaptive_alpha=False), mpicomm=MPI.COMM_SELF,
            startup_reference_data=data, startup_anchor=((.5, .5), (3.,)))
        owner.initialize_master()
        stabilization = SynchronousStabilizer(owner)
        stabilization.initialize()
        # External incumbent supplies no auxiliary value; the retained seed
        # remains sufficient for an entirely fixed reference.
        stabilization.accept_reference(MasterCandidate(1, (0., 1.), (4.,), master_cost=0.))
        self.assertIsNone(stabilization.reference)
        for var, value in ((model.x[0], 0.), (model.x[1], 1.), (model.aux, 0.), (model.eta, 4.)):
            var.set_value(value, skip_validation=True)
        self.assertTrue(stabilization.apply(MasterOutcome('optimal', 0., True)))
        self.assertAlmostEqual(model.x[0].value, .4)
        self.assertAlmostEqual(model.aux.value, .8)
        self.assertTrue(owner.validation_cache.feasible(1e-6, check_integrality=False))


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'requires three ranks')
class TestInteriorReferenceMPI(unittest.TestCase):
    def test_first_proposal_overlaps_xbar_evaluation(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
        evaluate = StandardL1CutGenerator.evaluate_recourse
        world = MPI.COMM_WORLD
        for neighborhood in (False, True):
            with self.subTest(neighborhood=neighborhood):
                main_rank = 1 if neighborhood else 2
                comm = world.Split(0 if world.rank <= main_rank else MPI.UNDEFINED, world.rank)
                evaluations = []
                def overlap():
                    request = comm.Ibarrier()
                    deadline = time.monotonic() + 10.
                    while not request.Test():
                        self.assertLess(time.monotonic(), deadline,
                                        'Ipopt proposal did not overlap xbar evaluation')
                        time.sleep(.001)
                def propose(*args, **kwargs):
                    overlap()
                    return propose_reference(*args, **kwargs)
                def recourse(oracle, index, candidate_id, values, **kwargs):
                    if candidate_id == 0:
                        if not evaluations:
                            overlap()
                        evaluations.append(kwargs.get('generate_cut', True))
                    return evaluate(oracle, index, candidate_id, values, **kwargs)
                try:
                    with patch('mpisppy.utils.lshaped.interior.propose_reference',
                               side_effect=propose) as proposal, \
                            patch.object(StandardL1CutGenerator, 'evaluate_recourse', recourse):
                        result = solve_lshaped(('a', 'b'), scenario, dict(
                            root_solver='highs', sp_solver='highs', neighborhood_master=neighborhood,
                            cut_group_max_count=1, max_iter=40, abs_gap=1e-6, rel_gap=0.))
                    self.assertEqual(result.termination, 'optimal')
                    self.assertAlmostEqual(result.inner_bound, 8.75)
                    if world.rank == main_rank:
                        self.assertEqual(proposal.call_count, 1)
                        self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'accepted')
                    elif world.rank < main_rank:
                        # Both xbar cuts and centered-point certification remain.
                        self.assertIn(True, evaluations)
                        self.assertIn(False, evaluations)
                        self.assertEqual(evaluations, sorted(evaluations, reverse=True))
                finally:
                    if comm != MPI.COMM_NULL:
                        comm.Free()

    def test_default_fixed_proximity_reference(self):
        self._check_fixed_reference(None)

    def test_center_with_fixed_reference(self):
        self._check_fixed_reference('center')

    def test_proximity_with_fixed_reference(self):
        self._check_fixed_reference('proximity')

    def _check_fixed_reference(self, method):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        options = dict(
            root_solver='highs', sp_solver='highs', neighborhood_master=True,
            cut_group_max_count=1, max_iter=40, abs_gap=1e-6, rel_gap=0.)
        if method is not None:
            options.update(stabilization_initial_reference=method,
                           stabilization_initial_reference_weight=1.)
        result = solve_lshaped(('a', 'b'), scenario, options)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 1:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'accepted')
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(result.local_diagnostics['interior_reference']['method'], method or 'proximity')
            if method is None:
                self.assertEqual(result.local_diagnostics['interior_reference']['mu_target'], 1e-6)
                self.assertEqual(result.local_diagnostics['interior_reference']['initialization'], 'xbar_policy')
            self.assertEqual(stats['initial_reference_weight'], 1.)

    def test_retained_xbar_with_grouping_and_heuristic_without_ipopt(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   side_effect=AssertionError('unexpected Ipopt solve')):
            result = solve_lshaped(('a', 'b'), scenario, dict(
                root_solver='highs', sp_solver='highs', neighborhood_master=True,
                cut_group_max_count=1, stabilization_initial_reference='xbar',
                stabilization_initial_reference_weight=.1,
                max_iter=40, abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 1:
            self.assertNotIn('interior_reference', result.local_diagnostics)
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'accepted')
            self.assertEqual(stats['initial_reference_weight'], .1)

    def test_full_startup_with_grouping_and_heuristic(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        result = solve_lshaped(('a', 'b'), scenario, dict(
            root_solver='highs', sp_solver='highs', neighborhood_master=True,
            cut_group_max_count=1, stabilization_initial_reference='ipopt',
            max_iter=40, abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 1:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'accepted')
            self.assertEqual(result.local_diagnostics['synchronous_stabilization']['startup_anchor_status'], 'accepted')

    def test_repeated_infeasible_proposal_falls_back_to_xbar(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        def incomplete(name):
            model = scenario(name)
            if name == 'a':
                model.y.setub(0.)
            return model
        def propose(data, xbar, options, remaining):
            data['proposed_snapshot'] = pyo.ComponentMap(
                (v, 0.) for v in data['cache'].variables)
            return (0.,), dict(status='master_feasible', seconds=0.)
        with patch('mpisppy.utils.lshaped.interior.propose_reference', propose):
            result = solve_lshaped(('a', 'b'), incomplete, dict(
                root_solver='highs', sp_solver='highs',
                stabilization_initial_reference='ipopt', max_iter=40,
                abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 2:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'no_progress')
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'accepted')
            self.assertNotIn('initial_reference_weight', stats)

    def test_incomplete_recourse_with_grouped_and_heuristic_masters(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        from mpisppy.opt.lshaped import solve_lshaped
        result = solve_lshaped(('a', 'b'), incomplete_scenario, dict(
            root_solver='highs', sp_solver='highs', neighborhood_master=True,
            cut_group_max_count=1, max_iter=40, abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        if MPI.COMM_WORLD.rank == 1:
            diagnostics = result.local_diagnostics['interior_reference']
            self.assertEqual(diagnostics['status'], 'accepted')
            self.assertGreaterEqual(diagnostics['rounds'], 2)
            self.assertGreaterEqual(diagnostics['feasibility_cuts'], 1)


def incomplete_scenario(name):
    from mpisppy.tests.test_lshaped_startup import scenario
    model = scenario(name)
    model.row.set_value(model.x + model.y >= (2.5 if name == 'a' else 1.5))
    if name == 'a':
        model.y.setub(0.)
    return model


class TestReferenceFeasibilitySearch(unittest.TestCase):
    def setUp(self):
        self.prepare()

    def prepare(self, solver='highs', creator=incomplete_scenario):
        from mpisppy.utils.lshaped.prepare import (
            scenario_metadata,
            split_recourse,
        )
        from mpisppy.utils.lshaped.startup import initialize
        self.context = MasterBuildContext(('a', 'b'), ('ROOT:0',), {'a': None, 'b': None}, (), True, 0.)
        cache = {name: creator(name) for name in ('a', 'b')}
        metadata = {name: scenario_metadata(model, 2) for name, model in cache.items()}
        self.state, self.bootstrap = initialize(MPI.COMM_SELF, cache, metadata, self.context,
            dict(sp_solver=solver, sp_solver_options={'threads': 1} if 'xpress' in solver else {},
                 synchronous_stabilization=True), split_recourse)
        self.options = dict(stabilization_initial_reference='proximity')
        self.hooks = []

    def builder(self, context):
        owner = LShapedMasterModel(('a', 'b'), context, 'reference-search',
            scenario_creator=incomplete_scenario, options={'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        descriptor = owner.prepare()
        return dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))

    def search(self, remaining=lambda: None):
        oracle, handles, models, pools = self.state
        return initialize_reference(MPI.COMM_SELF, oracle, models, pools, self.context,
            (1.75,), self.options, self.builder, self.hooks.append, remaining)

    def test_certifies_after_adding_feasibility_cut_without_model_churn(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        cuts, info = self.search()
        self.assertEqual(info['status'], 'accepted')
        self.assertEqual(info['rounds'], 2)
        self.assertEqual(info['recourse_evaluations'], 4)
        self.assertEqual(self.hooks, ['pre_solve_loop', 'post_solve_loop']*2)
        self.assertTrue(cuts)
        oracle = self.state[0]
        point, costs = oracle.startup_lp_anchor
        self.assertGreaterEqual(point[0], 2.5)
        self.assertIsNotNone(costs)
        data = oracle.startup_reference_data
        self.assertIn('snapshot', data)
        self.assertFalse(hasattr(data['descriptor'].model, '_lshaped_reference_cuts'))
        self.assertNotIn('reference_cuts', data)
        self.assertNotIn('proposed_snapshot', data)
        for cut in cuts:
            self.assertFalse(cut.eta_coefficients)
            self.assertLessEqual(cut.violation({'ROOT:0': 2.5}, {}), 1e-7)
            self.assertGreater(cut.violation({'ROOT:0': 1.75}, {}), 1e-7)

    def test_zero_or_expired_global_budget_skips_ipopt(self):
        for local_limit, global_limit in ((0., None), (60., 0.)):
            self.options['stabilization_initial_reference_time_limit'] = local_limit
            with patch('mpisppy.utils.lshaped.interior.propose_reference',
                       side_effect=AssertionError('must not solve')):
                cuts, info = self.search(lambda: global_limit)
            self.assertEqual(info['status'], 'time_limit')
            self.assertEqual(info['rounds'], 0)
            self.assertEqual(cuts, ())

    def test_xpress_persistent_feasibility_search_and_budget_restore(self):
        if (not pyo.SolverFactory('xpress_persistent').available(exception_flag=False)
                or not pyo.SolverFactory('ipopt').available(exception_flag=False)):
            self.skipTest('Xpress persistent and Ipopt required')
        self.prepare('xpress_persistent')
        self.options['stabilization_initial_reference_time_limit'] = 60.
        cuts, info = self.search()
        self.assertEqual(info['status'], 'accepted')
        self.assertTrue(cuts)
        oracle = self.state[0]
        solver = oracle.subproblem_data[0].solver
        self.assertEqual(solver.options['maxtime'], 0)
        self.assertIsInstance(solver.options['maxtime'], int)
        with reference_solve_budget(oracle, 0, .05):
            self.assertEqual(solver.options['maxtime'], -1)
        # Ordinary work uses the restored native option on its next solve.
        oracle.evaluate_recourse(0, 1, (3.,))
        self.assertEqual(solver._solver_model.controls.maxtime, 0)

    def test_necessarily_tight_recourse_face_needs_no_positive_margin(self):
        if not pyo.SolverFactory('ipopt').available(exception_flag=False):
            self.skipTest('Ipopt unavailable')
        def face(name):
            model = incomplete_scenario(name)
            if name == 'b':
                model.y.setub(0.)
                model.row.set_value(model.x - model.y <= 2.5)
            return model
        self.prepare(creator=face)
        cuts, info = self.search()
        self.assertEqual(info['status'], 'accepted')
        self.assertGreaterEqual(info['rounds'], 3)
        self.assertAlmostEqual(self.state[0].startup_lp_anchor[0][0], 2.5, places=6)
        self.assertTrue(any(cut.coefficients[0] > 0 for cut in cuts))
        self.assertTrue(any(cut.coefficients[0] < 0 for cut in cuts))

    def test_timeout_retains_completed_cuts_but_not_partial_reference(self):
        now = [0.]
        oracle = self.state[0]
        evaluate = oracle.evaluate_feasibility
        def expire_after_cut(*args, **kwargs):
            result = evaluate(*args, **kwargs)
            now[0] = 2.
            return result
        def proposal(data, xbar, options, remaining):
            self.assertEqual(remaining, 1.)
            return (1.75,), dict(status='master_feasible')
        self.options['stabilization_initial_reference_time_limit'] = 1.
        with patch('mpisppy.utils.lshaped.interior.time.monotonic', side_effect=lambda: now[0]), \
                patch('mpisppy.utils.lshaped.interior.propose_reference', side_effect=proposal), \
                patch.object(oracle, 'evaluate_feasibility', side_effect=expire_after_cut):
            cuts, info = self.search()
        self.assertEqual(info['status'], 'time_limit')
        self.assertEqual(info['recourse_evaluations'], 1)
        self.assertTrue(cuts)
        self.assertNotIn('snapshot', oracle.startup_reference_data)
        self.assertIsNone(oracle.startup_lp_anchor[1])

    def test_early_proposal_budget_includes_overlap_and_cleans_snapshot(self):
        oracle, _, models, pools = self.state
        data = self.builder(self.context)
        data['proposed_snapshot'] = pyo.ComponentMap()
        self.options['stabilization_initial_reference_time_limit'] = 1.
        with patch('mpisppy.utils.lshaped.interior.time.monotonic', return_value=2.), \
                patch('mpisppy.utils.lshaped.interior.propose_reference',
                      side_effect=AssertionError('proposal repeated')), \
                patch.object(oracle, 'evaluate_recourse', side_effect=AssertionError('expired evaluation')):
            cuts, info = initialize_reference(MPI.COMM_SELF, oracle, models, pools, self.context,
                (1.75,), self.options, lambda context: data, self.hooks.append, lambda: None,
                initial_proposal=((2.5,), dict(status='master_feasible', seconds=.5)), started=0.)
        self.assertEqual(info['status'], 'time_limit')
        self.assertEqual(info['elapsed_seconds'], 2.)
        self.assertEqual(info['seconds'], .5)
        self.assertEqual(info['rounds'], 1)
        self.assertEqual(cuts, ())
        self.assertNotIn('proposed_snapshot', data)
        self.assertNotIn('snapshot', data)
        self.assertFalse(hasattr(data['descriptor'].model, '_lshaped_reference_cuts'))

    def test_solver_budget_restored_and_explicit_tighter_limit_respected(self):
        oracle = self.state[0]
        solver = oracle.subproblem_data[0].solver
        solver.options['time_limit'] = .5
        with reference_solve_budget(oracle, 0, 2.):
            self.assertEqual(solver.options['time_limit'], .5)
        self.assertEqual(solver.options['time_limit'], .5)
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with reference_solve_budget(oracle, 0, .1):
                self.assertEqual(solver.options['time_limit'], .1)
                raise RuntimeError('test')
        self.assertEqual(solver.options['time_limit'], .5)

    def test_interrupted_certification_retains_cuts_and_falls_back(self):
        from mpisppy.utils.lshaped.data import EvaluationStatus, ScenarioEvaluation
        oracle = self.state[0]
        evaluate = oracle.evaluate_recourse
        def interrupt_second(index, *args, **kwargs):
            if index == 1:
                return ScenarioEvaluation('b', 0, EvaluationStatus.INTERRUPTED, 'maxTimeLimit')
            return evaluate(index, *args, **kwargs)
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   return_value=((1.75,), dict(status='master_feasible'))), \
                patch.object(oracle, 'evaluate_recourse', side_effect=interrupt_second):
            cuts, info = self.search()
        self.assertEqual(info['status'], 'interrupted')
        self.assertTrue(cuts)
        self.assertNotIn('snapshot', oracle.startup_reference_data)

    def test_complete_recourse_assertion_still_errors(self):
        oracle = self.state[0]
        oracle.complete_recourse = True
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   return_value=((1.75,), dict(status='master_feasible'))):
            with self.assertRaisesRegex(Exception, 'complete_recourse=True'):
                self.search()
        self.assertNotIn('snapshot', oracle.startup_reference_data)
