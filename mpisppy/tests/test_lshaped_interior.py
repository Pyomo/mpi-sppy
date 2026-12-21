"""QP startup margins, economic proposals, cut banking and certification."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverResults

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
        self.assertEqual(options['stabilization_initial_reference'], 'qp')
        self.assertEqual(options['stabilization_target_distance'], 1e-3)
        self.assertEqual(options['stabilization_initial_reference_weight'], 1.)
        for options, embedded in (({'synchronous_stabilization': False}, ()), ({}, ('s',))):
            validate_stabilization_options(options, embedded)
            self.assertEqual(options['stabilization_initial_reference'], 'none')
        for bad in (-1., float('inf'), float('nan'), True):
            with self.subTest(distance=bad), self.assertRaisesRegex(ValueError, 'target_distance'):
                validate_stabilization_options({'stabilization_target_distance': bad})
        for mode in ('ipopt', 'proximity', 'center'):
            with self.assertRaisesRegex(ValueError, 'replaced'):
                validate_stabilization_options({'stabilization_initial_reference': mode})
        with self.assertRaisesRegex(ValueError, 'Removed'):
            validate_stabilization_options({'stabilization_ipopt_mu_target': 1e-6})

    def test_margin_qp_then_economic_lp_preserves_model(self):
        for name in ('highs', 'xpress_persistent', 'gurobi_persistent', 'cplex_persistent'):
            if not pyo.SolverFactory(name).available(exception_flag=False):
                continue
            with self.subTest(solver=name):
                data = master_data()
                model = data['descriptor'].model
                expression = model.obj.expr
                variables = tuple(model.component_data_objects(pyo.Var))
                rows = tuple(model.component_data_objects(pyo.Constraint))
                values = tuple(v.value for v in variables)
                domains = tuple(v.domain for v in variables)
                point, info = propose_reference(data, (.5, .5), dict(
                    root_solver=name, root_solver_options={'threads': 1} if name.startswith('xpress') else {},
                    stabilization_target_distance=.1, feasibility_tolerance=1e-7))
                self.assertEqual(info['status'], 'master_feasible')
                # Economic objective prefers the smallest x[0], not xbar=.5.
                self.assertAlmostEqual(point[0], .1, places=5)
                self.assertAlmostEqual(point[1], .9, places=5)
                self.assertAlmostEqual(data['proposed_snapshot'][model.aux], .2, places=5)
                # Eta's zero lower bound is not artificially tightened.
                self.assertAlmostEqual(data['proposed_snapshot'][model.eta], 0.)
                self.assertIs(model.obj.expr, expression)
                self.assertEqual(tuple(model.component_data_objects(pyo.Constraint)), rows)
                self.assertEqual(tuple(model.component_data_objects(pyo.Var)), variables)
                self.assertEqual(tuple(v.value for v in variables), values)
                self.assertEqual(tuple(v.domain for v in variables), domains)

    def test_absolute_inequality_margins_and_forced_face(self):
        data = master_data()
        model = data['descriptor'].model
        model.extra = pyo.Constraint(expr=2*model.x[0] >= .4)
        point, info = propose_reference(data, (.5, .5), dict(
            root_solver='highs', stabilization_target_distance=.1))
        self.assertEqual(info['status'], 'master_feasible')
        # Absolute row slack of .1 gives x[0]=.25, not .3.
        self.assertAlmostEqual(point[0], .25, places=5)
        self.assertFalse(hasattr(model, '_lshaped_margin_search'))
        model.extra.deactivate()
        model.forced = pyo.Constraint(expr=model.x[0] == 0.)
        point, info = propose_reference(data, (.5, .5), dict(root_solver='highs'))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertAlmostEqual(point[0], 0.)
        self.assertGreater(info['margin_shortfall_objective'], 0.)

    def test_maximizing_economic_objective_and_cleanup_on_error(self):
        data = master_data()
        model = data['descriptor'].model
        model.obj.sense = pyo.maximize
        model.obj.set_value(model.x[0]-model.eta)
        point, info = propose_reference(data, (.5, .5), dict(
            root_solver='highs', stabilization_target_distance=.1))
        self.assertEqual(info['status'], 'master_feasible')
        self.assertAlmostEqual(point[0], .9, places=5)
        self.assertEqual(model.obj.sense, pyo.maximize)
        expression = model.obj.expr
        solver = pyo.SolverFactory('highs')
        with patch.object(solver, 'solve', side_effect=RuntimeError('backend error')), \
                patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            with self.assertRaisesRegex(RuntimeError, 'margin QP failed'):
                propose_reference(data, (.5, .5), dict(root_solver='highs'))
        self.assertIs(model.obj.expr, expression)
        self.assertEqual(model.obj.sense, pyo.maximize)
        self.assertTrue(model.x[0].is_binary())
        self.assertFalse(hasattr(model, '_lshaped_margin_search'))

    def test_qp_capability_failure_has_no_fallback(self):
        solver = Mock()
        solver.available.return_value = True
        solver.has_capability.return_value = False
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver) as factory:
            with self.assertRaisesRegex(RuntimeError, 'continuous convex QP support'):
                propose_reference(master_data(), (0., 1.), dict(root_solver='application_solver'))
        factory.assert_called_once_with('application_solver')
        solver.solve.assert_not_called()

    def test_nonoptimal_margin_solve_is_not_a_reference(self):
        solver = pyo.SolverFactory('highs')
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.maxTimeLimit
        with patch.object(solver, 'solve', return_value=result), \
                patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
            data = master_data()
            point, info = propose_reference(data, (0., 1.), dict(root_solver='highs'))
        self.assertIsNone(point)
        self.assertNotIn('proposed_snapshot', data)
        self.assertFalse(hasattr(data['descriptor'].model, '_lshaped_margin_search'))

    def test_reference_budget_validation_and_skip(self):
        for limit in (-1., float('nan'), float('inf'), True):
            with self.assertRaisesRegex(ValueError, 'time_limit'):
                validate_stabilization_options({'stabilization_initial_reference_time_limit': limit})
        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', side_effect=AssertionError('expired')):
            point, info = propose_reference(master_data(), (0., 1.), {'root_solver': 'highs'}, 0.)
        self.assertIsNone(point)
        self.assertEqual(info['status'], 'time_limit')

    def test_generic_configuration_exposes_distance_and_modes(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('reference').parse_args([
            '--lshaped-stabilization-initial-reference', 'qp',
            '--lshaped-stabilization-target-distance', '.02',
            '--lshaped-stabilization-initial-reference-time-limit', '12.5']))
        options = lshaped_runtime_options(cfg)
        self.assertEqual(options['stabilization_initial_reference'], 'qp')
        self.assertEqual(options['stabilization_target_distance'], .02)
        self.assertEqual(options['stabilization_initial_reference_time_limit'], 12.5)

    def test_complete_snapshot_seeds_fractional_reference_and_retained_weight(self):
        data = master_data()
        model = data['descriptor'].model
        data['snapshot'] = pyo.ComponentMap(((model.x[0], .5), (model.x[1], .5),
                                           (model.aux, 1.), (model.eta, 3.)))
        context = MasterBuildContext(('s',), ('x', 'y'), {'s': 0.}, (), True, 0.)
        options = dict(root_solver='highs', synchronous_stabilization=True,
            stabilization_initial_reference='qp', stabilization_initial_reference_weight=.2,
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
            stabilization_reference='incumbent', stabilization_initial_reference='qp',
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


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three ranks')
class TestInteriorReferenceMPI(unittest.TestCase):
    def test_bootstrap_with_groups_and_neighborhood(self):
        from mpisppy.opt.lshaped import solve_lshaped
        result = solve_lshaped(('a', 'b'), incomplete_scenario, dict(
            root_solver='highs', sp_solver='highs', neighborhood_master=True,
            cut_group_max_count=1, max_iter=40, abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertLessEqual(result.outer_bound, 8.75+1e-6)
        if MPI.COMM_WORLD.rank == 1:
            info = result.local_diagnostics['interior_reference']
            self.assertEqual(info['status'], 'accepted')
            self.assertGreaterEqual(info['rounds'], 2)
            self.assertGreaterEqual(info['feasibility_cuts'], 1)
            self.assertGreater(info['optimality_cuts'], 0)
            # The fractional reference seeds stabilization, while the reported
            # incumbent above is the integer optimum.
            self.assertGreater(result.local_diagnostics['synchronous_stabilization']['anchor_updates'], 0)

    def test_disabled_reference_does_not_call_qp(self):
        from mpisppy.opt.lshaped import solve_lshaped
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   side_effect=AssertionError('QP must be skipped')):
            result = solve_lshaped(('a', 'b'), incomplete_scenario, dict(
                root_solver='highs', sp_solver='highs', neighborhood_master=True,
                stabilization_initial_reference='none', max_iter=40,
                abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)

    def test_explicit_xbar_certification(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        with patch('mpisppy.utils.lshaped.interior.propose_reference',
                   side_effect=AssertionError('xbar must not use QP')):
            result = solve_lshaped(('a', 'b'), scenario, dict(
                root_solver='highs', sp_solver='highs', neighborhood_master=True,
                stabilization_initial_reference='xbar', max_iter=40,
                abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        if MPI.COMM_WORLD.rank == 1:
            self.assertEqual(result.local_diagnostics['interior_reference']['status'], 'accepted')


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
        self.options = dict(stabilization_initial_reference='qp', root_solver='highs')
        self.hooks = []

    def builder(self, context):
        owner = LShapedMasterModel(('a', 'b'), context, 'reference-search',
            scenario_creator=incomplete_scenario, options={'root_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        descriptor = owner.prepare()
        return dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))

    def search(self, remaining=lambda: None):
        oracle, handles, models, pools = self.state
        return initialize_reference(MPI.COMM_SELF, oracle, models, pools, self.context,
            (1.75,), self.options, self.builder, self.hooks.append, remaining, initial_cuts=self.bootstrap)

    def test_restricted_reference_keeps_wait_and_see_bound(self):
        from mpisppy.utils.lshaped.prepare import scenario_metadata, split_recourse
        from mpisppy.utils.lshaped.startup import initialize
        models = {name: incomplete_scenario(name) for name in ('a', 'b')}
        metadata = {name: scenario_metadata(model, 2) for name, model in models.items()}
        options = dict(self.options, sp_solver='highs', synchronous_stabilization=True)
        state, cuts = initialize(MPI.COMM_SELF, models, metadata, self.context,
            options, split_recourse, master_builder=self.builder)
        oracle = state[0]
        self.assertEqual(options['_interior_reference']['status'], 'accepted')
        # Wait-and-see is .25*(2+2.5) + .75*(7+1.5) = 7.5.
        self.assertAlmostEqual(options['startup_outer_bound'], 7.5)
        point, etas = oracle.startup_lp_anchor
        # The continuous optimum is 8.25 at x=2.5. Margin restrictions
        # deliberately raise the reference objective above that optimum.
        self.assertGreater(point[0] + sum(etas), 8.25 + 1e-4)
        self.assertFalse(float(point[0]).is_integer())
        self.assertTrue(any(not cut.eta_coefficients for cut in cuts))

    def test_certifies_after_adding_feasibility_cut_without_model_churn(self):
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
        self.assertTrue(any(cut.eta_coefficients for cut in cuts))
        for cut in (c for c in cuts if not c.eta_coefficients):
            self.assertLessEqual(cut.violation({'ROOT:0': 2.5}, {}), 1e-7)
            self.assertGreater(cut.violation({'ROOT:0': 1.75}, {}), 1e-7)

    def test_successful_reference_banks_new_optimality_cuts(self):
        from mpisppy.tests.test_lshaped_startup import scenario
        self.prepare(creator=scenario)
        cuts, info = self.search()
        self.assertEqual(info['status'], 'accepted')
        self.assertEqual(info['rounds'], 1)
        bootstrap_ids = {cut.cut_id for cut in self.bootstrap}
        final_optimality = [cut for cut in cuts if cut.eta_coefficients
                           and cut.cut_id not in bootstrap_ids]
        self.assertTrue(final_optimality, 'successful reference cuts must be delivered')
        point, costs = self.state[0].startup_lp_anchor
        for cut in final_optimality:
            self.assertAlmostEqual(cut.violation({'ROOT:0': point[0]},
                dict(zip(('a', 'b'), costs))), 0.)

    def test_zero_or_expired_global_budget_skips_qp(self):
        for local_limit, global_limit in ((0., None), (60., 0.)):
            self.options['stabilization_initial_reference_time_limit'] = local_limit
            with patch('mpisppy.utils.lshaped.interior.propose_reference',
                       side_effect=AssertionError('must not solve')):
                cuts, info = self.search(lambda: global_limit)
            self.assertEqual(info['status'], 'time_limit')
            self.assertEqual(info['rounds'], 0)
            self.assertEqual(cuts, ())

    def test_xpress_persistent_feasibility_search_and_budget_restore(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress persistent required')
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
        self.assertTrue(any(cut.coefficients[0] > 0 for cut in cuts if not cut.eta_coefficients))
        self.assertTrue(any(cut.coefficients[0] < 0 for cut in cuts if not cut.eta_coefficients))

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
        self.assertTrue(any(not cut.eta_coefficients for cut in cuts))
        self.assertNotIn('snapshot', oracle.startup_reference_data)
        self.assertIsNone(oracle.startup_lp_anchor[1])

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
