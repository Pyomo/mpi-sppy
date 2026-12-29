"""QP startup margins, economic proposals, cut banking and certification."""

import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolverResults

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import MasterOutcome, MasterValidationCache
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.utils.lshaped.interior import (
    propose_reference,
)
from mpisppy.utils.lshaped.master import MasterBuildContext, MasterDescriptor
from mpisppy.utils.lshaped.stabilization import (
    SynchronousStabilizer,
    validate_stabilization_options,
)
from mpisppy.utils.sputils import translate_solver_options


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
    def test_persistent_phase_transition_avoids_individual_native_edits(self):
        for name in ('xpress_persistent', 'gurobi_persistent', 'cplex_persistent'):
            for refresh in (False, True):
                solver = pyo.SolverFactory(name)
                if not solver.available(exception_flag=False):
                    continue
                with self.subTest(solver=name, refresh=refresh), ExitStack() as stack:
                    data = master_data()
                    model = data['descriptor'].model
                    near = pyo.ComponentMap(((model.x[0], 0.), (model.x[1], 1.),
                                             (model.aux, 0.), (model.eta, 3.)))
                    expression = model.obj.expr
                    stack.enter_context(patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory',
                                              return_value=solver))
                    rebuild = stack.enter_context(patch.object(solver, 'set_instance',
                                                               wraps=solver.set_instance))
                    # Legacy persistent plugins can do quadratic work deleting
                    # rows/columns individually. Re-export the scratch model.
                    for method in ('add_constraint', 'remove_constraint', 'remove_var'):
                        stack.enter_context(patch.object(solver, method,
                            side_effect=AssertionError('individual native edit: '+method)))
                    point, info = propose_reference(data, (0., 1.), dict(
                        root_solver=name, root_solver_options={'threads': 1},
                        stabilization_target_distance=.1, feasibility_tolerance=1e-7),
                        proximity=near if refresh else None)
                    self.assertEqual(info['status'], 'master_feasible')
                    self.assertEqual(rebuild.call_count, 2)
                    for key, value in translate_solver_options({'threads': 1}, name).items():
                        self.assertEqual(solver.options[key], value)
                    self.assertAlmostEqual(point[0], .1, places=5)
                    self.assertAlmostEqual(point[1], .9, places=5)
                    self.assertAlmostEqual(data['proposed_snapshot'][model.aux], .2, places=5)
                    self.assertIs(model.obj.expr, expression)
                    self.assertTrue(model.x[0].is_binary())
                    self.assertIsNone(model.x[0].value)
                    self.assertFalse(hasattr(model, '_lshaped_margin_search'))

    def test_persistent_rebuild_failure_restores_original_master(self):
        solver = pyo.SolverFactory('xpress_persistent')
        if not solver.available(exception_flag=False):
            self.skipTest('requires xpress_persistent')
        data = master_data()
        model = data['descriptor'].model
        before = pyo.ComponentMap(((model.x[0], 0.), (model.x[1], 1.),
                                   (model.aux, 0.), (model.eta, 3.)))
        for variable, value in before.items():
            variable.set_value(value)
        expression = model.obj.expr
        rows = tuple(model.component_data_objects(pyo.Constraint))

        def setup(instance, plugin, label):
            if not hasattr(instance._lshaped_margin_search, 'shortfall'):
                raise RuntimeError('second export failed')
            plugin.set_instance(instance)

        with patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver), \
             patch('mpisppy.utils.lshaped.interior.set_instance_retry', side_effect=setup):
            with self.assertRaisesRegex(RuntimeError, 'second export failed'):
                propose_reference(data, (0., 1.), dict(root_solver='xpress_persistent',
                    root_solver_options={'threads': 1}), proximity=before)
        self.assertIs(model.obj.expr, expression)
        self.assertEqual(tuple(model.component_data_objects(pyo.Constraint)), rows)
        self.assertEqual(tuple(model.component_data_objects(pyo.Var)), tuple(before))
        self.assertEqual([v.value for v in before], list(before.values()))
        self.assertTrue(model.x[0].is_binary())
        self.assertTrue(model.x[1].is_binary())
        self.assertFalse(hasattr(model, '_lshaped_margin_search'))
        self.assertNotIn('proposed_snapshot', data)

    def test_defaults_and_disabled_stabilization(self):
        options = {}
        validate_stabilization_options(options)
        self.assertEqual(options['stabilization_initial_reference'], 'qp')
        self.assertEqual(options['stabilization_target_distance'], 1e-5)
        self.assertEqual(options['stabilization_initial_reference_weight'], 0.)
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

    def test_nonadjustable_rows_remain_constraints_without_margin_penalties(self):
        for fixed_variable in (False, True):
            for feasible in (True, False):
                with self.subTest(fixed_variable=fixed_variable, feasible=feasible):
                    data = master_data()
                    model = data['descriptor'].model
                    if fixed_variable:
                        model.fixed_value = pyo.Var(initialize=0.)
                        model.fixed_value.fix()
                        expression = model.fixed_value >= (0. if feasible else 1.)
                    else:
                        expression = pyo.Constraint.Feasible if feasible else pyo.Constraint.Infeasible
                    model.nonadjustable = pyo.Constraint(expr=expression)
                    data['cache'] = MasterValidationCache(data['descriptor'])
                    point, info = propose_reference(data, (.5, .5), dict(
                        root_solver='highs', stabilization_target_distance=.1))
                    if feasible:
                        self.assertEqual(info['status'], 'master_feasible')
                        self.assertAlmostEqual(point[0], .1, places=5)
                        self.assertAlmostEqual(point[1], .9, places=5)
                        self.assertEqual(info['margin_sides'], 6)
                        self.assertAlmostEqual(info['margin_shortfall_objective'], 0.)
                    else:
                        self.assertIsNone(point)
                        self.assertNotIn('proposed_snapshot', data)
                    self.assertTrue(model.nonadjustable.active)
                    self.assertFalse(hasattr(model, '_lshaped_margin_search'))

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

    def test_highs_auxiliary_method_default_respects_explicit_solver_options(self):
        for controls, expected in (({}, 'ipm'), ({'solver': 'choose'}, 'choose')):
            with self.subTest(controls=controls):
                solver = pyo.SolverFactory('highs')
                data = master_data()
                model = data['descriptor'].model
                near = pyo.ComponentMap(((model.x[0], .5), (model.x[1], .5),
                                         (model.aux, 1.), (model.eta, 3.)))
                with patch.object(solver, 'version', return_value=(1, 15, 1)), \
                     patch('mpisppy.utils.lshaped.interior.pyo.SolverFactory', return_value=solver):
                    propose_reference(data, (.5, .5), dict(root_solver='highs',
                        stabilization_target_distance=.1, root_solver_options=controls), proximity=near)
                self.assertEqual(solver.options['solver'], expected)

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
            '--lshaped-stabilization-initial-reference-economic-lp',
            '--lshaped-stabilization-target-distance', '.02',
            '--lshaped-stabilization-initial-reference-time-limit', '12.5']))
        options = lshaped_runtime_options(cfg)
        self.assertEqual(options['stabilization_initial_reference'], 'qp')
        self.assertTrue(options['stabilization_initial_reference_economic_lp'])
        self.assertEqual(options['stabilization_target_distance'], .02)
        self.assertEqual(options['stabilization_initial_reference_time_limit'], 12.5)
        for value in (1, 'true', None):
            with self.subTest(economic_lp=value), self.assertRaisesRegex(ValueError, 'economic_lp must be boolean'):
                validate_stabilization_options({'stabilization_initial_reference_economic_lp': value})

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
