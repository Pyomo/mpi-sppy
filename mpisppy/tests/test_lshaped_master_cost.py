"""Explicit-master objective accounting without scenario-model traversals."""
import unittest
from dataclasses import replace

import pyomo.environ as pyo

from mpisppy.utils import sputils
from mpisppy.utils.lshaped.master import (
    InferredMasterBuilder,
    MasterBuildContext,
    MasterDescriptor,
    MasterModel,
    finalize_master,
)


def zero_probability_scenario(name, maximizing=False):
    model = pyo.ConcreteModel(name=name)
    model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 6))
    model.y = pyo.Var(bounds=(0, 1))
    demand = {'zero_low': 2, 'zero_high': 4, 'positive': 1}[name]
    model.demand = pyo.Constraint(expr=model.x + model.y >= demand)
    sign = -1 if maximizing else 1
    constant = 7 if name == 'positive' else 100
    model.cost = pyo.Objective(expr=constant + sign*(model.x + 10*model.y),
                               sense=pyo.maximize if maximizing else pyo.minimize)
    model._mpisppy_probability = 1. if name == 'positive' else 0.
    sputils.attach_root_node(model, sign*model.x, [model.x])
    return model


class TestZeroProbabilityEmbedding(unittest.TestCase):
    def test_zero_weight_bundle_retains_cost_and_feasibility(self):
        names = ('zero_low', 'zero_high', 'positive')
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                # No first_stage_coefficients also exercises legacy callers.
                context = MasterBuildContext(names, ('ROOT:0',), {'positive': 0.},
                                             names[:2], not maximizing, 0.)
                descriptor = InferredMasterBuilder(zero_probability_scenario,
                    {'maximizing': maximizing}, context).build()
                result = pyo.SolverFactory('highs').solve(descriptor.model)
                self.assertEqual(result.solver.termination_condition, pyo.TerminationCondition.optimal)
                self.assertAlmostEqual(descriptor.first_stage_variables['ROOT:0'].value, 3.)
                self.assertAlmostEqual(descriptor.actual_cost(), 3.)
                self.assertEqual(descriptor.model._mpisppy_probability, 0.)
                for name in names[:2]:
                    model = descriptor.model.component(name)
                    self.assertEqual(model._mpisppy_probability, 0.)
                    self.assertGreaterEqual(pyo.value(model.demand.body), pyo.value(model.demand.lower))
                    model.y.set_value(1.)
                self.assertAlmostEqual(descriptor.actual_cost(), 3.)


class TestMasterFinalization(unittest.TestCase):
    def test_grouping_bounds_and_original_objective_sense(self):
        for minimizing in (False, True):
            with self.subTest(minimizing=minimizing):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 5), initialize=2.)
                model.aux = pyo.Var(initialize=4.)
                model.link = pyo.Constraint(expr=model.aux == 2*model.x)
                model.obj = pyo.Objective(expr=3*model.x+model.aux,
                    sense=pyo.minimize if minimizing else pyo.maximize)
                application = MasterModel(model, {'ROOT:0': model.x})
                ctx = MasterBuildContext(('a', 'b', 'c'), ('ROOT:0',),
                    {'a': -3., 'b': 1., 'c': None}, (), minimizing, 0.,
                    aggregation_groups=(('ab', ('a', 'b')), ('c', ('c',))),
                    first_stage_bounds=((1., 4.),))
                descriptor = finalize_master(application, ctx)
                self.assertEqual(tuple(descriptor.eta_variables), ('ab', 'c'))
                self.assertEqual(model.eta['ab'].bounds, (-2., None))
                self.assertEqual(model.eta['c'].bounds, (None, None))
                self.assertEqual(model.x.bounds, (1., 4.))
                self.assertTrue(model.x.is_integer())
                self.assertEqual(model.obj.sense, pyo.minimize)
                model.eta['ab'].set_value(5.)
                model.eta['c'].set_value(6.)
                expected_cost = 10. if minimizing else -10.
                self.assertEqual(descriptor.actual_cost(), expected_cost)
                self.assertEqual(pyo.value(model.obj), expected_cost+11.)
                model.eta['ab'].set_value(20.)
                self.assertEqual(descriptor.actual_cost(), expected_cost)

    def test_application_eta_name_is_preserved(self):
        model = pyo.ConcreteModel()
        model.eta = pyo.Var(initialize=2.)
        model.obj = pyo.Objective(expr=model.eta)
        ctx = MasterBuildContext(('a',), ('ROOT:0',), {'a': 0.}, (), True, 0.)
        descriptor = finalize_master(MasterModel(model, {'ROOT:0': model.eta}), ctx)
        self.assertIs(descriptor.first_stage_variables['ROOT:0'], model.eta)
        self.assertIsNot(descriptor.eta_variables['a'], model.eta)
        self.assertEqual(descriptor.actual_cost(), 2.)

    def test_complete_descriptor_is_not_a_callback_result(self):
        ctx = MasterBuildContext((), (), {}, (), True, 0.)
        with self.assertRaisesRegex(TypeError, 'must return a MasterModel'):
            finalize_master(MasterDescriptor(pyo.ConcreteModel(), {}, {}), ctx)


class TestMasterCostContract(unittest.TestCase):
    def context(self, minimizing=True, constant=0.):
        return MasterBuildContext(('low', 'high'), ('retire', 'connect'),
            {'low': 0., 'high': 0.}, (), minimizing, constant,
            first_stage_coefficients=(-80., 7.))

    def descriptor(self, context):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(context.variable_ids, initialize=0.)
        model.eta = pyo.Var(context.scenario_names, initialize=0.)
        variables = dict(model.x.items())
        sign = 1 if context.is_minimizing else -1
        model.cost = pyo.Expression(expr=context.first_stage_cost_expression(variables)
                                    + sign*context.objective_constant)
        model.obj = pyo.Objective(expr=model.cost + sum(model.eta.values()))
        return MasterDescriptor(model, variables, dict(model.eta.items()),
            is_minimizing=context.is_minimizing, actual_cost=lambda: pyo.value(model.cost))

    def test_original_coefficients_normalize_sense_without_probabilities(self):
        for minimizing in (False, True):
            with self.subTest(minimizing=minimizing):
                ctx = self.context(minimizing, constant=3.)
                d = self.descriptor(ctx).validate_cost(ctx)
                d.model.x['retire'].set_value(1.)
                d.model.x['connect'].set_value(2.)
                expected = -63. if minimizing else 63.
                self.assertEqual(d.actual_cost(), expected)
                self.assertEqual(pyo.value(d.model.obj), expected)

    def test_retirement_connection_constant_and_eta_mismatches(self):
        ctx = self.context()
        for error, expression in (
                ('retire', lambda m: 20*m.x['retire'] + 7*m.x['connect'] + sum(m.eta.values())),
                ('connect', lambda m: -80*m.x['retire'] + sum(m.eta.values())),
                ('constant mismatch', lambda m: m.cost + 100 + sum(m.eta.values())),
                ('eta', lambda m: m.cost + .25*m.eta['low'] + .75*m.eta['high'])):
            with self.subTest(error=error):
                d = self.descriptor(ctx)
                d.model.obj.set_value(expression(d.model))
                with self.assertRaisesRegex(ValueError, error):
                    d.validate_cost(ctx)

    def test_fixed_coordinates_remain_symbolic_and_are_restored_on_error(self):
        ctx = self.context()
        d = self.descriptor(ctx)
        d.model.x['retire'].fix(1.)
        d.model.eta['low'].fix(2.)
        d.validate_cost(ctx)
        d.model.obj.set_value(d.model.obj.expr + d.model.x['retire'])
        with self.assertRaisesRegex(ValueError, 'retire'):
            d.validate_cost(ctx)
        self.assertTrue(d.model.x['retire'].fixed)
        self.assertTrue(d.model.eta['low'].fixed)
        self.assertEqual(d.model.x['retire'].value, 1.)
        self.assertEqual(d.model.eta['low'].value, 2.)

    def test_optional_validation_rejects_unsupported_contracts(self):
        ctx = self.context()
        d = self.descriptor(ctx)
        d.model.aux = pyo.Var(initialize=0.)
        d.model.obj.set_value(d.model.cost + d.model.aux + sum(d.model.eta.values()))
        d.validate(ctx)  # Existing structural validation remains permissive.
        with self.assertRaisesRegex(ValueError, 'auxiliary cost reformulations'):
            d.validate_cost(ctx)
        d.model.obj.set_value(d.model.cost**2 + sum(d.model.eta.values()))
        with self.assertRaisesRegex(ValueError, 'affine'):
            d.validate_cost(ctx)
        absent = replace(ctx, first_stage_coefficients=None)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            absent.first_stage_cost_expression(d.first_stage_variables)
        with self.assertRaisesRegex(ValueError, 'unavailable'):
            d.validate_cost(absent)

    def test_helper_uses_ids_and_excludes_master_owned_constant(self):
        ctx = self.context(constant=9.)
        d = self.descriptor(ctx)
        d.model.x['retire'].set_value(1.)
        reverse = dict(reversed(tuple(d.first_stage_variables.items())))
        self.assertEqual(pyo.value(ctx.first_stage_cost_expression(reverse)), -80.)
        with self.assertRaisesRegex(ValueError, 'variable_ids'):
            ctx.first_stage_cost_expression({'retire': d.model.x['retire']})

    def test_zero_coefficients_do_not_require_unused_variable_values(self):
        ctx = replace(self.context(), first_stage_coefficients=(0., 7.))
        d = self.descriptor(ctx)
        d.model.x['retire'].set_value(None)
        d.model.x['connect'].set_value(2.)
        self.assertEqual(d.actual_cost(), 14.)


if __name__ == '__main__':
    unittest.main()
