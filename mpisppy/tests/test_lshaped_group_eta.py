"""Master group coordinates remain distinct from scenario recourse ownership."""
import unittest
from dataclasses import replace

import pyomo.environ as pyo

from mpisppy.tests.test_lshaped_stage0 import NAMES, accounting_scenario
from mpisppy.utils.lshaped.master import (
    InferredMasterBuilder,
    MasterBuildContext,
    MasterDescriptor,
)


def context():
    return MasterBuildContext(NAMES, ('ROOT:0',), {'low': 1., 'mid': None, 'high': 2.},
        (), True, 0., aggregation_groups=(('tails', ('low', 'high')), ('middle', ('mid',))),
        first_stage_coefficients=(2.,))


class TestGroupEtaCoordinates(unittest.TestCase):
    def test_group_bounds_require_every_constituent_bound(self):
        ctx = context()
        self.assertEqual(ctx.eta_ids, ('tails', 'middle'))
        self.assertEqual(ctx.eta_groups, ctx.aggregation_groups)
        self.assertEqual(ctx.master_eta_lower_bounds, {'tails': 3., 'middle': None})
        self.assertEqual(ctx.eta_lower_bounds, {'low': 1., 'mid': None, 'high': 2.})
        missing = replace(ctx, eta_lower_bounds={'low': None, 'mid': 4., 'high': 2.})
        self.assertEqual(missing.master_eta_lower_bounds, {'tails': None, 'middle': 4.})

    def test_multicut_and_all_embedded_preserve_scenario_ownership(self):
        ctx = replace(context(), aggregation_groups=(), embedded_scenarios=('mid',))
        self.assertEqual(ctx.eta_ids, ('low', 'high'))
        self.assertEqual(ctx.eta_groups, (('low', ('low',)), ('high', ('high',))))
        self.assertEqual(ctx.master_eta_lower_bounds, {'low': 1., 'high': 2.})
        embedded = replace(ctx, embedded_scenarios=NAMES)
        self.assertEqual(embedded.eta_ids, ())
        self.assertEqual(embedded.eta_groups, ())
        self.assertEqual(embedded.master_eta_lower_bounds, {})

    def test_group_name_can_equal_an_unrelated_scenario_name(self):
        ctx = replace(context(), aggregation_groups=(('low', ('mid', 'high')), ('other', ('low',))))
        self.assertEqual(ctx.eta_ids, ('low', 'other'))
        self.assertEqual(ctx.aggregate_recourse_costs({'low': 2., 'mid': 3., 'high': 5.}), (8., 2.))

    def test_inferred_master_has_only_one_eta_variable_per_group(self):
        ctx = context()
        descriptor = InferredMasterBuilder(accounting_scenario, {}, ctx).build()
        self.assertEqual(tuple(descriptor.eta_variables), ctx.eta_ids)
        self.assertEqual(len(descriptor.model.eta), 2)
        self.assertEqual(len(tuple(descriptor.model.component_data_objects(pyo.Var))), 3)
        self.assertEqual(descriptor.eta_variables['tails'].lb, 3.)
        self.assertIsNone(descriptor.eta_variables['middle'].lb)
        descriptor.validate_cost(ctx)

    def test_explicit_master_uses_group_eta_cost_contract(self):
        ctx = context()
        model = pyo.ConcreteModel()
        model.x = pyo.Var(ctx.variable_ids, initialize=4.)
        model.eta = pyo.Var(ctx.eta_ids, initialize=5.,
                           bounds=lambda m, g: (ctx.master_eta_lower_bounds[g], None))
        cost = ctx.first_stage_cost_expression(dict(model.x.items()))
        model.obj = pyo.Objective(expr=cost + sum(model.eta.values()))
        descriptor = MasterDescriptor(model, dict(model.x.items()), dict(model.eta.items()),
                                      actual_cost=lambda: pyo.value(cost)).validate_cost(ctx)
        descriptor.eta_variables['tails'].set_value(5.)
        descriptor.eta_variables['middle'].set_value(4.)
        self.assertEqual(pyo.value(model.obj), 17.)
        self.assertEqual(descriptor.actual_cost(), 8.)



if __name__ == '__main__':
    unittest.main()
