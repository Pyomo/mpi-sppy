"""CVaR bounds must span both recourse and embedded scenario owners."""
import unittest

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.tests.test_cvar import (
    TINY_CVAR,
    TINY_MAX_CVAR,
    tiny_max_scenario_creator,
    tiny_scenario_creator,
)
from mpisppy.utils import cvar, sputils

NAMES = ('s0', 's1', 's2', 's3')


def scenario(name, maximizing=False, unbounded_cost=False, **cvar_options):
    creator = tiny_max_scenario_creator if maximizing else tiny_scenario_creator
    model = creator(name)
    if unbounded_cost and name == 's3':
        # Its actual cost stays constant, but expression bounds alone cannot
        # bound this tail. A finite subset must not reintroduce that VaR bound.
        model.extra = pyo.Var(bounds=(None, 0) if maximizing else (0, None))
        model.extra_row = pyo.Constraint(expr=model.extra == 0)
        objective = sputils.find_active_objective(model)
        objective.set_value(objective.expr + model.extra)
    cvar.add_cvar(model, cvar_weight=1., cvar_alpha=.6, cvar_mean_weight=0.,
                  **cvar_options)
    return model


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'needs exactly three ranks')
class TestLShapedCVaR(unittest.TestCase):
    def compare(self, embedded, expected_bounds, **kwargs):
        result = solve_lshaped(NAMES, scenario,
            dict(root_solver='highs', sp_solver='highs', synchronous_stabilization=False,
                 lp_max_iter=0, max_iter=30, abs_gap=1e-7, rel_gap=0.),
            scenario_creator_kwargs=kwargs, root_scenarios=embedded)
        ef = sputils.create_EF(NAMES, scenario, scenario_creator_kwargs=kwargs)
        ef_result = pyo.SolverFactory('highs').solve(ef)
        self.assertTrue(pyo.check_optimal_termination(ef_result))
        expected = pyo.value(ef.EF_Obj)
        self.assertAlmostEqual(expected, TINY_MAX_CVAR if kwargs.get('maximizing') else TINY_CVAR)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, expected)
        self.assertAlmostEqual(result.outer_bound, expected)
        self.assertAlmostEqual(result.first_stage[1], 20. if kwargs.get('maximizing') else 30.)
        owner = result.wheel.spcomm.opt
        self.assertEqual(owner.context.first_stage_bounds[1], expected_bounds)
        if not result.wheel.on_hub():
            # The inferred master must get exactly the same global VaR box.
            self.assertEqual(owner.descriptor.first_stage_variables['ROOT:1'].bounds,
                             expected_bounds)

    def test_automatic_bounds_across_embedding_and_empty_ranks(self):
        for maximizing in (False, True):
            for embedded in ((), ('s0',), NAMES[:3], NAMES):
                with self.subTest(maximizing=maximizing, embedded=embedded):
                    self.compare(embedded, (10., 40.), maximizing=maximizing)

    def test_explicit_bounds_and_disabled_automatic_bounds(self):
        for options, expected in ((dict(eta_lb=5., eta_ub=45.), (5., 45.)),
                                  (dict(eta_lb=5.), (5., 40.)),
                                  (dict(auto_eta_bound=False), (None, None))):
            with self.subTest(options=options):
                self.compare(('s0',), expected, **options)

    def test_globally_unbounded_tail_stays_unbounded_on_subset_owners(self):
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                self.compare(('s0',), (None, 40.) if maximizing else (10., None),
                             maximizing=maximizing, unbounded_cost=True)


if __name__ == '__main__':
    unittest.main()
