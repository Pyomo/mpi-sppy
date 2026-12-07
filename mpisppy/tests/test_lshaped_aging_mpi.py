"""Actual row retirement under overlapped and grouped three-rank solves."""

import unittest

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.utils.sputils import attach_root_node, create_EF


def scenario(name):
    model = pyo.ConcreteModel()
    model.x = pyo.Var([0, 1], bounds=(-5, 5))
    model.y = pyo.Var(bounds=(0, None))
    center = (-1., 1.) if name == 'a' else (2., -2.)
    model.rows = pyo.ConstraintList()
    for a in range(-5, 6):
        for b in range(-5, 6):
            model.rows.add(model.y >= 2*a*(model.x[0]-center[0])
                           + 2*b*(model.x[1]-center[1])-a*a-b*b)
    stage = .1*model.x[0]+.3*model.x[1]
    # Unequal recourse costs keep the wait-and-see average away from the
    # stochastic optimum, leaving enough rounds to exercise row retirement.
    model.obj = pyo.Objective(expr=stage+(1. if name == 'a' else 3.)*model.y)
    model._mpisppy_probability = .5
    attach_root_node(model, stage, [model.x])
    return model


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'requires three MPI ranks')
class TestAgingMPI(unittest.TestCase):
    def test_retirement_with_tiny_controls_matches_extensive_form(self):
        ef = create_EF(('a', 'b'), scenario)
        pyo.SolverFactory('highs').solve(ef)
        expected = pyo.value(ef.EF_Obj)
        for mode, age in (('multicut', 1), ('single', 1), ('multicut', 0)):
            with self.subTest(mode=mode, age=age):
                result = solve_lshaped(('a', 'b'), scenario,
                    dict(root_solver='highs', sp_solver='highs', max_iter=100,
                         cut_age_limit=age, max_cuts_per_scenario=2, cut_aggregation=mode,
                         # Exercise actual retirement and overlapped evaluation,
                         # independently of the evolving default reference policy.
                         synchronous_stabilization=True, stabilization_reference='incumbent',
                         stabilization_initial_reference='xbar',
                         stabilization_initial_reference_weight=0., stabilization_adaptive_alpha=False,
                         abs_gap=1e-7, rel_gap=0., payload_words=15, control_payload_words=4))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, expected)
                self.assertAlmostEqual(result.outer_bound, expected)
                if MPI.COMM_WORLD.rank != 2:
                    stats = result.local_diagnostics['cut_aging']
                    if age:
                        self.assertGreater(stats['retired'], 0)
                        self.assertGreater(stats['acknowledged_updates'], 0)
                    else:
                        self.assertEqual(stats['retired'], 0)
                        self.assertEqual(stats['acknowledged_updates'], 0)
                elif mode == 'multicut':
                    self.assertGreater(result.local_diagnostics['master_point_evaluations'], 0)


if __name__ == '__main__':
    unittest.main()
