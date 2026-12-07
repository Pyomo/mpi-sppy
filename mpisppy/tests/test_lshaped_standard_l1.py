###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
import unittest

import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

import mpisppy.utils.sputils as sputils
from mpisppy import MPI
from mpisppy.opt.lshaped_legacy import LShapedMethod
from mpisppy.tests.examples import farmer
from mpisppy.tests.utils import get_solver
from mpisppy.utils.lshaped.cuts import (
    StandardL1CutGenerator,
    _StandardL1SubproblemData,
    solver_dual_sign_convention,
)
from mpisppy.utils.lshaped.data import EvaluationStatus

solver_available, solver_name, _, _ = get_solver()
standard_l1_solver_available = (
    solver_available
    and solver_name in solver_dual_sign_convention
)
ipopt_available = pyo.SolverFactory("ipopt").available(exception_flag=False)


class TestStandardL1CutGenerator(unittest.TestCase):
    def test_l1_transform_does_not_add_objective_row(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var()
        m.y = pyo.Var()
        m.obj = pyo.Objective(expr=1000 * m.y)
        m.eq = pyo.Constraint(expr=m.y == m.x + 1)

        gen = StandardL1CutGenerator()
        gen._build_l1_model(m)

        self.assertTrue(m.obj.active)
        self.assertFalse(m._mpisppy_l1_obj.active)
        # One equality keeps its row and gains two correction links. The
        # objective is not converted into an additional eta/violation row.
        self.assertEqual(len(m._mpisppy_l1_cons), 2)

    def test_validate_accepts_quadratic_objective(self):
        m = pyo.ConcreteModel()
        m.y = pyo.Var()
        m.obj = pyo.Objective(expr=m.y * m.y)
        m.con = pyo.Constraint(expr=m.y >= 0)

        gen = StandardL1CutGenerator()
        gen._validate_continuous_subproblem(m)

    def test_validate_accepts_nonlinear_constraint(self):
        m = pyo.ConcreteModel()
        m.y = pyo.Var()
        m.obj = pyo.Objective(expr=m.y)
        m.con = pyo.Constraint(expr=pyo.exp(m.y) <= 2)

        gen = StandardL1CutGenerator()
        gen._validate_continuous_subproblem(m)

    def test_validate_rejects_discrete_variables(self):
        m = pyo.ConcreteModel()
        m.y = pyo.Var(within=pyo.Binary)
        m.obj = pyo.Objective(expr=m.y)

        gen = StandardL1CutGenerator()
        with self.assertRaisesRegex(ValueError, "continuous subproblem variables"):
            gen._validate_continuous_subproblem(m)

    def test_validate_rejects_sos_constraints(self):
        m = pyo.ConcreteModel()
        m.I = pyo.RangeSet(2)
        m.y = pyo.Var(m.I, bounds=(0, 1))
        m.obj = pyo.Objective(expr=sum(m.y[i] for i in m.I))
        m.sos = pyo.SOSConstraint(var=m.y, sos=1)

        gen = StandardL1CutGenerator()
        with self.assertRaisesRegex(ValueError, "does not support SOS"):
            gen._validate_continuous_subproblem(m)

    def test_l1_feasibility_problem_keeps_hard_fixing_rows_outside_relaxation(self):
        root = pyo.ConcreteModel()
        root.x = pyo.Var(initialize=0.0)

        subproblem = pyo.ConcreteModel()
        subproblem.x = pyo.Var()
        subproblem.y = pyo.Var()
        subproblem.obj = pyo.Objective(expr=subproblem.y)
        subproblem.con = pyo.Constraint(expr=subproblem.y >= subproblem.x + 1.0)

        gen = StandardL1CutGenerator()
        gen.root_vars = [root.x]
        gen.subproblem_data = [
            _StandardL1SubproblemData(
                subproblem=subproblem,
                complicating_vars_map=pyo.ComponentMap([(root.x, subproblem.x)]),
                solver=None,
                solver_name="glpk",
                solver_options={},
                global_index=0,
                scenario_name="s",
            )
        ]

        gen._initialize_fixing_constraints(subproblem, gen.subproblem_data[0].complicating_vars_map)
        original_row = subproblem._mpisppy_lshaped_fix_cons[0]
        l1_model, cmap, solver = gen._get_l1_feasibility_problem(0, "glpk")
        again_model, again_cmap, again_solver = gen._get_l1_feasibility_problem(0, "glpk")

        self.assertIs(l1_model, subproblem)
        self.assertIs(l1_model._mpisppy_lshaped_fix_cons[0], original_row)
        self.assertIs(l1_model, again_model)
        self.assertIs(cmap, again_cmap)
        self.assertIs(solver, again_solver)
        self.assertEqual(len(l1_model._mpisppy_lshaped_fix_cons), 1)
        self.assertFalse(l1_model._mpisppy_lshaped_fix_rhs[0].fixed)
        self.assertEqual(len(l1_model._mpisppy_l1_cons), 1)

    def test_l1_transform_preserves_domain_implied_recourse_bounds(self):
        m = pyo.ConcreteModel()
        m.y = pyo.Var(domain=pyo.NonNegativeReals)
        m.u = pyo.Var(domain=pyo.UnitInterval)
        m.obj = pyo.Objective(expr=m.y + m.u)
        m.con = pyo.Constraint(expr=m.y + m.u >= 1)

        gen = StandardL1CutGenerator()
        gen._build_l1_model(m)
        self.assertEqual(m.y.bounds, (0, None))
        self.assertEqual(m.u.bounds, (0, 1))
        self.assertIs(m.y.domain, pyo.NonNegativeReals)
        self.assertIs(m.u.domain, pyo.UnitInterval)
        self.assertFalse(hasattr(m, '_mpisppy_lshaped_bound_cons'))
        self.assertEqual(len(m._mpisppy_l1_cons), 1)
        self.assertTrue(m.con.active)

    def test_unknown_lshaped_cut_generator_option_errors(self):
        names = farmer.scenario_names_creator(3)
        options = {
            "root_solver": solver_name,
            "sp_solver": solver_name,
            "sp_solver_options": {},
            "valid_eta_lb": dict.fromkeys(names, -1e6),
            "lshaped_cut_generator": "not_a_generator",
        }
        ls = LShapedMethod(
            options,
            names,
            farmer.scenario_creator,
            scenario_creator_kwargs={"num_scens": 3},
        )

        with self.assertRaisesRegex(ValueError, "Unknown lshaped_cut_generator"):
            ls.lshaped_algorithm()

    def test_ambiguous_recourse_status_with_zero_l1_violation_errors(self):
        root = pyo.ConcreteModel()
        root.x = pyo.Var(initialize=0.0)
        root.eta = pyo.Var(initialize=0.0)
        subproblem = pyo.ConcreteModel()
        subproblem.x = pyo.Var()
        subproblem.obj = pyo.Objective(expr=0.0)

        from pyomo.opt import SolverResults
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.infeasibleOrUnbounded

        gen = StandardL1CutGenerator()
        gen.set_input([root.x], comm=MPI.COMM_SELF)
        gen.set_scenarios(('s',))
        gen.subproblem_data = [
            _StandardL1SubproblemData(
                subproblem=subproblem,
                complicating_vars_map=pyo.ComponentMap([(root.x, subproblem.x)]),
                solver=object(),
                solver_name="cbc",
                solver_options={},
                global_index=0,
                scenario_name="s",
            )
        ]
        gen._solve_model = lambda *args: result
        gen._solve_l1_feasibility = lambda *args: {
            "constant": 0.0,
            "coefficients": [0.0],
            "infeasible": True,
        }

        with self.assertRaisesRegex(RuntimeError, "may be unbounded"):
            gen.evaluate_scenario(0, 1, [root.x.value])

    @unittest.skipUnless(ipopt_available, "ipopt is not available")
    def test_quadratic_recourse_solve_with_ipopt(self):
        root = pyo.ConcreteModel()
        root.x = pyo.Var(initialize=1.0)
        root.eta = pyo.Var(initialize=-0.1)

        subproblem = pyo.ConcreteModel()
        subproblem.x = pyo.Var(initialize=1.0)
        subproblem.y = pyo.Var(initialize=1.0)
        subproblem.obj = pyo.Objective(expr=(subproblem.y - subproblem.x) ** 2)
        subproblem.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

        gen = StandardL1CutGenerator()
        gen.set_input([root.x], comm=MPI.COMM_SELF)
        gen.set_scenarios(('s',))
        gen.subproblem_data = [
            _StandardL1SubproblemData(
                subproblem=subproblem,
                complicating_vars_map=pyo.ComponentMap([(root.x, subproblem.x)]),
                solver=pyo.SolverFactory("ipopt"),
                solver_name="ipopt",
                solver_options={},
                global_index=0,
                scenario_name="s",
            )
        ]

        result = gen.evaluate_scenario(0, 1, [root.x.value])

        self.assertEqual(result.status, EvaluationStatus.OPTIMAL)
        self.assertAlmostEqual(result.objective, 0.0, places=6)
        self.assertIsNotNone(result.cut)
        self.assertGreater(result.cut.violation({'ROOT:0': root.x.value},
                                               {'s': root.eta.value}), gen.tol)


class TestStandardL1LShapedSolve(unittest.TestCase):
    @unittest.skipUnless(MPI.COMM_WORLD.size == 3, "requires three ranks")
    @unittest.skipUnless(standard_l1_solver_available, "requires a supported LP solver")
    def test_embedded_farmer_scenario_on_multiple_ranks(self):
        # Issue #551: skip the embedded middle scenario without confusing
        # local subproblem indices with global scenario indices.
        names = farmer.scenario_names_creator(3)
        options = {
            "root_solver": solver_name,
            "sp_solver": solver_name,
            "sp_solver_options": {"threads": 1},
            "root_solver_options": {"threads": 1},
            "root_scenarios": [names[1]],
            "max_iter": 50,
            "verbose": False,
        }
        ls = LShapedMethod(options, names, farmer.scenario_creator,
                          scenario_creator_kwargs={"num_scens": 3})
        ls.lshaped_algorithm()
        self.assertAlmostEqual(ls._LShaped_bound, -108390.0, delta=5.0)

    @unittest.skipUnless(
        standard_l1_solver_available,
        f"{solver_name} solver is not available or is not supported by standard_l1",
    )
    def test_farmer_lshaped_standard_l1(self):
        names = farmer.scenario_names_creator(3)
        options = {
            "root_solver": solver_name,
            "sp_solver": solver_name,
            "sp_solver_options": {},
            "valid_eta_lb": dict.fromkeys(names, -1e6),
            "max_iter": 20,
            "verbose": False,
        }
        ls = LShapedMethod(
            options,
            names,
            farmer.scenario_creator,
            farmer.scenario_denouement,
            scenario_creator_kwargs={"num_scens": 3},
        )

        ls.lshaped_algorithm()

        self.assertAlmostEqual(ls._LShaped_bound, -108390.0, delta=5.0)

    @unittest.skipUnless(
        standard_l1_solver_available,
        f"{solver_name} solver is not available or is not supported by standard_l1",
    )
    def test_infeasible_recourse_generates_l1_feasibility_cuts(self):
        names = ["low", "high"]
        demand = {"low": 5.0, "high": 7.0}

        def scenario_creator(scenario_name):
            model = pyo.ConcreteModel(name=scenario_name)
            model.capacity = pyo.Var(bounds=(0.0, 10.0))
            model.emergency_supply = pyo.Var(bounds=(0.0, 1.0))
            model.meet_demand = pyo.Constraint(
                expr=(
                    model.capacity + model.emergency_supply
                    >= demand[scenario_name]
                )
            )
            model.total_cost = pyo.Objective(
                expr=model.capacity + 0.1 * model.emergency_supply
            )
            model._mpisppy_probability = 1.0 / len(names)
            sputils.attach_root_node(model, model.capacity, [model.capacity])
            return model

        options = {
            "root_solver": solver_name,
            "sp_solver": solver_name,
            "sp_solver_options": {},
            "valid_eta_lb": dict.fromkeys(names, 0.0),
            "lshaped_cut_generator": "standard_l1",
            "max_iter": 10,
            "verbose": False,
        }
        ls = LShapedMethod(
            options,
            names,
            scenario_creator,
        )

        ls.lshaped_algorithm()

        capacity = ls.root.capacity
        cuts = list(ls.root._standard_l1_cuts.values())
        eta_ids = {id(eta) for eta in ls.root.eta.values()}
        feasibility_cuts = [
            cut for cut in cuts
            if eta_ids.isdisjoint(id(var) for var in identify_variables(cut.body))
        ]

        # The initial master picks capacity=0.  Each scenario rejects it with
        # an eta-free feasibility cut (capacity >= 4 and capacity >= 6).
        self.assertEqual(len(feasibility_cuts), 2)
        final_capacity = pyo.value(capacity)
        capacity.set_value(0.0)
        for cut in feasibility_cuts:
            self.assertGreater(pyo.value(cut.body - cut.upper), 1e-7)

        # Both cuts accept the converged solution, where the high-demand
        # scenario is binding.  One subsequent optimality cut prices its
        # emergency-supply recourse.
        capacity.set_value(final_capacity)
        for cut in feasibility_cuts:
            self.assertLessEqual(pyo.value(cut.body - cut.upper), 1e-7)
        self.assertEqual(len(cuts), 3)
        self.assertAlmostEqual(final_capacity, 6.0, places=6)
        self.assertAlmostEqual(ls._LShaped_bound, 6.05, places=6)


if __name__ == "__main__":
    unittest.main()
