###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Run with mpiexec -np 3 python -m mpi4py -m pytest -q this_file."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.extensions.extension import Extension
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.tests.test_lshaped_mpi import (
    NAMES,
    explicit_embedded_master,
    scenario,
)
from mpisppy.tests.test_lshaped_startup import scenario as fractional_scenario
from mpisppy.utils.lshaped.incumbent import IncumbentProposal
from mpisppy.utils.lshaped.master import MasterModel
from mpisppy.utils.sputils import attach_root_node, write_nonant_tree_csv


def objective_scenario(name, constant=False):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 3))
    model.y = pyo.Var(domain=pyo.NonNegativeReals)
    model.row = pyo.Constraint(expr=model.x + model.y >= 1)
    model.obj = pyo.Objective(expr=5 if constant else model.x + model.y)
    model._mpisppy_probability = 1.
    attach_root_node(model, 5 if constant else model.x, [model.x])
    return model


def constant_explicit_master():
    model = objective_scenario('only', constant=True)
    return MasterModel(model, {'ROOT:0': model.x},
        embedded_scenarios=('only',),
        scenario_solution_variables={'only': {'x': model.x, 'y': model.y}})


def quadratic_explicit_master():
    # An equivalent QP representation of the original linear problem.
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 3))
    model.z = pyo.Var(bounds=(0, 3))
    model.link = pyo.Constraint(expr=model.z == model.x)
    cost = model.x + (model.x - model.z)**2
    model.obj = pyo.Objective(expr=cost)
    return MasterModel(model, {'ROOT:0': model.x})


def fixed_policy_scenario(name, maximizing=False):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 1), initialize=0.)
    model.x.fix()
    model.y = pyo.Var(bounds=(-1000, 1000))
    model.link = pyo.Constraint(expr=model.y == -1e9*model.x)
    model.obj = pyo.Objective(expr=-model.y if maximizing else model.y,
                              sense=pyo.maximize if maximizing else pyo.minimize)
    model._mpisppy_probability = .5
    attach_root_node(model, 0., [model.x])
    return model


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'needs exactly three ranks')
class TestImportedIncumbents(unittest.TestCase):
    def options(self, **kwargs):
        options = dict(root_solver='highs', sp_solver='highs', max_iter=30,
                       abs_gap=1e-6, rel_gap=0., lp_max_iter=2)
        options.update(kwargs)
        return options

    def imported(self, value, suffix='.csv', **kwargs):
        # Only the master reads the file: it need not exist on scenario ranks.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(MPI.COMM_WORLD.bcast(str(Path(directory)/('policy'+suffix)), root=2))
            if MPI.COMM_WORLD.Get_rank() == 2:
                if suffix == '.npy':
                    np.save(path, np.array([value]))
                else:
                    write_nonant_tree_csv(path, {'ROOT': [('x', value)]})
            return solve_lshaped(NAMES, scenario,
                self.options(initial_solution_file=str(path), **kwargs.pop('options', {})), **kwargs)

    def test_file_evaluation_min_max_without_fixed_policy_bound_leak(self):
        for maximizing in (False, True):
            for suffix in ('.csv', '.npy'):
                with self.subTest(maximizing=maximizing, suffix=suffix):
                    result = self.imported(3., suffix, scenario_creator_kwargs={'maximizing': maximizing})
                    initial, final = (-7., -2.5) if maximizing else (17., 12.5)
                    self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
                    self.assertAlmostEqual(result.incumbent_evaluations[0]['objective'], initial)
                    self.assertEqual(result.termination, 'optimal')
                    self.assertAlmostEqual(result.inner_bound, final)
                    self.assertAlmostEqual(result.outer_bound, final)
                    self.assertEqual(result.first_stage, (0.,))
                    self.assertGreaterEqual(result.anchor_version, 2)

    def test_invalid_domain_and_infeasible_recourse_are_rejected(self):
        for value in (.5, 4.):
            with self.subTest(value=value):
                result = self.imported(value)
                self.assertEqual(result.incumbent_evaluations[0]['status'], 'original_domain_or_fix')
                self.assertAlmostEqual(result.inner_bound, 12.5)
        result = self.imported(0., scenario_creator_kwargs={'incomplete': True})
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'infeasible')
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 15.25)

    def test_explicit_embedded_completion_and_retained_solutions(self):
        result = self.imported(3., root_scenarios=('high',), master_creator=explicit_embedded_master,
                               master_creator_kwargs=dict(embedded_scenarios=('high',)))
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
        self.assertAlmostEqual(result.inner_bound, 12.5)
        solutions = {s: values for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                     for s, values in group.items()}
        self.assertEqual(set(solutions), set(NAMES))
        for name, values in solutions.items():
            self.assertEqual(values['x'], 0.)
            self.assertEqual(values['y'], 1. if name == 'low' else 3.)

    def test_tolerated_import_preserves_original_fix_and_embedded_feasibility(self):
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(MPI.COMM_WORLD.bcast(str(Path(directory)/'policy.csv'), root=2))
                    if MPI.COMM_WORLD.rank == 2:
                        write_nonant_tree_csv(path, {'ROOT': [('x', 5e-7)]})
                    result = solve_lshaped(('a', 'b'), fixed_policy_scenario,
                        self.options(initial_solution_file=str(path), synchronous_stabilization=False),
                        root_scenarios=('a',), scenario_creator_kwargs=dict(maximizing=maximizing))
                self.assertEqual(result.termination, 'optimal')
                self.assertEqual(result.first_stage, (0.,))
                self.assertAlmostEqual(result.inner_bound, 0.)
                self.assertAlmostEqual(result.outer_bound, 0.)
                self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
                self.assertAlmostEqual(result.incumbent_evaluations[0]['objective'], 0.)
                solutions = {name: values for group in MPI.COMM_WORLD.allgather(result.local_scenario_solutions)
                             for name, values in group.items()}
                self.assertEqual(set(solutions), {'a', 'b'})
                objective = 0.
                for name, values in solutions.items():
                    original = fixed_policy_scenario(name, maximizing=maximizing)
                    for key, value in values.items():
                        original.find_component(key).set_value(value)
                    self.assertEqual(original.x.value, 0.)
                    self.assertAlmostEqual(pyo.value(original.link.body), 0.)
                    objective += .5*pyo.value(original.obj)
                self.assertAlmostEqual(objective, result.inner_bound)

    def test_numeric_provider_runs_only_on_master(self):
        calls = []
        def source():
            self.assertEqual(MPI.COMM_WORLD.Get_rank(), 2)
            calls.append(1)
            return IncumbentProposal((3.,), source='PH-inbox') if len(calls) == 1 else None
        result = solve_lshaped(NAMES, scenario, self.options(), incumbent_source=source)
        self.assertEqual(result.incumbent_evaluations[0]['source'], 'PH-inbox')
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
        self.assertAlmostEqual(result.inner_bound, 12.5)

    def test_imported_recourse_limit_does_not_stop_main_solve(self):
        limited = []

        class LimitImportedRecourse(Extension):
            def solve_subproblem(self, model, subproblem_solve, **kwargs):
                if (model._mpisppy_data.lshaped_phase != 'recourse'
                        or not all(v.value == 3.
                                   for v in model._mpisppy_lshaped_fix_rhs.values())):
                    return subproblem_solve()
                # Only the imported policy uses x=3. Force an actual solver
                # limit there, leaving startup and main separation unrestricted.
                options = model._solver_plugin.options
                previous = dict(options)
                options.update({'time_limit': 0., 'presolve': 'off'})
                try:
                    outcome = subproblem_solve()
                    limited.append(outcome.results.solver.termination_condition)
                    return outcome
                finally:
                    options.clear()
                    options.update(previous)

        proposals = iter((IncumbentProposal((3.,), source='limited-import'),))
        result = solve_lshaped(NAMES, scenario,
            self.options(lp_max_iter=0, synchronous_stabilization=False,
                         sp_solver_options={'time_limit': float('inf'), 'presolve': 'choose'}),
            incumbent_source=lambda: next(proposals, None), extensions=LimitImportedRecourse)
        terminations = [condition for group in MPI.COMM_WORLD.allgather(limited)
                        for condition in group]
        self.assertTrue(terminations)
        self.assertTrue(all(condition == pyo.TerminationCondition.maxTimeLimit
                            for condition in terminations))
        self.assertEqual(result.incumbent_evaluations[0]['source'], 'limited-import')
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'interrupted')
        self.assertIsNone(result.incumbent_evaluations[0]['objective'])
        self.assertEqual(result.termination, 'optimal')
        self.assertEqual(result.first_stage, (0.,))
        self.assertAlmostEqual(result.inner_bound, 12.5)
        self.assertAlmostEqual(result.outer_bound, 12.5)

    def test_startup_limit_without_incumbent_returns_cleanly(self):
        result = solve_lshaped(NAMES, scenario,
            self.options(sp_solver_options={'time_limit': 0., 'presolve': 'off'}))
        self.assertEqual(result.termination, 'recourse_limit')
        self.assertEqual(result.iterations, 0)
        self.assertIsNone(result.inner_bound)
        self.assertIsNone(result.outer_bound)
        self.assertIsNone(result.first_stage)

    def test_startup_xbar_limit_returns_cleanly_after_model_transformation(self):
        limited = []

        class LimitInitialRecourse(Extension):
            def solve_subproblem(self, model, subproblem_solve, **kwargs):
                if model._mpisppy_data.lshaped_phase != 'recourse':
                    return subproblem_solve()
                model._solver_plugin.options.update({'time_limit': 0., 'presolve': 'off'})
                outcome = subproblem_solve()
                limited.append(outcome.results.solver.termination_condition)
                return outcome

        result = solve_lshaped(NAMES, scenario, self.options(), extensions=LimitInitialRecourse)
        terminations = [condition for group in MPI.COMM_WORLD.allgather(limited)
                        for condition in group]
        self.assertTrue(terminations)
        self.assertTrue(all(condition == pyo.TerminationCondition.maxTimeLimit
                            for condition in terminations))
        self.assertEqual(result.termination, 'recourse_limit')
        self.assertEqual(result.iterations, 0)
        self.assertIsNone(result.inner_bound)
        self.assertAlmostEqual(result.outer_bound, 12.5)
        self.assertIsNone(result.first_stage)

    def test_import_survives_fractional_lp_and_iteration_limit(self):
        # Centered and economic warm-up rounds, then one ordinary LP round.
        result = solve_lshaped(('a', 'b'), fractional_scenario, self.options(max_iter=3),
                              incumbent_source=lambda: IncumbentProposal((3.,), source='PH'))
        self.assertEqual(result.termination, 'iteration_limit')
        self.assertEqual(result.iterations, 3)
        self.assertEqual(result.first_stage, (3.,))
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertLess(result.outer_bound, result.inner_bound)
        self.assertEqual(result.incumbent_source, 'PH')
        self.assertEqual(result.anchor_version, 1)
        for values in result.local_scenario_solutions.values():
            self.assertEqual(values['x'], 3.)

    def test_legacy_persistent_feedback(self):
        for solver in ('gurobi_persistent', 'cplex_persistent', 'xpress_persistent'):
            available = pyo.SolverFactory(solver).available(exception_flag=False)
            if not all(MPI.COMM_WORLD.allgather(available)):
                continue
            with self.subTest(solver=solver):
                result = self.imported(1., incumbent_source=lambda: IncumbentProposal((3.,), source='worse'),
                    options={'root_solver': solver, 'sp_solver': solver,
                             'lp_max_iter': 0})
                self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
                self.assertEqual(result.incumbent_evaluations[1]['status'], 'not_improving')
                self.assertAlmostEqual(result.incumbent_evaluations[1]['objective'], 17.)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 12.5)
                self.assertAlmostEqual(result.outer_bound, 12.5)

    def abort_malformed_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(MPI.COMM_WORLD.bcast(str(Path(directory)/'bad.csv'), root=2))
            if MPI.COMM_WORLD.Get_rank() == 2:
                path.write_text('ROOT,wrong,1\n')
            solve_lshaped(NAMES, scenario, self.options(initial_solution_file=str(path)))

    def test_constant_explicit_objective_returns_certified_incumbent(self):
        result = solve_lshaped(('only',), objective_scenario, self.options(),
            scenario_creator_kwargs={'constant': True}, root_scenarios=('only',),
            master_creator=constant_explicit_master,
            incumbent_source=lambda: IncumbentProposal((3.,), source='constant'))
        self.assertEqual(result.termination, 'optimal')
        self.assertEqual(result.inner_bound, 5.)
        self.assertEqual(result.outer_bound, 5.)
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
        self.assertEqual(result.first_stage, (3.,))

    def test_quadratic_explicit_objective_keeps_highs_qp_compatibility(self):
        result = solve_lshaped(('only',), objective_scenario, self.options(),
            master_creator=quadratic_explicit_master,
            incumbent_source=lambda: IncumbentProposal((3.,), source='quadratic'))
        self.assertEqual(result.incumbent_evaluations[0]['status'], 'accepted')
        self.assertAlmostEqual(result.incumbent_evaluations[0]['objective'], 3.)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 1.)
        self.assertAlmostEqual(result.outer_bound, 1.)
        self.assertGreaterEqual(result.anchor_version, 2)


if __name__ == '__main__':
    unittest.main()
