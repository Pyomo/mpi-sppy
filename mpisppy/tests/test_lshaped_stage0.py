"""Stage 0 contracts: accounting, numeric oracle, and master adapters."""

import pickle
import unittest
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped_legacy import LShapedMethod
from mpisppy.tests.utils import get_solver
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus
from mpisppy.utils.lshaped.master import MasterModel, MasterSolverState, finalize_master

NAMES = ('low', 'mid', 'high')
PROBABILITIES = dict(zip(NAMES, (.2, .3, .5)))
CONSTANTS = dict(zip(NAMES, (5., 7., 11.)))
DEMAND = dict(zip(NAMES, (1., 3., 5.)))


def accounting_scenario(name, maximizing=False, fixed=False):
    m = pyo.ConcreteModel(name=name)
    m.x = pyo.Var(bounds=(0, 5))
    if fixed:
        m.x.fix(2)
    m.y = pyo.Var(bounds=(0, 10))
    m.demand = pyo.Constraint(expr=m.x + m.y >= DEMAND[name])
    sign = -1 if maximizing else 1
    m.cost = pyo.Objective(expr=CONSTANTS[name] + sign * (2*m.x + 3*m.y),
                           sense=pyo.maximize if maximizing else pyo.minimize)
    m._mpisppy_probability = PROBABILITIES[name]
    sputils.attach_root_node(m, sign * 2*m.x, [m.x])
    return m


def explicit_master(maximizing=False, constant=0.):
    m = pyo.ConcreteModel()
    m.policy = pyo.Var(bounds=(0, 5))
    m.objective = pyo.Objective(expr=constant + (-2 if maximizing else 2)*m.policy,
                              sense=pyo.maximize if maximizing else pyo.minimize)
    return MasterModel(m, {'ROOT:0': m.policy})


class TestObjectiveAccounting(unittest.TestCase):
    def _compare(self, maximizing, embedded=(), fixed=False, master_creator=None,
                 solver='highs'):
        kwargs = {'maximizing': maximizing, 'fixed': fixed}
        ef = sputils.create_EF(NAMES, accounting_scenario, scenario_creator_kwargs=kwargs)
        opt = pyo.SolverFactory(solver)
        if sputils.is_persistent(opt):
            opt.set_instance(ef)
            opt.solve()
        else:
            opt.solve(ef)
        expected = pyo.value(sputils.find_active_objective(ef))
        options = dict(root_solver=solver, sp_solver=solver, valid_eta_lb=dict.fromkeys(NAMES, -100),
                       root_scenarios=list(embedded), verbose=False, max_iter=30)
        ls = LShapedMethod(options, NAMES, accounting_scenario,
                           scenario_creator_kwargs=kwargs, master_creator=master_creator,
                           master_creator_kwargs=dict(maximizing=maximizing,
                               constant=sum(PROBABILITIES[s]*CONSTANTS[s] for s in NAMES)))
        ls.lshaped_algorithm()
        self.assertAlmostEqual(ls._LShaped_bound, expected, places=6)
        if ls.cylinder_rank == 0:
            self.assertTrue(ls.first_stage_solution_available)
        return ls

    def test_constants_probabilities_senses_and_embedded_ownership(self):
        for maximizing in (False, True):
            for embedded in ((), ('low',), ('low', 'mid'), NAMES):
                with self.subTest(maximizing=maximizing, embedded=embedded):
                    self._compare(maximizing, embedded)

    def test_fixed_nonants_do_not_become_lost_constants(self):
        for embedded in ((), ('low', 'mid')):
            self._compare(False, embedded, fixed=True)

    def test_explicit_master_uses_same_scenario_split(self):
        for maximizing in (False, True):
            self._compare(maximizing, master_creator=explicit_master)

    def test_removed_pyomo_generator_reports_migration(self):
        options = dict(root_solver='highs', sp_solver='highs',
                       lshaped_cut_generator='pyomo_feasibility')
        ls = LShapedMethod(options, NAMES, accounting_scenario)
        with self.assertRaisesRegex(ValueError, "removed; use 'standard_l1'"):
            ls.lshaped_algorithm()

    def test_persistent_master_adapter(self):
        available, solver, _, _ = get_solver()
        if not available or not solver.endswith('_persistent'):
            self.skipTest('No traditional persistent solver available')
        self._compare(True, ('low', 'mid'), solver=solver)


class TestNumericOracle(unittest.TestCase):
    def _oracle(self, bounded=False, solver='highs', complete_recourse=False):
        # The coordinate handles do not belong to a master model. Their values
        # deliberately differ from the numeric evaluation point.
        coordinates = pyo.ConcreteModel()
        coordinates.x = pyo.Var(initialize=99)
        def scenario(scenario_name):
            m = pyo.ConcreteModel()
            m.x = pyo.Var()
            m.y = pyo.Var(bounds=(0, 1 if bounded else None))
            m.demand = pyo.Constraint(expr=m.x + m.y >= 5)
            m.cost = pyo.Objective(expr=2*m.y)
            return m, pyo.ComponentMap([(coordinates.x, m.x)])
        oracle = StandardL1CutGenerator(complete_recourse=complete_recourse)
        oracle.set_input([coordinates.x])
        oracle.set_scenarios(['s'])
        oracle.add_subproblem(scenario, {'scenario_name': 's'}, None, subproblem_solver=solver)
        return oracle, coordinates

    def test_custom_solver_name_uses_standard_duals_without_registration(self):
        class ApplicationSolver:
            name = 'application_lp'

            def __init__(self):
                self.solver = pyo.SolverFactory('highs')

            def solve(self, *args, **kwargs):
                return self.solver.solve(*args, **kwargs)

        oracle, _ = self._oracle(bounded=True, solver=ApplicationSolver())
        with patch.object(oracle, '_fixing_dual_coefficients',
                          side_effect=AssertionError('unrequested dual extraction')):
            primal = oracle.evaluate_recourse(0, 1, [4.5], generate_cut=False)
        self.assertEqual(primal.status, EvaluationStatus.OPTIMAL)
        self.assertAlmostEqual(primal.objective, 1.)
        self.assertIsNone(primal.cut)

        # Check both cut types, and ordinary recourse after elasticization.
        for candidate_id, x in enumerate((4.5, 0., 4.25), start=2):
            with self.subTest(x=x):
                result = oracle.evaluate_scenario(0, candidate_id, [x])
                if x == 0.:
                    self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
                    self.assertFalse(result.cut.eta_coefficients)
                    self.assertGreater(result.cut.violation({'ROOT:0': x}, {}), 0.)
                    for feasible in (4., 4.5, 5., 6.):
                        self.assertLessEqual(result.cut.violation({'ROOT:0': feasible}, {}), 1e-8)
                else:
                    self.assertEqual(result.status, EvaluationStatus.OPTIMAL)
                    self.assertAlmostEqual(result.objective, 2*(5-x))
                    self.assertAlmostEqual(result.cut.coefficients[0], -2.)
                    self.assertAlmostEqual(result.cut.violation(
                        {'ROOT:0': x}, {'s': result.objective}), 0.)
                    for feasible in (4., 4.5, 5., 6.):
                        self.assertLessEqual(result.cut.violation(
                            {'ROOT:0': feasible}, {'s': 2*max(0., 5-feasible)}), 1e-8)

    def test_complete_recourse_errors_before_elasticization(self):
        oracle, _ = self._oracle(bounded=True, complete_recourse=True)
        feasible = oracle.evaluate_scenario(0, 7, [5])
        self.assertEqual(feasible.status, EvaluationStatus.OPTIMAL)
        self.assertIsNotNone(feasible.cut)
        with patch.object(oracle, '_solve_l1_feasibility',
                          side_effect=AssertionError('unexpected feasibility solve')):
            for generate_cut in (False, True):
                with self.subTest(generate_cut=generate_cut):
                    with self.assertRaisesRegex(RuntimeError,
                            "complete_recourse=True.*scenario 's'.*candidate 8.*infeasible"):
                        oracle.evaluate_scenario(0, 8, [0], generate_cut=generate_cut,
                                                 generate_feasibility_cut=False)
            with self.assertRaisesRegex(RuntimeError, 'complete_recourse=True.*candidate 9'):
                oracle.evaluate_feasibility(0, 9, [0])
        data = oracle.subproblem_data[0]
        self.assertIsNone(data.l1_subproblem)
        self.assertFalse(data.subproblem._lshaped_elasticized)

    def test_complete_recourse_does_not_disambiguate_with_feasibility(self):
        from pyomo.opt import SolverResults
        oracle, _ = self._oracle(complete_recourse=True)
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.infeasibleOrUnbounded
        with patch.object(oracle, '_solve_model', return_value=result), \
             patch.object(oracle, '_solve_l1_feasibility',
                          side_effect=AssertionError('unexpected feasibility solve')):
            with self.assertRaisesRegex(RuntimeError,
                    "complete_recourse=True.*scenario 's'.*candidate 3.*infeasibleOrUnbounded"):
                oracle.evaluate_scenario(0, 3, [0])

    def test_numeric_cut_is_independent_of_master_and_survives_later_solves(self):
        oracle, coords = self._oracle()
        first = oracle.evaluate_recourse(0, 7, [1], save_solution=True)
        self.assertEqual(first.status, EvaluationStatus.OPTIMAL)
        self.assertEqual(first.objective, 8)
        self.assertEqual(coords.x.value, 99)
        self.assertEqual(pickle.loads(pickle.dumps(first)), first)
        second = oracle.evaluate_scenario(0, 8, [6])
        self.assertNotEqual(first.cut.cut_id, second.cut.cut_id)
        self.assertEqual(dict(first.solution)['y'], 4)
        for x in (0, 1, 3, 5, 6):
            self.assertLessEqual(first.cut.violation({'ROOT:0': x}, {'s': 2*max(0, 5-x)}), 1e-8)
        self.assertGreater(first.cut.violation({'ROOT:0': 1}, {'s': 0}), 0)
        self.assertEqual(len(oracle.cuts), 0)

    def test_feasibility_is_separate_solver_call_and_cached(self):
        oracle, _ = self._oracle(bounded=True)
        outcome = oracle.evaluate_recourse(0, 1, [0])
        self.assertEqual(outcome.status, EvaluationStatus.NEEDS_FEASIBILITY)
        self.assertIsNone(oracle.subproblem_data[0].l1_subproblem)
        rejection = oracle.evaluate_feasibility(0, 1, [0])
        data = oracle.subproblem_data[0]
        self.assertIs(data.subproblem, data.l1_subproblem)
        self.assertIs(data.solver, data.l1_solver)
        cached = (data.solver, data.l1_subproblem, data.l1_solver)
        again = oracle.evaluate_scenario(0, 2, [1])
        self.assertEqual(cached, (data.solver, data.l1_subproblem, data.l1_solver))
        for cut in (rejection.cut, again.cut):
            self.assertFalse(cut.eta_coefficients)
            self.assertGreater(cut.violation({'ROOT:0': 0}, {}), 0)
            self.assertLessEqual(cut.violation({'ROOT:0': 4}, {}), 1e-8)

    def test_empty_rank_reduces_without_solving(self):
        root = pyo.ConcreteModel()
        root.x = pyo.Var(initialize=0)
        root.eta = pyo.Var(['s'], initialize=0)
        class Owner:
            pass
        owner = Owner()
        owner.root = root
        oracle = StandardL1CutGenerator()
        oracle.set_input([root.x], comm=MPI.COMM_SELF)
        oracle.set_ls(owner)
        self.assertEqual(oracle.generate_cut(), [])

    def test_missing_dual_is_an_error(self):
        oracle, coords = self._oracle()
        model = oracle.subproblem_data[0].subproblem
        row = model.demand
        with self.assertRaisesRegex(RuntimeError, 'Missing or invalid'):
            oracle._fixing_dual_coefficients(model, pyo.ComponentMap([(coords.x, row)]))

    def test_optimal_with_unknown_solution_never_loads_stale_oracle_values(self):
        from pyomo.opt import SolutionStatus, SolverResults
        oracle, _ = self._oracle()
        oracle.evaluate_scenario(0, 1, [1])
        data = oracle.subproblem_data[0]
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.optimal
        result.solution.add().status = SolutionStatus.unknown
        with patch.object(data.solver, 'solve', return_value=result), \
             patch.object(data.subproblem.solutions, 'load_from') as load:
            with self.assertRaisesRegex(RuntimeError, 'fresh primal'):
                oracle.evaluate_scenario(0, 2, [2])
        load.assert_not_called()

    def test_unbounded_and_interrupted_are_not_feasible_certificates(self):
        from pyomo.opt import SolverResults
        oracle, _ = self._oracle()
        for tc, expected in ((pyo.TerminationCondition.unbounded, EvaluationStatus.UNBOUNDED),
                             (pyo.TerminationCondition.maxTimeLimit, EvaluationStatus.INTERRUPTED)):
            result = SolverResults()
            result.solver.termination_condition = tc
            oracle._solve_model = lambda *args: result
            evaluation = oracle.evaluate_recourse(0, 1, [0])
            self.assertEqual(evaluation.status, expected)
            self.assertIsNone(evaluation.cut)
            self.assertIsNone(evaluation.objective)

    def test_feasibility_interruptions_do_not_reuse_prior_certificates(self):
        from pyomo.opt import SolverResults
        oracle, _ = self._oracle(bounded=True)
        previous_cut = oracle.evaluate_scenario(0, 1, [0]).cut
        previous_primal = oracle.evaluate_recourse(0, 2, [5], save_solution=True)
        self.assertTrue(previous_primal.solution)
        self.assertEqual(oracle.evaluate_recourse(0, 3, [0]).status,
                         EvaluationStatus.NEEDS_FEASIBILITY)
        for tc in (pyo.TerminationCondition.maxTimeLimit,
                   pyo.TerminationCondition.maxIterations,
                   pyo.TerminationCondition.userInterrupt,
                   pyo.TerminationCondition.resourceInterrupt,
                   pyo.TerminationCondition.error, pyo.TerminationCondition.other):
            with self.subTest(termination=tc):
                interrupted = SolverResults()
                interrupted.solver.termination_condition = tc
                oracle._solve_model = lambda *args: interrupted
                evaluation = oracle.evaluate_feasibility(0, 3, [0])
                self.assertEqual(evaluation.status, EvaluationStatus.INTERRUPTED)
                self.assertEqual(evaluation.candidate_id, 3)
                self.assertEqual(evaluation.termination_condition, str(tc))
                self.assertIsNone(evaluation.cut)
                self.assertIsNone(evaluation.objective)
                self.assertFalse(evaluation.solution)
                model = oracle.subproblem_data[0].subproblem
                self.assertTrue(model.cost.active)
                self.assertFalse(model._mpisppy_l1_obj.active)
                self.assertEqual(model._mpisppy_l1_z.bounds, (0, None))
                self.assertTrue(all(v.bounds == (0, 0) for v in model._mpisppy_l1_corrections.values()))
        self.assertEqual(previous_cut.candidate_id, 1)
        self.assertEqual(previous_primal.candidate_id, 2)

    def test_master_installs_general_eta_cut_and_deduplicates(self):
        from mpisppy.utils.lshaped.master import MasterBuildContext
        ctx = MasterBuildContext(NAMES, ('ROOT:0',), dict.fromkeys(NAMES, -100), (), True, 8.6)
        descriptor = finalize_master(explicit_master(constant=8.6), ctx)
        state = MasterSolverState(descriptor, 'highs')
        cut = CutRecord('cut:1', 'low', 0, 2, ('ROOT:0',), (-1,), (('low', -1), ('mid', -.5)))
        row = state.install_cut(cut)
        self.assertIsNotNone(row)
        self.assertIsNone(state.install_cut(cut))
        descriptor.model.policy.set_value(1)
        descriptor.model.eta['low'].set_value(0)
        descriptor.model.eta['mid'].set_value(0)
        self.assertAlmostEqual(pyo.value(row.body), 1)
        from pyomo.opt import SolverResults
        limited = SolverResults()
        limited.solver.termination_condition = pyo.TerminationCondition.maxTimeLimit
        limited.problem.lower_bound = -10
        limited.problem.upper_bound = 100
        self.assertEqual(state.outer_bound(limited), -10)
        self.assertIsNone(state.outer_bound(SolverResults()))
        for condition in (pyo.TerminationCondition.infeasible, pyo.TerminationCondition.unbounded,
                          pyo.TerminationCondition.infeasibleOrUnbounded):
            limited.solver.termination_condition = condition
            self.assertIsNone(state.outer_bound(limited))


if __name__ == '__main__':
    unittest.main()
