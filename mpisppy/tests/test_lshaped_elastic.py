"""In-place feasibility math, solver reuse, and extension lifecycle regressions."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pyomo.environ as pyo
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from mpisppy import MPI
from mpisppy.extensions.extension import Extension
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.tests import test_lshaped_stage0 as oracle_fixtures
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.protocol import MasterCandidate


class ElasticBounds(Extension):
    """Discover a tighter native application bound after lazy elastic setup."""
    def __init__(self, opt):
        super().__init__(opt)
        assert all(model._lshaped_elasticized is False
                   for model in opt.local_scenarios.values())
        self.calls = []
        self.tightened = False
        self.cplex_advance = []

    def solve_subproblem(self, model, solve, **kwargs):
        phase = model._mpisppy_data.lshaped_phase
        self.calls.append((phase, id(model), id(model._solver_plugin)))
        result = solve()
        if self.opt.options.get('sp_solver') == 'cplex_persistent':
            self.cplex_advance.append((phase,
                model._solver_plugin._solver_model.parameters.advance.get()))
        if phase == 'feasibility' and not self.tightened:
            assert model._lshaped_elasticized
            solver = model._solver_plugin
            model.y.setub(.5)
            if sputils.is_persistent(solver):
                solver.update_var(model.y)
            self.tightened = True
            # Simulate an extension invalidating its variable export cache.
            self.opt.notify_model_changed(model)
            result = solve()
        return result


class TestInPlaceFeasibility(unittest.TestCase):
    def test_positive_feasibility_certificate_is_independent_of_delivery_tolerance(self):
        for tolerance in (1e-9, 1e-6, 1e-4):
            with self.subTest(tolerance=tolerance):
                root = pyo.ConcreteModel()
                root.x = pyo.Var()
                model = pyo.ConcreteModel()
                model.x = pyo.Var(bounds=(0., 1e-6))
                model.y = pyo.Var(bounds=(0., 0.))
                model.row = pyo.Constraint(expr=model.y >= model.x)
                model.obj = pyo.Objective(expr=model.y)
                oracle = StandardL1CutGenerator()
                oracle.set_input([root.x], tol=tolerance, comm=MPI.COMM_SELF)
                oracle.set_scenarios(('s',))
                oracle.add_subproblem(
                    lambda **kw: (model, pyo.ComponentMap(((root.x, model.x),))),
                    {'scenario_name': 's'}, None, subproblem_solver='highs')
                recourse = oracle.evaluate_recourse(0, 1, (5e-7,))
                self.assertEqual(recourse.status, EvaluationStatus.NEEDS_FEASIBILITY)
                for condition in (recourse.termination_condition, 'infeasibleOrUnbounded'):
                    evaluation = oracle.evaluate_feasibility(0, 1, (5e-7,),
                        recourse_termination=condition)
                    self.assertEqual(evaluation.status, EvaluationStatus.INFEASIBLE)
                    self.assertFalse(evaluation.cut.eta_coefficients)
                    self.assertAlmostEqual(evaluation.cut.violation({'ROOT:0': 5e-7}, {}), 5e-7,
                                           delta=1e-12)
                    self.assertAlmostEqual(evaluation.cut.violation({'ROOT:0': 0.}, {}), 0., delta=1e-12)

    def test_link_duals_are_zero_without_structural_mode_updates(self):
        from contextlib import ExitStack

        from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver
        for solver_name in ('highs', 'appsi_highs', 'xpress_persistent',
                            'cplex_persistent', 'gurobi_persistent', 'glpk'):
            if not pyo.SolverFactory(solver_name).available(exception_flag=False):
                continue
            for kind in ('lower', 'upper', 'equality'):
                with self.subTest(solver=solver_name, kind=kind):
                    root = pyo.ConcreteModel()
                    root.x = pyo.Var()
                    m = pyo.ConcreteModel()
                    m.x = pyo.Var()
                    m.y = pyo.Var(domain=pyo.UnitInterval)
                    expression = m.x + m.y
                    m.row = pyo.Constraint(expr=(expression <= 5 if kind == 'upper' else
                                                expression >= 5 if kind == 'lower' else expression == 5))
                    sign = -1 if kind == 'upper' else 1
                    m.obj = pyo.Objective(expr=sign*m.y)
                    oracle = StandardL1CutGenerator()
                    oracle.set_input([root.x], comm=MPI.COMM_SELF)
                    oracle.set_scenarios(('s',))
                    oracle.add_subproblem(lambda **kw: (m, pyo.ComponentMap([(root.x, m.x)])),
                        {'scenario_name': 's'}, None, subproblem_solver=solver_name,
                        subproblem_solver_options={'threads': 1} if solver_name.startswith('xpress') else {})
                    solver = oracle.subproblem_data[0].solver
                    rejected = 6. if kind == 'upper' else 0.
                    oracle.evaluate_scenario(0, 0, (rejected,))
                    links = tuple(m._mpisppy_l1_cons.values())
                    with ExitStack() as stack:
                        if isinstance(solver, PersistentSolver):
                            for operation in ('add_constraint', 'remove_constraint', 'add_var', 'add_column', 'set_instance'):
                                stack.enter_context(patch.object(solver, operation,
                                    side_effect=AssertionError('structural mode update')))
                            update = stack.enter_context(patch.object(solver, 'update_var', wraps=solver.update_var))
                        for cid, point in enumerate((4.5, rejected, 4.25), start=1):
                            result = oracle.evaluate_scenario(0, cid, (point,))
                            self.assertEqual(m._mpisppy_l1_z.bounds, (0, None))
                            self.assertFalse(m._mpisppy_l1_z.fixed)
                            self.assertTrue(all(v.bounds == (0, 0) and not v.fixed
                                                for v in m._mpisppy_l1_corrections.values()))
                            self.assertEqual(tuple(m._mpisppy_l1_cons.values()), links)
                            self.assertTrue(all(row.active for row in links))
                            self.assertEqual(m.y.bounds, (0, 1))
                            if point == rejected:
                                self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
                                self.assertGreater(result.cut.violation({'ROOT:0': point}, {}), 0.)
                                for feasible in (4., 4.5, 5.):
                                    self.assertLessEqual(result.cut.violation({'ROOT:0': feasible}, {}), 1e-7)
                            else:
                                self.assertEqual(result.status, EvaluationStatus.OPTIMAL)
                                self.assertAlmostEqual(result.objective, sign*(5-point))
                                if isinstance(solver, PersistentSolver):
                                    oracle._load_fixing_duals(m, solver, solver_name, links)
                                self.assertLessEqual(max(abs(m.dual[row]) for row in links), 1e-8)
                        if isinstance(solver, PersistentSolver):
                            self.assertFalse(any(call.args[0] is m._mpisppy_l1_z for call in update.call_args_list))

    def test_first_feasibility_respects_explicit_advanced_start_options(self):
        for name, key, configured in (('xpress_persistent', 'keepbasis', 1),
                                      ('cplex_persistent', 'advance', 2)):
            if not pyo.SolverFactory(name).available(exception_flag=False):
                continue
            with self.subTest(solver=name):
                oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=name)
                solver = oracle.subproblem_data[0].solver
                solver.options.update({'threads': 1, key: configured})
                observed = []
                solve = solver._apply_solver
                def record():
                    result = solve()
                    native = (solver._solver_model.controls.keepbasis if key == 'keepbasis'
                              else solver._solver_model.parameters.advance.get())
                    observed.append((getattr(solver._pyomo_model,
                        '_lshaped_feasibility_model', False), solver.options[key], native))
                    return result
                with patch.object(solver, '_apply_solver', record):
                    for cid, point in enumerate((0., 4.5, 0.)):
                        oracle.evaluate_scenario(0, cid, (point,))
                self.assertEqual([(option, native) for feasibility, option, native in observed
                                  if feasibility], [(configured, configured),
                                                    (configured, configured)])
                self.assertEqual(solver.options[key], configured)

    def test_gurobi_resets_only_first_feasibility(self):
        name = 'gurobi_persistent'
        if not pyo.SolverFactory(name).available(exception_flag=False):
            self.skipTest('Gurobi unavailable')
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=name)
        data = oracle.subproblem_data[0]
        data.solver.options['Threads'] = 1
        with patch.object(data.solver, 'reset', wraps=data.solver.reset) as reset:
            for cid, point in enumerate((0., 4.5, 0.)):
                result = oracle.evaluate_scenario(0, cid, (point,))
                self.assertEqual(result.status, EvaluationStatus.OPTIMAL if point == 4.5
                                 else EvaluationStatus.INFEASIBLE)
            self.assertEqual(reset.call_count, 1)
            self.assertIs(data.l1_solver, data.solver)

    def test_first_feasibility_respects_options_before_spopt_applies_them(self):
        for name, key in (('xpress_persistent', 'keepbasis'), ('cplex_persistent', 'advance')):
            for source in ('solver', 'flat', 'iteration'):
                for spelling in (key, key.upper()):
                    with self.subTest(solver=name, source=source, spelling=spelling):
                        configured = {spelling: 1}
                        solver = Mock(spec=PersistentSolver)
                        solver.options = configured.copy() if source == 'solver' else {}
                        solver._solver_model = Mock()
                        owner = SimpleNamespace(
                            options={'sp_solver_options': configured if source == 'flat' else {}},
                            _lshaped_iteration=3,
                            _effective_solver_options=Mock(return_value=(
                                configured if source == 'iteration' else {})))
                        oracle = StandardL1CutGenerator()
                        oracle.solve_owner = owner
                        data = SimpleNamespace(solver=solver, l1_first_solve=True,
                                               subproblem=pyo.ConcreteModel())
                        with oracle._first_feasibility_basis(data, name):
                            self.assertEqual(solver.options, configured if source == 'solver' else {})
                            self.assertFalse(hasattr(data.subproblem, '_lshaped_feasibility_solver_options'))
                        owner._effective_solver_options.assert_called_once_with(3)
                        self.assertFalse(data.l1_first_solve)

    def test_first_feasibility_error_restores_native_controls(self):
        for name, key in (('xpress_persistent', 'keepbasis'), ('cplex_persistent', 'advance')):
            if not pyo.SolverFactory(name).available(exception_flag=False):
                continue
            for supplied in (False, True):
                with self.subTest(solver=name, supplied=supplied):
                    oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=name)
                    data = oracle.subproblem_data[0]
                    solver = data.solver
                    solver.options['threads'] = 1
                    oracle._get_l1_feasibility_problem(0, name)
                    old_native = (solver._solver_model.controls.keepbasis if key == 'keepbasis'
                                  else solver._solver_model.parameters.advance.get())
                    if supplied:
                        solver.options[key] = 1
                    def fail(*args):
                        self.assertEqual(solver.options[key], 1 if supplied else 0)
                        if not supplied:
                            if key == 'keepbasis':
                                solver._solver_model.controls.keepbasis = 0
                            else:
                                solver._solver_model.parameters.advance.set(0)
                        raise RuntimeError('solver failed')
                    with patch.object(oracle, '_solve_model', fail):
                        with self.assertRaisesRegex(RuntimeError, 'solver failed'):
                            oracle.evaluate_feasibility(0, 0, (0.,))
                    self.assertEqual(key in solver.options, supplied)
                    if supplied:
                        self.assertEqual(solver.options[key], 1)
                    native = (solver._solver_model.controls.keepbasis if key == 'keepbasis'
                              else solver._solver_model.parameters.advance.get())
                    self.assertEqual(native, old_native)
                    self.assertIsNone(getattr(data.subproblem, '_lshaped_feasibility_solver_options', None))
                    self.assertTrue(data.recourse_objective.active)
                    self.assertTrue(all(v.bounds == (0, 0)
                                       for v in data.subproblem._mpisppy_l1_corrections.values()))

    def test_extension_constructor_sees_flag_before_startup(self):
        from mpisppy.tests.test_lshaped_extensions_mpi import lazy_scenario
        context = MasterBuildContext(('s',), ('ROOT:0',), {'s': 0.}, (), True, 0.)
        model = lazy_scenario('s')
        owner = LShapedEvaluatorModel(('s',), context, 'elastic', None,
            local_scenarios={'s': model}, options={'sp_solver': 'highs'},
            mpicomm=MPI.COMM_SELF, extensions=ElasticBounds)
        self.assertIsInstance(owner.extobject, ElasticBounds)
        self.assertFalse(model._lshaped_elasticized)

    def test_ranged_and_equality_cuts_preserve_maximum_violation(self):
        for solver in ('highs', 'appsi_highs', 'xpress_persistent', 'cplex_persistent',
                       'gurobi_persistent', 'glpk'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            for equality in (True, False):
                with self.subTest(solver=solver, equality=equality):
                    root = pyo.ConcreteModel()
                    root.x = pyo.Var()
                    m = pyo.ConcreteModel()
                    m.x = pyo.Var()
                    m.y = pyo.Var(bounds=(0, 1))
                    m.row = pyo.Constraint(expr=(5 if equality else 4, m.x+m.y, 5))
                    m.obj = pyo.Objective(expr=m.y)
                    oracle = StandardL1CutGenerator()
                    oracle.set_input([root.x], comm=MPI.COMM_SELF)
                    oracle.set_scenarios(('s',))
                    oracle.add_subproblem(lambda **kw: (m, pyo.ComponentMap([(root.x, m.x)])),
                        {'scenario_name': 's'}, None, subproblem_solver=solver,
                        subproblem_solver_options={'threads': 1} if solver.startswith('xpress') else {})
                    for cid, (x, violation) in enumerate(((0., 4. if equality else 3.),
                                                          (6., 1.))):
                        result = oracle.evaluate_scenario(0, cid, (x,))
                        self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
                        self.assertAlmostEqual(result.cut.violation({'ROOT:0': x}, {}), violation)
                        for feasible in (4., 4.5, 5.):
                            self.assertLessEqual(result.cut.violation({'ROOT:0': feasible}, {}), 1e-7)
                    result = oracle.evaluate_scenario(0, 3, (4.5,))
                    self.assertEqual(result.status, EvaluationStatus.OPTIMAL)
                    self.assertAlmostEqual(result.objective, .5 if equality else 0.)
                    self.assertTrue(m.row.active)

    def test_failed_feasibility_restores_recourse_and_allows_next_solve(self):
        for solver in ('highs', 'appsi_highs', 'xpress_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=solver)
                data = oracle.subproblem_data[0]
                if solver.startswith('xpress'):
                    data.solver.options['threads'] = 1
                oracle.evaluate_scenario(0, 0, (0.,))
                m = data.subproblem
                with patch.object(oracle, '_solve_model', side_effect=RuntimeError('solver failed')):
                    with self.assertRaisesRegex(RuntimeError, 'solver failed'):
                        oracle.evaluate_feasibility(0, 1, (0.,))
                self.assertTrue(m.cost.active)
                self.assertFalse(m._mpisppy_l1_obj.active)
                self.assertFalse(m._lshaped_feasibility_model)
                self.assertFalse(m._mpisppy_l1_z.fixed)
                self.assertEqual(m._mpisppy_l1_z.bounds, (0, None))
                self.assertTrue(all(v.bounds == (0, 0) for v in m._mpisppy_l1_corrections.values()))
                result = oracle.evaluate_scenario(0, 2, (4.5,), save_solution=True)
                self.assertAlmostEqual(result.objective, 1.)
                self.assertEqual(set(dict(result.solution)), {'x', 'y'})

    def test_constant_feasible_row_with_native_integer_body(self):
        solver = 'xpress_persistent'
        if not pyo.SolverFactory(solver).available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=solver)
        data = oracle.subproblem_data[0]
        data.solver.options['threads'] = 1
        m = data.subproblem
        m.constant_int = pyo.Constraint(expr=pyo.Constraint.Feasible)
        self.assertIsInstance(m.constant_int.to_bounded_expression()[1], int)
        data.solver.add_constraint(m.constant_int)
        operations = []
        add_column, add_constraint = data.solver.add_column, data.solver.add_constraint
        def column(*args):
            operations.append('column')
            return add_column(*args)
        def row(*args):
            operations.append('row')
            return add_constraint(*args)
        with patch.object(data.solver, 'add_column', column), \
                patch.object(data.solver, 'add_constraint', row):
            result = oracle.evaluate_scenario(0, 0, (0.,))
        first, last = operations.index('column'), len(operations)-1-operations[::-1].index('column')
        self.assertNotIn('row', operations[first:last+1])
        self.assertIs(m._mpisppy_l1_corrections[m.demand.name],
                      m._lshaped_row_corrections[m.demand])
        self.assertIn((m.demand.name, 'upper'), m._mpisppy_l1_cons)
        self.assertAlmostEqual(result.cut.violation({'ROOT:0': 0.}, {}), 4.)
        self.assertLessEqual(result.cut.violation({'ROOT:0': 4.}, {}), 1e-7)
        self.assertAlmostEqual(oracle.evaluate_scenario(0, 1, (4.5,)).objective, 1.)

    def test_legacy_fallback_without_column_insertion(self):
        from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver
        solver = 'xpress_persistent'
        if not pyo.SolverFactory(solver).available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True, solver=solver)
        data = oracle.subproblem_data[0]
        data.solver.options['threads'] = 1
        with patch.object(type(data.solver), '_add_column', PersistentSolver._add_column):
            result = oracle.evaluate_scenario(0, 0, (0.,))
        self.assertAlmostEqual(result.cut.violation({'ROOT:0': 0.}, {}), 4.)
        self.assertLessEqual(result.cut.violation({'ROOT:0': 4.}, {}), 1e-7)
        self.assertAlmostEqual(oracle.evaluate_scenario(0, 1, (4.5,)).objective, 1.)

    def test_spopt_extension_same_model_solver_and_native_bound_updates(self):
        for solver in ('highs', 'appsi_highs', 'xpress_persistent',
                       'gurobi_persistent', 'cplex_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                def creator(scenario_name, first_stage_variables):
                    m = pyo.ConcreteModel(name=scenario_name)
                    m.x = pyo.Var()
                    m.y = pyo.Var(bounds=(0, 1))
                    m.row = pyo.Constraint(expr=m.x + m.y >= 5)
                    m.obj = pyo.Objective(expr=2*m.y)
                    m.application_cost = pyo.Expression(expr=2*m.y)
                    return m, pyo.ComponentMap([(first_stage_variables['ROOT:0'], m.x)])
                context = MasterBuildContext(('s',), ('ROOT:0',), {'s': 0.}, (), True, 0.)
                solver_options = ({'Threads': 1} if solver == 'gurobi_persistent'
                                  else {'threads': 1} if solver.endswith('_persistent') else {})
                if solver == 'cplex_persistent':
                    solver_options['advance'] = 2
                elif solver == 'xpress_persistent':
                    solver_options['keepbasis'] = 1
                owner = LShapedEvaluatorModel(('s',), context, 'elastic', creator,
                    options={'sp_solver': solver, 'sp_solver_options': solver_options},
                    mpicomm=MPI.COMM_SELF, extensions=ElasticBounds)
                oracle = owner.prepare()
                m = owner.local_subproblems['s']
                self.assertFalse(m._lshaped_elasticized)
                with patch.object(m, 'clone', side_effect=AssertionError('clone')):
                    result, = owner.evaluate_local(MasterCandidate(1, (0.,), (0.,)))
                    self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
                    self.assertAlmostEqual(result.cut.violation({'ROOT:0': 0.}, {}), 4.5)
                    self.assertLessEqual(result.cut.violation({'ROOT:0': 4.5}, {}), 1e-7)
                    self.assertFalse(m._mpisppy_data.solution_available)
                    self.assertIsNone(m._mpisppy_data.inner_bound)
                    self.assertIsNone(m._mpisppy_data.outer_bound)
                    self.assertEqual(m._mpisppy_data.lshaped_phase, 'recourse')
                    self.assertEqual({v.name for v in owner._snapshot_variables['s']}, {'x', 'y'})
                    result, = owner.evaluate_local(MasterCandidate(2, (4.5,), (0.,)))
                    self.assertAlmostEqual(result.objective, 1.)
                    self.assertTrue(m._mpisppy_data.solution_available)
                    owner.update_best_solution_if_improving(result.objective)
                    # A second rejection must reuse the converted model even
                    # with extensions installed, and respect the tighter bound.
                    result, = owner.evaluate_local(MasterCandidate(3, (0.,), (0.,)))
                    self.assertAlmostEqual(result.cut.violation({'ROOT:0': 0.}, {}), 4.5)
                if solver == 'cplex_persistent':
                    self.assertEqual([v for phase, v in owner.extobject.cplex_advance
                                      if phase == 'feasibility'], [2, 2])
                self.assertGreater(m._mpisppy_l1_z.value, 0.)
                self.assertTrue(owner.load_best_solution())
                self.assertEqual(m._mpisppy_l1_z.value, 0.)
                self.assertTrue(all(v.value == 0. for v in m._mpisppy_l1_corrections.values()))
                self.assertEqual((m.x.value, m.y.value), (4.5, .5))
                with tempfile.TemporaryDirectory() as directory:
                    owner.write_tree_solution(directory)
                    names = {row.split(',')[0] for row in Path(directory, 's.csv').read_text().splitlines()}
                    self.assertEqual(names, {'x', 'y', 'application_cost'})
                    seen = []
                    def custom_writer(path, name, model, bundling):
                        seen.append(model)
                        self.assertEqual(model._mpisppy_l1_z.value, 0.)
                    owner.write_tree_solution(directory, custom_writer)
                    self.assertEqual(seen, [m])
                calls = owner.extobject.calls
                self.assertEqual({model for _, model, _ in calls}, {id(m)})
                self.assertEqual(len({solver for _, _, solver in calls}), 1)
                self.assertEqual([phase for phase, _, _ in calls],
                                 ['recourse', 'feasibility', 'recourse', 'recourse', 'feasibility'])
                self.assertIs(oracle.subproblem_data[0].l1_solver, m._solver_plugin)
