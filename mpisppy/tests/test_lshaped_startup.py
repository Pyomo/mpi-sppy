"""Startup accounting and LP phase policy, including persistent state reuse."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolutionStatus
from pyomo.opt.results import SolverResults

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import Coordinator, MasterValidationCache, solve_master
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.master import (
    MasterBuildContext,
    MasterDescriptor,
    MasterSolverState,
)
from mpisppy.utils.lshaped.prepare import (
    scenario_metadata,
    split_recourse,
)
from mpisppy.utils.lshaped.protocol import MasterCandidate
from mpisppy.utils.lshaped.startup import full_scenario_lp, initialize


def scenario(name, maximizing=False):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(domain=pyo.Integers, bounds=(0, 3))
    m.y = pyo.Var(domain=pyo.NonNegativeReals)
    m.row = pyo.Constraint(expr=m.x + m.y >= (1.5 if name == 'a' else 2.5))
    sign = -1 if maximizing else 1
    m.obj = pyo.Objective(expr=(2 if name == 'a' else 7) + sign * (m.x + 3*m.y),
                          sense=pyo.maximize if maximizing else pyo.minimize)
    m._mpisppy_probability = .25 if name == 'a' else .75
    sputils.attach_root_node(m, sign*m.x, [m.x])
    return m


def small_feasibility_scenario(name):
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0., 1e-6))
    model.y = pyo.Var(bounds=(0., 0.))
    model.obj = pyo.Objective(expr=-model.x+model.y)
    if name == 'b':
        model.row = pyo.Constraint(expr=model.y >= model.x)
    model._mpisppy_probability = .5
    sputils.attach_root_node(model, -model.x, [model.x])
    return model


class TestStartup(unittest.TestCase):
    def initialize(self, maximizing=False, solver='highs'):
        cache = {name: scenario(name, maximizing) for name in ('a', 'b')}
        metadata = {s: scenario_metadata(m, 2) for s, m in cache.items()}
        context = MasterBuildContext(('a', 'b'), ('ROOT:0',), {'a': None, 'b': None}, (),
                                     not maximizing, 0.)
        options = {'sp_solver': solver, 'synchronous_stabilization': True}
        evaluate = StandardL1CutGenerator.evaluate_recourse
        self.startup_points = []
        def record(oracle, index, candidate_id, values, **kwargs):
            self.startup_points.append(tuple(values))
            return evaluate(oracle, index, candidate_id, values, **kwargs)
        with patch.object(StandardL1CutGenerator, 'evaluate_recourse', record):
            state, cuts = initialize(MPI.COMM_SELF, cache, metadata, context, options, split_recourse)
        return state, cuts, options

    def test_initial_timeout_is_agreed_before_solver_setup(self):
        for elapsed in (0.1, 1.0):
            with self.subTest(elapsed=elapsed):
                # A different rank may already have exhausted the budget.
                comm = Mock()
                comm.allreduce.return_value = True
                owner = Mock()
                owner._create_solvers.side_effect = AssertionError('solver setup after timeout')
                options = {'time_limit': 0.5}
                with patch('mpisppy.utils.lshaped.startup.time',
                           monotonic=Mock(side_effect=(0., elapsed))):
                    result = initialize(comm, {}, {}, None, options, None, solve_owner=owner)
                self.assertEqual(result, (None, ()))
                self.assertEqual(options['startup_termination'], 'time_limit')
                comm.allreduce.assert_called_once_with(elapsed >= 0.5, op=MPI.LOR)
                owner._create_solvers.assert_not_called()

    def test_wait_and_see_accounting_constants_probabilities_and_xbar(self):
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                state, cuts, options = self.initialize(maximizing)
                self.assertEqual(len(cuts), 4)
                ws = [cut for cut in cuts if cut.cut_id.endswith('wait-and-see')]
                sign = -1 if maximizing else 1
                self.assertAlmostEqual(ws[0].constant, .25*(sign*2 + 1.5))
                self.assertAlmostEqual(ws[1].constant, .75*(sign*7 + 2.5))
                self.assertEqual(ws[0].coefficients, (-.25,))
                self.assertEqual(ws[1].coefficients, (-.75,))
                self.assertAlmostEqual(options['startup_outer_bound'],
                                       (-5.75 if maximizing else 5.75) + 2.25)
                xbar = [cut for cut in cuts if not cut.cut_id.endswith('wait-and-see')]
                self.assertEqual(self.startup_points, [(1.5,), (2.5,)])
                self.assertEqual(xbar[0].variable_ids, ())
                # Every row remains valid at independently solved recourse points.
                oracle = state[0]
                anchor_x, anchor_eta = oracle.startup_lp_anchor
                self.assertEqual(anchor_x, (2.25,))
                self.assertIsNone(anchor_eta)  # These were distinct scenario-local policies.
                for x in (0., 1., 2.25, 3.):
                    values = [oracle.evaluate_scenario(i, 1, (x,)).objective for i in range(2)]
                    self.assertAlmostEqual(values[0], .25*(sign*2 + 3*max(0, 1.5-x)))
                    self.assertAlmostEqual(values[1], .75*(sign*7 + 3*max(0, 2.5-x)))
                    for cut in cuts:
                        self.assertLessEqual(cut.violation({'ROOT:0': x}, dict(zip(('a', 'b'), values))), 1e-7)

    def test_solver_limits_end_startup_without_partial_bootstrap(self):
        # Under MPI only one rank hits the limit; every rank must return before
        # grouping, anchor reductions, or bootstrap transport can start.
        comm = MPI.COMM_WORLD
        for phase in ('wait_and_see', 'recourse'):
            with self.subTest(phase=phase):
                cache = ({name: scenario(name) for name in ('a', 'b')}
                         if comm.Get_rank() == 0 else {})
                metadata = {s: scenario_metadata(m, 2) for s, m in cache.items()}
                context = MasterBuildContext(('a', 'b'), ('ROOT:0',),
                    {'a': None, 'b': None}, (), True, 0.)
                options = {'sp_solver': 'highs', 'synchronous_stabilization': True,
                           'stabilization_initial_reference': 'qp'}
                master_data = {}
                def propose(data, *args):
                    data['proposed_snapshot'] = object()
                    return (2.25,), {'status': 'master_feasible'}
                if phase == 'wait_and_see':
                    options['sp_solver_options'] = {'time_limit': 0., 'presolve': 'off'}

                def solve_then_limit_recourse(*args, **kwargs):
                    result = full_scenario_lp(*args, **kwargs)
                    if phase == 'recourse':
                        result[2].options.update({'time_limit': 0., 'presolve': 'off'})
                    return result

                with patch('mpisppy.utils.lshaped.startup.full_scenario_lp',
                           solve_then_limit_recourse), \
                        patch('mpisppy.utils.lshaped.interior.propose_reference', propose):
                    state, cuts = initialize(comm, cache, metadata, context,
                                             options, split_recourse,
                                             master_builder=lambda context: master_data)
                self.assertIsNone(state)
                self.assertEqual(cuts, ())
                self.assertEqual(options['startup_termination'], 'recourse_limit')
                self.assertNotIn('proposed_snapshot', master_data)

    def test_solver_accepted_scaled_rows_do_not_fail_startup(self):
        rng = np.random.default_rng(0)
        matrix = rng.uniform(-1., 1., (20, 20))
        target = rng.uniform(-1., 1., 20)
        rhs = matrix @ target
        for scale in (1., 1e9):
            with self.subTest(scale=scale):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(range(20), bounds=(-5., 5.))
                model.rows = pyo.Constraint(range(20), rule=lambda m, i:
                    scale * sum(matrix[i, j]*m.x[j] for j in range(20)) == scale*rhs[i])
                model.obj = pyo.Objective(expr=sum(model.x.values()))
                model._mpisppy_probability = 1.
                sputils.attach_root_node(model, model.obj.expr, list(model.x.values()))
                scenario_metadata(model, 1)
                bound, values, _, _ = full_scenario_lp(model, {'sp_solver': 'highs'}, None)
                self.assertAlmostEqual(bound, sum(target))
                np.testing.assert_allclose(values, target, atol=1e-10)

    def test_local_bootstrap_does_not_certify_infeasible_xbar(self):
        cache = {name: scenario(name) for name in ('a', 'b')}
        for name, model in cache.items():
            model.row.set_value(model.x+model.y >= (2.5 if name == 'a' else 1.5))
        cache['a'].y.setub(0.)
        metadata = {s: scenario_metadata(m, 2) for s, m in cache.items()}
        context = MasterBuildContext(('a', 'b'), ('ROOT:0',), {'a': None, 'b': None}, (), True, 0.)
        state, cuts = initialize(MPI.COMM_SELF, cache, metadata, context,
            {'sp_solver': 'highs', 'synchronous_stabilization': True},
            split_recourse)
        self.assertEqual(state[0].startup_lp_anchor, ((1.75,), None))
        self.assertTrue(all(cut.eta_coefficients for cut in cuts))
        result = state[0].evaluate_scenario(0, 1, (1.75,))
        self.assertEqual(result.status.value, 'infeasible')

    def test_local_bootstrap_does_not_evaluate_small_xbar_violation(self):
        for tolerance in (1e-9, 1e-4):
            with self.subTest(tolerance=tolerance):
                cache = {name: small_feasibility_scenario(name) for name in ('a', 'b')}
                metadata = {s: scenario_metadata(m, 2) for s, m in cache.items()}
                context = MasterBuildContext(('a', 'b'), ('ROOT:0',),
                    {'a': None, 'b': None}, (), True, 0.)
                options = {'sp_solver': 'highs', 'synchronous_stabilization': True,
                           'cut_tolerance': tolerance, 'feasibility_tolerance': tolerance}
                state, cuts = initialize(MPI.COMM_SELF, cache, metadata, context, options, split_recourse)
                self.assertNotIn('startup_termination', options)
                self.assertEqual(state[0].startup_lp_anchor, ((5e-7,), None))
                self.assertTrue(all(cut.eta_coefficients for cut in cuts))
                feasibility = state[0].evaluate_scenario(1, 1, (5e-7,)).cut
                self.assertEqual(feasibility.scenario_id, 'b')
                self.assertAlmostEqual(feasibility.violation({'ROOT:0': 5e-7}, {}), 5e-7, delta=1e-12)
                self.assertAlmostEqual(feasibility.violation({'ROOT:0': 0.}, {}), 0., delta=1e-12)

    def test_fixed_first_stage_cost_is_not_absorbed_into_recourse(self):
        for maximizing in (False, True):
            m = scenario('a', maximizing)
            m.x.fix(2)
            m.y.set_value(1)
            scenario_metadata(m, 2)
            coordinates = pyo.ConcreteModel()
            coordinates.x = pyo.Var()
            split_recourse(m, {'ROOT:0': coordinates.x})
            # Only the original constant and recourse variable cost remain.
            self.assertAlmostEqual(pyo.value(m.obj), .25*((-2 if maximizing else 2) + 3))

    def test_bootstrap_pools_keep_both_rounds_and_delivery_history(self):
        state, cuts, _ = self.initialize()
        pools = state[3]
        self.assertEqual(set(pools), {'a', 'b'})
        self.assertEqual(len(cuts), 4)  # N=1 still admits separate WS and xbar rounds.
        self.assertIs(pools['a'].coordinates, pools['b'].coordinates)
        for name, pool in pools.items():
            self.assertEqual(len(pool), 2)
            self.assertEqual({row.cut_id for row in pool._rows}, {c.cut_id for c in cuts if c.scenario_id == name})
            self.assertTrue(all(row.delivery == 'delivered' for row in pool._rows))

    def test_full_scenario_retains_original_rows_bounds_fixes_and_cost(self):
        m = scenario('a')
        m.x.fix(2)
        scenario_metadata(m, 2)
        bound, values, _, _ = full_scenario_lp(m, {'sp_solver': 'highs'}, None)
        self.assertEqual(bound, 4.)
        self.assertEqual(values, (2.,))
        self.assertTrue(m.x.is_integer())
        self.assertTrue(m.x.fixed)
        self.assertEqual(pyo.value(m.obj), 4.)

    def test_unbounded_lp_requires_safe_fallback_and_is_not_integer_unboundedness(self):
        m = scenario('a')
        m.obj.set_value(-m.y)
        scenario_metadata(m, 2)
        with self.assertRaisesRegex(RuntimeError, 'does not prove'):
            full_scenario_lp(m, {'sp_solver': 'highs'}, None)
        bound, _, _, _ = full_scenario_lp(m, {'sp_solver': 'highs'}, -100.)
        self.assertIsNone(bound)

    def test_optimal_startup_rejects_stale_or_incomplete_primal(self):
        for fresh_record in (False, True):
            m = scenario('a')
            m.x.set_value(2)
            m.y.set_value(10)
            scenario_metadata(m, 2)
            result = SolverResults()
            result.solver.termination_condition = pyo.TerminationCondition.optimal
            result.problem.lower_bound = 4.
            if fresh_record:
                result.solution.add().status = SolutionStatus.feasible
            solver = Mock(options={})
            solver.solve.return_value = result
            with patch('mpisppy.utils.lshaped.startup.pyo.SolverFactory', return_value=solver), \
                 patch.object(m.solutions, 'load_from'):
                with self.assertRaisesRegex(RuntimeError, 'fresh primal|incomplete primal'):
                    full_scenario_lp(m, {'sp_solver': 'fake'}, None)
            self.assertTrue(m.x.is_integer())

    def test_startup_rejects_bound_above_fresh_primal(self):
        m = scenario('a')
        scenario_metadata(m, 2)
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.optimal
        result.problem.lower_bound = 100.
        result.solution.add().status = SolutionStatus.feasible
        solver = Mock(options={})
        solver.solve.return_value = result
        def load(*args):
            m.x.set_value(2.)
            m.y.set_value(0.)
        with patch('mpisppy.utils.lshaped.startup.pyo.SolverFactory', return_value=solver), \
             patch.object(m.solutions, 'load_from', load):
            with self.assertRaisesRegex(RuntimeError, 'bound exceeds'):
                full_scenario_lp(m, {'sp_solver': 'fake'}, None)

    def test_persistent_startup_incrementally_reuses_instance(self):
        self._check_persistent_startup('gurobi_persistent')

    def test_xpress_persistent_startup_incrementally_reuses_instance(self):
        self._check_persistent_startup('xpress_persistent')

    def test_cplex_persistent_startup_incrementally_reuses_instance(self):
        self._check_persistent_startup('cplex_persistent')

    def _check_persistent_startup(self, solver_name):
        solver = pyo.SolverFactory(solver_name)
        if not solver.available(exception_flag=False):
            self.skipTest(f'{solver_name} unavailable')
        cls = type(solver)
        counts = dict.fromkeys(('set_instance', 'update_var', 'add_constraint', 'set_objective'), 0)
        originals = {name: getattr(cls, name) for name in counts}
        def wrapper(name):
            def call(instance, *args, **kwargs):
                counts[name] += 1
                return originals[name](instance, *args, **kwargs)
            return call
        from contextlib import ExitStack
        with ExitStack() as stack:
            for name in counts:
                stack.enter_context(patch.object(cls, name, wrapper(name)))
            state, cuts, _ = self.initialize(solver=solver_name)
            for i in range(2):
                state[0].evaluate_scenario(i, 1, (1.,))
        for data in state[0].subproblem_data:
            self.assertIs(data.subproblem.y.domain, pyo.NonNegativeReals)
            self.assertEqual(data.subproblem.y.bounds, (0, None))
            self.assertFalse(hasattr(data.subproblem, '_mpisppy_lshaped_bound_cons'))
            self.assertIsNone(data.l1_subproblem)
        self.assertEqual(counts['set_instance'], 2)
        self.assertGreaterEqual(counts['update_var'], 4)
        self.assertGreater(counts['add_constraint'], 0)
        self.assertGreaterEqual(counts['set_objective'], 2)
        self.assertEqual(len(cuts), 4)


class TestLPRecourseSwitch(unittest.TestCase):
    def test_automatic_tolerance_uses_global_gap_and_preserves_overrides(self):
        from mpisppy.utils.lshaped.defaults import resolve_lp_recourse_rel_tol
        self.assertEqual(resolve_lp_recourse_rel_tol({}), 1e-4)
        for gap, tolerance, expected in ((.01, 'auto', .01), (0., 'auto', 0.),
                (-1., 'auto', None), (.01, None, None), (-1., .002, .002), (.01, 0., 0.)):
            with self.subTest(gap=gap, tolerance=tolerance):
                c = self.coordinator(rel_gap=gap, lp_recourse_rel_tol=tolerance,
                    root_solver_options={'miprelstop': .5}, neighborhood_mipgap=.9)
                self.assertEqual(c.options['lp_recourse_rel_tol'], expected)
                # A changing global/solver tolerance must not retune the
                # already resolved LP switching signal during this run.
                c.options['rel_gap'] = .75
                self.assertEqual(c.options['lp_recourse_rel_tol'], expected)
        for bad in ('invalid', -1., float('inf'), float('nan')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve_lp_recourse_rel_tol({'lp_recourse_rel_tol': bad})

    def test_automatic_signal_keeps_three_consecutive_qualifying_rounds(self):
        for gap, switch in ((.001, True), (.0001, False), (-1., False), (0., False)):
            c = self.coordinator(rel_gap=gap, lp_recourse_rel_tol='auto')
            for i in range(3):
                self.observe(c)
                self.assertEqual(c.switch_to_mip, switch and i == 2)
        c = self.coordinator(rel_gap=0., lp_recourse_rel_tol='auto')
        for i in range(3):
            self.observe(c, etas=(1., 1.))
            self.assertEqual(c.switch_to_mip, i == 2)

    def coordinator(self, **options):
        settings = dict(lp_recourse_rel_tol=.001, lp_recourse_window=3,
                        lp_stall_window=0, lp_max_iter=100)
        settings.update(options)
        context = MasterBuildContext(('a', 'b'), ('ROOT:0',), {'a': 0., 'b': 0.}, (), True, 0.)
        return Coordinator(SimpleNamespace(options=settings, context=context,
                                           is_minimizing=True, lshaped_diagnostics={}))

    def observe(self, c, objectives=(1., 1.), etas=(.95, .95), **changes):
        candidate = MasterCandidate(c.iterations+1, (.5,), etas, phase='lp',
            master_cost=100., outer_bound=-1000., incumbent_eligible=False, **changes)
        results = tuple(SimpleNamespace(scenario_id=s, objective=q,
            status=SimpleNamespace(value='optimal' if q is not None else 'infeasible'))
            for s, q in zip(('a', 'b'), objectives))
        c.record(candidate, results, violated=True)

    def test_consecutive_same_point_error_ignores_outer_bound_and_does_not_certify(self):
        c = self.coordinator()
        for i in range(3):
            self.observe(c)
            self.assertEqual(c.switch_to_mip, i == 2)
        self.assertEqual(c.lp_switch_reason, 'recourse_underestimation')
        self.assertAlmostEqual(c.owner.lshaped_diagnostics['lp_recourse']['positive_error'], .1)
        self.assertIsNone(c.upper)  # Fractional evaluations are not incumbents.

    def test_bad_missing_infeasible_or_stabilized_round_breaks_window(self):
        for changes in (dict(objectives=(10., 1.)), dict(objectives=(None, 1.)),
                        dict(objectives=(1.,)), dict(source='stabilized_master'),
                        dict(screening_values=(.6,), screening_eta_values=(.95, .95))):
            with self.subTest(changes=changes):
                c = self.coordinator()
                self.observe(c)
                self.observe(c, **changes)
                self.assertEqual(c.lp_recourse_streak, 0)
                self.observe(c)
                self.observe(c)
                self.assertFalse(c.switch_to_mip)
                self.observe(c)
                self.assertTrue(c.switch_to_mip)

    def test_group_errors_take_positive_parts_after_aggregation(self):
        for grouped in (False, True):
            c = self.coordinator(lp_recourse_rel_tol=0., lp_recourse_abs_tol=1., lp_recourse_window=1)
            if grouped:
                c.owner.context = replace(c.owner.context, aggregation_groups=(('all', ('a', 'b')),))
            self.observe(c, objectives=(3., 5.), etas=(7.,) if grouped else (7., 0.))
            self.assertEqual(c.switch_to_mip, grouped)  # E+=5 separately, 1 in a shared eta.

    def test_heuristic_does_not_count_and_selected_feasibility_resets(self):
        c = self.coordinator(lp_recourse_window=2)
        self.observe(c)
        heuristic = MasterCandidate(1, (1.,), (1., 1.), phase='incumbent', source='neighborhood')
        c.observe(heuristic, heuristic=True)
        self.assertEqual(c.lp_recourse_streak, 1)
        candidate = MasterCandidate(2, (.5,), (.95, .95), phase='lp', master_cost=100.)
        c.observe(candidate, violated=True, recourse_feasible=False)
        self.assertEqual(c.lp_recourse_streak, 0)

    def test_disabled_signal_and_iteration_cap(self):
        c = self.coordinator(lp_recourse_rel_tol=None, lp_max_iter=3)
        for _ in range(3):
            self.observe(c)
        self.assertEqual(c.lp_recourse_streak, 0)
        self.assertEqual(c.lp_switch_reason, 'iteration_limit')

    def test_raw_evaluation_after_stabilized_lp_counts_once_per_round(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                c = self.coordinator(lp_recourse_window=2)
                if grouped:
                    c.owner.context = replace(c.owner.context, aggregation_groups=(('all', ('a', 'b')),))
                trial_etas = (1.,) if grouped else (.5, .5)
                raw_etas = (1.9,) if grouped else (.95, .95)
                for i in range(2):
                    trial = MasterCandidate(2*i+1, (.25,), trial_etas, phase='lp',
                        source='stabilized_master', master_cost=100., incumbent_eligible=False,
                        screening_values=(.5,), screening_eta_values=raw_etas)
                    c.observe(trial, violated=True)
                    self.assertFalse(c.switch_to_mip)
                    raw = MasterCandidate(2*i+2, (.5,), raw_etas, phase='incumbent',
                        source='master_evaluation', master_cost=100., incumbent_eligible=False)
                    results = tuple(SimpleNamespace(scenario_id=s, objective=1.,
                        status=SimpleNamespace(value='optimal')) for s in ('a', 'b'))
                    c.record(raw, results)
                    self.assertEqual(c.switch_to_mip, i == 1)
                    self.assertEqual(c.iterations, i+1)
                self.assertEqual(c.lp_switch_reason, 'recourse_underestimation')
                self.assertIsNone(c.upper)

    def test_unmatched_raw_point_does_not_qualify(self):
        c = self.coordinator(lp_recourse_window=1)
        trial = MasterCandidate(1, (.25,), (.5, .5), phase='lp',
            source='stabilized_master', screening_values=(.5,), screening_eta_values=(.95, .95))
        c.observe(trial, violated=True)
        raw = MasterCandidate(2, (.6,), (.95, .95), phase='incumbent',
            source='master_evaluation', master_cost=100., incumbent_eligible=False)
        c.observe(raw)
        self.assertFalse(c.switch_to_mip)
        self.assertEqual(c.lp_recourse_streak, 0)

    def test_internal_minimization_scaling_for_maximization_and_embeddings(self):
        c = self.coordinator(lp_recourse_window=1)
        c.owner.is_minimizing = False
        c.owner.context = replace(c.owner.context, scenario_names=('embedded', 'a', 'b'),
                                  embedded_scenarios=('embedded',))
        self.observe(c, objectives=(-10., -10.), etas=(-10.02, -10.02))
        self.assertEqual(c.lp_switch_reason, 'recourse_underestimation')
        self.assertIsNone(c.upper)


class TestLPPhase(unittest.TestCase):
    def test_default_caps_are_unlimited_and_recourse_error_controls_switch(self):
        ctx = MasterBuildContext(('s',), ('ROOT:0',), {'s': 0.}, (), True, 0.)
        c = Coordinator(SimpleNamespace(options={}, context=ctx, is_minimizing=True))
        for iteration in range(150):
            candidate = MasterCandidate(iteration+1, (.5,), (0.,), phase='lp',
                master_cost=0., outer_bound=0., incumbent_eligible=False)
            results = (SimpleNamespace(scenario_id='s', objective=1.,
                status=SimpleNamespace(value='optimal')),)
            c.record(candidate, results, violated=True)
        self.assertIsNone(c.termination)
        self.assertFalse(c.switch_to_mip)
        for i in range(3):
            candidate = MasterCandidate(151+i, (.5,), (.99995,), phase='lp',
                master_cost=0., outer_bound=0., incumbent_eligible=False)
            c.record(candidate, results, violated=True)
            self.assertEqual(c.switch_to_mip, i == 2)
        self.assertEqual(c.lp_switch_reason, 'recourse_underestimation')
        self.assertFalse(c.lp_points)

    def coordinator(self, **options):
        settings = dict(max_iter=100, lp_max_iter=10, lp_stall_window=0,
                        lp_recourse_rel_tol=None)
        settings.update(options)
        return Coordinator(SimpleNamespace(options=settings, is_minimizing=True))

    def record(self, coordinator, bound=1., violated=True, eligible=False, *,
               values=(.5,), etas=(), screening_values=(), screening_etas=(), feasible=True):
        candidate = MasterCandidate(coordinator.iterations+1, values, etas, phase='lp',
                                    outer_bound=bound, master_cost=100., incumbent_eligible=eligible,
                                    screening_values=screening_values, screening_eta_values=screening_etas)
        results = () if feasible else (SimpleNamespace(status=SimpleNamespace(value='infeasible')),)
        coordinator.record(candidate, results, violated=violated)

    def test_cap_and_no_cut_transition_without_fractional_incumbent(self):
        c = self.coordinator(lp_max_iter=2)
        self.record(c, 0.)
        self.assertFalse(c.switch_to_mip)
        self.record(c, 1.)
        self.assertTrue(c.switch_to_mip)
        self.assertIsNone(c.termination)
        self.assertIsNone(c.upper)
        c = self.coordinator()
        self.record(c, 0., violated=False)
        self.assertTrue(c.switch_to_mip)
        self.assertIsNone(c.termination)

    def test_solution_stability_is_independent_of_bound_stability(self):
        c = self.coordinator(lp_stall_window=2)
        for x in (0., .5, 1.):
            self.record(c, values=(x,))  # Identical bounds, different policies.
            self.assertFalse(c.switch_to_mip)
        c = self.coordinator(lp_stall_window=2)
        self.record(c, 1.)
        self.record(c, 2.)
        self.assertFalse(c.switch_to_mip)
        self.record(c, 3.)  # Changing bounds do not invalidate stable coordinates.
        self.assertTrue(c.switch_to_mip)
        self.assertEqual(c.lp_switch_reason, 'solution_stable')

    def test_eta_movement_and_cycles_prevent_stability(self):
        c = self.coordinator(lp_stall_window=2)
        for eta in (0., 1., 0.):
            self.record(c, etas=(eta,))
            self.assertFalse(c.switch_to_mip)
        c = self.coordinator(lp_stall_window=2)
        for x in (0., 1., 0.):
            self.record(c, values=(x,))
            self.assertFalse(c.switch_to_mip)

    def test_uses_raw_master_coordinates_not_smoothed_trials(self):
        c = self.coordinator(lp_stall_window=2)
        for x in (0., .5, 1.):
            self.record(c, screening_values=(x,), screening_etas=(0.,), etas=(0.,))
        self.assertFalse(c.switch_to_mip)
        c = self.coordinator(lp_stall_window=2)
        for x in (0., .5, 1.):
            self.record(c, values=(x,), etas=(x,), screening_values=(.5,), screening_etas=(0.,))
        self.assertTrue(c.switch_to_mip)

    def test_infeasible_window_prevents_stall_but_not_iteration_cap(self):
        c = self.coordinator(lp_stall_window=2, lp_max_iter=6)
        for feasible in (True, False, True, True):
            self.record(c, feasible=feasible)
            self.assertFalse(c.switch_to_mip)
        self.record(c)
        self.assertTrue(c.switch_to_mip)
        c = self.coordinator(lp_stall_window=2, lp_max_iter=3)
        for _ in range(3):
            self.record(c, feasible=False, violated=False)
        self.assertEqual(c.lp_switch_reason, 'iteration_limit')

    def test_coordinate_width_scaling_and_separate_eta_scaling(self):
        c = self.coordinator(lp_stall_window=2)
        c.owner.context = SimpleNamespace(first_stage_bounds=((1e6, 1e6+1.),))
        for delta in (0., .1, 0.):
            self.record(c, values=(1e6+delta,), etas=(1e9,))
        self.assertFalse(c.switch_to_mip)  # Large coordinate/eta levels cannot hide x motion.
        c = self.coordinator(lp_stall_window=2, lp_stall_abs_tol=.001, lp_stall_rel_tol=.01)
        c.owner.context = SimpleNamespace(first_stage_bounds=((0., 100.),))
        for x, eta in ((20., 1000.), (20.5, 1005.), (20., 1000.)):
            self.record(c, values=(x,), etas=(eta,))
        self.assertTrue(c.switch_to_mip)

    def test_disabled_stability_retains_no_history(self):
        c = self.coordinator(lp_stall_window=0)
        for _ in range(4):
            self.record(c)
        self.assertFalse(c.switch_to_mip)
        self.assertEqual(len(c.lp_points), 0)

    def test_original_gap_can_terminate_lp_phase(self):
        c = self.coordinator()
        self.record(c, 100., violated=False, eligible=True)
        self.assertEqual(c.termination, 'optimal')

    def test_auxiliary_and_embedded_domains_are_relaxed_checked_and_restored(self):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(domain=pyo.Binary)
        m.aux = pyo.Var(domain=pyo.Integers, bounds=(0, 3))
        m.embedded = pyo.Block()
        m.embedded.x = pyo.Var(domain=pyo.Binary)
        m.row = pyo.Constraint(expr=m.aux >= .5)
        m.obj = pyo.Objective(expr=m.x + m.aux + m.embedded.x)
        descriptor = MasterDescriptor(m, {'ROOT:0': m.x}, {}, actual_cost=lambda: pyo.value(m.obj))
        validation = MasterValidationCache(descriptor)
        state = MasterSolverState(descriptor, 'highs')
        owner = SimpleNamespace(options={}, descriptor=descriptor, validation_cache=validation,
                                prepare_solver=lambda: state)
        self.assertTrue(state.start_lp_phase())
        self.assertEqual(m.x.bounds, (0, 1))
        self.assertTrue(solve_master(owner).has_primal)
        self.assertFalse(validation.original_domains_feasible(1e-6))
        state.finish_lp_phase()
        self.assertTrue(m.x.is_binary())
        self.assertTrue(m.aux.is_integer())
        self.assertTrue(m.embedded.x.is_binary())
        self.assertTrue(solve_master(owner).has_primal)
        self.assertEqual(m.aux.value, 1.)
        self.assertTrue(validation.original_domains_feasible(1e-6))


if __name__ == '__main__':
    unittest.main()
