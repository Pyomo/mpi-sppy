###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Fresh solver results, bound certification, and cached original-policy checks."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo
from pyomo.opt import SolutionStatus, SolverStatus
from pyomo.opt.results import SolverResults

from mpisppy.opt.lshaped_driver import (
    Coordinator,
    MasterValidationCache,
    _master_candidate,
    solve_master,
    tighten_master_mip_gap,
    tighten_mip_gap,
)
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus, ScenarioEvaluation
from mpisppy.utils.lshaped.master import MasterDescriptor, MasterSolverState
from mpisppy.utils.lshaped.protocol import MasterCandidate


def master():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0, 3), domain=pyo.Integers, initialize=2)
    model.unused = pyo.Var(bounds=(1, 5))
    model.row = pyo.Constraint(expr=model.x >= 1)
    model.obj = pyo.Objective(expr=model.x)
    descriptor = MasterDescriptor(model, {"ROOT:0": model.x}, {}, actual_cost=lambda: pyo.value(model.x))
    return model, descriptor


class TestMasterResult(unittest.TestCase):
    def test_integrality_tolerance_is_separate_from_row_and_bound_feasibility(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, 1.)
        state.solve().solution.add().status = SolutionStatus.feasible
        state.persistent = True
        state.solver = SimpleNamespace(load_vars=lambda: model.x.set_value(1. + 3.3146e-6, skip_validation=True))
        owner.options['original_integer_indices'] = (0,)
        outcome = solve_master(owner)
        candidate = _master_candidate(owner, 1, outcome, 1., phase='mip', source='master')
        self.assertTrue(candidate.incumbent_eligible)
        owner.options['integrality_tolerance'] = 1e-6
        self.assertFalse(_master_candidate(owner, 2, outcome, 1., phase='mip', source='master').incumbent_eligible)
        self.assertTrue(solve_master(owner).has_primal)
        cache = owner.validation_cache
        for value in (1.-3.3146e-6, 3.+3.3146e-6, 1.+2e-5):
            model.x.set_value(value, skip_validation=True)
            self.assertFalse(cache.feasible(1e-6))

    def fake_owner(self, condition, bound=0.):
        model, descriptor = master()
        result = SolverResults()
        result.solver.termination_condition = condition
        state = SimpleNamespace(model=model, persistent=False, solve=lambda **kwargs: result,
                                outer_bound=lambda result: bound)
        owner = SimpleNamespace(descriptor=descriptor, options={}, prepare_solver=lambda: state)
        return owner, state, model

    def test_no_primal_limit_never_uses_old_values(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.maxTimeLimit, -.5)
        outcome = solve_master(owner)
        self.assertFalse(outcome.has_primal)
        self.assertEqual(outcome.termination, "master_limit")
        self.assertEqual(outcome.outer_bound, -.5)
        self.assertEqual(model.x.value, 2)  # present, but never advertised as fresh

    def test_small_bound_overshoots_publish_corrected_point_and_cost(self):
        for persistent in (False, True):
            for value, expected in ((-6.91e-7, 0.), (3.+6.91e-7, 3.), (.2, .2),
                                    (-2e-6, -2e-6), (3.+2e-6, 3.+2e-6)):
                with self.subTest(persistent=persistent, value=value):
                    owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, -1.)
                    model.x.domain = pyo.Reals
                    model.row.deactivate()
                    model.obj.set_value(3.+1e6*model.x)
                    owner.descriptor.actual_cost = lambda: pyo.value(model.obj)
                    state.solve().solution.add().status = SolutionStatus.feasible
                    state.persistent = persistent
                    def load(*args, **kwargs):
                        model.x.set_value(value, skip_validation=True)
                    state.solver = SimpleNamespace(load_vars=load)
                    with patch.object(model.solutions, 'load_from', side_effect=load):
                        outcome = solve_master(owner)
                    candidate = _master_candidate(owner, 1, outcome, outcome.outer_bound,
                                                  phase='lp', source='master')
                    self.assertEqual(candidate.values, (expected,))
                    self.assertEqual(candidate.master_cost, 3.+1e6*expected)
                    self.assertEqual(candidate.outer_bound, -1.)
                    self.assertEqual(dict(owner.validation_cache.snapshot())['x'], expected)

    def test_solver_bound_uses_unclipped_primal_but_candidate_uses_clipped_cost(self):
        for persistent in (False, True):
            for value, coefficient, constant, expected in (
                    (1.+5e-7, 1000., -900., 1.), (-5e-7, -1000., 100., 0.)):
                with self.subTest(persistent=persistent, value=value):
                    bound = coefficient*value + constant
                    owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, bound)
                    model.x.domain = pyo.Reals
                    model.x.setub(1.)
                    model.row.deactivate()
                    model.obj.set_value(coefficient*model.x + constant)
                    owner.descriptor.actual_cost = lambda: pyo.value(model.obj)
                    state.solve().solution.add().status = SolutionStatus.feasible
                    state.persistent = persistent
                    def load(*args, **kwargs):
                        model.x.set_value(value, skip_validation=True)
                    state.solver = SimpleNamespace(load_vars=load)
                    with patch.object(model.solutions, 'load_from', side_effect=load):
                        outcome = solve_master(owner)
                    self.assertTrue(outcome.has_primal)
                    self.assertTrue(outcome.point_feasible)
                    self.assertEqual(outcome.outer_bound, bound)
                    candidate = _master_candidate(owner, 1, outcome, bound, phase='lp', source='master')
                    self.assertEqual(candidate.values, (expected,))
                    self.assertEqual(candidate.master_cost, 100.)
                    self.assertGreater(bound-candidate.master_cost, 1e-6*abs(candidate.master_cost))

    def test_bound_above_unclipped_primal_is_still_rejected(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, 4.)
        state.solve().solution.add().status = SolutionStatus.feasible
        state.persistent = True
        state.solver = SimpleNamespace(
            load_vars=lambda: model.x.set_value(3.+5e-7, skip_validation=True))
        with self.assertRaisesRegex(RuntimeError, 'Master solver bound exceeds its primal objective'):
            solve_master(owner)

    def test_clipping_rejects_infeasible_incumbent_and_reference_without_stopping(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, -1.)
        model.x.domain = pyo.Reals
        model.row.set_value(1e6*model.x + .691 == 0.)
        state.solve().solution.add().status = SolutionStatus.feasible
        state.persistent = True
        state.solver = SimpleNamespace(
            load_vars=lambda: model.x.set_value(-6.91e-7, skip_validation=True))
        outcome = solve_master(owner)
        self.assertTrue(outcome.has_primal)
        self.assertFalse(outcome.point_feasible)
        candidate = _master_candidate(owner, 1, outcome, outcome.outer_bound,
                                      phase='lp', source='master')
        self.assertEqual(candidate.values, (0.,))
        self.assertFalse(candidate.incumbent_eligible)
        self.assertFalse(candidate.reference_eligible)
        self.assertTrue(candidate.generate_cuts)
        self.assertEqual(candidate.outer_bound, -1.)
        coordinator = Coordinator(SimpleNamespace(options={}, is_minimizing=True))
        coordinator.certify(candidate, [ScenarioEvaluation('s', 1, EvaluationStatus.OPTIMAL, 'optimal', 1.)])
        self.assertIsNone(coordinator.incumbent_id)
        self.assertIsNone(coordinator.upper)
        self.assertEqual(model.x.value, 0.)
        # Explicit application fixes are not solver-generated overshoots.
        model.x.set_value(-6.91e-7, skip_validation=True)
        model.x.fix()
        self.assertTrue(solve_master(owner).has_primal)
        self.assertEqual(model.x.value, -6.91e-7)

    def test_clipped_point_eligibility_stays_with_saved_solve(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.optimal, -1.)
        model.x.domain = pyo.Reals
        model.row.set_value(1e6*model.x + model.unused == 1.)
        state.solve().solution.add().status = SolutionStatus.feasible
        state.persistent = True
        def load_bad():
            model.x.set_value(-5e-7, skip_validation=True)
            model.unused.set_value(1.5)
        state.solver = SimpleNamespace(load_vars=load_bad)
        rejected = solve_master(owner)
        snapshot = owner.validation_cache.snapshot()
        self.assertFalse(rejected.point_feasible)
        state.solver.load_vars = lambda: (model.x.set_value(-5e-7, skip_validation=True),
                                          model.unused.set_value(1.))
        accepted = solve_master(owner)
        self.assertTrue(accepted.point_feasible)
        candidate = _master_candidate(owner, 2, accepted, -1., phase='lp', source='master')
        self.assertTrue(candidate.incumbent_eligible)
        self.assertTrue(candidate.reference_eligible)
        # A prefetched solve must not overwrite the previous point's eligibility.
        owner.validation_cache.restore(snapshot)
        for source in ('master_evaluation', 'stabilized_master'):
            candidate = _master_candidate(owner, 3, rejected, -1., phase='lp', source=source)
            self.assertFalse(candidate.incumbent_eligible)
            self.assertFalse(candidate.reference_eligible)

    def test_scaled_solver_primal_is_accepted_without_absolute_row_rescan(self):
        rng = np.random.default_rng(0)
        matrix = rng.uniform(-1, 1, (20, 20))
        target = rng.uniform(-1, 1, 20)
        rhs = matrix @ target
        for scale in (1., 1e9):
            with self.subTest(scale=scale):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(range(20), bounds=(-5, 5))
                model.rows = pyo.Constraint(range(20), rule=lambda m, j:
                    sum(float(scale*matrix[j, i])*m.x[i] for i in m.x) == float(scale*rhs[j]))
                model.obj = pyo.Objective(expr=sum(model.x.values()))
                descriptor = MasterDescriptor(model, dict(model.x.items()), {},
                                              actual_cost=lambda: pyo.value(model.obj))
                state = MasterSolverState(descriptor, 'highs')
                owner = SimpleNamespace(descriptor=descriptor, options={}, prepare_solver=lambda: state)
                self.assertTrue(solve_master(owner).has_primal)
                np.testing.assert_allclose([v.value for v in model.x.values()], target, atol=1e-10)

    def test_optimal_without_fresh_solution_is_error(self):
        owner, _, _ = self.fake_owner(pyo.TerminationCondition.optimal)
        with self.assertRaisesRegex(RuntimeError, "fresh primal"):
            solve_master(owner)

    def test_other_with_feasible_solution_preserves_solver_bound(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.other, .5)
        state.solve().solution.add().status = SolutionStatus.feasible
        state.persistent = True
        state.solver = SimpleNamespace(load_vars=lambda: model.x.set_value(1.))
        outcome = solve_master(owner)
        self.assertTrue(outcome.has_primal)
        self.assertEqual(outcome.termination, "limit")
        self.assertEqual(outcome.outer_bound, .5)
        self.assertEqual(model.x.value, 1.)

    def test_pyomo_optimal_termination_variants(self):
        for condition in (pyo.TerminationCondition.locallyOptimal,
                          pyo.TerminationCondition.globallyOptimal):
            with self.subTest(condition=condition):
                owner, state, model = self.fake_owner(condition, 1.)
                state.solve().solution.add().status = SolutionStatus.optimal
                state.persistent = True
                state.solver = SimpleNamespace(load_vars=lambda: model.x.set_value(1.))
                outcome = solve_master(owner)
                self.assertEqual(outcome.termination, 'optimal')
                self.assertTrue(outcome.has_primal)
                self.assertEqual(outcome.outer_bound, 1.)

    def test_unusable_solution_records_are_not_loaded(self):
        for status in (SolutionStatus.unknown, SolutionStatus.infeasible):
            with self.subTest(status=status):
                owner, state, model = self.fake_owner(pyo.TerminationCondition.maxTimeLimit, .5)
                state.solve().solution.add().status = status
                outcome = solve_master(owner)
                self.assertFalse(outcome.has_primal)
                self.assertEqual(outcome.outer_bound, .5)
                self.assertEqual(model.x.value, 2.)

    def test_aborted_error_retains_bound_without_loading_unknown_primal(self):
        owner, state, model = self.fake_owner(pyo.TerminationCondition.error, -.5)
        result = state.solve()
        result.solver.status = SolverStatus.aborted
        result.solution.add().status = SolutionStatus.unknown
        with patch.object(model.solutions, 'load_from') as load:
            outcome = solve_master(owner)
        load.assert_not_called()
        self.assertEqual(outcome.termination, 'master_limit')
        self.assertEqual(outcome.outer_bound, -.5)
        self.assertFalse(outcome.has_primal)
        self.assertEqual(model.x.value, 2.)

    def test_solver_exception_propagates(self):
        owner, state, _ = self.fake_owner(pyo.TerminationCondition.error)
        with patch.object(state, 'solve', side_effect=RuntimeError('solver call failed')):
            with self.assertRaisesRegex(RuntimeError, 'solver call failed'):
                solve_master(owner)

    def test_xpress_node_limit_retains_real_bound_without_incumbent(self):
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        model = pyo.ConcreteModel()
        model.x = pyo.Var(range(200), domain=pyo.Binary, initialize=0)
        rng = np.random.default_rng(42)
        costs = rng.integers(1, 100, 200)
        matrix = rng.integers(1, 100, (30, 200))
        model.obj = pyo.Objective(expr=-sum(int(costs[i])*model.x[i] for i in model.x))
        model.rows = pyo.Constraint(range(30), rule=lambda m, j:
            sum(int(matrix[j, i])*m.x[i] for i in m.x) <= int(sum(matrix[j])*.4))
        descriptor = MasterDescriptor(model, dict(model.x.items()), {},
                                      actual_cost=lambda: pyo.value(model.obj))
        state = MasterSolverState(descriptor, 'xpress_persistent',
            dict(threads=1, maxnode=0, heuremphasis=0,
                 heursearchrootselect=0, heurbeforelp=0))
        owner = SimpleNamespace(descriptor=descriptor, options={}, prepare_solver=lambda: state)
        outcome = solve_master(owner)
        self.assertEqual(outcome.termination, 'master_limit')
        self.assertFalse(outcome.has_primal)
        self.assertTrue(np.isfinite(outcome.outer_bound))
        self.assertLess(outcome.outer_bound, 0.)
        self.assertEqual(outcome.outer_bound, state.last_result.problem.lower_bound)
        self.assertTrue(all(v.value == 0 for v in model.x.values()))

    def test_unbounded_master_is_only_unbounded_relaxation(self):
        owner, _, _ = self.fake_owner(pyo.TerminationCondition.unbounded)
        self.assertEqual(solve_master(owner).termination, "unbounded_relaxation")

    def test_nan_bound_is_fatal_even_at_a_solve_limit(self):
        owner, state, _ = self.fake_owner(pyo.TerminationCondition.maxTimeLimit)
        def invalid(result):
            raise RuntimeError("Master solver returned a NaN outer bound")
        state.outer_bound = invalid
        with self.assertRaisesRegex(RuntimeError, "NaN"):
            solve_master(owner)

    def test_cached_discovery_and_cuids_survive_repeated_solves(self):
        model, descriptor = master()
        state = MasterSolverState(descriptor, "highs")
        owner = SimpleNamespace(descriptor=descriptor, options={}, prepare_solver=lambda: state)
        first = solve_master(owner)
        self.assertTrue(first.has_primal)
        cache = owner.validation_cache
        cut = CutRecord("a:1", "a", 1, 2., ("ROOT:0",), (-1.,))
        state.install_cut(cut)
        cache.add_cut(cut)
        with patch("mpisppy.opt.lshaped_driver.generate_standard_repn", side_effect=AssertionError("repeated tree walk")), \
             patch("mpisppy.opt.lshaped_driver.ComponentUID", side_effect=AssertionError("repeated CUID")):
            second = solve_master(owner)
            saved = cache.snapshot()
            cache.restore(saved)
        self.assertTrue(second.has_primal)
        self.assertIs(owner.validation_cache, cache)
        self.assertEqual(len(cache.rows), 1)  # no accumulated cut rescanning
        self.assertEqual(model.x.value, 2.)

    def test_startup_cuts_do_not_enter_original_policy_cache(self):
        model, descriptor = master()
        state = MasterSolverState(descriptor, "highs")
        cut = CutRecord("a:startup", "a", 0, 2., ("ROOT:0",), (-1.,))
        state.install_cut(cut)
        owner = SimpleNamespace(descriptor=descriptor, options={}, initial_cuts=(cut,),
                                prepare_solver=lambda: state)
        self.assertTrue(solve_master(owner).has_primal)
        self.assertEqual(owner.validation_cache.rows, (model.row,))
        self.assertEqual(model.x.value, 2.)

    def test_zero_coefficients_do_not_require_omitted_solver_values(self):
        model, descriptor = master()
        descriptor.first_stage_variables["ROOT:1"] = model.unused
        model.obj.set_value(model.x + 0*model.unused)
        model.zero = pyo.Constraint(expr=model.x + 0*model.unused >= 1)
        cache = MasterValidationCache(descriptor)
        cache.add_cut(CutRecord("a:1", "a", 1, 2., ("ROOT:0", "ROOT:1"), (-1., 0.)))
        # File-based solvers omit variables that have no nonzero coefficients.
        cache.clear_unfixed_values()
        model.x.set_value(2.)
        cache.complete_unused_variables()
        self.assertEqual(model.unused.value, 1.)
        self.assertTrue(cache.feasible(1e-6))


class TestCoordinator(unittest.TestCase):
    def owner(self, minimizing=True):
        return SimpleNamespace(is_minimizing=minimizing, options={"max_iter": 2, "rel_gap": 0., "abs_gap": 1e-6},
                               context=SimpleNamespace(variable_ids=("ROOT:0",), eta_ids=("a",),
                                                       aggregation_groups=()), decomposed_scenarios=("a",))

    def evaluation(self, candidate, objective):
        cut = CutRecord(f"a:{candidate}", "a", candidate, objective, ("ROOT:0",), (0.,), (("a", -1.),))
        return ScenarioEvaluation("a", candidate, EvaluationStatus.OPTIMAL, "optimal", cut, objective)

    def test_interrupted_optional_recourse_preserves_incumbent_and_continues(self):
        for source in ('external', 'neighborhood', 'master_evaluation'):
            with self.subTest(source=source):
                coordinator = Coordinator(self.owner())
                coordinator.certify(MasterCandidate(1, (0.,), (0.,), master_cost=0.),
                                    (self.evaluation(1, 10.),))
                candidate = MasterCandidate(2, (1.,), (0.,), phase='incumbent',
                                            source=source, master_cost=4.)
                interrupted = ScenarioEvaluation('a', 2, EvaluationStatus.INTERRUPTED, 'maxTimeLimit')
                coordinator.record(candidate, (interrupted,))
                self.assertIsNone(coordinator.termination)
                self.assertEqual(coordinator.iterations, 0)
                self.assertEqual((coordinator.incumbent_id, coordinator.upper, coordinator.values),
                                 (1, 10., (0.,)))

    def test_interrupted_main_recourse_stops_cleanly(self):
        for phase in ('lp', 'mip'):
            with self.subTest(phase=phase):
                coordinator = Coordinator(self.owner())
                candidate = MasterCandidate(1, (0.,), (0.,), phase=phase)
                interrupted = ScenarioEvaluation('a', 1, EvaluationStatus.INTERRUPTED, 'maxTimeLimit')
                coordinator.record(candidate, (interrupted,))
                self.assertEqual(coordinator.termination, 'recourse_limit')

    def test_no_cut_mip_retries_once_then_stops_and_resets_after_separation(self):
        owner = self.owner()
        owner.options.update(abs_gap=-1., rel_gap=-1.)
        coordinator = Coordinator(owner)
        coordinator.lower, coordinator.upper = 100., 102.
        candidate = MasterCandidate(1, (0.,), (0.,), phase='mip')
        coordinator.conclude(candidate)
        self.assertIsNone(coordinator.termination)
        self.assertTrue(coordinator.retry_master_gap)
        coordinator.conclude(candidate)
        self.assertEqual(coordinator.termination, 'no_progress')
        coordinator.termination = None
        coordinator.conclude(candidate, violated=True)
        coordinator.conclude(candidate)
        self.assertTrue(coordinator.retry_master_gap)
        coordinator.conclude(candidate, expired=True)
        self.assertEqual(coordinator.termination, 'time_limit')

    def test_stabilized_mip_no_cut_trial_preserves_raw_recovery_and_retry_guard(self):
        owner = self.owner()
        owner.options.update(abs_gap=-1., rel_gap=-1.)
        coordinator = Coordinator(owner)
        coordinator.lower, coordinator.upper = 100., 102.
        trial = MasterCandidate(1, (.5,), (0.,), phase='mip', source='stabilized_master')
        raw = MasterCandidate(2, (0.,), (0.,), phase='mip', source='master')
        coordinator.conclude(trial, violated=False)
        self.assertIsNone(coordinator.termination)
        self.assertFalse(coordinator.retry_master_gap)
        coordinator.conclude(raw, violated=False)
        self.assertTrue(coordinator.retry_master_gap)
        coordinator.conclude(trial, violated=False)
        self.assertIsNone(coordinator.termination)
        coordinator.conclude(raw, violated=False)
        self.assertEqual(coordinator.termination, 'no_progress')
        coordinator.termination = None
        coordinator.conclude(trial, violated=True)
        coordinator.conclude(raw, violated=False)
        self.assertIsNone(coordinator.termination)
        self.assertTrue(coordinator.retry_master_gap)

    def test_negative_gap_tolerances_continue_after_crossing_until_other_limits(self):
        owner = self.owner()
        owner.options.update(abs_gap=-10., rel_gap=-1.)
        coordinator = Coordinator(owner)
        coordinator.lower = coordinator.upper = 10.
        self.assertFalse(coordinator.gap_met())
        coordinator.upper, coordinator.lower = 1e8, 1e8+2.
        self.assertFalse(coordinator.gap_met())
        candidate = MasterCandidate(1, (0.,), (0.,), phase='lp')
        coordinator.conclude(candidate)
        self.assertIsNone(coordinator.termination)
        coordinator.conclude(candidate, expired=True)
        self.assertEqual(coordinator.termination, 'time_limit')
        coordinator.conclude(candidate)
        self.assertEqual(coordinator.termination, 'time_limit')
        coordinator.termination = None
        coordinator.iterations = owner.options['max_iter']
        coordinator.conclude(candidate)
        self.assertEqual(coordinator.termination, 'iteration_limit')
        self.assertEqual((coordinator.lower, coordinator.upper), (1e8+2., 1e8))

    def test_worse_later_evaluation_preserves_best_incumbent(self):
        coordinator = Coordinator(self.owner())
        coordinator.record(MasterCandidate(1, (0.,), (0.,), master_cost=0., outer_bound=0.),
                           (self.evaluation(1, 10.),), violated=True)
        coordinator.record(MasterCandidate(2, (1.,), (0.,), master_cost=4., outer_bound=4.),
                           (self.evaluation(2, 8.),), violated=True)
        self.assertEqual(coordinator.incumbent_id, 1)
        self.assertEqual(coordinator.upper, 10.)
        self.assertEqual(coordinator.values, (0.,))
        self.assertEqual(coordinator.termination, "iteration_limit")

    def test_maximization_bound_and_objective_conversion(self):
        coordinator = Coordinator(self.owner(False))
        coordinator.record(MasterCandidate(1, (1.,), (0.,), master_cost=-7., outer_bound=5.),
                           (self.evaluation(1, 2.),))
        self.assertEqual(coordinator.as_dict()["inner_bound"], 5.)
        self.assertEqual(coordinator.as_dict()["outer_bound"], 5.)
        self.assertEqual(coordinator.termination, "optimal")



class TestAdaptiveMasterGap(unittest.TestCase):
    def owner(self, solver='xpress_persistent', **settings):
        state = SimpleNamespace(solver_name=solver, solver_options=settings,
                                solver_options_layers=[], current_solver_options={}, iteration=1)
        return SimpleNamespace(options={}, is_minimizing=True, prepare_solver=lambda: state,
                               lshaped_diagnostics={}), state

    def test_gap_cap_native_precedence_retry_and_monotone_tightening(self):
        from mpisppy.utils.sputils import translate_solver_options
        owner, state = self.owner(miprelstop=.01, mipabsstop=10.)
        tighten_master_mip_gap(owner, dict(inner_bound=None, outer_bound=10.))
        self.assertEqual(state.current_solver_options, {})
        tighten_master_mip_gap(owner, dict(inner_bound=120., outer_bound=100.))
        self.assertAlmostEqual(owner._master_absolute_gap, 1.)
        options = translate_solver_options(dict(state.solver_options, **state.current_solver_options), state.solver_name)
        self.assertEqual(options['miprelstop'], 0.)
        self.assertEqual(options['mipabsstop'], 1.)
        self.assertNotIn('mipabscutoff', options)
        tighten_master_mip_gap(owner, dict(inner_bound=101., outer_bound=100.))
        self.assertEqual(owner._master_absolute_gap, .5)
        tighten_master_mip_gap(owner, dict(inner_bound=101., outer_bound=100.), retry=True)
        self.assertEqual(owner._master_absolute_gap, .05)
        tighten_master_mip_gap(owner, dict(inner_bound=120., outer_bound=100.))
        self.assertEqual(owner._master_absolute_gap, .05)

    def test_neighborhood_uses_half_gap_and_its_own_relative_ceiling(self):
        from mpisppy.utils.sputils import translate_solver_options
        for solver in ('xpress_persistent', 'gurobi_persistent', 'cplex_persistent', 'highs'):
            with self.subTest(solver=solver):
                owner, state = self.owner(solver, mipgap=1e-4, threads=1)
                # The main master's adaptive setting does not disable the heuristic.
                owner.options['master_mipgap_ratio'] = 0.
                def update(inner, outer):
                    state.current_solver_options['mipgap'] = .05
                    tighten_mip_gap(owner, dict(inner_bound=inner, outer_bound=outer),
                        ratio=.5, relative_cap=.05, diagnostic_prefix='neighborhood')
                update(None, 100.)
                self.assertFalse(hasattr(owner, '_neighborhood_absolute_gap'))
                update(120., 100.)
                self.assertEqual(owner._neighborhood_absolute_gap, 5.)
                update(100.01, 100.)
                self.assertAlmostEqual(owner._neighborhood_absolute_gap, .005)
                update(120., 100.)
                self.assertAlmostEqual(owner._neighborhood_absolute_gap, .005)
                options = translate_solver_options(dict(state.solver_options,
                    **state.current_solver_options), solver)
                for key, value in translate_solver_options(
                        {'mipgap': 0., 'absgap': owner._neighborhood_absolute_gap}, solver).items():
                    self.assertEqual(options[key], value)
                self.assertIn('neighborhood_mip_gaps', owner.lshaped_diagnostics)
                self.assertNotIn('master_mip_gaps', owner.lshaped_diagnostics)

    def test_neighborhood_maximization_and_exact_gap_override(self):
        owner, state = self.owner('gurobi', MIPGap=.01, MIPGapAbs=2.)
        owner.is_minimizing = False
        tighten_mip_gap(owner, dict(inner_bound=-100., outer_bound=-99.75),
            ratio=.5, relative_cap=.05, diagnostic_prefix='neighborhood')
        self.assertEqual(owner._neighborhood_absolute_gap, .125)
        self.assertEqual(state.current_solver_options['MIPGap'], 0.)
        owner, state = self.owner('gurobi')
        owner.is_minimizing = False
        tighten_mip_gap(owner, dict(inner_bound=-100., outer_bound=-99.75),
            ratio=.5, relative_cap=0., diagnostic_prefix='neighborhood')
        self.assertEqual(owner._neighborhood_absolute_gap, 0.)

    def test_neighborhood_preserves_explicit_native_gap_precedence(self):
        for relative, absolute, expected in ((.001, 2., .1), (0., 0., 0.), (0., 2., 2.)):
            with self.subTest(relative=relative, absolute=absolute):
                owner, state = self.owner(miprelstop=relative, mipabsstop=absolute)
                tighten_mip_gap(owner, dict(inner_bound=120., outer_bound=100.),
                    ratio=.5, relative_cap=.05, diagnostic_prefix='neighborhood')
                self.assertAlmostEqual(owner._neighborhood_absolute_gap, expected)
                self.assertEqual(state.current_solver_options['miprelstop'], 0.)
                self.assertAlmostEqual(state.current_solver_options['mipabsstop'], expected)

    def test_maximization_case_aliases_and_opt_out(self):
        owner, state = self.owner('gurobi', MIPGap=.001, MIPGapAbs=2.)
        owner.is_minimizing = False
        tighten_master_mip_gap(owner, dict(inner_bound=-100., outer_bound=-99.))
        self.assertAlmostEqual(owner._master_absolute_gap, .099)
        self.assertEqual(state.current_solver_options['MIPGap'], 0.)
        self.assertEqual(state.current_solver_options['mipgap'], 0.)
        owner.options['master_mipgap_ratio'] = 0.
        before = dict(state.current_solver_options)
        tighten_master_mip_gap(owner, dict(inner_bound=-99.01, outer_bound=-99.))
        self.assertEqual(state.current_solver_options, before)

    def test_absolute_only_configuration_and_solver_without_absolute_gap(self):
        owner, state = self.owner(miprelstop=0., mipabsstop=2.)
        tighten_master_mip_gap(owner, dict(inner_bound=120., outer_bound=100.))
        self.assertEqual(owner._master_absolute_gap, 2.)
        owner, state = self.owner('glpk', mipgap=.01)
        tighten_master_mip_gap(owner, dict(inner_bound=120., outer_bound=100.))
        self.assertEqual(state.current_solver_options, {'mipgap': 0.})

    @unittest.skipUnless(pyo.SolverFactory('xpress_persistent').available(exception_flag=False),
                         'requires Xpress persistent')
    def test_xpress_absolute_gap_does_not_cut_off_large_objective(self):
        model, descriptor = master()
        model.obj.set_value(1000.+model.x)
        state = MasterSolverState(descriptor, 'xpress_persistent', {'threads': 1, 'miprelstop': .01})
        owner = SimpleNamespace(options={}, is_minimizing=True, descriptor=descriptor,
            prepare_solver=lambda: state, lshaped_diagnostics={})
        tighten_master_mip_gap(owner, dict(inner_bound=1002., outer_bound=1000.))
        result = solve_master(owner)
        self.assertTrue(result.has_primal)
        self.assertAlmostEqual(pyo.value(model.obj), 1001.)
        self.assertEqual(state.solver._solver_model.controls.mipabsstop, 1.)
        self.assertEqual(state.solver._solver_model.controls.miprelstop, 0.)
        self.assertGreater(state.solver._solver_model.controls.mipabscutoff, 1001.)


if __name__ == "__main__":
    unittest.main()
