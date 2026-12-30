"""Incumbent-anchored certificates and retained primals; run on three MPI ranks."""

import time
import unittest
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.utils.lshaped.master import MasterModel
from mpisppy.utils.sputils import attach_root_node


def scenario(name, maximizing=False, constant_recourse=False, incomplete=False):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0., 2.))
    m.y = pyo.Var(domain=pyo.NonNegativeReals, bounds=(None, 1. if incomplete else None))
    demand = 1. if name == 'a' else 2.
    m.row = pyo.Constraint(expr=m.y >= (m.x if incomplete else 0. if constant_recourse else demand-m.x))
    sign = -1 if maximizing else 1
    stage = -m.x if incomplete else m.x if constant_recourse else .75*m.x
    recourse = .1*m.y if incomplete else m.y
    m.obj = pyo.Objective(expr=sign*(stage+recourse), sense=pyo.maximize if maximizing else pyo.minimize)
    m._mpisppy_probability = .5
    attach_root_node(m, sign*stage, [m.x])
    return m


def explicit():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0., 2.))
    m.z = pyo.Var(bounds=(0., 2.))
    m.link = pyo.Constraint(expr=m.z == m.x)
    cost = .25*m.x + .5*m.z
    m.obj = pyo.Objective(expr=cost)
    return MasterModel(m, {'ROOT:0': m.x})


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'requires three MPI ranks')
class TestStabilizationMPI(unittest.TestCase):
    def test_callback_rejected_points_never_enter_hub_average(self):
        def rejecting_master():
            descriptor = explicit()
            descriptor.validate_candidate = lambda: False
            return descriptor
        result = self.solve(('a', 'b'), scenario,
            self.options(stabilization_reference='feasible_average'), master_creator=rejecting_master)
        self.assertIsNone(result.inner_bound)
        if MPI.COMM_WORLD.rank == 2:
            self.assertEqual(result.local_diagnostics['synchronous_stabilization']['average_points'], 0)
        else:
            self.assertEqual(result.local_diagnostics['stabilization_average']['points'], 0)

    def test_optimal_warm_start_does_not_freeze_feasible_average(self):
        # Keep a reference away from the optimum to exercise movement. The
        # centered cuts can make the economic warm-up seed optimal already.
        options = self.options(stabilization_reference='feasible_average',
                               stabilization_initial_reference='xbar')
        options.update(abs_gap=-1., rel_gap=-1., max_iter=6)
        result = self.solve(('a', 'b'), scenario, options, seed=(1.,))
        self.assertAlmostEqual(result.inner_bound, 1.25)
        self.assertAlmostEqual(result.outer_bound, 1.25)
        self.assertEqual(result.first_stage, (1.,))
        if MPI.COMM_WORLD.rank == 2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertGreaterEqual(stats['average_points'], 3)
            self.assertGreater(stats['anchor_updates'], 2)
        else:
            sources = result.local_diagnostics['stabilization_average']['sources']
            self.assertGreater(sources.get('stabilized_master', 0), 0)

    def test_feasible_average_min_max_grouped_and_complete_auxiliaries(self):
        for maximizing, creator, aggregation in ((False, None, 'multicut'),
                (True, None, 'single'), (False, explicit, 'multicut')):
            with self.subTest(maximizing=maximizing, auxiliary=creator is not None, aggregation=aggregation):
                result = self.solve(('a', 'b'), scenario,
                    self.options(stabilization_reference='feasible_average', cut_aggregation=aggregation,
                                 payload_words=8, control_payload_words=8), master_creator=creator,
                    scenario_creator_kwargs=dict(maximizing=maximizing))
                self.check_snapshots(result, -1.25 if maximizing else 1.25)
                if MPI.COMM_WORLD.rank == 2:
                    stats = result.local_diagnostics['synchronous_stabilization']
                    self.assertEqual(stats['strategy'], 'feasible_average')
                    self.assertGreater(stats['average_points'], 1)
                    self.assertEqual(stats['average_scope'],
                        'local_complete_snapshots' if creator else 'all_evaluations')
                else:
                    stats = result.local_diagnostics['stabilization_average']
                    self.assertGreater(stats['points'], 1)

    def solve(self, *args, seed=(2.,), **kwargs):
        proposals = iter((seed,)) if seed is not None else iter(())
        return solve_lshaped(*args, incumbent_source=lambda: next(proposals, None), **kwargs)

    def options(self, **extra):
        return dict(root_solver='highs', sp_solver='highs', max_iter=60,
                    abs_gap=1e-7, rel_gap=0., **extra)

    def check_snapshots(self, result, expected):
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, expected, places=6)
        self.assertAlmostEqual(result.outer_bound, expected, places=6)
        for solution in result.local_scenario_solutions.values():
            self.assertAlmostEqual(solution['x'], result.first_stage[0])

    def test_default_min_max_and_explicit_auxiliary_decisions(self):
        for maximizing in (False, True):
            result = self.solve(('a','b'), scenario, self.options(),
                                  scenario_creator_kwargs=dict(maximizing=maximizing))
            self.check_snapshots(result, -1.25 if maximizing else 1.25)
        result = self.solve(('a','b'), scenario, self.options(), master_creator=explicit)
        self.check_snapshots(result, 1.25)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertGreater(result.local_diagnostics['synchronous_stabilization']['separation_rounds'], 0)

    def test_progress_recovery_delivers_raw_cuts_and_keeps_certified_optimum(self):
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke

        def curved(name, mip=False, maximizing=False):
            model = pyo.ConcreteModel()
            model.x = pyo.Var(bounds=(0., 64.), domain=pyo.Integers)
            model.y = pyo.Var(domain=pyo.NonNegativeReals)
            x = model.x/16
            demand = 1. if name == 'a' else 3.
            model.rows = pyo.Constraint(range(1, 65), rule=lambda m, k:
                m.y >= 2*(k/16)*(demand-x)-(k/16)**2)
            sign = -1 if maximizing else 1
            model.obj = pyo.Objective(expr=sign*(.73*x+model.y),
                                      sense=pyo.maximize if maximizing else pyo.minimize)
            model._mpisppy_probability = .5
            attach_root_node(model, sign*.73*x, [model.x])
            return model

        published = []
        publish = LShapedMasterSpoke.publish_candidate
        def publishing(master, candidate):
            published.append((candidate, master.opt.reference_warmup.active,
                              master.opt.lshaped_diagnostics['synchronous_stabilization']['progress']['active']))
            return publish(master, candidate)
        # A deliberately large bound-progress tolerance exercises the recovery
        # path on this small model without needing a long numerical plateau.
        options = self.options(stabilization_progress_window=1,
            stabilization_progress_abs_tol=100., stabilization_progress_rel_tol=0.,
            stabilization_progress_recourse_abs_tol=1e-7,
            stabilization_progress_recourse_rel_tol=0., lp_recourse_rel_tol=None)
        options['stabilization_adaptive_alpha'] = False
        for mip, maximizing in ((False, False), (True, True)):
            with self.subTest(mip=mip, maximizing=maximizing):
                published.clear()
                options['lp_max_iter'] = 0 if mip else 100
                with patch.object(LShapedMasterSpoke, 'publish_candidate', publishing):
                    result = self.solve(('a', 'b'), curved, options, seed=None,
                        scenario_creator_kwargs=dict(mip=mip, maximizing=maximizing))
                self.check_snapshots(result, -1.92375 if maximizing else 1.92375)
                if MPI.COMM_WORLD.rank == 2:
                    stats = result.local_diagnostics['synchronous_stabilization']['progress']
                    self.assertGreater(stats['recoveries'], 0, (stats, published))
                    recovered = [candidate for candidate, warming, active in published if active and not warming]
                    self.assertTrue(recovered)
                    self.assertTrue(any(candidate.phase == ('mip' if mip else 'lp') for candidate in recovered))
                    for candidate in recovered:
                        self.assertEqual(candidate.source, 'master')
                        self.assertTrue(candidate.deliver_cuts)
                        self.assertFalse(candidate.screening_values)

    def test_closing_master_bound_stops_before_recourse_and_keeps_incumbent(self):
        from mpisppy.cylinders.lshaped_transport import MasterSpokeProtocol
        from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
        publish, evaluate = MasterSpokeProtocol.publish_candidate, LShapedEvaluatorModel.evaluate_local
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                optimum = -1.25 if maximizing else 1.25
                closing, evaluated = [], []

                def publishing(channel, candidate):
                    if candidate.outer_bound is not None and abs(candidate.outer_bound-optimum) <= 1e-7:
                        closing.append(candidate.candidate_id)
                    return publish(channel, candidate)

                def evaluating(owner, candidate, **kwargs):
                    evaluated.append(candidate.candidate_id)
                    if candidate.outer_bound is not None:
                        self.assertGreater(abs(candidate.outer_bound-optimum), 1e-7,
                                           'Closing master bound unnecessarily triggered recourse')
                    return evaluate(owner, candidate, **kwargs)

                with patch.object(MasterSpokeProtocol, 'publish_candidate', publishing), \
                     patch.object(LShapedEvaluatorModel, 'evaluate_local', evaluating):
                    result = self.solve(('a', 'b'), scenario,
                        self.options(payload_words=8, control_payload_words=8, time_limit=15),
                        seed=(1.,), scenario_creator_kwargs=dict(maximizing=maximizing))
                self.check_snapshots(result, optimum)
                self.assertEqual(result.first_stage, (1.,))
                reports = MPI.COMM_WORLD.allgather((closing, evaluated))
                self.assertTrue(reports[2][0], 'No gap-closing bound was submitted')
                for _, evaluated_ids in reports[:2]:
                    self.assertTrue(set(reports[2][0]).isdisjoint(evaluated_ids))

    def test_iteration_limit_retains_trial_point_and_its_true_cost(self):
        options = self.options()
        options['max_iter'] = 2  # Centered warm-up, then the first ordinary trial.
        result = self.solve(('a','b'), scenario, options, master_creator=explicit)
        self.assertEqual(result.termination, 'iteration_limit')
        x, = result.first_stage
        objective = .75*x + .5*max(1-x, 0.) + .5*max(2-x, 0.)
        self.assertAlmostEqual(result.inner_bound, objective)
        self.assertGreater(result.inner_bound, 1.25)
        for solution in result.local_scenario_solutions.values():
            self.assertAlmostEqual(solution['x'], x)

    def test_negative_gap_can_continue_to_iteration_limit(self):
        from mpisppy.opt.lshaped_driver import Coordinator
        conclude = Coordinator.conclude
        for maximizing in (False, True):
            with self.subTest(maximizing=maximizing):
                rounds_after_crossing = []

                def concluding(coordinator, candidate, *args, **kwargs):
                    conclude(coordinator, candidate, *args, **kwargs)
                    if (coordinator.upper is not None and coordinator.lower is not None
                            and coordinator.upper < coordinator.lower):
                        rounds_after_crossing.append(coordinator.iterations)

                # Deliberately inconsistent bound: the true optimum is +/-1.25.
                # The negative gaps stay above both configured thresholds.
                sign = -1 if maximizing else 1
                options = dict(self.options(), initial_outer_bound=sign*2.,
                               abs_gap=-1., rel_gap=-1., max_iter=3)
                with patch.object(Coordinator, 'conclude', concluding):
                    result = self.solve(('a', 'b'), scenario, options,
                        scenario_creator_kwargs=dict(maximizing=maximizing))
                self.assertEqual(result.termination, 'iteration_limit')
                self.assertEqual(result.iterations, 3)
                self.assertEqual(result.outer_bound, sign*2.)
                self.assertLess(sign*result.inner_bound, sign*result.outer_bound)
                if MPI.COMM_WORLD.rank < 2:
                    self.assertGreater(len(set(rounds_after_crossing)), 1)

    def test_duplicate_only_trial_falls_back_instead_of_stopping(self):
        from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
        send_bounds = LShapedCutHub.send_boundsout
        bounds = []

        def reporting(hub):
            bounds.append(hub.BestInnerBound)
            return send_bounds(hub)

        with patch.object(LShapedCutHub, 'send_boundsout', reporting):
            result = self.solve(('a','b'), scenario, self.options(),
                                  scenario_creator_kwargs=dict(constant_recourse=True))
        self.check_snapshots(result, 0.)
        self.assertEqual(result.incumbent_source, 'master_evaluation')
        self.assertEqual(result.iterations, 2)  # Centered warm-up, then separation.
        if MPI.COMM_WORLD.Get_rank() != 2:
            self.assertIn(0., bounds)
        else:
            self.assertEqual(result.local_diagnostics['synchronous_stabilization']['no_cut_trials'], 1)

    def test_two_point_with_empty_scenario_worker(self):
        def single(name):
            model = scenario(name, constant_recourse=True)
            model._mpisppy_probability = 1.
            return model

        result = self.solve(('a',), single, self.options())
        self.check_snapshots(result, 0.)
        self.assertEqual(result.incumbent_source, 'master_evaluation')
        self.assertEqual(result.iterations, 2)  # Centered warm-up, then separation.

    def test_one_point_control(self):
        result = self.solve(('a', 'b'), scenario,
            self.options(evaluate_master_point=False), master_creator=explicit)
        self.check_snapshots(result, 1.25)
        self.assertFalse(any(e['source'] == 'master_evaluation' for e in result.incumbent_evaluations))

    def test_without_a_complete_startup_reference_uses_ordinary_separation(self):
        # Without a QP/LP proposal, xbar has no auxiliary completion.
        result = self.solve(('a', 'b'), scenario,
            self.options(stabilization_initial_reference='xbar',
                         stabilization_initial_reference_weight=0.),
            seed=None, master_creator=explicit)
        self.check_snapshots(result, 1.25)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertEqual(result.local_diagnostics['synchronous_stabilization']['separation_rounds'], 0)

    def test_fractional_startup_anchor_separates_without_an_integer_incumbent(self):
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        result = self.solve(('a', 'b'), integer_scenario, self.options(), seed=None)
        self.check_snapshots(result, 8.75)
        if MPI.COMM_WORLD.Get_rank() == 2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'accepted')
            self.assertGreater(stats['separation_rounds'], 0)
            self.assertEqual(result.first_stage, (3.,))

    def test_fractional_startup_anchor_never_supplies_an_integer_bound(self):
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        options = self.options()
        options['max_iter'] = 1  # Certify the centered reference, without an ordinary round.
        result = self.solve(('a', 'b'), integer_scenario, options, seed=None)
        self.assertIsNone(result.inner_bound)
        self.assertIsNone(result.first_stage)
        if MPI.COMM_WORLD.Get_rank() == 2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'accepted')
            self.assertEqual(stats['anchor_kind'], 'relaxation')

    def test_startup_anchor_requires_feasibility_on_every_worker(self):
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        def incomplete(name):
            model = integer_scenario(name)
            model.row.set_value(model.x+model.y >= (2.5 if name == 'a' else 1.5))
            if name == 'a':
                model.y.setub(0.)
            return model
        # Exercise rejection of xbar itself; the default QP/LP search instead
        # finds a feasible reference before stabilization begins.
        options = self.options()
        options['stabilization_initial_reference'] = 'xbar'
        result = self.solve(('a', 'b'), incomplete, options, seed=None)
        self.check_snapshots(result, 8.75)
        if MPI.COMM_WORLD.Get_rank() == 2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(stats['startup_anchor_status'], 'infeasible_recourse')
            # A later certified point can now enable stabilization in MIP mode.
            self.assertNotEqual(stats['reference_initialization'], 'startup_xbar')

    def test_raw_lp_certificate_switches_and_discards_prefetched_relaxation(self):
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        publish = LShapedMasterSpoke.publish_candidate
        mip_points = []
        def publishing(master, candidate):
            if candidate.phase == 'mip':
                mip_points.append(candidate)
                raw_values = candidate.screening_values or candidate.values
                self.assertTrue(all(abs(x-round(x)) <= 1e-6 for x in raw_values))
                if candidate.source == 'master':
                    self.assertTrue(candidate.incumbent_eligible)
                elif any(abs(x-round(x)) > 1e-6 for x in candidate.values):
                    self.assertFalse(candidate.incumbent_eligible)
            return publish(master, candidate)
        with patch.object(LShapedMasterSpoke, 'publish_candidate', publishing):
            result = self.solve(('a', 'b'), integer_scenario,
                self.options(lp_recourse_rel_tol=1., lp_recourse_window=1, lp_max_iter=100,
                             lp_stall_window=0), seed=(2.,))
        self.check_snapshots(result, 8.75)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertTrue(mip_points)
            self.assertEqual(result.local_diagnostics['master_phases']['lp_switch_reason'],
                             'recourse_underestimation')
            self.assertGreater(result.local_diagnostics['master_point_evaluations'], 0)

    def test_mip_stabilization_and_raw_incumbent_without_lp_warmstart(self):
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        publish = LShapedMasterSpoke.publish_candidate
        for solver in ('highs', 'xpress_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                trials, raw = [], []
                def publishing(master, candidate):
                    if candidate.source == 'stabilized_master':
                        trials.append(candidate)
                        self.assertEqual(candidate.phase, 'mip')
                        self.assertFalse(candidate.incumbent_eligible)
                        self.assertTrue(candidate.screening_values)
                        self.assertTrue(all(abs(x-round(x)) <= 1e-6 for x in candidate.screening_values))
                    elif candidate.source == 'master_evaluation':
                        raw.append(candidate)
                        self.assertTrue(candidate.incumbent_eligible)
                        self.assertFalse(candidate.deliver_cuts)
                    return publish(master, candidate)
                options = self.options(lp_max_iter=0)
                options.update(root_solver=solver, sp_solver=solver)
                if solver == 'xpress_persistent':
                    options.update(root_solver_options={'threads': 1}, sp_solver_options={'threads': 1})
                with patch.object(LShapedMasterSpoke, 'publish_candidate', publishing):
                    result = self.solve(('a', 'b'), integer_scenario, options, seed=None)
                self.check_snapshots(result, 8.75)
                self.assertTrue(all(abs(x-round(x)) <= 1e-6 for x in result.first_stage))
                if MPI.COMM_WORLD.rank == 2:
                    self.assertTrue(trials)
                    self.assertTrue(raw)
                    stats = result.local_diagnostics
                    self.assertEqual(stats['master_phases']['lp_solves'], 0)
                    self.assertEqual(stats['synchronous_stabilization']['startup_anchor_status'], 'accepted')

    def test_explicit_evaluation_overlaps_next_solve_and_retains_its_snapshot(self):
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
        from mpisppy.opt import lshaped_driver
        from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
        # Use a separate communicator solely to require simultaneous progress.
        # A serialized implementation times out instead of passing by timing luck.
        handshake = MPI.COMM_WORLD.Dup()
        solve, evaluate = lshaped_driver.solve_master, LShapedEvaluatorModel.evaluate_local
        receive_evaluation = LShapedMasterSpoke.receive_evaluation
        calls = 0
        overlapped = False

        def receive(source):
            deadline = time.monotonic() + 10
            while not handshake.Iprobe(source=source, tag=71):
                if time.monotonic() > deadline:
                    raise RuntimeError('Two-point solve/evaluation failed to overlap')
                time.sleep(.001)
            return handshake.recv(source=source, tag=71)

        def solving(owner):
            nonlocal calls, overlapped
            if getattr(owner.solver_state, 'evaluating_policy', False):
                return solve(owner)
            calls += 1
            if calls == 2:
                for rank in (0, 1):
                    receive(rank)
                    handshake.send('solving', dest=rank, tag=71)
                for rank in (0, 1):
                    receive(rank)
                overlapped = True
            return solve(owner)

        def evaluating(owner, candidate, **kwargs):
            nonlocal overlapped
            if candidate.source == 'master_evaluation':
                self.assertTrue(candidate.generate_cuts)
                self.assertFalse(candidate.deliver_cuts)
                handshake.send('evaluating', dest=2, tag=71)
                receive(2)
                result = evaluate(owner, candidate, **kwargs)
                self.assertTrue(all(r.cut is not None for r in result))
                self.assertTrue(all(candidate.candidate_id in owner.cut_pools[r.scenario_id].evaluation_rows
                                    for r in result))
                self.assertEqual(owner.select_cuts(candidate), ())
                handshake.send('evaluated', dest=2, tag=71)
                overlapped = True
                return result
            return evaluate(owner, candidate, **kwargs)

        def receiving(master):
            candidate = master.current_candidate
            result = receive_evaluation(master)
            if result is not None and candidate.source == 'master_evaluation':
                self.assertEqual(result[0], ())
            return result

        try:
            with patch.object(lshaped_driver, 'solve_master', solving), \
                 patch.object(LShapedEvaluatorModel, 'evaluate_local', evaluating), \
                 patch.object(LShapedMasterSpoke, 'receive_evaluation', receiving):
                result = self.solve(('a', 'b'), scenario,
                    self.options(payload_words=16, control_payload_words=16), master_creator=explicit)
            self.check_snapshots(result, 1.25)
            self.assertTrue(overlapped)
            self.assertEqual(result.incumbent_source, 'master_evaluation')
            self.assertEqual(result.iterations, 2)  # Centered warm-up, then separation.
            self.assertEqual(result.first_stage, (1.,))
            if MPI.COMM_WORLD.Get_rank() == 2:
                self.assertEqual(result.local_diagnostics['master_point_evaluations'], 1)
        finally:
            handshake.Free()

    def test_removed_options_fail_during_setup(self):
        for option in ('asynchronous_cut_delivery', 'alpha_sweep', 'pool_shortcut_limit'):
            with self.subTest(option=option), self.assertRaisesRegex(Exception, 'Removed L-shaped async'):
                self.solve(('a', 'b'), scenario, self.options(**{option: False}))

    def test_legacy_persistent_two_point(self):
        for solver in ('xpress_persistent', 'gurobi_persistent', 'cplex_persistent'):
            if not all(MPI.COMM_WORLD.allgather(pyo.SolverFactory(solver).available(exception_flag=False))):
                continue
            # Fix the reference for this two-point protocol test. The default
            # economic startup can already select the raw optimum.
            options = self.options(stabilization_initial_reference='xbar')
            options.update(root_solver=solver, sp_solver=solver,
                           root_solver_options={'threads': 1}, sp_solver_options={'threads': 1})
            with self.subTest(solver=solver):
                result = self.solve(('a', 'b'), scenario, options, master_creator=explicit)
                self.check_snapshots(result, 1.25)
                self.assertEqual(result.incumbent_source, 'master_evaluation')

    def test_overlap_limit_retains_earlier_better_trial(self):
        from mpisppy.opt import lshaped_driver
        calls = 0
        solve = lshaped_driver.solve_master

        def limited(owner):
            nonlocal calls
            if getattr(owner.solver_state, 'evaluating_policy', False):
                return solve(owner)
            calls += 1
            if calls == 2:
                # No fresh primal from the solve overlapping explicit x=0.
                return lshaped_driver.MasterOutcome('master_limit', 1., False)
            return solve(owner)

        with patch('mpisppy.utils.lshaped.startup.initialize', return_value=(None, ())), \
             patch.object(lshaped_driver, 'solve_master', limited):
            result = self.solve(('a', 'b'), scenario,
                self.options(valid_eta_lb={'a': 0., 'b': 0.}), master_creator=explicit)
        self.assertEqual(result.termination, 'master_limit')
        self.assertEqual(result.incumbent_source, 'stabilized_master')
        self.assertAlmostEqual(result.first_stage[0], 1.6)
        self.assertAlmostEqual(result.inner_bound, 1.4)
        self.assertAlmostEqual(result.outer_bound, 1.)
        for solution in result.local_scenario_solutions.values():
            self.assertAlmostEqual(solution['x'], 1.6)

    def test_time_limit_during_second_evaluation_drains_and_retains_trial(self):
        from mpisppy.opt import lshaped_driver
        from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
        evaluate = LShapedEvaluatorModel.evaluate_local
        expired = lshaped_driver.Coordinator.expired
        finished_explicit = False

        def evaluating(owner, candidate, **kwargs):
            nonlocal finished_explicit
            result = evaluate(owner, candidate, **kwargs)
            finished_explicit |= candidate.source == 'master_evaluation'
            return result

        with patch('mpisppy.utils.lshaped.startup.initialize', return_value=(None, ())), \
             patch.object(LShapedEvaluatorModel, 'evaluate_local', evaluating), \
             patch.object(lshaped_driver.Coordinator, 'expired', lambda c: finished_explicit or expired(c)):
            result = self.solve(('a', 'b'), scenario,
                self.options(valid_eta_lb={'a': 0., 'b': 0.}, payload_words=16, control_payload_words=16),
                master_creator=explicit)
        self.assertEqual(result.termination, 'time_limit')
        self.assertEqual(result.incumbent_source, 'stabilized_master')
        self.assertAlmostEqual(result.first_stage[0], 1.6)
        self.assertAlmostEqual(result.inner_bound, 1.4)
        for solution in result.local_scenario_solutions.values():
            self.assertAlmostEqual(solution['x'], 1.6)

    def test_fractional_explicit_point_cannot_be_an_incumbent(self):
        from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
        from mpisppy.tests.test_lshaped_startup import scenario as integer_scenario
        publish = LShapedMasterSpoke.publish_candidate
        fractional = []

        def publishing(master, candidate):
            if candidate.source == 'master_evaluation' and any(abs(x-round(x)) > 1e-6 for x in candidate.values):
                fractional.append(candidate)
                self.assertFalse(candidate.incumbent_eligible)
            return publish(master, candidate)

        with patch.object(LShapedMasterSpoke, 'publish_candidate', publishing):
            result = self.solve(('a', 'b'), integer_scenario, self.options())
        self.assertEqual(result.termination, 'optimal')
        self.assertTrue(all(abs(x-round(x)) <= 1e-6 for x in result.first_stage))
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertTrue(fractional)

    def test_infeasible_trial_falls_back_without_certifying_it(self):
        with patch('mpisppy.utils.lshaped.startup.initialize', return_value=(None, ())):
            result = self.solve(('a','b'), scenario,
                self.options(valid_eta_lb={'a': 0., 'b': 0.}, stabilization_alpha=.9),
                scenario_creator_kwargs=dict(incomplete=True), seed=(0.,))
        self.check_snapshots(result, -.9)
        self.assertAlmostEqual(result.first_stage[0], 1.)
        if MPI.COMM_WORLD.Get_rank() == 2:
            self.assertGreater(result.local_diagnostics['synchronous_stabilization']['infeasible_trials'], 0)
            self.assertGreater(result.local_diagnostics['synchronous_stabilization']['anchor_updates'], 0)


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'requires three MPI ranks')
class TestAdaptiveStabilizationMPI(TestStabilizationMPI):
    """Repeat certificate, recovery, empty-rank and overlap checks with feedback."""

    def options(self, **extra):
        return super().options(stabilization_adaptive_alpha=True, **extra)

    def test_feedback_arrives_without_extra_evaluation_rounds(self):
        result = self.solve(('a', 'b'), scenario,
            self.options(payload_words=16, control_payload_words=16), master_creator=explicit)
        self.check_snapshots(result, 1.25)
        self.assertEqual(result.iterations, 2)  # Centered warm-up, then separation.
        if MPI.COMM_WORLD.Get_rank() == 2:
            stats = result.local_diagnostics['synchronous_stabilization']
            self.assertEqual(sum(r['trials'] for r in stats['adaptive_alpha']), 1)
            self.assertEqual(stats['separation_rounds'], 1)
            self.assertEqual(result.local_diagnostics['master_point_evaluations'], 1)


if __name__ == '__main__':
    unittest.main()
