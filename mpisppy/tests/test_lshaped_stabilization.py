"""Synchronous stabilization geometry, solver restoration, and fresh selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import (
    MasterOutcome,
    _master_candidate,
    master_driver,
    solve_master,
)
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel, LShapedMasterModel
from mpisppy.tests.test_lshaped_aggregation import context, cut
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.master import MasterModel
from mpisppy.utils.lshaped.protocol import MasterCandidate
from mpisppy.utils.lshaped.stabilization import (
    STABILIZED_SOURCE,
    AdaptiveAlpha,
    AverageReference,
    FeasiblePointAverage,
    SynchronousStabilizer,
    validate_stabilization_options,
)


def master():
    model = pyo.ConcreteModel()
    model.x = pyo.Var(bounds=(0., 2.))
    model.z = pyo.Var(bounds=(0., 4.))
    model.link = pyo.Constraint(expr=model.z == 2*model.x)
    cost = .75*model.x + model.z
    model.obj = pyo.Objective(expr=cost)
    return MasterModel(model, {'ROOT:0': model.x})


class TestSynchronousStabilization(unittest.TestCase):
    def test_refreshed_reference_rejects_averages_through_certification(self):
        def plain():
            model = pyo.ConcreteModel()
            model.x = pyo.Var(bounds=(0., 2.))
            model.obj = pyo.Objective(expr=model.x)
            return MasterModel(model, {'ROOT:0': model.x})

        for received_before_reply in (False, True):
            with self.subTest(received_before_reply=received_before_reply):
                owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()),
                    'refresh-watermark', master_creator=plain, mpicomm=MPI.COMM_SELF,
                    options=dict(root_solver='highs', synchronous_stabilization=True,
                        stabilization_reference='feasible_average', stabilization_alpha=.2,
                        stabilization_adaptive_alpha=False))
                owner.initialize_master()
                s = SynchronousStabilizer(owner)
                self.assertFalse(s._local_average_only)
                model = owner.descriptor.model
                hub = FeasiblePointAverage()
                hub.add((0.,), (8.,), 'master', iteration=1)
                previous = hub.snapshot()
                s.accept_average(previous)
                # Certification adds the pushed point to a mean that still
                # contains older points. That mean is not the pushed reference.
                hub.add((1.5,), (3.,), 'reference_refresh', iteration=2)
                delayed = hub.snapshot()
                if received_before_reply:
                    s.accept_average(delayed)
                snapshot = pyo.ComponentMap(((model.x, 1.5), (model.eta['a'], 3.)))
                s.install_refreshed_reference(snapshot, average_count=hub.count)
                for message in (previous, delayed, delayed):
                    s.accept_average(message)
                    self.assertEqual(s.reference[s._x_positions[0]], 1.5)
                    self.assertEqual(s.reference[s._eta_positions[0]], 3.)
                model.x.set_value(0.)
                model.eta['a'].set_value(0.)
                self.assertTrue(s.apply(MasterOutcome('optimal', 0., True)))
                self.assertAlmostEqual(model.x.value, 1.2)
                self.assertAlmostEqual(model.eta['a'].value, 2.4)
                # A later distinct certified point resumes ordinary averaging.
                hub.add((1.,), (4.,), 'rens', iteration=2)
                s.accept_average(hub.snapshot())
                self.assertAlmostEqual(s.reference[s._x_positions[0]], 2.5/3)
                self.assertAlmostEqual(s.reference[s._eta_positions[0]], 5.)
                self.assertEqual(s.stats['anchor_kind'], 'feasible_average')

    def test_decay_uses_iteration_age_not_evaluation_count(self):
        average = FeasiblePointAverage(half_life=10.)
        samples = [(0, (0., 2.), (8.,)), (10, (2., 0.), (4.,)),
                   (10, (4., 4.), (12.,)), (30, (6., 2.), (0.,))]
        for k, x, eta in samples:
            average.add(x, eta, 'test', iteration=k)
        weights = np.array([2.**(-(30-k)/10) for k, _, _ in samples])
        np.testing.assert_allclose(average.values, np.average([x for _, x, _ in samples], axis=0, weights=weights))
        np.testing.assert_allclose(average.etas, np.average([q for _, _, q in samples], axis=0, weights=weights))
        self.assertAlmostEqual(average.weight, weights.sum())
        before = average.snapshot()
        # Repeated policies neither gain mass nor refresh their birth round.
        self.assertFalse(average.add(samples[0][1], samples[0][2], 'repeat', iteration=40))
        self.assertAlmostEqual(average.weight, before.weight/2)
        np.testing.assert_equal(average.values, before.values)
        self.assertEqual(average.count, 4)
        with self.assertRaises(ValueError):
            average.advance(39)
        # Underflow after an enormous idle interval preserves the old point;
        # the next distinct sample safely replaces its negligible mass.
        average.advance(100000)
        average.add((8., 8.), (2.,), 'test', iteration=100000)
        np.testing.assert_equal(average.values, (8., 8.))
        self.assertEqual(average.weight, 1.)

    def test_decayed_average_keeps_local_auxiliaries_feasible(self):
        owner = self.owner(stabilization_reference='feasible_average', stabilization_average_half_life=10.)
        s = SynchronousStabilizer(owner)
        for cid, k, x, eta in ((1, 1, 0., 9.), (2, 11, 1.5, 3.)):
            owner.descriptor.model.x.set_value(x)
            owner.descriptor.model.z.set_value(2*x)
            s.accept_evaluation(MasterCandidate(cid, (x,), (0.,), phase='lp', reference_eligible=True),
                [dict(scenario_id='a', status='optimal', objective=eta)], iteration=k)
        self.assertAlmostEqual(s.reference[s._x_positions[0]], 1.)
        self.assertAlmostEqual(s.reference[s._other_positions[0]], 2.)
        self.assertAlmostEqual(s.reference[s._eta_positions[0]], 5.)

    def test_decayed_hub_seed_survives_coalescing_without_rejuvenation(self):
        def plain():
            m = pyo.ConcreteModel()
            m.x = pyo.Var(bounds=(0., 2.))
            m.obj = pyo.Objective(expr=m.x)
            return MasterModel(m, {'ROOT:0': m.x})
        owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()), 'decayed-seed',
            master_creator=plain, options=dict(root_solver='highs', synchronous_stabilization=True,
                stabilization_reference='feasible_average', stabilization_average_half_life=10.),
            mpicomm=MPI.COMM_SELF, startup_anchor=((0.,), (8.,)))
        owner.initialize_master()
        s = SynchronousStabilizer(owner)
        s.initialize()
        hub = FeasiblePointAverage(startup_values=(0.,), half_life=10.)
        hub.add((2.,), (2.,), 'master', iteration=10)
        s.accept_average(hub.snapshot())
        self.assertAlmostEqual(s.reference[s._x_positions[0]], 4/3)
        self.assertAlmostEqual(s.reference[s._eta_positions[0]], 4.)
        # Coalesce another new policy and a repeat of the iteration-zero seed.
        hub.add((1.,), (4.,), 'neighborhood', iteration=20)
        hub.add((0.,), (8.,), 'master_evaluation', iteration=20)
        s.accept_average(hub.snapshot())
        self.assertAlmostEqual(hub.weight, 1.75)
        self.assertAlmostEqual(s.reference[s._x_positions[0]], 2/1.75)
        self.assertAlmostEqual(s.reference[s._eta_positions[0]], 7/1.75)
        self.assertEqual(s.stats['average_points'], 3)
        self.assertEqual(s.stats['average_iteration'], 20)

    def test_distinct_policy_average_keeps_worse_feasible_points(self):
        average = FeasiblePointAverage(startup_values=(0., 1.))
        self.assertTrue(average.add((2., 3.), (1.,), 'neighborhood'))
        self.assertTrue(average.add((0., 1.), (9.,), 'master_evaluation'))
        self.assertFalse(average.add((-0., 1.), (9.,), 'stabilized_master'))
        snapshot = average.snapshot()
        self.assertEqual(snapshot, AverageReference(2, (1., 2.), (5.,), True))
        self.assertEqual(average.stats['duplicates'], 1)
        self.assertEqual(average.stats['sources'], {'neighborhood': 1, 'master_evaluation': 1})

    def test_average_preserves_complete_local_auxiliaries_and_true_etas(self):
        owner = self.owner(stabilization_reference='feasible_average')
        s = SynchronousStabilizer(owner)
        with patch.object(owner.solver_state, 'solve', side_effect=AssertionError('extra solve')), \
             patch.object(owner.descriptor.model, 'component_data_objects', side_effect=AssertionError('model walk')):
            for cid, x, eta in ((1, 2., 1.), (2, 0., 9.)):
                owner.descriptor.model.x.set_value(x)
                owner.descriptor.model.z.set_value(2*x)
                owner.descriptor.model.eta['a'].set_value(999.)
                s.accept_evaluation(MasterCandidate(cid, (x,), (0.,), phase='lp',
                    incumbent_eligible=False, reference_eligible=True),
                    [dict(scenario_id='a', status='optimal', objective=eta)])
        self.assertEqual(s.stats['average_points'], 2)
        self.assertEqual(s.reference[s._x_positions[0]], 1.)
        self.assertEqual(s.reference[s._other_positions[0]], 2.)
        self.assertEqual(s.reference[s._eta_positions[0]], 5.)
        self.assertEqual(owner.descriptor.model.eta['a'].value, 999.)
        before = s.reference.copy()
        s.accept_evaluation(MasterCandidate(3, (1.,), (0.,), reference_eligible=True),
                            [dict(scenario_id='a', status='infeasible', objective=None)])
        s.accept_average(AverageReference(10, (2.,), (20.,)))
        np.testing.assert_equal(s.reference, before)
        self.assertIsNone(owner.best_master_solution)
        self.assertIsNone(s.anchor_objective)

    def test_average_excludes_callback_rejection_but_keeps_certified_fractional_points(self):
        owner = self.owner(stabilization_reference='feasible_average')
        s = SynchronousStabilizer(owner)
        outcome = solve_master(owner)
        owner.descriptor.validate_candidate = lambda: False
        rejected = _master_candidate(owner, 1, outcome, None, phase='lp', source='master')
        self.assertFalse(rejected.incumbent_eligible)
        self.assertFalse(rejected.reference_eligible)
        statuses = [dict(scenario_id='a', status='optimal', objective=0.)]
        s.accept_evaluation(rejected, statuses)
        self.assertEqual(s.stats['average_points'], 0)
        owner.descriptor.validate_candidate = None
        owner.options['original_integer_indices'] = (0,)
        owner.descriptor.model.x.setlb(.5)
        outcome = solve_master(owner)
        fractional = _master_candidate(owner, 2, outcome, None, phase='lp', source='master')
        self.assertFalse(fractional.incumbent_eligible)
        self.assertTrue(fractional.reference_eligible)
        s.accept_evaluation(fractional, statuses)
        self.assertEqual(s.stats['average_points'], 1)
        # A callback skipped by the integer check is not a relaxed certificate.
        with patch.object(owner.descriptor, 'validate_candidate', return_value=True) as callback:
            unchecked = _master_candidate(owner, 3, outcome, None, phase='lp', source='master')
            callback.assert_not_called()
        self.assertFalse(unchecked.reference_eligible)

    def test_trial_from_ineligible_clipped_point_cannot_update_average(self):
        owner = self.owner(stabilization_reference='feasible_average')
        stabilizer = SynchronousStabilizer(owner)
        model = owner.descriptor.model
        model.x.set_value(1.)
        model.z.set_value(2.)
        statuses = [dict(scenario_id='a', status='optimal', objective=0.)]
        stabilizer.accept_evaluation(MasterCandidate(1, (1.,), (0.,), reference_eligible=True), statuses)
        reference = stabilizer.reference.copy()
        model.x.set_value(2.)
        model.z.set_value(4.-2e-6)
        outcome = MasterOutcome('optimal', 0., True, point_feasible=False)
        self.assertTrue(stabilizer.apply(outcome))
        trial = _master_candidate(owner, 2, outcome, 0., phase='lp', source=STABILIZED_SOURCE)
        self.assertFalse(trial.incumbent_eligible)
        self.assertFalse(trial.reference_eligible)
        stabilizer.accept_evaluation(trial, statuses)
        np.testing.assert_equal(stabilizer.reference, reference)
        self.assertEqual(stabilizer.stats['average_points'], 1)

    def test_average_startup_waits_for_custom_candidate_validation(self):
        owner = self.owner(stabilization_reference='feasible_average')
        owner.startup_anchor = ((1.,), (0.,))
        with patch.object(owner.descriptor, 'validate_candidate', return_value=False) as callback:
            s = SynchronousStabilizer(owner)
            s.initialize()
            callback.assert_not_called()
        self.assertEqual(s.stats['startup_anchor_status'], 'custom_validation_required')
        self.assertIsNone(s.reference)

    def test_hub_average_keeps_startup_seed_once_and_ignores_incumbent_replacement(self):
        def plain():
            m = pyo.ConcreteModel()
            m.x = pyo.Var(bounds=(0., 2.))
            m.obj = pyo.Objective(expr=m.x)
            return MasterModel(m, {'ROOT:0': m.x})
        owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()), 'average-seed',
            master_creator=plain, options=dict(root_solver='highs', synchronous_stabilization=True,
                stabilization_reference='feasible_average'), mpicomm=MPI.COMM_SELF,
            startup_anchor=((.5,), (4.,)))
        owner.initialize_master()
        s = SynchronousStabilizer(owner)
        s.initialize()
        s.accept_reference(MasterCandidate(1, (1.,), (0.,), master_cost=1.))
        self.assertEqual(s.reference[s._x_positions[0]], .5)
        s.accept_average(AverageReference(1, (1.,), (0.,)))
        self.assertEqual(s.stats['average_points'], 2)
        self.assertEqual(s.reference[s._x_positions[0]], .75)
        self.assertEqual(s.reference[s._eta_positions[0]], 2.)
        # A coalesced total includes the startup policy and two other samples.
        # The seed must now stop being an extra contribution.
        s.accept_average(AverageReference(3, (1.,), (3.,), True))
        self.assertEqual(s.stats['average_points'], 3)
        self.assertEqual(s.reference[s._x_positions[0]], 1.)
        self.assertEqual(s.reference[s._eta_positions[0]], 3.)
        updates = s.stats['anchor_updates']
        s.accept_average(AverageReference(3, (1.,), (3.,), True))
        self.assertEqual(s.stats['anchor_updates'], updates)
        self.assertIsNone(owner.best_master_solution)

    def owner(self, solver='highs', **extra):
        options = dict(root_solver=solver, **extra)
        # Geometry tests below exercise the retained incumbent-reference mode.
        options.setdefault('stabilization_reference', 'incumbent')
        options.setdefault('stabilization_adaptive_alpha', False)
        options.setdefault('root_solver_options', {'threads': 1} if solver.startswith('xpress') else {})
        validate_stabilization_options(options)
        owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()), 'stabilization-unit',
            master_creator=master, options=options, mpicomm=MPI.COMM_SELF)
        owner.initialize_master()
        return owner

    def test_option_defaults_and_compatibility(self):
        for opts, expected in (({}, True),
                               ({'cut_aggregation': 'single'}, True),
                               ({'cut_aggregation': 'groups'}, True)):
            validate_stabilization_options(opts)
            self.assertEqual(opts['synchronous_stabilization'], expected)
            self.assertEqual(opts['stabilization_reference'], 'feasible_average')
            self.assertEqual(opts['stabilization_average_half_life'], 2.)
        opts = {}
        validate_stabilization_options(opts, ('a',))
        self.assertFalse(opts['synchronous_stabilization'])
        for opts in ({'synchronous_stabilization': 1}, {'stabilization_alpha': 0.},
                     *({'stabilization_average_half_life': v} for v in (0, -1, True, float('nan'), float('inf'), '10')),
                     {'stabilization_reference': 'unknown'},
                     {'stabilization_adaptive_alpha': 1}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                validate_stabilization_options(opts)
        with self.assertRaisesRegex(ValueError, 'without embedded'):
            validate_stabilization_options({'synchronous_stabilization': True}, ('a',))

    def test_inactive_options_are_rejected(self):
        for key, value in (('stabilization_retention', .5),
                           ('stabilization_stall_limit', 5),
                           ('stabilization_stall_abs_tol', 1e-6)):
            with self.subTest(option=key), self.assertRaisesRegex(
                    ValueError, 'Removed inactive L-shaped options: ' + key):
                validate_stabilization_options({key: value})

    def seed(self, owner, stabilizer, x=2., eta=0., candidate_id=1):
        owner.descriptor.model.x.set_value(x)
        owner.descriptor.model.z.set_value(2*x)
        owner.descriptor.model.eta['a'].set_value(eta)
        candidate = MasterCandidate(candidate_id, (x,), (eta,),
            master_cost=2.75*x, phase='incumbent')
        stabilizer.accept_local(candidate, {'incumbent_id': candidate_id})

    def test_driver_screens_raw_point_when_only_retained_reference_is_available(self):
        class Published(Exception):
            pass

        for evaluate_raw in (False, True):
            for weight in (.2, 1.):
                with self.subTest(evaluate_raw=evaluate_raw, weight=weight):
                    owner = self.owner(lp_max_iter=0, evaluate_master_point=evaluate_raw,
                                       stabilization_initial_reference_weight=weight)
                    model = owner.descriptor.model
                    owner.startup_anchor = ((1.,), (4.,))
                    owner.startup_reference_data = dict(cache=owner.validation_cache,
                        snapshot=pyo.ComponentMap(((model.x, 1.), (model.z, 2.), (model.eta['a'], 4.))))
                    # A neighborhood incumbent lacks this master's auxiliary z.
                    # Accepting it clears the moving reference, but retains the
                    # complete startup snapshot for stabilization.
                    channel = SimpleNamespace(opt=owner,
                        reference=(None, MasterCandidate(2, (0.,), (3.,), master_cost=0.)),
                        progress=lambda: None, take_controls=lambda: [])
                    published = []
                    def publish(candidate):
                        published.append(candidate)
                        raise Published
                    channel.publish_candidate = publish
                    with self.assertRaises(Published):
                        master_driver(channel)
                    candidate, = published
                    self.assertEqual(candidate.source, STABILIZED_SOURCE)
                    self.assertEqual(candidate.screening_values, (0.,))
                    self.assertEqual(candidate.screening_eta_values, (0.,))
                    self.assertAlmostEqual(candidate.values[0], .8)
                    self.assertAlmostEqual(model.z.value, 1.6)
                    self.assertAlmostEqual(candidate.eta_values[0], 3.2)
                    self.assertEqual(owner.lshaped_diagnostics['synchronous_stabilization']['incomplete_anchors'], 1)

    def test_adaptation_explores_then_rewards_useful_rounds(self):
        controller = AdaptiveAlpha(.2)
        seen = []
        for _ in range(5):
            seen.append(controller.alpha)
            controller.observe(.8 if controller.alpha == .1 else .4, 1., 1, .5)
        self.assertEqual(seen, [.2, .1, .4, .05, .8])
        self.assertEqual(controller.alpha, .1)
        for initial in (.01, .4, .99):
            controller = AdaptiveAlpha(initial)
            self.assertEqual(controller.alpha, initial)
            self.assertTrue(all(0 < a < 1 for a in controller.grid))
            for _ in range(20):
                controller.observe(1., 1., 1, .5)
                self.assertIn(controller.alpha, controller.grid)

    def test_alpha_refines_below_and_above_point_eight_and_probes_far_end(self):
        controller = AdaptiveAlpha(.2)
        stats = controller.stats
        seen = []
        for _ in range(18):
            alpha = controller.alpha
            seen.append(alpha)
            controller.observe(1. if alpha == .8 else .1, 1., 1, .5)
        for expected in (.6, .9, .9999):
            self.assertTrue(any(abs(a-expected) < 1e-12 for a in seen), seen)
        self.assertIs(controller.stats, stats)
        self.assertEqual(controller.grid, [row['alpha'] for row in stats])
        self.assertEqual(sum(row['trials'] for row in stats), len(seen))
        self.assertEqual(stats[controller.grid.index(.8)]['reward'], 1.)

    def test_alpha_discovers_an_intermediate_peak_and_revisits_old_weights(self):
        controller = AdaptiveAlpha(.2)
        for _ in range(160):
            alpha = controller.alpha
            reward = max(0., 1.-abs(alpha-.65))
            controller.observe(reward, 1., 1, .5)
        best = max(controller.stats, key=lambda row: row['reward'])
        self.assertLess(abs(best['alpha']-.65), .02)
        self.assertGreater(controller.stats[controller.grid.index(.05)]['trials'], 1)
        self.assertTrue(all(0 < a <= .9999 for a in controller.grid))
        self.assertLess(len(controller.grid), 100)

    def test_no_fresh_cut_can_expand_past_the_original_upper_limit(self):
        controller = AdaptiveAlpha(.2)
        for _ in range(80):
            controller.observe(0., 1., 0, 0., failure='no_fresh_cut')
        self.assertAlmostEqual(controller.alpha, .9999)
        self.assertTrue(all(a < 1. for a in controller.grid))
        previous = controller.alpha
        controller.observe(0., 1., 0, 0., failure='infeasible')
        self.assertLess(controller.alpha, previous)

    def test_alpha_halves_remaining_distance_even_after_broad_cap_probe(self):
        controller = AdaptiveAlpha(.99)
        controller._select(controller.upper)
        self.assertAlmostEqual(controller._refine(controller.index, -1), .995)
        controller._select(.99)
        self.assertAlmostEqual(controller._refine(controller.index, 1), .995)
        for expected in (.995, .9975, .99875, .999375, .9996875, .99984375, .9999):
            controller.observe(0., 1., 0, 0., failure='no_fresh_cut')
            self.assertAlmostEqual(controller.alpha, expected)
        self.assertTrue(all(a < 1. for a in controller.grid))

    def test_adaptation_uses_full_segment_without_extra_solves(self):
        owner = self.owner(stabilization_adaptive_alpha=True)
        s = SynchronousStabilizer(owner)
        # v(master)=4, v(anchor)=-1, alpha=.2 gives v(trial)=0.
        # The cut excludes 4/5 of the segment; its reward is .8 per round.
        with patch.object(owner.solver_state, 'solve', side_effect=AssertionError('extra solve')):
            s.feedback([object()], [{'status': 'optimal'}], separation=(4., 0., 1), elapsed=2.)
        row = next(r for r in s.adaptation.stats if r['alpha'] == .2)
        self.assertAlmostEqual(row['mean_exclusion'], .8)
        self.assertAlmostEqual(row['reward'], .8)
        self.assertEqual(row['seconds'], 2.)
        self.assertEqual(s.adaptation.alpha, .1)
        self.seed(owner, s)
        self.assertTrue(s.apply(solve_master(owner)))
        self.assertAlmostEqual(owner.descriptor.model.x.value, 1.8)

    def test_grouped_reward_counts_actual_group_etas(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var()
        model.eta = pyo.Var(('g',))
        cache = SimpleNamespace(variables=(model.x, model.eta['g']),
            affine=True, _first_stage_positions={'ROOT:0': 0}, _eta_positions={'g': 1})
        owner = SimpleNamespace(validation_cache=cache, context=context(('a', 'b'), n=1),
            options={'synchronous_stabilization': True, 'stabilization_adaptive_alpha': True})
        stabilizer = SynchronousStabilizer(owner)
        stabilizer.feedback([object()], [{'status': 'optimal'}]*2,
                            separation=(4., 0., 1), elapsed=2.)
        row = next(r for r in stabilizer.adaptation.stats if r['alpha'] == .2)
        self.assertAlmostEqual(row['reward'], .8)
        with self.assertRaisesRegex(RuntimeError, 'Invalid adaptive-alpha'):
            stabilizer.feedback([object()], [], separation=(4., 0., 2), elapsed=2.)

    def test_alpha_sequence_is_independent_of_elapsed_times(self):
        controls = [SynchronousStabilizer(self.owner(stabilization_adaptive_alpha=True))
                    for _ in range(3)]
        for k in range(24):
            self.assertEqual(len({s.adaptation.alpha for s in controls}), 1)
            # Prefer alpha .1 by its geometric exclusion. Vary costs by both
            # alpha and round, including zero and a large one-time startup.
            alpha = controls[0].adaptation.alpha
            reference_violation = -1. if alpha == .1 else -6.
            trial = alpha*4.+(1-alpha)*reference_violation
            times = (1., 1e4 if k == 0 or alpha == .1 else .001,
                     0. if k % 2 else 17.)
            for s, elapsed in zip(controls, times):
                s.feedback([object()], [{'status': 'optimal'}],
                           separation=(4., trial, 1), elapsed=elapsed)
            expected = [{key: value for key, value in row.items() if key != 'seconds'}
                        for row in controls[0].adaptation.stats]
            for s in controls[1:]:
                self.assertEqual(expected, [{key: value for key, value in row.items() if key != 'seconds'}
                                            for row in s.adaptation.stats])
        self.assertEqual(len({s.adaptation.alpha for s in controls}), 1)
        self.assertNotEqual(controls[0].adaptation.stats, controls[1].adaptation.stats)

    def test_adaptation_failure_steps_keep_ordinary_recovery(self):
        for status, expected in (('infeasible', .1), ('optimal', .4)):
            s = SynchronousStabilizer(self.owner(stabilization_adaptive_alpha=True))
            s.feedback([], [{'status': status}], separation=(0., 0., 0), elapsed=1.)
            self.assertTrue(s.raw_round_due)
            self.assertEqual(s.adaptation.alpha, expected)
            self.assertFalse(s.apply(SimpleNamespace(termination='optimal')))
        s = SynchronousStabilizer(self.owner(stabilization_adaptive_alpha=True))
        with self.assertRaisesRegex(RuntimeError, 'feasible trial anchor'):
            s.feedback([object()], [], separation=(4., 2., 1), elapsed=1.)
        with self.assertRaisesRegex(RuntimeError, 'Invalid adaptive-alpha'):
            s.feedback([object()], [], separation=(float('nan'), 0., 1), elapsed=1.)

    def test_near_one_alpha_does_not_amplify_scalar_roundoff_into_an_error(self):
        owner = self.owner(stabilization_adaptive_alpha=True, stabilization_alpha=.999999999)
        s = SynchronousStabilizer(owner)
        # Numeric dot products for a cut with zero violation at the anchor.
        # Direct division reconstructs +2.49e-5, above the ordinary tolerance.
        raw, trial = 21.364963803084066, 21.364963781719126
        s.feedback([object()], [{'status': 'optimal'}], separation=(raw, trial, 1), elapsed=1.)
        self.assertEqual(sum(r['trials'] for r in s.adaptation.stats), 1)
        # A material inconsistency must still raise, even for this alpha.
        s = SynchronousStabilizer(owner)
        with self.assertRaisesRegex(RuntimeError, 'feasible trial anchor'):
            s.feedback([object()], [{'status': 'optimal'}],
                       separation=(raw, trial+1e-6, 1), elapsed=1.)

    def test_certified_anchor_preserves_affine_auxiliaries_without_model_walks(self):
        for solver in ('highs', 'xpress_persistent'):
            if not pyo.SolverFactory(solver).available(exception_flag=False):
                continue
            with self.subTest(solver=solver):
                owner = self.owner(solver)
                stabilizer = SynchronousStabilizer(owner)
                self.seed(owner, stabilizer)
                outcome = solve_master(owner)
                with patch.object(owner.descriptor.model, 'component_data_objects',
                                  side_effect=AssertionError('repeated model walk')):
                    self.assertTrue(stabilizer.apply(outcome))
                self.assertAlmostEqual(owner.descriptor.model.x.value, 1.6)
                self.assertAlmostEqual(owner.descriptor.model.z.value, 3.2)
                self.assertAlmostEqual(owner.descriptor.actual_cost(), 4.4)
                self.assertEqual(stabilizer.stats['anchor_updates'], 1)
                geometry = stabilizer.stats['trial_geometry'][-1]
                self.assertEqual(geometry['round'], 1)
                self.assertEqual(geometry['alpha'], .2)
                self.assertAlmostEqual(geometry['reference_master_x_distance'], 1.)
                self.assertAlmostEqual(geometry['trial_master_x_distance'], .8)
                for name in ('x', 'eta'):
                    self.assertAlmostEqual(geometry[f'trial_master_{name}_distance'],
                        .8*geometry[f'reference_master_{name}_distance'])

    def test_flat_bounds_do_not_disable_stabilization(self):
        owner = self.owner()
        s = SynchronousStabilizer(owner)
        self.seed(owner, s)
        outcome = SimpleNamespace(termination='optimal', outer_bound=0.)
        for _ in range(10):
            owner.descriptor.model.x.set_value(0.)
            owner.descriptor.model.z.set_value(0.)
            self.assertTrue(s.apply(outcome))
        self.assertEqual(s.stats['separation_rounds'], 10)

    def test_no_anchor_has_no_auxiliary_solve_and_uses_raw_point(self):
        owner = self.owner()
        s = SynchronousStabilizer(owner)
        with patch.object(owner.solver_state, 'solve', side_effect=AssertionError('extra solve')):
            s.initialize()
        outcome = solve_master(owner)
        before = owner.validation_cache.snapshot()
        self.assertFalse(s.apply(outcome))
        self.assertEqual(owner.validation_cache.snapshot(), before)
        self.assertEqual(s.stats['reference_initialization'], 'awaiting_incumbent')

    def test_fractional_startup_anchor_does_not_become_integer_incumbent(self):
        for lp_phase in (True, False):
            with self.subTest(lp_phase=lp_phase):
                self.check_fractional_startup_anchor(lp_phase)

    def test_retained_xbar_uses_matching_eta_without_extra_solves(self):
        def plain():
            m = pyo.ConcreteModel()
            m.x = pyo.Var(bounds=(0., 2.))
            m.obj = pyo.Objective(expr=m.x)
            return MasterModel(m, {'ROOT:0': m.x})
        for weight in (0., .1, 1.):
            with self.subTest(weight=weight):
                owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()), 'retained-xbar',
                    master_creator=plain, options=dict(root_solver='highs', synchronous_stabilization=True,
                        stabilization_reference='feasible_average', stabilization_adaptive_alpha=False,
                        stabilization_initial_reference_weight=weight, stabilization_alpha=.2),
                    mpicomm=MPI.COMM_SELF, startup_anchor=((.5,), (10.,)))
                owner.initialize_master()
                s = SynchronousStabilizer(owner)
                with patch.object(owner.solver_state, 'solve', side_effect=AssertionError('extra solve')), \
                     patch.object(owner.descriptor.model, 'component_data_objects', side_effect=AssertionError('model walk')):
                    s.initialize()
                    # A new, cheaper feasible mean normally displaces xbar.
                    s.accept_average(AverageReference(1, (1.,), (2.,), iteration=100))
                    owner.descriptor.model.x.set_value(0.)
                    owner.descriptor.model.eta['a'].set_value(0.)
                    self.assertTrue(s.apply(SimpleNamespace(termination='optimal')))
                self.assertAlmostEqual(owner.descriptor.model.x.value, .8*((1-weight)*1.+weight*.5))
                self.assertAlmostEqual(owner.descriptor.model.eta['a'].value, .8*((1-weight)*2.+weight*10.))
                self.assertIsNone(s.anchor_objective)
                self.assertIsNone(owner.best_master_solution)
                # A rejected startup point must never become a retained seed.
                owner.startup_anchor = ((.5,), None)
                rejected = SynchronousStabilizer(owner)
                rejected.initialize()
                self.assertIsNone(rejected._retained_startup_reference)

    def check_fractional_startup_anchor(self, lp_phase):
        def plain():
            m = pyo.ConcreteModel()
            m.x = pyo.Var(domain=pyo.Integers, bounds=(0., 2.))
            m.obj = pyo.Objective(expr=m.x)
            return MasterModel(m, {'ROOT:0': m.x})
        owner = LShapedMasterModel(('a',), context(('a',), n=1, groups=()), 'startup-anchor',
            master_creator=plain, options=dict(root_solver='highs', synchronous_stabilization=True,
                                              stabilization_reference='incumbent'),
            mpicomm=MPI.COMM_SELF, startup_anchor=((.5,), (0.,)))
        owner.initialize_master()
        if lp_phase:
            owner.solver_state.start_lp_phase()
        s = SynchronousStabilizer(owner)
        before = tuple(v.value for v in s.variables)
        with patch.object(owner.solver_state, 'solve', side_effect=AssertionError('extra solve')), \
             patch.object(owner.solver_state, 'set_incumbent', side_effect=AssertionError('fractional incumbent')), \
             patch.object(owner.descriptor.model, 'component_data_objects', side_effect=AssertionError('model walk')):
            s.initialize()
        self.assertEqual(tuple(v.value for v in s.variables), before)
        self.assertIsNone(owner.best_master_solution)
        self.assertIsNone(s.anchor_objective)
        self.assertEqual(s.stats['anchor_kind'], 'relaxation')
        self.assertTrue(s.apply(solve_master(owner)))
        self.assertAlmostEqual(owner.descriptor.model.x.value, .4)
        self.assertEqual(owner.descriptor.model.x.is_integer(), not lp_phase)
        candidate = _master_candidate(owner, 2, MasterOutcome('optimal', 0., True),
            0., phase='lp' if lp_phase else 'mip', source=STABILIZED_SOURCE)
        self.assertFalse(candidate.incumbent_eligible)
        self.assertTrue(candidate.reference_eligible)
        # Default validation still enforces integer domains on loaded MIP points.
        self.assertEqual(owner.validation_cache.feasible(1e-6), lp_phase)
        # The first actual incumbent replaces the cheaper fractional point.
        s.accept_reference(MasterCandidate(1, (1.,), (10.,), master_cost=1.))
        self.assertEqual(s.stats['anchor_kind'], 'incumbent')
        self.assertEqual(s.anchor_objective, 11.)
        self.assertEqual(s.reference[s._x_positions[0]], 1.)

    def test_startup_anchor_requires_complete_feasible_relaxed_master(self):
        owner = self.owner()
        owner.startup_anchor = ((1.,), (0.,))
        s = SynchronousStabilizer(owner)
        s.initialize()
        self.assertIsNone(s.reference)
        self.assertEqual(s.stats['startup_anchor_status'], 'incomplete_auxiliaries')
        # With the auxiliary fixed inconsistently, affine row feasibility fails.
        owner.descriptor.model.z.fix(0.)
        s.initialize()
        self.assertIsNone(s.reference)
        self.assertEqual(s.stats['startup_anchor_status'], 'infeasible_master')
        owner.descriptor.model.z.fix(2.)
        s.initialize()
        self.assertEqual(s.stats['startup_anchor_status'], 'accepted')
        self.assertAlmostEqual(s.reference[s._x_positions[0]], 1.)

    def test_infeasible_startup_recourse_does_not_supply_an_anchor(self):
        owner = self.owner()
        owner.startup_anchor = ((1.,), None)
        s = SynchronousStabilizer(owner)
        s.initialize()
        self.assertIsNone(s.reference)
        self.assertEqual(s.stats['startup_anchor_status'], 'infeasible_recourse')

    def test_infeasible_and_no_cut_trials_recover_for_one_round(self):
        for cuts, statuses in (([object()], [{'status': 'infeasible'}]),
                               ([], [{'status': 'optimal'}])):
            owner = self.owner()
            s = SynchronousStabilizer(owner)
            self.seed(owner, s)
            outcome = solve_master(owner)
            s.feedback(cuts, statuses)
            self.assertFalse(s.apply(outcome))
            self.assertEqual(owner.descriptor.model.x.value, 0.)
            self.assertTrue(s.apply(outcome))
            self.assertEqual(s.stats['recovery_rounds'], 1)

    def test_tiny_cuts_do_not_reset_progress_recovery(self):
        from mpisppy.tests.test_lshaped_stabilization_progress import trial, raw, results
        owner = self.owner(stabilization_progress_window=1)
        s = SynchronousStabilizer(owner)
        self.seed(owner, s)
        outcome = solve_master(owner)
        for index in range(2):
            point = trial(index)
            s.observe_progress(point, results())
            # Nonempty admitted cuts still count for the ordinary fallback,
            # but cannot mask flat bounds and unresolved raw recourse error.
            s.feedback([object()], results())
            s.observe_progress(raw(point), results())
        for _ in range(3):
            s.feedback([object()], results())
            self.assertFalse(s.apply(outcome))
        self.assertEqual(s.stats['recovery_rounds'], 3)
        self.assertEqual(s.stats['progress']['recoveries'], 1)
        self.assertTrue(s.raw_separation_due)

    def test_only_improving_complete_anchors_replace_reference(self):
        owner = self.owner()
        s = SynchronousStabilizer(owner)
        self.seed(owner, s)
        first = s.reference.copy()
        s.accept_reference(MasterCandidate(3, (2.,), (10.,), master_cost=5.5))
        np.testing.assert_equal(s.reference, first)
        # This external improvement lacks z, so never combine its x with old z.
        s.accept_reference(MasterCandidate(5, (1.,), (0.,), master_cost=2.75))
        self.assertIsNone(s.reference)
        s.accept_reference(MasterCandidate(5, (1.,), (0.,), master_cost=2.75))
        self.assertEqual(s.stats['incomplete_anchors'], 1)
        self.seed(owner, s, x=1., candidate_id=5)
        self.assertEqual(s.stats['anchor_candidate_id'], 5)
        self.assertEqual(s.reference[owner.validation_cache._first_stage_positions['ROOT:0']], 1.)

    def test_external_anchor_updates_complete_x_eta_master(self):
        owner = self.owner()
        owner.descriptor.model.z.fix(0.)
        s = SynchronousStabilizer(owner)
        s.accept_reference(MasterCandidate(3, (0.,), (10.,), master_cost=0.))
        s.accept_reference(MasterCandidate(5, (0.,), (5.,), master_cost=0.))
        s.accept_reference(MasterCandidate(3, (0.,), (10.,), master_cost=0.))
        self.assertEqual(s.stats['anchor_candidate_id'], 5)
        self.assertEqual(s.anchor_objective, 5.)
        self.assertEqual(s.stats['anchor_updates'], 2)

    def test_fresh_owner_selection_ignores_trial_eta_and_old_pool_rows(self):
        ctx = context(('a',), n=1, groups=())
        owner = object.__new__(LShapedEvaluatorModel)
        owner.aggregation = None
        owner.context, owner.options = ctx, {}
        owner.cut_pools = make_cut_pools(ctx, ('a',))
        pool = owner.cut_pools['a']
        pool.add(cut('a', 'old', 50., candidate=1))
        fresh = pool.add(cut('a', 'fresh', 2., candidate=2))
        owner._fresh_cut_ids = [('a', fresh)]
        point = MasterCandidate(2, (0.,), (100.,), source=STABILIZED_SOURCE,
                                screening_values=(0.,), screening_eta_values=(0.,))
        selected = owner.select_cuts(point)
        self.assertEqual([r.cut_id for r in selected], ['fresh'])
        pool.mark_delivered(('fresh',))
        self.assertEqual(owner.select_cuts(point), ())

    def test_fixed_coordinates_are_preserved_exactly(self):
        owner = self.owner()
        m = owner.descriptor.model
        m.x.fix(.1)
        m.z.fix(.2)
        m.eta['a'].set_value(0.)
        s = SynchronousStabilizer(owner)
        s.accept_reference(MasterCandidate(1, (.1,), (1.,), master_cost=.275))
        self.assertFalse(s.apply(SimpleNamespace(termination='optimal', outer_bound=0.)))
        self.assertEqual(m.x.value, .1)
        self.assertEqual(m.z.value, .2)


if __name__ == '__main__':
    unittest.main()
