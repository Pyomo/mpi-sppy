"""Same-point recourse error and certified-bound progress guard stabilization."""

from dataclasses import replace
from types import SimpleNamespace
import unittest

from mpisppy.utils.lshaped.protocol import MasterCandidate
from mpisppy.utils.lshaped.stabilization import validate_stabilization_options
from mpisppy.utils.lshaped.stabilization_progress import StabilizationProgress


def results(value=12., status='optimal'):
    return [dict(scenario_id='a', status=status, objective=value)]


def trial(index, bound=100., phase='lp'):
    return MasterCandidate(2*index+2, (.5*index,), (20.,), outer_bound=bound,
        master_cost=0., phase=phase, source='stabilized_master',
        screening_values=(float(index),), screening_eta_values=(10.,),
        reference_eligible=True, incumbent_eligible=False)


def raw(point):
    return replace(point, candidate_id=point.candidate_id+1,
        values=point.screening_values, eta_values=point.screening_eta_values,
        phase='incumbent', source='master_evaluation', outer_bound=None,
        screening_values=(), screening_eta_values=())


class TestStabilizationProgress(unittest.TestCase):
    def guard(self, minimizing=True, **options):
        options.setdefault('stabilization_progress_window', 2)
        return StabilizationProgress(SimpleNamespace(options=options,
            context=SimpleNamespace(is_minimizing=minimizing, eta_groups=(('a', ('a',)),))))

    def observe_trial(self, guard, index, bound=100., phase='lp', evaluated=12.):
        point = trial(index, bound, phase)
        self.assertIsNone(guard.observe(point, results()))
        return guard.observe(raw(point), results(evaluated))

    def test_flat_bound_requires_unresolved_matching_raw_error_in_both_senses_and_phases(self):
        for phase in ('lp', 'mip'):
            for minimizing in (False, True):
                with self.subTest(phase=phase, minimizing=minimizing):
                    guard = self.guard(minimizing)
                    sign = 1 if minimizing else -1
                    for index in range(2):
                        self.assertIsNone(self.observe_trial(guard, index, sign*100., phase))
                    point = trial(2, sign*100., phase)
                    guard.observe(point, results(1000.))
                    self.assertFalse(guard.active)  # Trial error is not raw error.
                    transition = guard.observe(raw(point), results())
                    self.assertIn('unresolved raw recourse error', transition)
                    self.assertTrue(guard.active)
                    self.assertEqual(guard.stats['raw_error'], 2.)

    def test_small_raw_error_or_improving_bound_does_not_trigger(self):
        for accurate in (False, True):
            guard = self.guard()
            for index in range(10):
                self.observe_trial(guard, index, 100. if accurate else 100.+index,
                                   evaluated=10.+1e-8 if accurate else 12.)
                self.assertFalse(guard.active)

    def test_recovery_persists_then_resumes_on_progress_or_accurate_recourse(self):
        for reason in ('bound', 'recourse'):
            guard = self.guard()
            for index in range(3):
                self.observe_trial(guard, index)
            self.assertTrue(guard.active)
            for index in range(3, 6):
                point = replace(raw(trial(index)), phase='lp', source='master', outer_bound=100.)
                guard.observe(point, results())
                self.assertTrue(guard.active)
            point = replace(point, candidate_id=20, outer_bound=101. if reason == 'bound' else 100.)
            transition = guard.observe(point, results(10. if reason == 'recourse' else 12.))
            self.assertIn('improved' if reason == 'bound' else 'resolved', transition)
            self.assertFalse(guard.active)
            self.assertEqual(len(guard.bounds), 1)

    def test_tiny_improvements_accumulate_over_window(self):
        guard = self.guard(stabilization_progress_abs_tol=1., stabilization_progress_rel_tol=0.)
        for index in range(8):
            self.observe_trial(guard, index, 100.+.6*index)
            self.assertFalse(guard.active)

    def test_ignored_evaluations_do_not_advance_window_or_consume_pending(self):
        guard = self.guard()
        point = trial(0)
        guard.observe(point, results())
        for phase, source in (('warmup', 'startup_reference'), ('incumbent', 'rens'),
                              ('incumbent', 'rins'), ('incumbent', 'imported')):
            guard.observe(replace(point, phase=phase, source=source), results(1000.))
        self.assertEqual(len(guard.bounds), 1)
        guard.observe(raw(point), results())
        self.assertEqual(guard.stats['raw_candidate_id'], raw(point).candidate_id)

    def test_missing_mismatched_stale_or_incomplete_raw_results_cannot_trigger(self):
        for fault in ('missing', 'values', 'etas', 'stale', 'incomplete', 'infeasible', 'ineligible'):
            with self.subTest(fault=fault):
                guard = self.guard()
                for index in range(4):
                    point = trial(index)
                    guard.observe(point, results())
                    candidate, statuses = raw(point), results()
                    if fault == 'missing':
                        continue
                    if fault == 'values':
                        candidate = replace(candidate, values=(100.,))
                    elif fault == 'etas':
                        candidate = replace(candidate, eta_values=(0.,))
                    elif fault == 'stale':
                        candidate = replace(candidate, candidate_id=point.candidate_id-1)
                    elif fault == 'incomplete':
                        statuses = []
                    elif fault == 'infeasible':
                        statuses = results(None, 'infeasible')
                    elif fault == 'ineligible':
                        candidate = replace(candidate, reference_eligible=False)
                    guard.observe(candidate, statuses)
                self.assertFalse(guard.active)

    def test_prefetched_bound_does_not_relabel_raw_error(self):
        guard = self.guard()
        for index in range(2):
            self.observe_trial(guard, index)
        point = trial(2)
        guard.observe(point, results())
        # A following solve has finished, but has not been evaluated. Its
        # improved bound cannot be paired with this candidate's raw reply.
        following = trial(3, bound=120.)
        guard.observe(raw(point), results())
        self.assertTrue(guard.active)
        self.assertEqual(guard.recovery_bound, 100.)
        guard.observe(following, results())
        self.assertFalse(guard.active)

    def test_phase_switch_starts_fresh_window(self):
        guard = self.guard()
        for index in range(3):
            self.observe_trial(guard, index)
        point = trial(3, phase='mip')
        guard.observe(point, results())
        guard.observe(raw(point), results())
        self.assertFalse(guard.active)
        self.assertEqual(len(guard.bounds), 1)

    def test_group_error_aggregates_before_positive_parts_without_cross_group_cancellation(self):
        guard = self.guard()
        guard.context.eta_groups = (('ab', ('a', 'b')), ('c', ('c',)))
        point = replace(raw(trial(0)), eta_values=(10., 20.))
        statuses = [dict(scenario_id=name, status='optimal', objective=cost)
                    for name, cost in (('a', 8.), ('b', 4.), ('c', 10.))]
        self.assertEqual(guard._raw_error(point, statuses), (2., 30.))

    def test_disabled_window_and_unstabilized_runs_do_not_enter_recovery(self):
        for disabled in (True, False):
            guard = self.guard(stabilization_progress_window=0 if disabled else 2)
            for index in range(6):
                point = trial(index)
                if not disabled:
                    point = replace(raw(point), phase='lp', source='master', outer_bound=100.)
                guard.observe(point, results())
                guard.observe(raw(trial(index)), results())
            self.assertFalse(guard.active)

    def test_validation_and_config_forwarding(self):
        for suffix in ('window', 'abs_tol', 'rel_tol', 'recourse_abs_tol', 'recourse_rel_tol'):
            key = 'stabilization_progress_' + suffix
            for value in (-1, True, float('inf'), float('nan')):
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    validate_stabilization_options({key: value})
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        cfg = configuration()
        cfg.import_argparse(cfg.create_parser('progress').parse_args([
            '--lshaped-stabilization-progress-window', '7',
            '--lshaped-stabilization-progress-abs-tol', '.02',
            '--lshaped-stabilization-progress-rel-tol', '.03',
            '--lshaped-stabilization-progress-recourse-abs-tol', '.04',
            '--lshaped-stabilization-progress-recourse-rel-tol', '.05']))
        options = lshaped_runtime_options(cfg)
        for suffix, value in (('window', 7), ('abs_tol', .02), ('rel_tol', .03),
                              ('recourse_abs_tol', .04), ('recourse_rel_tol', .05)):
            self.assertEqual(options['stabilization_progress_' + suffix], value)
