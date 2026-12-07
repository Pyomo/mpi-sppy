"""Candidate-matched, objective-scaled feedback without additional solves."""
import unittest
from dataclasses import replace

from mpisppy.opt.lshaped_driver import ScenarioCertificate
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.group_feedback import (
    GroupFeedback,
    GroupFeedbackCollector,
    select_feedback_group,
)
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.protocol import MasterCandidate


class TestGroupFeedback(unittest.TestCase):
    def setUp(self):
        self.context = MasterBuildContext(('a', 'b', 'c', 'embedded'), ('x',), {},
            ('embedded',), True, 0., aggregation_groups=(('ab', ('a', 'b')), ('c', ('c',))))
        self.point = MasterCandidate(3, (0.,), (10., 10.), phase='lp', source='master', master_cost=100.)

    def results(self, point=None, values=(8., 5., 30.)):
        point = self.point if point is None else point
        return tuple(ScenarioCertificate(s, point.candidate_id, EvaluationStatus.OPTIMAL, q)
                     for s, q in zip(('a', 'b', 'c'), values))

    def test_shared_eta_sums_weighted_costs_before_positive_part(self):
        collector = GroupFeedbackCollector(self.context)
        self.assertTrue(collector.observe(self.point, self.results(), 1))
        self.assertEqual(collector.scores, (3./143., 20./143.))
        # Unequally probability-weighted costs are used directly. A negative
        # member contribution can offset another member within the shared eta.
        point = replace(self.point, candidate_id=6, eta_values=(0., 0.))
        other = GroupFeedbackCollector(self.context)
        other.observe(point, self.results(point, (9., -10., 4.)), 1)
        self.assertEqual(other.scores, (0., 4./103.))
        self.assertEqual(select_feedback_group(collector.snapshot()), 1)

    def test_full_objective_scale_and_currency_invariance(self):
        original = GroupFeedbackCollector(self.context)
        original.observe(self.point, self.results(), 1)
        scaled = GroupFeedbackCollector(self.context)
        point = replace(self.point, master_cost=100000., eta_values=(10000., 10000.))
        scaled.observe(point, self.results(point, (8000., 5000., 30000.)), 1)
        self.assertEqual(original.scores, scaled.scores)

    def test_raw_evaluation_requires_matching_screening_x_eta_and_iteration(self):
        stabilized = replace(self.point, source='stabilized_master', values=(.5,),
                             screening_values=self.point.values,
                             screening_eta_values=self.point.eta_values)
        raw = replace(self.point, candidate_id=6, phase='incumbent', source='master_evaluation')
        for invalid in (replace(raw, values=(1.,)), replace(raw, eta_values=(11., 10.))):
            collector = GroupFeedbackCollector(self.context)
            self.assertFalse(collector.observe(stabilized, self.results(stabilized), 1))
            self.assertFalse(collector.observe(invalid, self.results(invalid), 1))
            self.assertEqual(collector.candidate_id, 0)
        collector = GroupFeedbackCollector(self.context)
        collector.observe(stabilized, self.results(stabilized), 1)
        self.assertTrue(collector.observe(raw, self.results(raw), 1))
        self.assertEqual(collector.observation_iteration, 1)
        self.assertEqual(collector.candidate_id, 6)
        self.assertFalse(collector.observe(raw, self.results(raw), 1))
        collector = GroupFeedbackCollector(self.context)
        collector.observe(stabilized, self.results(stabilized), 1)
        self.assertFalse(collector.observe(raw, self.results(raw), 2))

    def test_missing_and_heuristic_results_are_not_zero_samples(self):
        collector = GroupFeedbackCollector(self.context)
        collector.observe(self.point, self.results(), 1)
        before = collector.scores
        point = replace(self.point, candidate_id=6)
        self.assertFalse(collector.observe(point, self.results(point)[:-1], 3))
        self.assertEqual(collector.scores, before)
        bad = list(self.results(point))
        bad[0] = replace(bad[0], candidate_id=999)
        self.assertFalse(collector.observe(point, bad, 3))
        self.assertFalse(collector.observe(replace(point, phase='incumbent', source='neighborhood'),
                                           self.results(point), 3))
        self.assertEqual(collector.scores, before)
        # One new observation after two main iterations gives old weight 1/2;
        # missing rounds contribute no synthetic zeros.
        self.assertTrue(collector.observe(point, self.results(point, (0., 0., 0.)), 3))
        for old, new in zip(before, collector.scores):
            self.assertAlmostEqual(new, old/3.)

    def test_freshness_noise_ties_and_mip_mode(self):
        collector = GroupFeedbackCollector(self.context)
        point = replace(self.point, phase='mip')
        collector.observe(point, self.results(point), 1)
        missing = replace(point, candidate_id=6)
        collector.observe(missing, (), 6)
        self.assertEqual(select_feedback_group(collector.snapshot()), 1)
        collector.observe(replace(point, candidate_id=9), (), 7)
        self.assertIsNone(select_feedback_group(collector.snapshot()))
        self.assertEqual(select_feedback_group(GroupFeedback(4, 3, 9, (.1, .1))), 0)
        self.assertIsNone(select_feedback_group(GroupFeedback(4, 3, 9, (1e-10, 0.))))
        noisy = GroupFeedbackCollector(self.context)
        noisy.observe(point, self.results(point, (5., 5.+1e-8, 10.+1e-8)), 1)
        self.assertEqual(noisy.scores, (0., 0.))
        self.assertIsNone(select_feedback_group(noisy.snapshot()))


if __name__ == '__main__':
    unittest.main()
