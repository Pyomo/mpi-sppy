"""Publish certified master bounds before spending work on recourse."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mpisppy import MPI
from mpisppy.cylinders.spwindow import Field
from mpisppy.opt.lshaped_driver import Coordinator, hub_driver
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate


class _ReachedRecourse(Exception):
    pass


class _Channel:
    def __init__(self, candidate):
        self.candidate = candidate
        self.controls, self.sent = [], []
        self.endpoint = SimpleNamespace(senders={Field.LSHAPED_CONTROL: SimpleNamespace(busy=False)})

    def receive_candidate(self):
        candidate, self.candidate = self.candidate, None
        return candidate

    def take_controls(self):
        controls, self.controls = self.controls, []
        return controls

    def send_control(self, message):
        self.sent.append(message)
        if message['kind'] == 'hub_drained':
            self.controls.append(dict(kind='stopped'))

    def outgoing_idle(self):
        return True

    def _on_leader(self, action):
        return action()


class TestEarlyGap(unittest.TestCase):
    def fixture(self, bound, *, minimizing=True, incumbent=10., **options):
        sign = 1 if minimizing else -1
        candidate = MasterCandidate(6, (1.,), (), phase='lp', source='stabilized_master',
                                    outer_bound=sign*bound, incumbent_eligible=False)
        heuristic = _Channel(MasterCandidate(1, (1.,), (), phase='incumbent', source='rens'))
        hub = _Channel(candidate)
        events = []

        def evaluate(candidate, **kwargs):
            events.append(('evaluate', candidate.candidate_id))
            raise _ReachedRecourse

        owner = SimpleNamespace(options=dict(neighborhood_master=True, neighborhood_master_count=1,
            cut_age_limit=0, cut_pool_age_limit=0, _lshaped_rens_feedback=False,
            lp_recourse_rel_tol=None, abs_gap=0., rel_gap=0.),
            is_minimizing=minimizing, context=SimpleNamespace(aggregation_groups=()),
            extensions=None, select_recipient=lambda index: None, evaluate_local=evaluate,
            _lshaped_iteration=3)
        owner.options.update(options)
        coordinator = Coordinator(owner)
        coordinator.lower, coordinator.upper = 0., incumbent
        coordinator.iterations = 3
        if incumbent is not None:
            coordinator.incumbent_id = 2
            coordinator.values = (0.,)
            coordinator.anchor_version = 1
            coordinator.incumbent_source = 'master'
        hub.opt, hub.cylinder_comm, hub.global_rank = owner, MPI.COMM_SELF, 0
        hub.latest_ib_char = hub.latest_ob_char = None
        hub.OuterBoundUpdate = lambda value: value
        hub.InnerBoundUpdate = lambda value, char: value
        hub.screen_trace = lambda: events.append(('screen', hub.BestOuterBound))
        hub.send_boundsout = lambda: events.append(('publish', hub.BestOuterBound))
        hub.heuristic_channels, hub.heuristic_channel = [heuristic], heuristic
        return hub, coordinator, events

    def run_hub(self, hub, coordinator):
        with patch('mpisppy.opt.lshaped_driver.Coordinator', return_value=coordinator), \
             patch('mpisppy.opt.lshaped_driver._pause'):
            hub_driver(hub)

    def test_closed_gap_skips_all_pending_evaluations_and_drains(self):
        for minimizing in (False, True):
            for bound, options in ((10., {}), (9.95, dict(abs_gap=.1)),
                                   (9., dict(rel_gap=.11)), (10.5, {}),
                                   (10.5, dict(abs_gap=-.1, rel_gap=-1.)),
                                   (10.5, dict(abs_gap=-1., rel_gap=-.01))):
                with self.subTest(minimizing=minimizing, bound=bound, options=options):
                    hub, coordinator, events = self.fixture(bound, minimizing=minimizing, **options)
                    self.run_hub(hub, coordinator)
                    sign = 1 if minimizing else -1
                    self.assertFalse(any(event[0] == 'evaluate' for event in events))
                    self.assertIn(('screen', sign*bound), events)
                    self.assertEqual(hub.result['termination'], 'optimal')
                    self.assertEqual(hub.result['iterations'], 3)
                    self.assertEqual(hub.result['incumbent_id'], 2)
                    self.assertEqual(hub.result['first_stage'], [0.])
                    self.assertEqual(hub.result['inner_bound'], sign*10.)
                    self.assertEqual(hub.result['outer_bound'], sign*bound)
                    for channel in (hub, hub.heuristic_channel):
                        self.assertEqual([message['kind'] for message in channel.sent], ['stop', 'hub_drained'])

    def test_open_gap_or_missing_incumbent_publishes_before_recourse(self):
        for minimizing in (False, True):
            for incumbent in (None, 10.):
                with self.subTest(minimizing=minimizing, incumbent=incumbent):
                    hub, coordinator, events = self.fixture(9., minimizing=minimizing, incumbent=incumbent)
                    with self.assertRaises(_ReachedRecourse):
                        self.run_hub(hub, coordinator)
                    bound = 9. if minimizing else -9.
                    self.assertLess(events.index(('screen', bound)), events.index(('evaluate', 6)))
                    self.assertLess(events.index(('publish', bound)), events.index(('evaluate', 6)))
                    self.assertEqual(coordinator.iterations, 3)

    def test_unchanged_bound_does_not_print_an_extra_row(self):
        hub, coordinator, events = self.fixture(-1.)
        with self.assertRaises(_ReachedRecourse):
            self.run_hub(hub, coordinator)
        self.assertEqual([event for event in events if event[0] == 'screen'], [('screen', 0.)])
        self.assertEqual(coordinator.lower, 0.)

    def test_negative_gap_thresholds_still_evaluate_at_equal_or_crossed_bounds(self):
        for minimizing in (False, True):
            for bound, tolerance in ((10., -1.), (10.5, -1.), (30., -100.)):
                with self.subTest(minimizing=minimizing, bound=bound):
                    hub, coordinator, events = self.fixture(
                        bound, minimizing=minimizing, abs_gap=tolerance, rel_gap=-1.)
                    with self.assertRaises(_ReachedRecourse):
                        self.run_hub(hub, coordinator)
                    self.assertIsNone(coordinator.termination)
                    self.assertIn(('evaluate', 6), events)

    def test_invalid_main_id_cannot_publish_a_bound(self):
        hub, coordinator, events = self.fixture(10.)
        hub.candidate = MasterCandidate(3, (1.,), (), outer_bound=10.)
        with self.assertRaisesRegex(LShapedProtocolError, 'does not belong'):
            self.run_hub(hub, coordinator)
        self.assertEqual(coordinator.lower, 0.)
