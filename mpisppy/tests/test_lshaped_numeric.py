###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Numeric bulk codec and bounded reliable framing regressions."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.group_feedback import GroupFeedback
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.numeric import (
    NumericChunkReceiver,
    NumericChunkSender,
    NumericCodec,
)
from mpisppy.utils.lshaped.protocol import (
    HEADER_LENGTH,
    LShapedProtocolError,
    MailboxBusy,
    MasterCandidate,
)
from mpisppy.utils.lshaped.stabilization import AverageReference


class TestNumericBulk(unittest.TestCase):
    def test_optional_group_feedback_with_and_without_average(self):
        feedback = GroupFeedback(8, 6, 21, (.02, .03))
        average = AverageReference(37, (1., 2., 3.), (4., 5.), True, iteration=52, weight=8.75)
        for mean in (None, average):
            data = self.codec.pack_reference(self.candidate, None, mean, feedback)
            result = self.codec.unpack_reference(self.roundtrip(data.copy(), words=1),
                                                with_average=True, with_feedback=True)
            self.assertEqual(result, (self.candidate, None, mean, feedback))
            self.assertEqual(self.codec.unpack_reference(data), (self.candidate, None))
        default = self.codec.pack_reference(None, self.candidate, average)
        self.assertEqual(self.codec.unpack_reference(default, with_average=True, with_feedback=True),
                         (None, self.candidate, average, None))
        for invalid in (replace(feedback, scores=(.1,)), replace(feedback, scores=(-.1, .2)),
                        replace(feedback, scores=(float('nan'), .2)),
                        replace(feedback, scores=(float('inf'), .2)),
                        replace(feedback, iteration=5), replace(feedback, observation_iteration=0),
                        replace(feedback, candidate_id=0), replace(feedback, candidate_id=1.5),
                        replace(feedback, iteration=True)):
            with self.subTest(invalid=invalid), self.assertRaises(LShapedProtocolError):
                self.codec.pack_reference(None, None, feedback=invalid)
        for invalid in ([0, 0, -2], [0, 0, -2, -1, 8, 6, 21, .02, .03],
                        [0, 0, -2, 1, 8, 6, 21, .02, .03]):
            with self.subTest(invalid=invalid), self.assertRaises(LShapedProtocolError):
                self.codec.unpack_reference(np.asarray(invalid, dtype='d'), with_feedback=True)

    def test_feasible_average_reference_roundtrip_and_validation(self):
        average = AverageReference(37, (1., 2., 3.), (4., 5.), True, iteration=52, weight=8.75)
        packet = self.codec.pack_reference(None, self.candidate, average)
        result = self.codec.unpack_reference(self.roundtrip(packet, words=1), with_average=True)
        self.assertEqual(result, (None, self.candidate, average))
        for invalid in (replace(average, count=0), replace(average, values=(1.,)),
                        replace(average, eta_values=(float('nan'), 1.)),
                        replace(average, iteration=-1), replace(average, iteration=1.5),
                        replace(average, weight=-1.), replace(average, weight=float('nan')),
                        replace(average, weight=float('inf')), replace(average, weight=True),
                        replace(average, startup_seen=2)):
            with self.subTest(invalid=invalid), self.assertRaises(LShapedProtocolError):
                self.codec.pack_reference(None, None, invalid)

    def test_reference_eligibility_roundtrip_is_independent_of_integrality(self):
        candidate = replace(self.candidate, incumbent_eligible=False, reference_eligible=True)
        self.assertEqual(self.codec.unpack_candidate(self.codec.pack_candidate(candidate)), candidate)
        with self.assertRaises(LShapedProtocolError):
            self.codec.pack_candidate(replace(candidate, reference_eligible=1))

    def setUp(self):
        self.context = MasterBuildContext(('a', 'embedded', 'β'), ('ROOT:0', 'ROOT:1', 'ROOT:2'),
                                         {'a': 0., 'β': 0.}, ('embedded',), True, 0.)
        self.codec = NumericCodec(self.context)
        self.candidate = MasterCandidate(7, (1., -2., 3.), (.5, 4.), phase='incumbent',
                                         master_cost=-6., source='PH-α.csv', generate_cuts=False)
        self.cuts = (
            CutRecord('a:custom-id-α', 'a', 7, -3., self.context.variable_ids,
                      (1., 0., -2.), (('a', -1.),), self.candidate.values, 9),
            CutRecord('sparse', 'β', 7, 5., ('ROOT:2', 'ROOT:0'),
                      (-1., 2.), (('β', -.75), ('a', -.25)), (99., 5.)),
            CutRecord('empty', 'a', 7, 1., (), (), (), ()),
        )

    def roundtrip(self, data, words=3):
        sender = NumericChunkSender((1, 2, 3, 4), words, 4096)
        receiver = NumericChunkReceiver((1, 2, 3, 4), words, 4096)
        sender.queue(data)
        original = data.copy()
        data[:] = 99.  # Queue owns its outstanding message.
        with self.assertRaises(MailboxBusy):
            sender.queue(data)
        result = None
        while sender.busy:
            frame = sender.frame()
            self.assertIsNone(sender.frame())
            message, ack = receiver.accept(frame)
            duplicate, dup_ack = receiver.accept(frame)
            self.assertIsNone(duplicate)
            self.assertEqual(ack, dup_ack)
            if message is not None:
                result = message
            sender.acknowledge(*ack)
        np.testing.assert_array_equal(result, original)
        self.assertIsNone(receiver.pending)
        return result

    def test_candidate_dense_sparse_empty_cuts_and_unicode_roundtrip_without_json(self):
        with patch('mpisppy.utils.lshaped.protocol._encode', side_effect=AssertionError('JSON encode')):
            candidate = self.codec.unpack_candidate(self.roundtrip(self.codec.pack_candidate(self.candidate)))
            cuts = self.codec.unpack_cuts(self.roundtrip(self.codec.pack_cuts(self.cuts, candidate)), candidate)
        self.assertEqual(candidate, self.candidate)
        self.assertEqual(cuts, self.cuts)
        self.assertEqual(self.codec.unpack_cuts(self.codec.pack_cuts((), candidate), candidate), ())

    def test_evaluation_roundtrip(self):
        statuses = [dict(scenario_id='a', candidate_id=7, status='optimal', objective=-4.,
                         termination_condition='optimal'),
                    dict(scenario_id='β', candidate_id=7, status='interrupted', objective=None,
                         termination_condition='limit-α')]
        cuts = (replace(self.cuts[0], candidate_id=3), *self.cuts[1:])
        data = self.codec.pack_evaluation(self.codec.pack_cuts(cuts, self.candidate),
                                          statuses, 7, 4096)
        result = self.codec.unpack_evaluations((self.roundtrip(data, words=1),), self.candidate, 4096)
        self.assertEqual(result, (cuts, tuple(statuses)))

    def test_evaluation_preserves_independent_section_capacities(self):
        statuses = [dict(scenario_id=s, candidate_id=7, status='optimal', objective=1.,
                         termination_condition='optimal') for s in self.codec.scenarios]
        cuts = self.codec.pack_cuts(self.cuts, self.candidate)
        limit = max(cuts.nbytes, self.codec.pack_statuses(statuses, 7).nbytes)
        packet = self.codec.pack_evaluation(cuts, statuses, 7, limit)
        self.assertGreater(packet.nbytes, limit)
        sender = NumericChunkSender((1, 2, 3, 4), 3, 2*limit+16)
        receiver = NumericChunkReceiver((1, 2, 3, 4), 3, 2*limit+16)
        sender.queue(packet)
        result = None
        while sender.busy:
            message, ack = receiver.accept(sender.frame())
            sender.acknowledge(*ack)
            if message is not None:
                result = message
        self.assertEqual(self.codec.unpack_evaluations((result,), self.candidate, limit),
                         (self.cuts, tuple(statuses)))

        # Either section must still fit its own limit even when the total fits
        # the doubled envelope allowance. Exercise both sender and receiver.
        for oversized in ('cuts', 'statuses'):
            with self.subTest(oversized=oversized):
                current = statuses if oversized == 'cuts' else [
                    dict(s, termination_condition='x'*1000) for s in statuses]
                status_size = self.codec.pack_statuses(current, 7).nbytes
                limit = max(cuts.nbytes, status_size)-8
                self.assertLessEqual(min(cuts.nbytes, status_size), limit)
                packet = self.codec.pack_evaluation(cuts, current, 7, limit+8)
                self.assertLessEqual(packet.nbytes, 2*limit+16)
                with self.assertRaisesRegex(LShapedProtocolError, 'section.*byte limit'):
                    self.codec.pack_evaluation(cuts, current, 7, limit)
                with self.assertRaisesRegex(LShapedProtocolError, 'section.*byte limit'):
                    self.codec.unpack_evaluations((packet,), self.candidate, limit)

    def test_owner_packets_require_complete_consistent_global_evaluation(self):
        statuses = [dict(scenario_id=s, candidate_id=7, status='optimal', objective=1.,
                         termination_condition='optimal') for s in self.codec.scenarios]

        def packet(cuts, status, cid=7):
            return self.codec.pack_evaluation(self.codec.pack_cuts(cuts, self.candidate),
                status, cid, 4096)

        first = packet(self.cuts[:1], statuses[:1])
        second = packet(self.cuts[1:], statuses[1:])
        empty = packet((), ())
        self.assertEqual(self.codec.unpack_evaluations((first, empty, second), self.candidate, 4096),
                         (self.cuts, tuple(statuses)))
        with self.assertRaisesRegex(LShapedProtocolError, 'every decomposed scenario'):
            self.codec.unpack_evaluations((first, empty), self.candidate, 4096)
        with self.assertRaisesRegex(LShapedProtocolError, 'evaluated candidate'):
            mixed = packet(self.cuts[1:], [dict(statuses[1], candidate_id=8)], cid=8)
            self.codec.unpack_evaluations((first, mixed), self.candidate, 4096)
        with self.assertRaisesRegex(LShapedProtocolError, 'Duplicate cut IDs'):
            duplicate = packet((replace(self.cuts[1], cut_id=self.cuts[0].cut_id),), statuses[1:])
            self.codec.unpack_evaluations((first, duplicate), self.candidate, 4096)

        # Local packets fit this limit; their combined cut section does not.
        limit = max(self.codec.pack_cuts(self.cuts[:1], self.candidate).nbytes,
                    self.codec.pack_cuts(self.cuts[1:], self.candidate).nbytes)
        with self.assertRaisesRegex(LShapedProtocolError, 'section.*byte limit'):
            self.codec.unpack_evaluations((first, second), self.candidate, limit)

    def test_cut_origin_preserved_and_generating_point_not_rebound(self):
        stale = replace(self.cuts[0], candidate_id=3)
        data = self.codec.pack_cuts((stale,), self.candidate)
        self.assertEqual(self.codec.unpack_cuts(data, self.candidate), (stale,))
        # A reference to the current candidate cannot be read at another ID.
        data = self.codec.pack_cuts(self.cuts[:1], self.candidate)
        with self.assertRaises(LShapedProtocolError):
            self.codec.unpack_cuts(data, replace(self.candidate, candidate_id=8))
        # Batch and row origin are explicit separate fields.
        data[5] = 3
        with self.assertRaisesRegex(LShapedProtocolError, 'reference'):
            self.codec.unpack_cuts(data, self.candidate)

    def test_startup_origin_zero_and_merge_preserve_explicit_points(self):
        candidate = SimpleNamespace(candidate_id=0, values=(0., 0., 0.))
        cuts = tuple(replace(c, candidate_id=0) for c in self.cuts)
        packets = [self.codec.pack_cuts(cuts[:1], candidate), self.codec.pack_cuts(cuts[1:], candidate),
                   self.codec.pack_cuts((), candidate)]
        self.assertEqual(self.codec.unpack_cuts(self.codec.merge_cut_packets(packets, 0), candidate), cuts)

    def test_future_cut_origin_is_rejected(self):
        with self.assertRaisesRegex(LShapedProtocolError, 'newer'):
            self.codec.pack_cuts((replace(self.cuts[0], candidate_id=8),), self.candidate)
        packet = self.codec.pack_cuts(self.cuts[:1], self.candidate)
        packet[5] = 8  # first row's generating candidate, distinct from batch ID
        with self.assertRaisesRegex(LShapedProtocolError, 'newer'):
            self.codec.unpack_cuts(packet, self.candidate)

    def test_invalid_numeric_frames_are_bounded_and_rejected(self):
        sender = NumericChunkSender((1, 2, 3, 4), 2, 128)
        receiver = NumericChunkReceiver((1, 2, 3, 4), 2, 128)
        with self.assertRaisesRegex(LShapedProtocolError, 'byte limit'):
            sender.queue(np.zeros(17))
        sender.queue(np.arange(6.))
        frame = sender.frame()
        for index, value in ((0, 1000), (1, 99), (5, 0), (6, 1), (8, 10000),
                             (9, 1), (HEADER_LENGTH, np.nan)):
            with self.subTest(index=index):
                bad = frame.copy()
                bad[index] = value
                fresh = NumericChunkReceiver((1, 2, 3, 4), 2, 128)
                with self.assertRaises(LShapedProtocolError):
                    fresh.accept(bad)
        receiver.accept(frame)
        sender.acknowledge(1, 0)
        bad = sender.frame()
        bad[8] = 5
        with self.assertRaisesRegex(LShapedProtocolError, 'mixed'):
            receiver.accept(bad)
        with self.assertRaisesRegex(LShapedProtocolError, 'unsent'):
            sender.acknowledge(1, 2)

    def test_malformed_messages_reject_dimensions_indices_and_nonfinite(self):
        data = self.codec.pack_candidate(self.candidate)
        for malformed in (data[:-1], np.append(data, 0.), np.where(np.arange(len(data)) == 13, np.nan, data)):
            with self.assertRaises(LShapedProtocolError):
                self.codec.unpack_candidate(malformed)
        data = self.codec.pack_cuts(self.cuts[1:2], self.candidate)
        # 3 batch + 11 row + 1 text length + len('sparse') = index vector.
        start = 15+len('sparse')
        for value in (3., -1., .5):
            bad = data.copy()
            bad[start] = value
            with self.assertRaises(LShapedProtocolError):
                self.codec.unpack_cuts(bad, self.candidate)
        bad = data.copy()
        bad[start+1] = bad[start]
        with self.assertRaisesRegex(LShapedProtocolError, 'unique'):
            self.codec.unpack_cuts(bad, self.candidate)

    def test_common_point_reference_removes_second_dense_vector(self):
        n = 40000
        ids = tuple(f'ROOT:{i}' for i in range(n))
        codec = NumericCodec(MasterBuildContext(('s',), ids, {'s': 0.}, (), True, 0.))
        candidate = MasterCandidate(1, tuple(float(i) for i in range(n)), (0.,))
        cut = CutRecord('s:1', 's', 1, 0., ids, (1.,)*n, (('s', -1.),), candidate.values)
        with patch('mpisppy.utils.lshaped.protocol._encode', side_effect=AssertionError('JSON encode')):
            payload = codec.pack_cuts((cut,), candidate)
        self.assertLess(payload.nbytes, n*8+1024)
        self.assertEqual(codec.unpack_cuts(payload, candidate), (cut,))
        cuts = (cut, replace(cut, cut_id='s:2'))
        decoded = codec.unpack_cuts(codec.pack_cuts(cuts, candidate), candidate)
        for row in decoded:
            self.assertIs(row.generating_point, candidate.values)

    def test_signed_zero_survives_optional_scalars_and_explicit_point(self):
        candidate = replace(self.candidate, values=(0., -2., 3.), master_cost=-0.)
        actual = self.codec.unpack_candidate(self.codec.pack_candidate(candidate))
        self.assertTrue(np.signbit(actual.master_cost))
        cut = replace(self.cuts[0], generating_point=(-0., -2., 3.))
        result = self.codec.unpack_cuts(self.codec.pack_cuts((cut,), candidate), candidate)[0]
        self.assertTrue(np.signbit(result.generating_point[0]))


if __name__ == '__main__':
    unittest.main()
