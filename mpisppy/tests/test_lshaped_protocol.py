###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Protocol invariants independent of MPI timing or a particular solver."""

import copy
import json
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mpisppy import MPI
from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
from mpisppy.cylinders.lshaped_transport import (
    EvaluationHubProtocol,
    LShapedTransportMixin,
    MasterSpokeProtocol,
    _Endpoint,
    _EvaluationReceiver,
    _EvaluationSender,
)
from mpisppy.cylinders.spcommunicator import RecvArray, SendArray, SPCommunicator
from mpisppy.cylinders.spwindow import Field, padded_len_n_doubles
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel, LShapedMasterModel
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_lshaped_stage0 import accounting_scenario, explicit_master
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.numeric import (
    NumericChunkReceiver,
    NumericChunkSender,
    NumericCodec,
)
from mpisppy.utils.lshaped.protocol import (
    HEADER_LENGTH,
    MAX_EXACT_ID,
    ChunkReceiver,
    ChunkSender,
    LShapedProtocolError,
    MailboxBusy,
    MasterCandidate,
    fingerprint,
    validate_statuses,
)


def context():
    return MasterBuildContext(("low", "mid", "high"), ("ROOT:0",),
                              dict(low=-100, mid=-100, high=-100), (), True, 8.6)


class TestLShapedProtocol(unittest.TestCase):
    def pair(self, words=2, limit=4096):
        identity = fingerprint(context(), "test-run")
        return (ChunkSender(identity, words, limit), ChunkReceiver(identity, words, limit))

    def test_acknowledgments_prevent_overwrite_and_chunks_are_complete(self):
        formats = ((ChunkSender, ChunkReceiver,
                    {"candidate": list(range(20)), "label": "scenario-\u03b1"}),
                   (NumericChunkSender, NumericChunkReceiver, np.arange(20.)))
        for sender_cls, receiver_cls, payload in formats:
            with self.subTest(format=sender_cls.__name__):
                sender = sender_cls((1, 2, 3, 4), 2)
                receiver = receiver_cls((1, 2, 3, 4), 2)
                original = copy.deepcopy(payload)
                sender.queue(payload)
                if isinstance(payload, dict):
                    payload['candidate'][:] = [-1]
                else:
                    payload[:] = -1
                with self.assertRaises(MailboxBusy):
                    sender.queue(payload)
                complete = []
                count = 0
                while sender.busy:
                    frame = sender.frame()
                    self.assertIsNotNone(frame)
                    self.assertIsNone(sender.frame())  # wait for the chunk ACK
                    message, ack = receiver.accept(frame)
                    repeated, duplicate_ack = receiver.accept(frame)
                    self.assertIsNone(repeated)
                    self.assertEqual(ack, duplicate_ack)
                    self.assertIsNone(sender.frame())  # receipt alone is not an ACK
                    if message is not None:
                        complete.append(message)
                    sender.acknowledge(*ack)
                    sender.acknowledge(*ack)  # a delayed duplicate cannot advance twice
                    count += 1
                self.assertGreater(count, 1)
                self.assertEqual(len(complete), 1)
                if isinstance(original, dict):
                    self.assertEqual(complete[0], original)
                else:
                    np.testing.assert_array_equal(complete[0], original)
                self.assertIsNone(receiver.pending)
                sender.queue(original)
                sender.acknowledge(1, 0)  # stale ACK from the previous message
                self.assertEqual(sender.sequence, 2)
                self.assertEqual(sender.chunk, 0)
                self.assertTrue(sender.busy)

    def test_byte_limits_exclude_control_padding_and_include_numeric_storage(self):
        cases = [(ChunkSender, ChunkReceiver, 'x'*(size-2), size)
                 for size in (2, 5, 6, 7, 11, 12, 13, 23, 24, 25)]
        cases += [(NumericChunkSender, NumericChunkReceiver, np.arange(n, dtype='d'), 8*n)
                  for n in (1, 2, 3, 5)]
        for sender_cls, receiver_cls, payload, size in cases:
            with self.subTest(format=sender_cls.__name__, size=size):
                if sender_cls is ChunkSender:
                    self.assertEqual(len(json.dumps(payload).encode('utf-8')), size)
                sender = sender_cls((1, 2, 3, 4), 2, size)
                receiver = receiver_cls((1, 2, 3, 4), 2, size)
                sender.queue(payload)
                with self.assertRaisesRegex(LShapedProtocolError, 'byte limit'):
                    sender_cls((1, 2, 3, 4), 2, size-1).queue(payload)
                frame = sender.frame()
                with self.assertRaisesRegex(LShapedProtocolError, 'dimensions'):
                    receiver_cls((1, 2, 3, 4), 2, size-1).accept(frame)
                result = None
                while sender.busy:
                    message, ack = receiver.accept(frame)
                    sender.acknowledge(*ack)
                    if message is not None:
                        result = message
                    frame = sender.frame()
                if sender_cls is ChunkSender:
                    self.assertEqual(result, payload)
                else:
                    np.testing.assert_array_equal(result, payload)

    def test_message_limit_and_exact_identifiers(self):
        sender, _ = self.pair(limit=12)
        with self.assertRaisesRegex(LShapedProtocolError, "byte limit"):
            sender.queue({"large": "x"*20})
        self.assertFalse(sender.busy)
        sender.sequence = MAX_EXACT_ID
        with self.assertRaisesRegex(LShapedProtocolError, "exact integer"):
            sender.queue(1)

    def test_wrong_context_cannot_be_read(self):
        sender, _ = self.pair()
        receiver = ChunkReceiver(fingerprint(context(), "another-run"), 2)
        sender.queue({"x": 1})
        with self.assertRaisesRegex(LShapedProtocolError, "mismatch"):
            receiver.accept(sender.frame())

    def test_missing_chunk_and_malformed_dimensions_fail(self):
        sender, receiver = self.pair()
        sender.queue({"x": list(range(10))})
        frame = sender.frame()
        wrong = frame.copy()
        wrong[6] = 1
        with self.assertRaises(LShapedProtocolError):
            receiver.accept(wrong)
        wrong = frame.copy()
        wrong[8] = 10**9
        with self.assertRaisesRegex(LShapedProtocolError, "dimensions"):
            receiver.accept(wrong)
        wrong = frame.copy()
        wrong[10] = np.nan
        with self.assertRaisesRegex(LShapedProtocolError, "payload word"):
            receiver.accept(wrong)

    def test_ack_for_unsent_chunk_fails(self):
        for sender_cls, payload in ((ChunkSender, {"x": 1}), (NumericChunkSender, np.array([1.]))):
            with self.subTest(format=sender_cls.__name__):
                sender = sender_cls((1, 2, 3, 4), 2)
                sender.queue(payload)
                with self.assertRaisesRegex(LShapedProtocolError, "unsent chunk"):
                    sender.acknowledge(1, 0)
                sender.frame()
                with self.assertRaisesRegex(LShapedProtocolError, "unsent message"):
                    sender.acknowledge(2, 0)

    def test_candidate_validation(self):
        codec = NumericCodec(context())
        candidate = MasterCandidate(1, (2.,), (3., 4., 5.), "lp", 12., -10.)
        self.assertEqual(codec.unpack_candidate(codec.pack_candidate(candidate)), candidate)
        with self.assertRaises(LShapedProtocolError):
            codec.pack_candidate(MasterCandidate(1, (), (3., 4., 5.)))
        with self.assertRaises(LShapedProtocolError):
            codec.pack_candidate(MasterCandidate(1, (np.nan,), (3., 4., 5.)))

    def test_status_requires_every_scenario_and_one_candidate(self):
        statuses = [dict(scenario_id=s, candidate_id=1, status="optimal",
                         termination_condition="optimal", objective=1.)
                    for s in context().scenario_names]
        validate_statuses(statuses, context(), 1)
        with self.assertRaisesRegex(LShapedProtocolError, "every decomposed"):
            validate_statuses(statuses[:-1], context(), 1)
        statuses[0]["candidate_id"] = 2
        with self.assertRaisesRegex(LShapedProtocolError, "Mixed candidate"):
            validate_statuses(statuses, context(), 1)


class TestLShapedOwnership(unittest.TestCase):
    def test_wheel_rejects_conflicting_master_reservation_before_model_creation(self):
        def forbidden(**kwargs):
            raise AssertionError("Models should not be created for an invalid allocation")
        hub = dict(hub_class=object, opt_class=forbidden)
        master = dict(spoke_class=LShapedMasterSpoke, opt_class=forbidden, rank_count=2)
        with self.assertRaisesRegex(ValueError, "requires rank_count=1"):
            WheelSpinner(hub, [master]).spin(MPI.COMM_SELF)

    def test_explicit_master_never_constructs_scenarios(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("Master attempted to create a decomposed scenario")
        owner = LShapedMasterModel(context().scenario_names, context(), "test",
                                  scenario_creator=forbidden, master_creator=explicit_master,
                                  mpicomm=MPI.COMM_SELF)
        descriptor = owner.prepare()
        self.assertIs(owner.prepare(), descriptor)
        self.assertEqual(owner.local_scenarios, {})

    def test_inferred_master_builds_only_its_representative(self):
        created = []
        def creator(name):
            created.append(name)
            return accounting_scenario(name)
        owner = LShapedMasterModel(context().scenario_names, context(), "test",
                                  scenario_creator=creator, mpicomm=MPI.COMM_SELF)
        owner.prepare()
        self.assertEqual(created, ["low"])

    def test_empty_evaluator_does_not_call_creator_or_solver(self):
        c = MasterBuildContext(("low",), ("ROOT:0",), {}, ("low",), True, 5.)
        def forbidden(*args, **kwargs):
            raise AssertionError("Embedded scenario was instantiated on the hub")
        owner = LShapedEvaluatorModel(c.scenario_names, c, "test", forbidden,
                                     options={'sp_solver': 'highs'}, mpicomm=MPI.COMM_SELF)
        candidate = MasterCandidate(1, (2.,), ())
        self.assertEqual(owner.evaluate_local(candidate), ())
        self.assertEqual(owner.local_subproblems, {})


class TestEvaluationCompletion(unittest.TestCase):
    def test_pool_refresh_reply_has_no_recourse_certificates(self):
        for refresh, certificates in ((True, False), (True, True), (False, False)):
            with self.subTest(refresh=refresh, certificates=certificates):
                protocol = self.receiver()
                candidate = protocol.current_candidate
                if refresh:
                    candidate = replace(candidate, phase='cut_refresh', source='neighborhood',
                                        incumbent_eligible=False)
                    protocol.current_candidate = candidate
                statuses = ([dict(scenario_id=s, candidate_id=1, status='optimal',
                                  termination_condition='optimal', objective=0.)
                             for s in context().scenario_names] if certificates else [])
                protocol.evaluation_receiver.replies[0] = protocol.codec.pack_evaluation(
                    protocol.codec.pack_cuts((), candidate), statuses, 1,
                    protocol.max_message_bytes)
                protocol.evaluation_receiver.progress = lambda: None
                if refresh and not certificates:
                    self.assertEqual(protocol.receive_evaluation(), ((), ()))
                else:
                    with self.assertRaises(LShapedProtocolError):
                        protocol.receive_evaluation()

    def test_singleton_leader_does_not_pickle_bulk_back_to_itself(self):
        class Comm:
            def Get_size(self):
                return 1
            def bcast(self, *args, **kwargs):
                raise AssertionError('Singleton decoded bulk was sent through object bcast')
        protocol = LShapedTransportMixin()
        protocol.cylinder_rank = 0
        protocol.cylinder_comm = Comm()
        result = tuple(range(40000))
        self.assertIs(protocol._on_leader(lambda: result), result)

    def test_worker_allocation_error_propagates_unchanged(self):
        field = Field.LSHAPED_CANDIDATE
        class Comm:
            def bcast(self, value, root):
                return False, [(int(field), 1, 8)], None
            def Bcast(self, *args, **kwargs):
                raise AssertionError('Entered bulk Bcast after failed allocation')
        protocol = LShapedTransportMixin()
        protocol.cylinder_rank = 1
        protocol.cylinder_comm = Comm()
        protocol.evaluation_sender = protocol.evaluation_receiver = None
        with patch('mpisppy.cylinders.lshaped_transport.np.empty',
                   side_effect=MemoryError('injected receive allocation failure')):
            with self.assertRaisesRegex(MemoryError, 'injected receive allocation'):
                protocol.progress()

    def receiver(self, completion_id=1):
        protocol = MasterSpokeProtocol()
        protocol.opt = SimpleNamespace(context=context(), options={})
        protocol.options = {}
        protocol.cylinder_rank = 0
        protocol.cylinder_comm = MPI.COMM_SELF
        protocol._init_master_protocol()
        protocol.current_candidate = MasterCandidate(1, (0.,), (0., 0., 0.))
        statuses = [dict(scenario_id=s, candidate_id=completion_id, status="optimal",
                         termination_condition="optimal", objective=0.)
                    for s in context().scenario_names]
        packet = protocol.codec.pack_evaluation(
            protocol.codec.pack_cuts((), protocol.current_candidate), statuses,
            completion_id, protocol.max_message_bytes)
        # Exercise real chunk reassembly: a partial reply is not consumable.
        words = (len(packet)+2)//3
        sender = NumericChunkSender((1, 2, 3, 4), words)
        receiver = NumericChunkReceiver((1, 2, 3, 4), words)
        sender.queue(packet)
        owners = _EvaluationReceiver.__new__(_EvaluationReceiver)
        owners.ranks = (0,)
        owners.replies = {}
        owners.reply_bytes = 0
        def progress():
            if sender.busy:
                message, ack = receiver.accept(sender.frame())
                sender.acknowledge(*ack)
                if message is not None:
                    owners.replies[0] = message
        owners.progress = progress
        protocol.evaluation_receiver = owners
        protocol.endpoint = SimpleNamespace(progress=lambda: ({}, False))
        return protocol

    def test_partial_evaluation_does_not_complete(self):
        protocol = self.receiver()
        self.assertIsNone(protocol.receive_evaluation())
        self.assertIsNone(protocol.receive_evaluation())
        self.assertIsNotNone(protocol.current_candidate)
        cuts, statuses = protocol.receive_evaluation()
        self.assertEqual(cuts, ())
        self.assertEqual(len(statuses), 3)
        self.assertIsNone(protocol.current_candidate)
        self.assertEqual(protocol.evaluation_receiver.replies, {})

    def test_control_progress_retains_pending_evaluation_payloads(self):
        protocol = self.receiver()
        # Draining a phase-change control ACK can receive an in-flight raw
        # point's reply before the driver resumes receive_evaluation().
        for _ in range(3):
            protocol.progress()
        protocol.endpoint.progress = lambda: ({}, False)
        result = protocol.receive_evaluation()
        self.assertIsNotNone(result)
        cuts, statuses = result
        self.assertEqual(cuts, ())
        self.assertEqual(len(statuses), 3)
        self.assertIsNone(protocol.current_candidate)

    def test_idle_master_progresses_controls_without_polling_evaluations(self):
        protocol = self.receiver()
        for _ in range(3):
            result = protocol.receive_evaluation()
        self.assertIsNotNone(result)
        with patch.object(protocol.evaluation_receiver, 'progress',
                          side_effect=AssertionError('Polled evaluation without a candidate')):
            protocol.endpoint.progress = lambda: (
                {Field.LSHAPED_CONTROL: ({'kind': 'hub_drained'}, 1),
                 Field.LSHAPED_REFERENCE: (protocol.codec.pack_reference(None, None), 1)}, False)
            protocol.progress()
        self.assertEqual(protocol.take_controls(), [{'kind': 'hub_drained'}])
        self.assertEqual(protocol.reference_version, 1)

    def test_mixed_candidate_is_fatal(self):
        protocol = self.receiver(completion_id=2)
        self.assertIsNone(protocol.receive_evaluation())
        self.assertIsNone(protocol.receive_evaluation())
        with self.assertRaisesRegex(LShapedProtocolError, "evaluated candidate"):
            protocol.receive_evaluation()

    def test_controls_and_references_progress_before_evaluation_completes(self):
        protocol = self.receiver()
        progress = protocol.endpoint.progress
        def with_control():
            messages, busy = progress()
            messages[Field.LSHAPED_CONTROL] = ({'kind': 'stop'}, 1)
            messages[Field.LSHAPED_REFERENCE] = (protocol.codec.pack_reference(None, None), 1)
            return messages, busy
        protocol.endpoint.progress = with_control
        self.assertIsNone(protocol.receive_evaluation())
        self.assertEqual(protocol.take_controls(), [{'kind': 'stop'}])
        self.assertEqual(protocol.reference_version, 1)
        self.assertEqual(protocol.evaluation_receiver.replies, {})

    def test_reply_waits_for_delayed_candidate_ack(self):
        protocol = self.receiver()
        original_progress = protocol.endpoint.progress
        # Keep the real candidate sender occupied after the reply is visible.
        sender = NumericChunkSender(fingerprint(context(), "test"))
        sender.queue(protocol.codec.pack_candidate(protocol.current_candidate))
        sender.frame()
        polls = 0

        def progress():
            nonlocal polls
            polls += 1
            if polls <= 3:
                messages, _ = original_progress()
                return messages, sender.busy
            sender.acknowledge(1, 0)
            return {}, sender.busy

        protocol.endpoint.progress = progress
        protocol.endpoint.queue = lambda field, message: sender.queue(message)
        for _ in range(3):
            self.assertIsNone(protocol.receive_evaluation())
        self.assertIsNotNone(protocol.current_candidate)
        self.assertIsNotNone(protocol.receive_evaluation())
        protocol.publish_candidate(MasterCandidate(2, (0.,), (0., 0., 0.)))
        self.assertTrue(sender.busy)

    def test_next_candidate_waits_for_delayed_reply_ack(self):
        protocol = EvaluationHubProtocol()
        protocol.opt = SimpleNamespace(context=context(), options={})
        protocol.options = {}
        protocol.cylinder_rank = 0
        protocol.cylinder_comm = MPI.COMM_SELF
        protocol._init_hub_protocol()
        protocol.current_candidate = MasterCandidate(1, (0.,), (0., 0., 0.))
        protocol._last_candidate_id = 1
        protocol._responded = True
        candidate = MasterCandidate(2, (1.,), (0., 0., 0.))
        events = iter([
            ({Field.LSHAPED_CANDIDATE: (protocol.codec.pack_candidate(candidate), 2)}, True),
            ({}, True),
            ({}, False),
        ])
        protocol.endpoint = SimpleNamespace(progress=lambda: next(events))
        self.assertIsNone(protocol.receive_candidate())
        self.assertEqual(protocol.current_candidate.candidate_id, 1)
        self.assertIsNone(protocol.receive_candidate())
        self.assertEqual(protocol.receive_candidate(), candidate)
        self.assertEqual(protocol.current_candidate.candidate_id, 2)


class _MemoryArray(RecvArray, SendArray):
    """Production array interface backed by NumPy instead of MPI allocation."""

    def __init__(self, length):
        self._data_length = length
        self._logical_len = length + 1
        self._padded_len = padded_len_n_doubles(self._logical_len)
        self._full_array = np.full(self._padded_len, np.nan)
        self._array = self._full_array[:self._logical_len]
        self._array[-1] = 0.
        self._id = 0
        self._is_new = False


class _MemoryWindow:
    """Record exact Get/Put sizes and permit publication between two Gets."""

    def __init__(self, comm, remote_rank):
        self.comm = comm
        self.remote = {field: buf.window_array().copy()
                       for (field, _), buf in comm.receive_buffers.items()}
        self.remote_rank = remote_rank
        self.reads = []
        self.writes = []
        self.after_probe = None

    def get(self, dest, rank, field, item_offset=0, item_count=None):
        assert rank == self.remote_rank
        count = len(self.remote[field]) if item_count is None else item_count
        assert len(dest) == count
        self.reads.append((field, item_offset, count))
        dest[:] = self.remote[field][item_offset:item_offset+count]
        if item_count == 1 and self.after_probe is not None:
            callback, self.after_probe = self.after_probe, None
            callback()

    def put(self, values, field):
        self.writes.append((field, len(values)))


class _MemoryComm(LShapedTransportMixin, SPCommunicator):
    def __init__(self, role='master', n=40000, flex=True, options=None):
        ctx = MasterBuildContext(('s',), tuple(f'ROOT:{i}' for i in range(n)),
                                 {'s': 0.}, (), True, 0.)
        self.opt = SimpleNamespace(context=ctx, identity=(1, 2, 3, 4))
        self.options = options or {}
        self._init_transport()
        self._flex_ranks = flex
        self._cylinder_bases = (0, 7)
        self.overlap_maps = {}
        self.protocol_send_fields = (Field.LSHAPED_CANDIDATE,) if role == 'master' else (
            Field.LSHAPED_REFERENCE,)
        self.protocol_receive_fields = (Field.LSHAPED_REFERENCE,) if role == 'master' else (
            Field.LSHAPED_CANDIDATE,)
        self.send_buffers = {field: _MemoryArray(self._field_length(field))
                             for field in (*self.protocol_send_fields, Field.LSHAPED_ACK,
                                           Field.LSHAPED_CONTROL)}
        self.receive_buffers = {(field, 1): _MemoryArray(self._field_length(field))
                                for field in (*self.protocol_receive_fields, Field.LSHAPED_ACK,
                                              Field.LSHAPED_CONTROL)}
        self.window = _MemoryWindow(self, 7 if flex else 1)
        self.endpoint = _Endpoint(self, 1, self.protocol_send_fields, self.protocol_receive_fields)


class TestOwnerReplies(unittest.TestCase):
    def channels(self, count=2):
        """Exercise real owner endpoints over shared, rank-addressed windows."""
        options = {'payload_words': 2, 'max_message_bytes': 128}
        master = _MemoryComm(n=2, options=options)
        owners = [_MemoryComm(role='hub', n=2, options=options) for _ in range(count)]
        for i, comm in enumerate((*owners, master)):
            comm.rank_counts = (count, 1)
            comm._cylinder_bases = (0, count)
            comm.cylinder_rank = i if i < count else 0
            field = Field.LSHAPED_EVALUATION if i < count else Field.LSHAPED_EVALUATION_ACK
            comm.send_buffers = {field: _MemoryArray(comm._field_length(field))}
        remote = [{field: buf.window_array().copy() for field, buf in comm.send_buffers.items()}
                  for comm in (*owners, master)]
        layouts = [{field: (0, buf.logical_len(), buf.padded_len())
                    for field, buf in comm.send_buffers.items()} for comm in (*owners, master)]

        class Window:
            strata_buffer_layouts = layouts

            def __init__(self, rank):
                self.rank, self.reads = rank, []

            def get(self, dest, rank, field, item_offset=0, item_count=None):
                data = remote[rank][field]
                count = len(data) if item_count is None else item_count
                self.reads.append((rank, field, item_offset, count))
                dest[:] = data[item_offset:item_offset+count]

            def put(self, values, field):
                remote[self.rank][field][:] = values

        for i, comm in enumerate((*owners, master)):
            comm.window = Window(i)
        with patch('mpisppy.cylinders.lshaped_transport.RecvArray', _MemoryArray):
            receiver = _EvaluationReceiver(master, 0)
        senders = [_EvaluationSender(owner, 1) for owner in owners]
        return receiver, senders

    def test_owners_complete_independently_and_ack_reads_are_constant_size(self):
        receiver, owners = self.channels()
        packets = (np.arange(21.), np.arange(21.)+100.)
        for owner, packet in zip(owners, packets):
            owner.sender.queue(packet)
        # One owner completes while the other has not published a first chunk.
        for _ in range(12):
            owners[0].progress()
            receiver.progress()
        self.assertTrue(receiver.receivers[0].complete)
        self.assertEqual(receiver.reply_bytes, 104)
        self.assertIsNone(receiver.take_reply())
        receiver.comm.window.reads.clear()
        for _ in range(12):
            owners[1].progress()
            receiver.progress()
        self.assertTrue(receiver.comm.window.reads)
        self.assertTrue(all(read[0] == 1 for read in receiver.comm.window.reads))
        # Equal to the combined limit: repeated chunks did not count twice.
        self.assertEqual(receiver.reply_bytes, 208)
        for actual, expected in zip(receiver.take_reply(), packets):
            np.testing.assert_array_equal(actual, expected)
        self.assertEqual(receiver.reply_bytes, 0)
        for i, owner in enumerate(owners):
            self.assertTrue(all(read[2:] == (2*i, 2) for read in owner.comm.window.reads))
            owner.sender.queue(np.arange(8.))
        for _ in range(5):
            for owner in owners:
                owner.progress()
            receiver.progress()
        self.assertIsNotNone(receiver.take_reply())
        self.assertTrue(all(r.sequence == 2 for r in receiver.receivers))

    def test_aggregate_byte_limit_rejects_on_first_chunks(self):
        receiver, owners = self.channels()
        for owner in owners:
            owner.sender.queue(np.arange(25.))  # Each fits, their content does not.
            owner.progress()
        with self.assertRaisesRegex(LShapedProtocolError, 'Owner replies.*byte limit'):
            receiver.progress()
        self.assertTrue(all(not r.complete for r in receiver.receivers))
        self.assertTrue(all(r.chunk == 0 for r in receiver.receivers))


class TestIdlePolling(unittest.TestCase):
    def test_idle_40000_coordinates_reads_only_scalar_ids(self):
        for role, expected_reads in (('master', 3), ('hub', 3)):
            with self.subTest(role=role):
                comm = _MemoryComm(role=role)
                self.assertGreater(comm.payload_words, 40000)
                for _ in range(3):
                    self.assertEqual(comm.endpoint.progress(), ({}, False))
                self.assertEqual(len(comm.window.reads), 3*expected_reads)
                self.assertTrue(all(count == 1 for _, _, count in comm.window.reads))
                self.assertEqual(sum(count*8 for _, _, count in comm.window.reads), 3*expected_reads*8)
                self.assertFalse(comm.window.writes)

    def test_probe_does_not_overwrite_receive_buffer_or_mark_new(self):
        comm = _MemoryComm(n=2)
        field = Field.LSHAPED_CONTROL
        buf = comm.receive_buffers[(field, 1)]
        buf.value_array()[:] = 13.
        buf._id = 4
        buf._array[-1] = 4
        buf._is_new = True
        comm.window.remote[field][-1] = 999.  # padding must not be used as ID
        comm.window.remote[field][buf.logical_len()-1] = 4
        self.assertIsNone(comm.endpoint._get(field))
        self.assertTrue(np.all(buf.value_array() == 13.))
        self.assertEqual(buf.id(), 4)
        self.assertFalse(buf.is_new())
        self.assertEqual(comm.window.reads, [(field, buf.logical_len()-1, 1)])

    def test_new_publication_after_probe_uses_full_read_actual_id(self):
        # ACKs may advance independently between notification and payload read.
        # Exercise real SPCommunicator acceptance on both rank layouts.
        for flex in (False, True):
            with self.subTest(flex=flex):
                comm = _MemoryComm(n=2, flex=flex)
                field = Field.LSHAPED_ACK
                buf = comm.receive_buffers[(field, 1)]
                comm.window.remote[field][:buf.data_len()] = 1.
                comm.window.remote[field][buf.logical_len()-1] = 1
                def publish_newer():
                    comm.window.remote[field][:buf.data_len()] = 2.
                    comm.window.remote[field][buf.logical_len()-1] = 2
                comm.window.after_probe = publish_newer
                self.assertTrue(np.all(comm.endpoint._get(field) == 2.))
                self.assertEqual(buf.id(), 2)
                self.assertTrue(buf.is_new())
                self.assertEqual([r[2] for r in comm.window.reads], [1, buf.padded_len()])
                self.assertIsNone(comm.endpoint._get(field))
                self.assertFalse(buf.is_new())

    def test_controls_stay_compact_and_large_results_still_chunk(self):
        comm = _MemoryComm()
        control = Field.LSHAPED_CONTROL
        self.assertEqual(comm._field_length(control), HEADER_LENGTH+256)
        comm.endpoint.queue(control, {'kind': 'continue'})
        comm.endpoint.progress()
        self.assertEqual(comm.window.writes, [(control, padded_len_n_doubles(HEADER_LENGTH+256+1))])
        self.assertLess(comm.window.writes[0][1]*8, 2200)
        # A final policy can exceed the compact capacity; normal ACK/chunk
        # semantics still reassemble it without enlarging the control mailbox.
        sender = ChunkSender(comm.opt.identity, comm.control_payload_words, comm.max_message_bytes)
        receiver = ChunkReceiver(comm.opt.identity, comm.control_payload_words, comm.max_message_bytes)
        results = ({'kind': 'stop', 'first_stage': [float(i) for i in range(40000)]},
                   {'kind': 'continue', 'retire_cut_ids': [f'scenario-{i}:cut-α' for i in range(4000)]})
        for result in results:
            with self.subTest(kind=result['kind']):
                sender.queue(result)
                count, actual = 0, None
                while sender.busy:
                    message, ack = receiver.accept(sender.frame())
                    sender.acknowledge(*ack)
                    count += 1
                    if message is not None:
                        actual = message
                self.assertGreater(count, 1)
                self.assertEqual(actual, result)

    def test_explicit_bulk_and_control_capacities(self):
        tiny = _MemoryComm(n=2, options={'payload_words': 4, 'max_message_bytes': 8192})
        self.assertEqual(tiny.payload_words, 4)
        self.assertEqual(tiny.control_payload_words, 4)
        self.assertEqual(tiny.max_message_bytes, 8192)
        self.assertEqual(tiny._message_bytes(Field.LSHAPED_EVALUATION), 2*8192+16)
        self.assertEqual(tiny.endpoint.receivers[Field.LSHAPED_CONTROL].max_bytes, 8192)
        separate = _MemoryComm(n=2, options={'payload_words': 8, 'control_payload_words': 3})
        self.assertEqual(separate._field_length(Field.LSHAPED_EVALUATION), HEADER_LENGTH+8)
        self.assertEqual(separate._field_length(Field.LSHAPED_CONTROL), HEADER_LENGTH+3)


if __name__ == "__main__":
    unittest.main()
