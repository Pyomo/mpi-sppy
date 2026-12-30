###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Acknowledged L-shaped messages over existing SPCommunicator windows.

The leader handles requests and coordination; each evaluator publishes its
own reply directly to each master. Exceptions propagate to the MPI runner; launch
with ``python -m mpi4py`` so an uncaught exception terminates the entire job.
"""

import numpy as np

from mpisppy import MPI, global_toc
from mpisppy.cylinders.spcommunicator import RecvArray
from mpisppy.cylinders.spwindow import Field
from mpisppy.utils.lshaped.data import EvaluationStatus
from mpisppy.utils.lshaped.defaults import neighborhood_master_count
from mpisppy.utils.lshaped.numeric import (
    EVALUATION_HEADER_WORDS,
    NumericChunkReceiver,
    NumericChunkSender,
    NumericCodec,
)
from mpisppy.utils.lshaped.protocol import (
    ACK_LENGTH,
    DEFAULT_CONTROL_PAYLOAD_WORDS,
    HEADER_LENGTH,
    ChunkReceiver,
    ChunkSender,
    LShapedProtocolError,
    evaluation_status,
    exact_id,
    transport_sizes,
    wire_int,
)

CHANNELS = (Field.LSHAPED_CANDIDATE, Field.LSHAPED_CONTROL, Field.LSHAPED_REFERENCE)

HEURISTIC_FIELDS = {Field(800+i): Field(810+i) for i in (0, 1, 3, 4, 5, 6)}
EXTRA_HEURISTIC_FIELDS = {Field(800+i): Field(820+i) for i in (0, 1, 3, 4, 5, 6)}
HEURISTIC_FIELD_MAPS = (HEURISTIC_FIELDS, EXTRA_HEURISTIC_FIELDS)
MAIN_FIELDS = {value: key for mapping in HEURISTIC_FIELD_MAPS for key, value in mapping.items()}


def _read_new(comm, field, remote_rank, buf, notification):
    """Probe cheaply, then accept one coherent field through SPCommunicator."""
    comm.window.get(notification, remote_rank, field,
                    item_offset=buf.logical_len()-1, item_count=1)
    if wire_int(notification[0], "field write ID") <= buf.id():
        buf._is_new = False
        return False
    # The probe is only a hint: the full read supplies the accepted write ID.
    return comm.get_receive_buffer_from_rank(buf, field, remote_rank)


class _Endpoint:
    """Leader-local message state; no MPI collectives in this object."""

    def __init__(self, comm, peer, sending, receiving):
        self.comm, self.peer = comm, peer
        self.senders = {f: (ChunkSender if f == Field.LSHAPED_CONTROL else NumericChunkSender)(
            identity=comm.opt.identity, words=comm._payload_words(f), max_bytes=comm._message_bytes(f))
                        for f in (*sending, Field.LSHAPED_CONTROL)}
        self.receivers = {f: (ChunkReceiver if f == Field.LSHAPED_CONTROL else NumericChunkReceiver)(
            identity=comm.opt.identity, words=comm._payload_words(f), max_bytes=comm._message_bytes(f))
                          for f in (*receiving, Field.LSHAPED_CONTROL)}
        self.remote_rank = comm._cylinder_bases[peer] if comm._flex_ranks else peer
        self._notification = np.empty(1, dtype='d')
        self.acks = np.zeros(ACK_LENGTH)

    def _put(self, field, values):
        field = self.comm.field_map.get(field, field)
        buf = self.comm.send_buffers[field]
        buf[:] = values
        self.comm.put_send_buffer(buf, field)

    def _get(self, field):
        field = self.comm.field_map.get(field, field)
        buf = self.comm.receive_buffers[(field, self.peer)]
        if _read_new(self.comm, field, self.remote_rank, buf, self._notification):
            return buf.value_array().copy()
        return None

    def queue(self, field, message):
        self.senders[field].queue(message)
        return self.senders[field].sequence

    def progress(self):
        ack = self._get(Field.LSHAPED_ACK)
        if ack is not None:
            for field, sender in self.senders.items():
                index = CHANNELS.index(field) * 2
                sender.acknowledge(*ack[index:index+2])
        for field, sender in self.senders.items():
            frame = sender.frame()
            if frame is not None:
                self._put(field, frame)
        messages = {}
        ack_changed = False
        for field, receiver in self.receivers.items():
            frame = self._get(field)
            if frame is not None:
                message, pair = receiver.accept(frame)
                index = CHANNELS.index(field) * 2
                self.acks[index:index+2] = pair
                ack_changed = True
                if message is not None:
                    messages[field] = (message, receiver.sequence)
        if ack_changed:
            self._put(Field.LSHAPED_ACK, self.acks)
        return messages, any(s.busy for s in self.senders.values())


class _EvaluationSender:
    """One evaluator's independently acknowledged reply to one master."""

    def __init__(self, comm, peer):
        self.comm = comm
        self.remote_rank = comm._cylinder_bases[peer] if comm._flex_ranks else peer
        self.field = comm.field_map.get(Field.LSHAPED_EVALUATION, Field.LSHAPED_EVALUATION)
        self.ack_field = comm.field_map.get(Field.LSHAPED_EVALUATION_ACK, Field.LSHAPED_EVALUATION_ACK)
        self.sender = NumericChunkSender(comm.opt.identity, comm.payload_words,
                                         comm._message_bytes(Field.LSHAPED_EVALUATION))
        self.ack = np.empty(2, dtype='d')

    def progress(self):
        if not self.sender.busy:
            return False
        # Read only this owner's pair, never an H-entry vector on H workers.
        self.comm.window.get(self.ack, self.remote_rank, self.ack_field,
                             item_offset=2*self.comm.cylinder_rank, item_count=2)
        self.sender.acknowledge(*self.ack)
        frame = self.sender.frame()
        if frame is not None:
            buf = self.comm.send_buffers[self.field]
            buf[:] = frame
            self.comm.put_send_buffer(buf, self.field)
        return self.sender.busy


class _EvaluationReceiver:
    """Master-local assembly of owner packets, sharing one scratch frame."""

    def __init__(self, comm, peer):
        self.comm = comm
        count = comm.rank_counts[peer] if comm._flex_ranks else 1
        base = comm._cylinder_bases[peer] if comm._flex_ranks else peer
        self.ranks = tuple(range(base, base+count))
        self.field = comm.field_map.get(Field.LSHAPED_EVALUATION, Field.LSHAPED_EVALUATION)
        self.ack_field = comm.field_map.get(Field.LSHAPED_EVALUATION_ACK, Field.LSHAPED_EVALUATION_ACK)
        length = comm._field_length(Field.LSHAPED_EVALUATION)
        for rank in self.ranks:
            _, remote_length, _ = comm.window.strata_buffer_layouts[rank][self.field]
            if remote_length != length+1:
                raise LShapedProtocolError('Mismatched owner evaluation field length')
        self.buffer = RecvArray(length)
        self.write_ids = [0] * count
        self.notification = np.empty(1, dtype='d')
        self.receivers = [NumericChunkReceiver(comm.opt.identity, comm.payload_words,
                            comm._message_bytes(Field.LSHAPED_EVALUATION)) for _ in self.ranks]
        self.replies = {}
        self.reply_bytes = 0
        self.acks = comm.send_buffers[self.ack_field]
        self.acks[:] = 0.
        comm.put_send_buffer(self.acks, self.ack_field)

    def progress(self):
        changed = False
        for i, (rank, receiver) in enumerate(zip(self.ranks, self.receivers)):
            if i in self.replies:
                continue
            # Only the write ID belongs to the source; the full-field scratch
            # allocation can be reused after accept copies into reassembly.
            self.buffer._id = self.write_ids[i]
            if _read_new(self.comm, self.field, rank, self.buffer, self.notification):
                self.write_ids[i] = self.buffer.id()
                previous_sequence = receiver.sequence
                message, pair = receiver.accept(self.buffer.value_array())
                if receiver.sequence != previous_sequence:
                    # The receiver validated total on the first chunk. Count
                    # each owner's content once, excluding its eight-word
                    # envelope/section headers, then add one global header.
                    self.reply_bytes += max(0, receiver.total-8)*8
                    if self.reply_bytes+64 > self.comm._message_bytes(Field.LSHAPED_EVALUATION):
                        raise LShapedProtocolError('Owner replies exceed configured evaluation byte limit')
                self.acks[2*i:2*i+2] = pair
                changed = True
                if message is not None:
                    self.replies[i] = message
        if changed:
            self.comm.put_send_buffer(self.acks, self.ack_field)

    def take_reply(self):
        if len(self.replies) != len(self.ranks):
            return None
        packets = tuple(self.replies[i] for i in range(len(self.ranks)))
        self.replies.clear()
        self.reply_bytes = 0
        return packets


class LShapedTransportMixin:
    """Shared field registration and message distribution for both roles."""

    field_map = {}

    def _init_transport(self):
        self.payload_words, self.max_message_bytes = transport_sizes(self.opt.context, self.options)
        self.control_payload_words = exact_id(self.options.get(
            "control_payload_words", min(DEFAULT_CONTROL_PAYLOAD_WORDS, self.payload_words)),
            "control payload words", 1)
        self.codec = NumericCodec(self.opt.context, multiple_masters=getattr(self.opt, "options", {}).get("neighborhood_master", False))
        self.reference = None
        self.stabilization_average = None
        self.reference_version = 0
        self.endpoint = None
        self.evaluation_sender = None
        self.evaluation_receiver = None
        self._evaluation_busy = False
        self._controls = []

    def _payload_words(self, field):
        if field == Field.LSHAPED_CONTROL:
            return self.control_payload_words
        return self.payload_words

    def _message_bytes(self, field):
        # Cuts and statuses each retain their configured section capacity.
        if field == Field.LSHAPED_EVALUATION:
            return 2*self.max_message_bytes + 8*EVALUATION_HEADER_WORDS
        return self.max_message_bytes

    def _field_length(self, field):
        field = MAIN_FIELDS.get(field, field)
        if field in (*CHANNELS, Field.LSHAPED_EVALUATION):
            return HEADER_LENGTH + self._payload_words(field)
        if field == Field.LSHAPED_ACK:
            return ACK_LENGTH
        if field == Field.LSHAPED_EVALUATION_ACK:
            return 2*(self.rank_counts[0] if self._flex_ranks else 1)
        return self._field_lengths[field]

    def validate_cylinder_configuration(self):
        """Every worker must interpret the leader's snapshots identically.

        The wire fingerprint protects communication between cylinder leaders;
        workers do not read those frames. Check their fingerprints and limits
        explicitly before any model construction or evaluation, even on ranks
        that currently own no decomposed scenarios.
        """
        local = (self.opt.identity, self.payload_words, self.control_payload_words,
                 self.max_message_bytes, self.protocol_send_fields, self.protocol_receive_fields)
        configurations = self.cylinder_comm.allgather(local)
        if any(config != configurations[0] for config in configurations[1:]):
            raise LShapedProtocolError("L-shaped configuration differs between cylinder ranks")

    def register_send_fields(self):
        for field in self.send_fields:
            self.register_send_field(field, self._field_length(field))

    def register_receive_fields(self):
        for field in self.receive_fields:
            self.receive_field_spcomms[field] = []
            if MAIN_FIELDS.get(field, field) in (Field.LSHAPED_EVALUATION, Field.LSHAPED_EVALUATION_ACK):
                continue  # Owner replies use explicit window ranks, not cylinder overlap maps.
            for peer in self.fields_to_ranks.get(field, ()):
                length = self._field_length(field)
                rank = self._cylinder_bases[peer] if self._flex_ranks else peer
                _, remote_length, _ = self.window.strata_buffer_layouts[rank][field]
                if remote_length != length + 1:
                    raise LShapedProtocolError(f"Mismatched L-shaped field length: {field.name}")
                buf = self.register_recv_field(field, peer, length)
                cls = self.communicators[peer]["spcomm_class"]
                self.receive_field_spcomms[field].append((peer, cls, buf))
        source = Field.LSHAPED_CANDIDATE if self.strata_rank == 0 else Field.LSHAPED_REFERENCE
        source = self.field_map.get(source, source)
        peers = self.fields_to_ranks.get(source, ())
        if len(peers) != 1 or (self.strata_rank != 0 and peers[0] != 0):
            raise LShapedProtocolError("L-shaped requires one evaluation hub and one master spoke")
        peer = peers[0]
        for field in (*self.protocol_receive_fields, Field.LSHAPED_ACK,
                      Field.LSHAPED_CONTROL):
            if (self.field_map.get(field, field), peer) not in self.receive_buffers:
                raise LShapedProtocolError(f"Peer does not publish required {field.name}")
        self.endpoint = _Endpoint(self, peer, self.protocol_send_fields, self.protocol_receive_fields)
        if self.strata_rank == 0:
            self.evaluation_sender = _EvaluationSender(self, peer)
        else:
            self.evaluation_receiver = _EvaluationReceiver(self, peer)
        if self.strata_rank == 0 and self.opt.options.get('neighborhood_master', False):
            self.heuristic_channels = [HeuristicHubChannel(self, mapping) for mapping in
                HEURISTIC_FIELD_MAPS[:neighborhood_master_count(self.opt.options)]]
            self.heuristic_channel = self.heuristic_channels[0]


    def _on_leader(self, action):
        """Run a transport action on the leader and distribute its result."""
        value = action() if self.cylinder_rank == 0 else None
        # The master is a singleton cylinder; avoid pickling its own result.
        if self.cylinder_comm.Get_size() == 1:
            return value
        return self.cylinder_comm.bcast(value, root=0)

    def progress(self):
        # Broadcast only compact metadata through Python; numeric bulk moves
        # with buffer collectives, avoiding another pickle of every cut/point.
        if self.evaluation_sender is not None:
            self._evaluation_busy = self.cylinder_comm.allreduce(
                self.evaluation_sender.progress(), op=MPI.LOR)
        if self.evaluation_receiver is not None and self.current_candidate is not None:
            self.evaluation_receiver.progress()
        messages, metadata = {}, None
        if self.cylinder_rank == 0:
            messages, busy = self.endpoint.progress()
            entries = [(int(f), seq, len(data)) for f, (data, seq) in messages.items()
                       if f != Field.LSHAPED_CONTROL]
            metadata = (busy or self._evaluation_busy, entries, messages.get(Field.LSHAPED_CONTROL))
        busy, entries, control = self.cylinder_comm.bcast(metadata, root=0)
        link = self.opt.options.get('_incumbent_evaluation_link')
        if link is not None and self.evaluation_receiver is not None:
            busy = link.progress_master(self.opt) or busy
        result = {}
        for field_id, sequence, size in entries:
            field = Field(field_id)
            data = (messages[field][0] if self.cylinder_rank == 0
                                        else np.empty(size, dtype='d'))
            self.cylinder_comm.Bcast([data, MPI.DOUBLE], root=0)
            if field == Field.LSHAPED_REFERENCE:
                reference = self.codec.unpack_reference(
                    data, with_average=True, with_feedback=True)
                self.reference, self.stabilization_average = reference[:2], reference[2]
                if reference[3] is not None:
                    self.opt._lshaped_group_feedback_snapshot = reference[3]
                self.reference_version += 1
            else:
                result[field] = (data, sequence)
        if control is not None:
            self._controls.append(control[0])
        return result, busy

    def outgoing_idle(self):
        """Include owner replies in channel readiness and shutdown draining."""
        return (not self._evaluation_busy and self._on_leader(
            lambda: not any(sender.busy for sender in self.endpoint.senders.values())))

    def send_reference(self, point, incumbent, average=None, feedback=None):
        data = self.codec.pack_reference(point, incumbent, average, feedback)
        self._on_leader(lambda: self.endpoint.queue(Field.LSHAPED_REFERENCE, data))

    def reference_idle(self):
        return self._on_leader(lambda: not self.endpoint.senders[Field.LSHAPED_REFERENCE].busy)

    def send_control(self, message):
        self._on_leader(lambda: self.endpoint.queue(Field.LSHAPED_CONTROL, message))

    def take_controls(self):
        messages, self._controls = self._controls, []
        return messages


class EvaluationHubProtocol(LShapedTransportMixin):
    protocol_send_fields = (Field.LSHAPED_REFERENCE,)
    protocol_receive_fields = (Field.LSHAPED_CANDIDATE,)

    def _init_hub_protocol(self):
        self._init_transport()
        self.current_candidate = None
        self._last_candidate_id = 0
        self._responded = False
        self._pending_candidate = None

    def receive_candidate(self):
        messages, busy = self.progress()
        if self._responded and not busy:
            self.current_candidate = None
            self._responded = False
        if Field.LSHAPED_CANDIDATE in messages:
            message, _ = messages[Field.LSHAPED_CANDIDATE]

            def accept():
                candidate = self.codec.unpack_candidate(message)
                if (self._pending_candidate is not None
                        or candidate.candidate_id <= self._last_candidate_id
                        or (self.current_candidate is not None and not self._responded)):
                    raise LShapedProtocolError("New candidate arrived before completing the previous candidate")
                return candidate

            self._pending_candidate = accept()
        # ACK and candidate are separate window reads. A master may consume our
        # reply and publish its next candidate after this poll's ACK read. Hold
        # that candidate until a subsequent poll observes the reply ACK.
        if self.current_candidate is not None or self._pending_candidate is None:
            return None
        candidate = self._pending_candidate
        self._pending_candidate = None
        self.current_candidate = candidate
        self._last_candidate_id = candidate.candidate_id
        return candidate

    def submit_evaluations(self, evaluations, selected_cuts=None):
        """Publish complete certificates plus independently owner-selected rows.

        Selected rows may originate at older candidates, including startup.
        Their provenance is unchanged; only certificates match this candidate.
        """
        if selected_cuts is None:
            selected_cuts = self.opt.select_cuts(self.current_candidate)
            selected_cuts = self.opt.aggregate_selected(self.current_candidate, selected_cuts)
        def local_payload():
            if self.current_candidate is None or self._responded:
                raise LShapedProtocolError("No unanswered candidate")
            results = tuple(evaluations)
            refresh = self.current_candidate.phase == 'cut_refresh'
            if refresh and results:
                raise LShapedProtocolError('Pool refresh cannot supply recourse certificates')
            if not refresh and (len(results) != len(self.opt.local_scenario_names)
                    or {r.scenario_id for r in results} != set(self.opt.local_scenario_names)):
                raise LShapedProtocolError("Local scenario results do not match rank ownership")
            for result in results:
                if result.cut is not None and (
                        result.cut.scenario_id != result.scenario_id
                        or result.cut.candidate_id != result.candidate_id
                        or result.status not in (EvaluationStatus.OPTIMAL, EvaluationStatus.INFEASIBLE)):
                    raise LShapedProtocolError("Cut does not belong to a certified scenario result")
            cuts = tuple(selected_cuts)
            for cut in cuts:
                owner_ok = (cut.scenario_id in self.opt.local_scenario_names if cut.aggregation_group is None
                            else cut.aggregation_group in self.codec.groups
                            and self.opt.aggregation.owns_group(cut.aggregation_group))
                if (not owner_ok or (cut.candidate_id > self.current_candidate.candidate_id and not self.codec.multiple_masters)):
                    raise LShapedProtocolError('Selected cut ownership or origin does not match reply')
            return (self.codec.pack_cuts(cuts, self.current_candidate),
                    [evaluation_status(r) for r in results], cuts)

        local_cuts, local_status, selected = local_payload()
        # Each owner keeps its reply until this master has received every
        # chunk. Reply payloads are not gathered or relayed by the hub leader.
        self.evaluation_sender.sender.queue(self.codec.pack_evaluation(
            local_cuts, local_status, self.current_candidate.candidate_id,
            self.max_message_bytes))
        # All ranks queue a packet, including empty owners. Set immediately:
        # shutdown can inspect readiness before the next collective progress.
        self._evaluation_busy = True
        self.opt.mark_cuts_delivered(selected)
        self._responded = True


class MasterSpokeProtocol(LShapedTransportMixin):
    protocol_send_fields = (Field.LSHAPED_CANDIDATE,)
    protocol_receive_fields = (Field.LSHAPED_REFERENCE,)

    def _init_master_protocol(self):
        self._init_transport()
        self.current_candidate = None
        self._last_candidate_id = 0

    def publish_candidate(self, candidate):
        def publish():
            if self.current_candidate is not None or candidate.candidate_id <= self._last_candidate_id:
                raise LShapedProtocolError("Only one outstanding, increasing candidate ID is allowed")
            self.endpoint.queue(Field.LSHAPED_CANDIDATE, self.codec.pack_candidate(candidate))
            if self.opt.options.get('display_progress', False) and candidate.phase != 'cut_refresh':
                global_toc(f'L-shaped evaluation {candidate.candidate_id} '
                           f'({candidate.phase}, {candidate.source}): submitted; awaiting recourse evaluation', True)
        self._on_leader(publish)
        self.current_candidate = candidate
        self._last_candidate_id = candidate.candidate_id
        link = self.opt.options.get('_incumbent_evaluation_link')
        if link is not None:
            link.submit(candidate, self.opt)

    def receive_evaluation(self):
        """Return (cuts, statuses) after the complete evaluation reply arrives.

        This is evaluation completion, not incumbent or optimality certification.
        Interrupted or unbounded results remain explicitly marked in statuses.
        """
        _, busy = self.progress()
        # A reply may arrive after this poll read the candidate's ACK field.
        # Do not release the caller to publish again until that sender drains.
        if busy:
            return None
        packets = self.evaluation_receiver.take_reply()
        if packets is None:
            return None

        def accept():
            if self.current_candidate is None:
                raise LShapedProtocolError("Unsolicited evaluation result")
            return self.codec.unpack_evaluations(packets, self.current_candidate,
                                                 self.max_message_bytes)

        result = self._on_leader(accept)
        self.current_candidate = None
        return result


class HeuristicHubChannel(EvaluationHubProtocol):
    """An independent mailbox on the same hub/window; shared recourse solvers."""

    field_map = HEURISTIC_FIELDS

    def __init__(self, hub, field_map=HEURISTIC_FIELDS):
        self.hub = hub
        self.field_map = field_map
        self._init_hub_protocol()
        peers = self.fields_to_ranks.get(field_map[Field.LSHAPED_CANDIDATE], ())
        if len(peers) != 1:
            raise LShapedProtocolError('Expected exactly one neighborhood master')
        self.endpoint = _Endpoint(self, peers[0], self.protocol_send_fields, self.protocol_receive_fields)
        self.evaluation_sender = _EvaluationSender(self, peers[0])

    def __getattr__(self, name):
        if name in ('heuristic_channel', 'heuristic_channels'):
            return None
        return getattr(self.hub, name)
