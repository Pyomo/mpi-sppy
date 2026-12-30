###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Bounded, acknowledged messages for the first L-shaped hub/spoke protocol.

Control/diagnostic messages use UTF-8 JSON (never pickle), packed six bytes
per exact-valued double. Controls and bulk vectors share float-buffer framing.
An immutable message is sent one chunk at a time; each chunk stays published
until acknowledged. This codec can change independently of the solver objects.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass

import numpy as np

from mpisppy.utils.lshaped.data import EvaluationStatus


@dataclass(frozen=True)
class ScenarioCertificate:
    scenario_id: str
    candidate_id: int
    status: EvaluationStatus
    objective: float | None


SCHEMA_VERSION = 18
MAX_EXACT_ID = 2**53 - 1
# version, fingerprint (four 32-bit words), sequence, chunk, count, total size,
# chunk size. JSON sizes are bytes (six bytes/word); numeric sizes are doubles.
HEADER_LENGTH = 10
ACK_LENGTH = 6  # sequence/chunk pairs for candidate, control, reference


# Buffer capacity in full dense cut equivalents. Applications can override
# cuts_per_chunk/max_cuts_per_message, or the existing byte/word options.
DEFAULT_CUTS_PER_CHUNK = 1
DEFAULT_CONTROL_PAYLOAD_WORDS = 256


def transport_sizes(context, options):
    """Size numeric bulk buffers from coordinates and configured cut counts.

    Dense coefficients plus an explicit generating point need 2*n doubles;
    sparse support/index/point vectors need at most 3*n doubles. Text cut IDs
    have conservative per-row overhead; coordinate strings are never repeated.
    Actual messages, including custom IDs, remain checked against byte limits.
    """
    cuts_per_chunk = exact_id(options.get("cuts_per_chunk", DEFAULT_CUTS_PER_CHUNK),
                              "cuts per chunk", 1)
    per_scenario = exact_id(options.get('max_cuts_per_scenario', 1), 'cuts per scenario', 1)
    cut_count = exact_id(options.get("max_cuts_per_message", max(
        1, (per_scenario + 1) * (len(context.scenario_names) - len(context.embedded_scenarios)))),
        "cuts per message", 1)
    scenario_bytes = max((len(s.encode('utf-8')) for s in context.scenario_names), default=0)
    cut_words = 128 + 3 * len(context.variable_ids) + 2 * len(context.scenario_names) + 2 * scenario_bytes
    words = exact_id(options.get("payload_words", max(1024, cut_words * cuts_per_chunk)),
                     "payload words", 1)
    limit = exact_id(options.get("max_message_bytes", max(16*1024*1024, 8*(cut_words*cut_count+128))),
                     "message byte limit", 1)
    return words, limit


class LShapedProtocolError(RuntimeError):
    """Invalid or failed distributed evaluation; never an optimality result."""


class MailboxBusy(LShapedProtocolError):
    """The previous message has not yet been acknowledged."""


def exact_id(value, name="ID", minimum=0):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or not minimum <= value <= MAX_EXACT_ID):
        raise LShapedProtocolError(f"{name} must be an exact integer in [{minimum}, {MAX_EXACT_ID}]")
    return int(value)


def wire_int(value, name="wire integer", maximum=MAX_EXACT_ID):
    if not math.isfinite(value) or value != int(value) or not 0 <= value <= maximum:
        raise LShapedProtocolError(f"Invalid {name}: {value}")
    return int(value)


def fingerprint(context, run_id):
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("A nonempty L-shaped run_id is required")
    data = json.dumps([SCHEMA_VERSION, run_id, asdict(context)],
                      sort_keys=True, allow_nan=False).encode("utf-8")
    digest = hashlib.sha256(data).digest()[:16]
    return tuple(int.from_bytes(digest[i:i+4], "big") for i in range(0, 16, 4))


def _encode(message):
    return json.dumps(message, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _decode(data):
    def invalid_constant(value):
        raise LShapedProtocolError(f"Nonfinite JSON value: {value}")
    try:
        return json.loads(data, parse_constant=invalid_constant)
    except (ValueError, UnicodeError) as exc:
        raise LShapedProtocolError("Invalid L-shaped payload") from exc


class NumericChunkSender:
    """Single-slot acknowledged float buffer shared by numeric and JSON messages."""

    _units_per_word = 1

    def __init__(self, identity, words=1024, max_bytes=16*1024*1024):
        self.identity = tuple(identity)
        self.words = exact_id(words, 'payload words', 1)
        self.max_bytes = exact_id(max_bytes, 'message byte limit', 1)
        self.sequence = self.chunk = self.total = 0
        self.pending = None
        self._published = False

    @property
    def busy(self):
        return self.pending is not None

    def _encode_payload(self, message):
        data = np.asarray(message, dtype='d')
        if data.ndim != 1 or not data.size or not np.isfinite(data).all():
            raise LShapedProtocolError('Numeric bulk payload must be a finite nonempty vector')
        if data.nbytes > self.max_bytes:
            raise LShapedProtocolError('L-shaped message exceeds configured byte limit')
        return data, data.size

    def queue(self, message):
        if self.busy:
            raise MailboxBusy('Previous L-shaped message is still unacknowledged')
        data, total = self._encode_payload(message)
        self.sequence = exact_id(self.sequence+1, 'message sequence', 1)
        self.pending = data.copy()  # Caller mutation cannot alter an outstanding message.
        self.total = total
        self.chunk = 0
        self._published = False

    def frame(self):
        if not self.busy or self._published:
            return None
        data = self.pending[self.chunk*self.words:(self.chunk+1)*self.words]
        capacity = self.words*self._units_per_word
        size = min(capacity, self.total-self.chunk*capacity)
        frame = np.zeros(HEADER_LENGTH+self.words)
        frame[:HEADER_LENGTH] = (SCHEMA_VERSION, *self.identity, self.sequence,
                                  self.chunk, (self.total+capacity-1)//capacity, self.total, size)
        frame[HEADER_LENGTH:HEADER_LENGTH+data.size] = data
        self._published = True
        return frame

    def acknowledge(self, sequence, chunk):
        sequence, chunk = wire_int(sequence), wire_int(chunk)
        if sequence < self.sequence:
            return
        if sequence > self.sequence:
            raise LShapedProtocolError('Acknowledgment refers to an unsent message')
        if not self.busy or chunk < self.chunk:
            return
        if chunk > self.chunk or not self._published:
            raise LShapedProtocolError('Acknowledgment refers to an unsent chunk')
        if (self.chunk+1)*self.words >= self.pending.size:
            self.pending = None
        else:
            self.chunk += 1
        self._published = False


class NumericChunkReceiver:
    """Bounded float-buffer reassembly shared by numeric and JSON messages."""

    _units_per_word = 1
    _bytes_per_unit = 8

    def __init__(self, identity, words=1024, max_bytes=16*1024*1024):
        self.identity = tuple(identity)
        self.words = exact_id(words, 'payload words', 1)
        self.max_bytes = exact_id(max_bytes, 'message byte limit', 1)
        self.sequence, self.chunk = 0, -1
        self.total = self.count = 0
        self.complete = True
        self.pending = None

    def _validate_payload(self, data):
        if not np.isfinite(data).all():
            raise LShapedProtocolError('Nonfinite numeric payload')

    def _decode_payload(self, data, total):
        return data

    def accept(self, frame):
        if len(frame) != HEADER_LENGTH+self.words:
            raise LShapedProtocolError('Incorrect L-shaped frame length')
        version, *rest = tuple(wire_int(v) for v in frame[:HEADER_LENGTH])
        if version != SCHEMA_VERSION or tuple(rest[:4]) != self.identity:
            raise LShapedProtocolError('L-shaped run/schema/coordinate mismatch')
        sequence, chunk, count, total, size = rest[4:]
        capacity = self.words*self._units_per_word
        if not (sequence > 0 and 0 < total <= self.max_bytes//self._bytes_per_unit
                and count == (total+capacity-1)//capacity and chunk < count
                and size == min(capacity, total-chunk*capacity)):
            raise LShapedProtocolError('Invalid L-shaped chunk dimensions')
        if sequence == self.sequence and chunk <= self.chunk:
            return None, (sequence, chunk)
        if sequence != self.sequence:
            if sequence != self.sequence+1 or chunk != 0 or not self.complete:
                raise LShapedProtocolError('Missing or overwritten L-shaped message')
            self.sequence, self.chunk = sequence, -1
            self.total, self.count = total, count
            self.pending = np.empty((total+self._units_per_word-1)//self._units_per_word, dtype='d')
            self.complete = False
        if chunk != self.chunk+1 or (total, count) != (self.total, self.count):
            raise LShapedProtocolError('Missing or mixed L-shaped chunks')
        nwords = (size+self._units_per_word-1)//self._units_per_word
        data = frame[HEADER_LENGTH:HEADER_LENGTH+nwords]
        self._validate_payload(data)
        self.pending[chunk*self.words:chunk*self.words+nwords] = data
        self.chunk = chunk
        message = None
        if chunk+1 == count:
            message = self._decode_payload(self.pending, total)
            self.pending = None
            self.complete = True
        return message, (sequence, chunk)


class ChunkSender(NumericChunkSender):
    """JSON controls packed six bytes per float; limits count unpadded bytes."""

    _units_per_word = 6

    def _encode_payload(self, message):
        data = _encode(message)
        if len(data) > self.max_bytes:
            raise LShapedProtocolError('L-shaped message exceeds configured byte limit')
        words = np.fromiter((int.from_bytes(data[i:i+6].ljust(6, b"\0"), 'big')
                             for i in range(0, len(data), 6)), dtype='d')
        return words, len(data)


class ChunkReceiver(NumericChunkReceiver):
    """Decode controls after the shared framing has collected every JSON byte."""

    _units_per_word = 6
    _bytes_per_unit = 1

    def _validate_payload(self, data):
        if (not np.isfinite(data).all() or np.any(data < 0) or np.any(data >= 2**48)
                or np.any(data != np.floor(data))):
            raise LShapedProtocolError('Invalid payload word')

    def _decode_payload(self, data, total):
        payload = b''.join(int(v).to_bytes(6, 'big') for v in data)[:total]
        return _decode(payload)


@dataclass(frozen=True)
class MasterCandidate:
    """Common evaluation point plus an independently certified master bound.

    ``source='stabilized_master'`` denotes a synchronous separation point.
    Costs, eligibility, certificates, and retained primals describe ``values``;
    the outer bound still comes from optimization of the current master.
    ``phase='cut_refresh'`` requests only retained pool rows, with no solve,
    evaluation certificates, or bound/incumbent publication.
    ``phase='warmup'`` and ``phase='reference_refresh'`` certify references
    through ordinary evaluation/cut delivery, without publishing bounds or
    incumbents.
    """
    candidate_id: int
    values: tuple
    eta_values: tuple  # Master group coordinates, in context.eta_ids order.
    phase: str = "mip"
    # Actual master-owned cost in internal minimization sense, not eta estimates.
    master_cost: float | None = None
    # A certified bound in the ORIGINAL objective sense; None means unavailable.
    outer_bound: float | None = None
    solve_status: str = "optimal"
    incumbent_eligible: bool = True
    source: str = "master"
    generate_cuts: bool = True
    deliver_cuts: bool = True
    # Only stabilized evaluations need a distinct, actual-master screening point.
    screening_values: tuple = ()
    screening_eta_values: tuple = ()
    # Original relaxed-master feasibility, distinct from integer eligibility.
    # Native producers set this after validation; source/phase alone is no proof.
    reference_eligible: bool = False

    def validate(self, context):
        exact_id(self.candidate_id, "candidate ID", 1)
        if len(self.values) != len(context.variable_ids):
            raise LShapedProtocolError("Incorrect first-stage candidate length")
        if len(self.eta_values) != len(context.eta_ids):
            raise LShapedProtocolError("Incorrect candidate eta length")
        if self.screening_values or self.screening_eta_values:
            if (len(self.screening_values) != len(self.values)
                    or len(self.screening_eta_values) != len(self.eta_values)):
                raise LShapedProtocolError("Incorrect screening point dimensions")
        scalars = (*self.values, *self.eta_values, *self.screening_values, *self.screening_eta_values,
                   *(v for v in (self.master_cost, self.outer_bound) if v is not None))
        if not all(math.isfinite(v) for v in scalars) or self.phase not in ("lp", "mip", "incumbent", "cut_refresh", "warmup", "reference_refresh"):
            raise LShapedProtocolError("Invalid candidate values or phase")
        if self.phase in ('warmup', 'reference_refresh') and (self.outer_bound is not None or self.incumbent_eligible):
            raise LShapedProtocolError('Warm-up references cannot publish bounds or incumbents')
        if self.solve_status not in ("optimal", "limit") or not isinstance(self.incumbent_eligible, bool):
            raise LShapedProtocolError("Invalid master solve status/incumbent eligibility")
        if not isinstance(self.reference_eligible, bool):
            raise LShapedProtocolError('Invalid stabilization reference eligibility')
        if self.phase == "incumbent" and self.outer_bound is not None:
            raise LShapedProtocolError("An incumbent proposal cannot certify a global outer bound")
        if self.phase == 'cut_refresh' and (self.outer_bound is not None
                or self.incumbent_eligible or self.reference_eligible or self.source != 'neighborhood'
                or self.master_cost is not None or self.screening_values
                or not self.generate_cuts or not self.deliver_cuts):
            raise LShapedProtocolError('Invalid neighborhood pool-refresh request')
        if (not isinstance(self.source, str) or not self.source
                or not isinstance(self.generate_cuts, bool) or not isinstance(self.deliver_cuts, bool)):
            raise LShapedProtocolError("Invalid candidate source/cut request")
        return self


def evaluation_status(evaluation):
    """No scenario model, solver, or full primal vector enters the status buffer."""
    return dict(scenario_id=evaluation.scenario_id,
                candidate_id=evaluation.candidate_id,
                status=evaluation.status.value,
                termination_condition=evaluation.termination_condition,
                objective=evaluation.objective)


def validate_statuses(statuses, context, candidate_id):
    expected = set(context.scenario_names) - set(context.embedded_scenarios)
    names = [s["scenario_id"] for s in statuses]
    if set(names) != expected or len(names) != len(expected):
        raise LShapedProtocolError("Evaluation must report every decomposed scenario exactly once")
    for result in statuses:
        exact_id(result["candidate_id"], "status candidate ID", 1)
        status = EvaluationStatus(result["status"])
        if result["candidate_id"] != candidate_id or status == EvaluationStatus.NEEDS_FEASIBILITY:
            raise LShapedProtocolError("Mixed candidate IDs or unfinished scenario evaluation")
        objective = result["objective"]
        if status == EvaluationStatus.OPTIMAL:
            if objective is None or not math.isfinite(objective):
                raise LShapedProtocolError("Optimal recourse needs a finite objective")
        elif objective is not None:
            raise LShapedProtocolError("Incomplete/infeasible recourse cannot certify an objective")
    return tuple(statuses)
