###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Numeric L-shaped bulk messages and reliable float64 chunk framing.

Coordinate/scenario dictionaries are agreed by the run fingerprint. All wire
lanes are finite doubles; integer headers/indices are exactly representable.
Small text identifiers use UTF-8 bytes in integer-valued lanes, never raw byte
reinterpretation through MPI.DOUBLE. No JSON or pickle encodes bulk vectors.
"""

import numpy as np

from mpisppy import MPI
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus
from mpisppy.utils.lshaped.group_feedback import GroupFeedback
from mpisppy.utils.lshaped.protocol import (
    LShapedProtocolError,
    MasterCandidate,
    exact_id,
    validate_statuses,
    wire_int,
)
from mpisppy.utils.lshaped.protocol import NumericChunkReceiver as NumericChunkReceiver
from mpisppy.utils.lshaped.protocol import NumericChunkSender as NumericChunkSender
from mpisppy.utils.lshaped.stabilization import AverageReference

_PHASES = ('lp', 'mip', 'incumbent', 'cut_refresh', 'warmup', 'reference_refresh')
_SOLVES = ('optimal', 'limit')
_STATUSES = tuple(s.value for s in EvaluationStatus if s != EvaluationStatus.NEEDS_FEASIBILITY)
EVALUATION_HEADER_WORDS = 2


class _Writer:
    def __init__(self, header):
        self.parts = [np.asarray(header, dtype='d')]

    def values(self, values):
        self.parts.append(np.asarray(values, dtype='d'))

    def text(self, value):
        if not isinstance(value, str):
            raise LShapedProtocolError('Numeric message text must be a string')
        data = value.encode('utf-8')
        self.values((len(data),))
        self.parts.append(np.frombuffer(data, dtype=np.uint8).astype('d'))

    def finish(self):
        result = np.concatenate(self.parts)
        if result.ndim != 1 or not np.isfinite(result).all():
            raise LShapedProtocolError('Nonfinite or malformed numeric payload')
        return result


class _Reader:
    def __init__(self, data, kind):
        self.data = np.asarray(data)
        if self.data.ndim != 1 or not np.isfinite(self.data).all():
            raise LShapedProtocolError('Nonfinite or malformed numeric payload')
        self.pos = 0
        if self.integer() != kind:
            raise LShapedProtocolError('Incorrect numeric message kind')

    def take(self, size):
        if size < 0 or size > len(self.data)-self.pos:
            raise LShapedProtocolError('Truncated numeric payload')
        result = self.data[self.pos:self.pos+size]
        self.pos += size
        return result

    def integer(self, maximum=2**53-1):
        return wire_int(self.take(1)[0], maximum=maximum)

    def real(self):
        return float(self.take(1)[0])

    def indices(self, size, limit):
        values = self.take(size)
        if np.any(values < 0) or np.any(values >= limit) or np.any(values != np.floor(values)):
            raise LShapedProtocolError('Invalid numeric coordinate/scenario index')
        return values.astype(np.intp)

    def text(self):
        values = self.indices(self.integer(), 256)
        try:
            return values.astype(np.uint8).tobytes().decode('utf-8')
        except UnicodeError as exc:
            raise LShapedProtocolError('Invalid numeric message UTF-8') from exc

    def done(self):
        if self.pos != len(self.data):
            raise LShapedProtocolError('Trailing numeric payload')


class NumericCodec:
    """Cached run dictionaries; bulk payloads contain indices, never names."""

    def __init__(self, context, *, multiple_masters=False):
        self.multiple_masters = multiple_masters
        self.context = context
        self.variables = tuple(context.variable_ids)
        self.variable_index = {v: i for i, v in enumerate(self.variables)}
        embedded = set(context.embedded_scenarios)
        self.scenarios = tuple(s for s in context.scenario_names if s not in embedded)
        self.scenario_index = {s: i for i, s in enumerate(self.scenarios)}
        self.etas = context.eta_ids
        self.eta_index = {key: i for i, key in enumerate(self.etas)}
        self.groups = dict(context.aggregation_groups)
        self.group_names = tuple(self.groups)
        self.group_index = {name: i for i, name in enumerate(self.group_names)}

    def pack_candidate(self, candidate):
        candidate.validate(self.context)
        w = _Writer((1, candidate.candidate_id, _PHASES.index(candidate.phase),
                     candidate.master_cost is not None, candidate.master_cost if candidate.master_cost is not None else 0.,
                     candidate.outer_bound is not None, candidate.outer_bound if candidate.outer_bound is not None else 0.,
                     _SOLVES.index(candidate.solve_status), candidate.incumbent_eligible,
                     candidate.generate_cuts, len(candidate.values), len(candidate.eta_values),
                     candidate.deliver_cuts, bool(candidate.screening_values or candidate.screening_eta_values),
                     candidate.reference_eligible))
        w.text(candidate.source)
        w.values(candidate.values)
        w.values(candidate.eta_values)
        w.values(candidate.screening_values)
        w.values(candidate.screening_eta_values)
        return w.finish()

    def unpack_candidate(self, data):
        r = _Reader(data, 1)
        cid, phase = r.integer(), _PHASES[r.integer(len(_PHASES)-1)]
        has_cost, cost, has_bound, bound = r.integer(1), r.real(), r.integer(1), r.real()
        status = _SOLVES[r.integer(len(_SOLVES)-1)]
        eligible, generate = bool(r.integer(1)), bool(r.integer(1))
        nx, ne = r.integer(), r.integer()
        deliver, screening = bool(r.integer(1)), bool(r.integer(1))
        reference_eligible = bool(r.integer(1))
        if nx != len(self.variables) or ne != len(self.etas):
            raise LShapedProtocolError('Incorrect numeric candidate dimension')
        source = r.text()
        values, etas = tuple(r.take(nx)), tuple(r.take(ne))
        screen_values, screen_etas = ((tuple(r.take(nx)), tuple(r.take(ne))) if screening else ((), ()))
        candidate = MasterCandidate(cid, values, etas, phase,
                                    cost if has_cost else None, bound if has_bound else None,
                                    status, eligible, source, generate, deliver,
                                    screen_values, screen_etas, reference_eligible).validate(self.context)
        r.done()
        return candidate

    def _average_payload(self, average):
        if average is None:
            return np.empty(0)
        exact_id(average.count, 'feasible average count', 1)
        exact_id(average.iteration, 'feasible average iteration', 0)
        if isinstance(average.weight, bool) or not isinstance(average.weight, (int, float)) or average.weight < 0:
            raise LShapedProtocolError('Invalid feasible average weight')
        if (not isinstance(average.startup_seen, bool)
                or len(average.values) != len(self.variables)
                or len(average.eta_values) != len(self.etas)):
            raise LShapedProtocolError('Invalid feasible average dimensions or seed flag')
        data = np.asarray((average.count, average.startup_seen, average.iteration, average.weight,
                           *average.values, *average.eta_values), dtype='d')
        if not np.isfinite(data).all():
            raise LShapedProtocolError('Nonfinite feasible average')
        return data

    def _feedback_payload(self, feedback):
        for value, name in ((feedback.iteration, 'group feedback iteration'),
                            (feedback.observation_iteration, 'group feedback observation iteration'),
                            (feedback.candidate_id, 'group feedback candidate ID')):
            exact_id(value, name, 0)
        if (feedback.observation_iteration > feedback.iteration
                or bool(feedback.candidate_id) != bool(feedback.observation_iteration)
                or len(feedback.scores) != len(self.etas)):
            raise LShapedProtocolError('Invalid group feedback dimensions or identity')
        data = np.asarray((feedback.iteration, feedback.observation_iteration,
                           feedback.candidate_id, *feedback.scores), dtype='d')
        if (not np.isfinite(data).all() or any(v < 0 for v in feedback.scores)
                or (not feedback.candidate_id and any(feedback.scores))):
            raise LShapedProtocolError('Invalid group feedback scores')
        return data

    def pack_reference(self, point, incumbent, average=None, feedback=None):
        first = self.pack_candidate(point) if point is not None else np.empty(0)
        second = self.pack_candidate(incumbent) if incumbent is not None else np.empty(0)
        tail = self._average_payload(average)
        if feedback is not None:
            # Optional tagged envelope preserves the default reference layout.
            tail = np.concatenate(([-2, len(tail)], tail, self._feedback_payload(feedback)))
        return np.concatenate(([len(first), len(second)], first, second, tail))

    def unpack_reference(self, data, *, with_average=False, with_feedback=False):
        if len(data) < 2:
            raise LShapedProtocolError('Invalid reference length')
        first, second = (wire_int(v, 'reference length') for v in data[:2])
        end = 2+first+second
        if min(first, second) < 0 or end > len(data):
            raise LShapedProtocolError('Invalid reference length')
        result = (self.unpack_candidate(data[2:2+first]) if first else None,
                  self.unpack_candidate(data[2+first:end]) if second else None)
        feedback = None
        if end < len(data) and data[end] == -2:
            if len(data)-end < 2:
                raise LShapedProtocolError('Invalid group feedback envelope')
            length = wire_int(data[end+1], 'feasible average length')
            feedback_start = end+2+length
            if length < 0 or len(data)-feedback_start != 3+len(self.etas):
                raise LShapedProtocolError('Invalid group feedback dimensions')
            payload = data[feedback_start:]
            feedback = GroupFeedback(*(wire_int(v, 'group feedback identity') for v in payload[:3]),
                                     tuple(payload[3:]))
            self._feedback_payload(feedback)
            data = data[end+2:feedback_start]
            end = 0
        average = None
        if end < len(data):
            if len(data)-end != 4+len(self.variables)+len(self.etas):
                raise LShapedProtocolError('Invalid feasible average dimensions')
            count, seeded = (wire_int(v) for v in data[end:end+2])
            if seeded not in (0, 1):
                raise LShapedProtocolError('Invalid feasible average seed flag')
            iteration = wire_int(data[end+2], 'feasible average iteration')
            average = AverageReference(count, tuple(data[end+4:end+4+len(self.variables)]),
                                       tuple(data[end+4+len(self.variables):]), bool(seeded),
                                       iteration, float(data[end+3]))
            self._average_payload(average)
        if with_average:
            result = (*result, average)
        return (*result, feedback) if with_feedback else result

    def pack_cuts(self, cuts, candidate):
        cuts = tuple(cuts)
        cid = exact_id(candidate.candidate_id, 'candidate ID')
        w = _Writer((2, cid, len(cuts)))
        point = np.asarray(candidate.values, dtype='d')
        for cut in cuts:
            exact_id(cut.candidate_id, 'cut candidate ID')
            if cut.candidate_id > cid and not self.multiple_masters:
                raise LShapedProtocolError('Cut origin is newer than the reply candidate')
            if not isinstance(cut.cut_id, str) or not cut.cut_id:
                raise LShapedProtocolError('Cut identity does not match candidate')
            try:
                grouped = cut.aggregation_group is not None
                if grouped:
                    scenario = self.group_index[cut.aggregation_group]
                    if (cut.scenario_id is not None or cut.eta_coefficients
                            != ((cut.aggregation_group, -1.),)):
                        raise LShapedProtocolError('Aggregate ownership or eta support is invalid')
                else:
                    scenario = self.scenario_index[cut.scenario_id]
                    if self.groups and cut.eta_coefficients:
                        raise LShapedProtocolError('Grouped delivery requires aggregated optimality rows')
                dense = cut.variable_ids == self.variables
                indices = None if dense else np.fromiter(
                    (self.variable_index[v] for v in cut.variable_ids), dtype=np.intp,
                    count=len(cut.variable_ids))
                eta_indices = [self.eta_index[s] for s, _ in cut.eta_coefficients]
            except KeyError as exc:
                raise LShapedProtocolError('Invalid cut ownership or coordinates') from exc
            mode = 0
            if cut.generating_point:
                reference = point if dense else point[indices]
                # Preserve even signed zero when using a candidate reference.
                same = np.array_equal(np.asarray(cut.generating_point, dtype='d').view(np.uint64),
                                      reference.view(np.uint64))
                mode = 2 if cut.candidate_id == cid and same else 1
            if cut.anchor_version is not None:
                exact_id(cut.anchor_version, 'anchor version')
            w.values((grouped, scenario, cut.candidate_id, cut.constant, cut.anchor_version is not None,
                      cut.anchor_version or 0, dense, len(cut.coefficients), len(eta_indices),
                      mode, cid if mode == 2 else 0))
            w.text(cut.cut_id)
            if not dense:
                w.values(indices)
            w.values(cut.coefficients)
            w.values(eta_indices)
            w.values([c for _, c in cut.eta_coefficients])
            if mode == 1:
                w.values(cut.generating_point)
        return w.finish()

    def unpack_cuts(self, data, candidate):
        r = _Reader(data, 2)
        cid, count = r.integer(), r.integer()
        if cid != candidate.candidate_id or count > (len(data)-3)//12:
            raise LShapedProtocolError('Cut batch identity or size does not match candidate')
        # A dense current-point reference shares the immutable candidate tuple.
        # Do not manufacture n new scalar objects for every received row.
        point_values = tuple(candidate.values)
        cuts = []
        for _ in range(count):
            grouped = r.integer(1)
            group = self.group_names[r.integer(len(self.group_names)-1)] if grouped else None
            scenario = None if grouped else self.scenarios[r.integer(len(self.scenarios)-1)]
            origin = r.integer()
            if origin > cid and not self.multiple_masters:
                raise LShapedProtocolError('Cut origin is newer than the reply candidate')
            constant, anchored, anchor = r.real(), r.integer(1), r.integer()
            dense, size, neta, mode, ref = r.integer(1), r.integer(), r.integer(), r.integer(2), r.integer()
            cut_id = r.text()
            if not cut_id or size > len(self.variables) or neta > len(self.etas):
                raise LShapedProtocolError('Invalid numeric cut dimensions or ID')
            if dense and size != len(self.variables):
                raise LShapedProtocolError('Incorrect dense cut dimension')
            indices = None if dense else r.indices(size, len(self.variables))
            variables = self.variables if dense else tuple(self.variables[i] for i in indices)
            coefficients = tuple(r.take(size))
            eta_indices = r.indices(neta, len(self.etas))
            etas = tuple((self.etas[i], float(c)) for i, c in zip(eta_indices, r.take(neta)))
            if grouped and etas != ((group, -1.),):
                raise LShapedProtocolError('Aggregate eta support does not match declared group')
            if not grouped and self.groups and etas:
                raise LShapedProtocolError('Grouped delivery requires aggregated optimality rows')
            generating = ()
            if mode == 1:
                generating = tuple(r.take(size))
            elif mode == 2:
                if ref != cid or origin != cid:
                    raise LShapedProtocolError('Generating-point reference has wrong candidate ID')
                generating = point_values if dense else tuple(point_values[i] for i in indices)
            if mode != 2 and ref != 0:
                raise LShapedProtocolError('Unexpected generating-point reference')
            try:
                cuts.append(CutRecord(cut_id, scenario, origin, constant, variables, coefficients,
                                      etas, generating, anchor if anchored else None, group))
            except ValueError as exc:
                raise LShapedProtocolError(str(exc)) from exc
        r.done()
        if len({c.cut_id for c in cuts}) != len(cuts):
            raise LShapedProtocolError('Duplicate cut IDs in evaluation batch')
        return tuple(cuts)

    def pack_statuses(self, statuses, candidate_id):
        candidate_id = exact_id(candidate_id, 'candidate ID', 1)
        w = _Writer((3, candidate_id, len(statuses)))
        for status in statuses:
            exact_id(status['candidate_id'], 'status candidate ID', 1)
            if status['candidate_id'] != candidate_id:
                raise LShapedProtocolError('Mixed candidate IDs in status')
            try:
                sid = self.scenario_index[status['scenario_id']]
                code = _STATUSES.index(status['status'])
            except (KeyError, ValueError) as exc:
                raise LShapedProtocolError('Invalid numeric scenario status') from exc
            obj = status['objective']
            if (code == _STATUSES.index('optimal')) != (obj is not None):
                raise LShapedProtocolError('Scenario status and objective do not match')
            w.values((sid, code, obj is not None, obj if obj is not None else 0.))
            w.text(status['termination_condition'])
        return w.finish()

    def unpack_statuses(self, data, complete=True):
        r = _Reader(data, 3)
        cid, nstatus = r.integer(), r.integer()
        if cid < 1 or nstatus > len(self.scenarios):
            raise LShapedProtocolError('Invalid numeric status dimensions')
        statuses = []
        for _ in range(nstatus):
            sid = r.integer(len(self.scenarios)-1)
            status = _STATUSES[r.integer(len(_STATUSES)-1)]
            has_obj, objective = r.integer(1), r.real()
            statuses.append(dict(scenario_id=self.scenarios[sid], candidate_id=cid, status=status,
                                 termination_condition=r.text(), objective=objective if has_obj else None))
        r.done()
        if complete:
            validate_statuses(statuses, self.context, cid)
        return dict(candidate_id=cid, scenarios=statuses)

    def pack_evaluation(self, cut_packet, statuses, candidate_id, max_section_bytes):
        """Join the independently bounded cut and status sections into one reply."""
        status_packet = self.pack_statuses(statuses, candidate_id)
        if max(cut_packet.nbytes, status_packet.nbytes) > max_section_bytes:
            raise LShapedProtocolError('Evaluation section exceeds configured byte limit')
        return np.concatenate((np.array((4, len(cut_packet)), dtype='d'),
                               cut_packet, status_packet))

    def unpack_evaluations(self, packets, candidate, max_section_bytes):
        """Decode owner replies directly; certify completeness across owners.

        The section byte budget remains global. Owner-local three-word cut
        and status headers replace one global header, not additional content.
        """
        cuts, statuses = [], []
        cut_bytes = status_bytes = 3*8
        refresh = candidate.phase == 'cut_refresh'
        for data in packets:
            r = _Reader(data, 4)
            cut_packet = r.take(r.integer())
            status_packet = r.take(len(data)-r.pos)
            cut_bytes += cut_packet.nbytes - 3*8
            status_bytes += status_packet.nbytes - 3*8
            if max(cut_bytes, status_bytes) > max_section_bytes:
                raise LShapedProtocolError('Evaluation section exceeds configured byte limit')
            cuts.extend(self.unpack_cuts(cut_packet, candidate))
            completion = self.unpack_statuses(status_packet, complete=False)
            if completion['candidate_id'] != candidate.candidate_id:
                raise LShapedProtocolError('Status does not match the evaluated candidate')
            statuses.extend(completion['scenarios'])
        if len({cut.cut_id for cut in cuts}) != len(cuts):
            raise LShapedProtocolError('Duplicate cut IDs in evaluation batch')
        if refresh and statuses:
            raise LShapedProtocolError('Pool refresh cannot supply recourse certificates')
        if not refresh:
            validate_statuses(statuses, self.context, candidate.candidate_id)
        return tuple(cuts), tuple(statuses)

    def merge_cut_packets(self, packets, candidate_id):
        """Concatenate owner-packed rows without decoding/reencoding vectors."""
        count = 0
        tails = []
        for packet in packets:
            if len(packet) < 3 or wire_int(packet[0]) != 2 or wire_int(packet[1]) != candidate_id:
                raise LShapedProtocolError('Mixed candidate IDs in gathered cut packets')
            count += wire_int(packet[2])
            tails.append(packet[3:])
        return np.concatenate((np.array((2, candidate_id, count), dtype='d'), *tails))


def gather_numeric(comm, data, root, max_bytes):
    """Gather packed vectors; only integer sizes use an object collective.

    Return rank-ordered views on the receiving allocation, or None on workers.
    """
    sizes = comm.allgather(data.size)
    total = sum(sizes)
    # Legacy MPI counts/displacements are bounded even on Python builds
    # that do not yet expose large-count collectives.
    if total*8 > max_bytes or total > np.iinfo(np.int32).max:
        raise LShapedProtocolError('Gathered numeric messages exceed configured byte/count limit')
    received = np.empty(total, dtype='d') if comm.Get_rank() == root else None
    offsets = np.cumsum([0, *sizes[:-1]], dtype=np.int64)
    if comm.Get_size() == 1:
        received[:] = data
    else:
        comm.Gatherv([data, MPI.DOUBLE],
                     [received, sizes, offsets, MPI.DOUBLE] if received is not None else None,
                     root=root)
    if received is None:
        return None
    return tuple(received[offset:offset+size] for offset, size in zip(offsets, sizes))
