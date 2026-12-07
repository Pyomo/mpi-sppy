###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Fixed, rank-independent aggregation of owner-selected affine lower bounds."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from mpisppy import MPI
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.protocol import LShapedProtocolError


def normalize_groups(names, embedded, options):
    """Normalize an exact partition, optionally balanced by scenario order.

    Count-only grouping preserves adjacency in the supplied scenario order,
    independent of MPI owners and without inspecting models or startup cuts.
    """
    from mpisppy.utils.lshaped.grouping import validate_grouping_options
    if validate_grouping_options(options):
        # Startup resolves solution groups before building any master or codec.
        # An early-terminated startup can retain this unused multicut context.
        return ()
    count = options.get('cut_group_count')
    mode = options.get('cut_aggregation')
    if mode is None:
        mode = 'groups' if count is not None else 'multicut'
    if mode not in ('multicut', 'single', 'groups'):
        raise ValueError('cut_aggregation must be multicut, single, or groups')
    embedded = set(embedded)
    decomposed = tuple(s for s in names if s not in embedded)
    supplied = options.get('cut_groups')
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError('cut_group_count must be a positive integer')
        if mode != 'groups':
            raise ValueError('cut_group_count requires cut_aggregation=groups or an omitted mode')
        if supplied is not None:
            raise ValueError('Specify cut_group_count or cut_groups, not both')
        if count > len(decomposed):
            raise ValueError('cut_group_count cannot exceed the number of decomposed scenarios')
        width = len(str(count-1))
        size, remainder = divmod(len(decomposed), count)
        # Keep nearby scenarios together when input order encodes similarity.
        # The first remainder groups receive one extra scenario each.
        groups, start = [], 0
        for i in range(count):
            stop = start + size + (i < remainder)
            groups.append((f'group_{i:0{width}d}', decomposed[start:stop]))
            start = stop
        return tuple(groups)
    if mode != 'groups':
        if supplied is not None:
            raise ValueError('cut_groups requires cut_aggregation=groups')
        return () if mode == 'multicut' or not decomposed else (('all_recourse', decomposed),)
    if not isinstance(supplied, dict):
        raise ValueError('cut_groups must map group names to scenario sequences')
    seen, groups = set(), []
    expected = set(decomposed)
    for key, members in supplied.items():
        if not isinstance(key, str) or not key:
            raise ValueError('Aggregation group names must be nonempty strings')
        if not isinstance(members, (list, tuple)) or not members:
            raise ValueError('Aggregation groups must be nonempty scenario sequences')
        if any(not isinstance(s, str) for s in members):
            raise ValueError('Aggregation members must be scenario names')
        membership = set(members)
        if len(membership) != len(members) or membership & seen or not membership <= expected:
            raise ValueError('Aggregation groups must partition decomposed scenarios exactly')
        seen.update(membership)
        groups.append((key, tuple(s for s in decomposed if s in membership)))
    if seen != expected:
        raise ValueError('Aggregation groups must cover every decomposed scenario')
    return tuple(sorted(groups))


@dataclass(frozen=True)
class AggregationSelection:
    feasibility: tuple
    optimality: dict  # local scenario -> tuple of owner-retained row IDs


@dataclass(frozen=True)
class AggregationPreview:
    cuts: tuple
    local_sources: tuple
    aggregate_ids: tuple
    # Emitted row ID, group name, and contributor slot (primary is slot zero
    # only when admission selected that group's current-evaluation bundle).
    aggregate_slots: tuple = ()


def baseline_cut(name, lower):
    if lower is None or not math.isfinite(lower):
        raise LShapedProtocolError(f'No finite wait-and-see or eta lower bound for {name}')
    return CutRecord(f'{name}:eta-lower-bound', name, 0, float(lower), (), (), ((name, -1.),))


def aggregate_identity(group, sources):
    digest = hashlib.sha256(b'lshaped-fixed-aggregate-v1')
    for value in (group.encode('utf-8'), *(part for name, signature in sources
                                         for part in (name.encode('utf-8'), signature))):
        digest.update(len(value).to_bytes(8, 'little'))
        digest.update(value)
    return 'aggregate:'+digest.hexdigest()


class FixedAggregation:
    """Distributed constituents and bounded, reusable coefficient batches.

    No full pools or dense vectors enter object collectives.
    """

    def __init__(self, context, pools, batch_size=DEFAULTS['aggregation_batch_size']):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('aggregation_batch_size must be a positive integer')
        self.batch_size = batch_size
        self.context, self.pools = context, pools
        self.groups = dict(context.aggregation_groups)
        self.scenarios = tuple(s for s in context.scenario_names if s not in context.embedded_scenarios)
        self.eta_index = {key: i for i, key in enumerate(context.eta_ids)}
        self._initialized = False
        self._known = set()
        self._pending_ids = set()
        self._pending_local = []
        self._send = self._recv = None
        self._owners = {}
        self._rank = None
        self._scenario_group = {s: group for group, members in self.groups.items() for s in members}
        self._group_for_id = {}
        self._local_sources = {}
        self._pending_groups = ()
        self._metadata_comm = None
        self._destinations = ()

    def close(self):
        """Collectively release the runtime metadata communicator, if created."""
        if self._metadata_comm is not None:
            self._metadata_comm.Free()
            self._metadata_comm = None

    def _metadata(self, selection):
        if set(selection.optimality) != set(self.pools):
            raise LShapedProtocolError('Aggregation selection must name every local scenario')
        return {s: tuple((key, self.pools[s].numeric_row(key).signature) for key in keys)
                for s, keys in selection.optimality.items()}

    def owns_group(self, group):
        """Whether this rank constructs and publishes this group's rows."""
        return self._owners[group] == self._rank

    def _plans(self, gathered, limit):
        merged = {}
        for group in gathered:
            if merged.keys() & group.keys():
                raise LShapedProtocolError('Duplicate aggregation scenario owner')
            merged.update(group)
        owned = {group: members for group, members in self.groups.items() if self.owns_group(group)}
        if set(merged) != {s for members in owned.values() for s in members}:
            raise LShapedProtocolError('Missing aggregation scenario owner')
        plans, seen = [], set(self._known) | self._pending_ids
        for group, members in owned.items():
            if any(not merged[s] for s in members):
                continue  # Individual feasibility may have consumed the budget.
            count = min(limit, max(len(merged[s]) for s in members))
            for slot in range(count):
                entries = [(s, *merged[s][slot if slot < len(merged[s]) else 0]) for s in members]
                key = aggregate_identity(group, [(s, signature) for s, _, signature in entries])
                if key in seen:
                    continue
                seen.add(key)
                plans.append((group, key, tuple((s, source) for s, source, _ in entries), slot))
        return plans

    def combine(self, candidate, selection, comm, root=None, limit=1,
                tolerance=1e-7, force=False, reserve=True):
        # Startup uses its explicit preparation master. Runtime assigns blocks
        # of groups, keeping full batches together instead of one root per row.
        self._rank = comm.Get_rank()
        self._owners = {group: (root if root is not None else
                                (i // self.batch_size) % comm.Get_size())
                        for i, group in enumerate(self.groups)}
        if root is None and len(set(self._owners.values())) == 1:
            root = next(iter(self._owners.values()))
        metadata = self._metadata(selection)
        if root is not None:
            if not self._initialized:
                history = tuple({key for pool in self.pools.values() for key in pool.aggregation_history})
                histories = comm.gather(history, root=root)
                if self._rank == root:
                    self._known.update(key for keys in histories for key in keys)
            gathered = comm.gather(metadata, root=root)
            plans = self._plans(gathered, limit) if self._rank == root else None
            by_owner = {root: comm.bcast(plans, root=root)}
        else:
            # Route only compact IDs/signatures to each group owner. Its
            # delivery history and deduplication state remain owner-local.
            outgoing = {}
            for scenario, rows in metadata.items():
                owner = self._owners[self._scenario_group[scenario]]
                history = tuple(self.pools[scenario].aggregation_history) if not self._initialized else ()
                outgoing.setdefault(owner, {})[scenario] = rows, history
            if self._metadata_comm is None:
                # Scenario placement and group ownership are fixed. One graph
                # connects contributors to owners, including self edges; MPI
                # discovers the incoming neighbors once for reuse each round.
                self._metadata_comm = comm.Create_dist_graph(
                    [self._rank], [len(outgoing)], list(outgoing), reorder=False)
                _, self._destinations, _ = self._metadata_comm.Get_dist_neighbors()
            incoming = self._metadata_comm.neighbor_alltoall(
                [outgoing[owner] for owner in self._destinations])
            gathered = []
            for packet in incoming:
                gathered.append({scenario: rows for scenario, (rows, _) in packet.items()})
                for _, history in packet.values():
                    self._known.update(history)
            local_plans = self._plans(gathered, limit)
            by_owner = dict(enumerate(comm.allgather(local_plans)))
        self._initialized = True
        plans = [plan for batch in by_owner.values() for plan in batch]
        values = np.asarray(candidate.values, dtype='d')
        # Clamp small runs to the selected work; grow only up to the user's
        # fixed cap. No group-by-coordinate storage is allocated eagerly.
        capacity = min(self.batch_size, max(map(len, by_owner.values()), default=0))
        if capacity and (self._send is None or self._send.shape[0] < capacity):
            self._send = np.empty((capacity, len(self.context.variable_ids)+1), dtype='d')
        local_capacity = min(self.batch_size, len(by_owner.get(self._rank, ())))
        if local_capacity and (self._recv is None or self._recv.shape[0] < local_capacity):
            self._recv = np.empty((local_capacity, len(self.context.variable_ids)+1), dtype='d')
        emitted, records = [], []
        for owner, owner_plans in by_owner.items():
            for start in range(0, len(owner_plans), self.batch_size):
                batch = owner_plans[start:start+self.batch_size]
                # Leading-row slices are contiguous even for a partial batch.
                send = self._send[:len(batch)]
                recv = self._recv[:len(batch)] if self._rank == owner else None
                send.fill(0.)
                for target, (_, _, sources, _) in zip(send, batch):
                    for scenario, source in sources:
                        pool = self.pools.get(scenario)
                        if pool is None:
                            continue
                        row = pool.numeric_row(source)
                        sid = pool.coordinates.scenario_index[scenario]
                        if (len(row.eta_indices) != 1 or row.eta_indices[0] != sid
                                or row.eta_coefficients[0] != -1.):
                            raise LShapedProtocolError('Noncanonical aggregation constituent')
                        target[0] += row.constant
                        target[1:][row.indices] += row.coefficients
                if not np.isfinite(send).all():
                    raise LShapedProtocolError('Nonfinite local aggregate')
                if comm.Get_size() == 1:
                    recv[:] = send
                else:
                    comm.Reduce(send, recv, op=MPI.SUM, root=owner)
                if self._rank != owner:
                    continue
                if not np.isfinite(recv).all():
                    raise LShapedProtocolError('Nonfinite aggregate reduction')
                for reduced, (group, aggregate_id, _, _) in zip(recv, batch):
                    if not force:
                        violation = float(reduced[0]+np.dot(reduced[1:], values)
                            - candidate.eta_values[self.eta_index[group]])
                        if not math.isfinite(violation):
                            raise LShapedProtocolError('Nonfinite aggregate violation')
                        if violation <= tolerance:
                            continue
                    support = np.flatnonzero(reduced[1:] != 0.)
                    variables = (self.context.variable_ids if len(support) == len(self.context.variable_ids)
                                 else tuple(self.context.variable_ids[i] for i in support))
                    records.append(CutRecord(aggregate_id, None, candidate.candidate_id, float(reduced[0]),
                        variables, tuple(reduced[1:][support]), ((group, -1.),),
                        aggregation_group=group))
                    emitted.append(aggregate_id)
        emitted = (comm.bcast(emitted if self._rank == root else None, root=root) if root is not None
                   else [key for keys in comm.allgather(emitted) for key in keys])
        accepted = set(emitted)
        local_sources = []
        self._pending_groups = tuple(emitted)
        for group, key, sources, slot in plans:
            if key in accepted:
                self._group_for_id[key] = group
                self._local_sources[key] = tuple((s, source) for s, source in sources if s in self.pools)
                local_sources.extend((key, s, source) for s, source in sources if s in self.pools)
        preview = AggregationPreview(tuple(records)+selection.feasibility, tuple(local_sources), tuple(emitted),
            tuple((key, group, slot) for group, key, _, slot in plans if key in accepted))
        if reserve:
            self.reserve(preview)
            return preview.cuts
        return preview

    def reserve(self, preview):
        self.validate_reservation(preview)
        for _, scenario, source in preview.local_sources:
            self.pools[scenario].touch(source)
        self._pending_local.extend(preview.local_sources)
        self._pending_ids.update(key for key in preview.aggregate_ids
                                 if self.owns_group(self._group_for_id[key]))

    def validate_reservation(self, preview):
        if any(key in self._known or key in self._pending_ids for key in preview.aggregate_ids):
            raise LShapedProtocolError('Aggregate preview is already delivered')
        if len(set(preview.aggregate_ids)) != len(preview.aggregate_ids):
            raise LShapedProtocolError('Duplicate aggregate preview identity')
        for key, scenario, source in preview.local_sources:
            if key not in preview.aggregate_ids or scenario not in self.pools:
                raise LShapedProtocolError('Invalid aggregate preview source')
            self.pools[scenario].numeric_row(source)

    def mark_delivered(self):
        """Successful synchronous delivery; not a future asynchronous row ACK."""
        for key, scenario, source in self._pending_local:
            self.pools[scenario].aggregation_history[key] = source
        self._pending_local.clear()
        self._pending_groups = ()
        self._known.update(self._pending_ids)
        self._pending_ids.clear()
