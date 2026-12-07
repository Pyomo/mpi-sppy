###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Distributed installed-row aging, independent of retained pool storage.

All slack arithmetic uses the owners' compact numeric rows. The master owns
only application of row changes; an explicit application ACK commits lifecycle
state. Startup and feasibility rows are deliberately never registered for aging.
"""

from dataclasses import dataclass

import numpy as np

from mpisppy import MPI
from mpisppy.utils.lshaped.admission import screening_point
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, exact_id


@dataclass
class InstalledCut:
    scenario: str | None
    group: str | None
    installed: bool = False
    age: int = 0
    retired: bool = False
    protected_version: int | None = None


class CutAging:
    """Owner-local scenario state and replicated small aggregate metadata."""

    def __init__(self, owner, comm=None, *, heuristic=False, recipient=0):
        self.heuristic = heuristic
        self.owner = owner
        self.comm = owner.mpicomm if comm is None else comm
        self.limit = exact_id(owner.options.get('cut_age_limit', 10), 'cut age limit')
        self.tolerance = owner.options.get('cut_tolerance', 1e-7)
        self.entries = {}
        self.pending = None
        self.last_candidate = 0
        self.stats = dict(retired=0, reactivated=0, acknowledged_updates=0)
        if not hasattr(owner, 'lshaped_diagnostics'):
            owner.lshaped_diagnostics = {}
        key = 'heuristic_cut_aging' if heuristic else 'cut_aging'
        if heuristic and recipient > 1:
            key += f'_{recipient}'
        owner.lshaped_diagnostics[key] = self.stats

    def _observe(self, key, violation, version):
        if not np.isfinite(violation):
            raise LShapedProtocolError('Nonfinite installed-cut slack')
        entry = self.entries[key]
        if entry.protected_version == version:
            entry.age = 0
            return False
        entry.age = entry.age + 1 if violation < -self.tolerance else 0
        return entry.age >= self.limit

    def plan(self, candidate, version):
        """Age each fresh normal master once; return globally agreed retire IDs."""
        if self.pending is not None:
            raise LShapedProtocolError('A new candidate preceded its cut application ACK')
        if ((candidate.phase == 'incumbent' and not self.heuristic)
                or not candidate.deliver_cuts or self.limit == 0):
            return ()
        if candidate.candidate_id <= self.last_candidate:
            raise LShapedProtocolError('Repeated master candidate in cut aging')
        self.last_candidate = candidate.candidate_id
        values, etas = screening_point(candidate)
        owner = self.owner
        def local_rows():
            retired = []
            for key, entry in self.entries.items():
                if not entry.installed or entry.group is not None:
                    continue
                pool = owner.cut_pools[entry.scenario]
                row = pool.numeric_row(key)
                violation = pool.affine_value(key, values) + np.dot(
                    row.eta_coefficients, etas[row.eta_indices])
                if self._observe(key, violation, version):
                    retired.append(key)
            return retired
        retired = local_rows()
        aggregation = getattr(owner, 'aggregation', None)
        if aggregation is not None:
            keys = tuple(key for key, entry in self.entries.items()
                         if entry.installed and entry.group is not None)
            def contributions():
                scores = np.zeros(len(keys), dtype='d')
                current = {}
                for i, key in enumerate(keys):
                    for name, source in aggregation._local_sources.get(key, ()):
                        pool = owner.cut_pools[name]
                        identity = name, source
                        if identity not in current:
                            current[identity] = pool.affine_value(source, values)
                        scores[i] += current[identity]
                return scores
            local = contributions()
            total = np.empty_like(local)
            self.comm.Allreduce(local, total, op=MPI.SUM)
            def group_rows():
                result = []
                for i, key in enumerate(keys):
                    group = self.entries[key].group
                    violation = total[i] - etas[aggregation.eta_index[group]]
                    if self._observe(key, violation, version) and self.comm.Get_rank() == 0:
                        result.append(key)
                return result
            retired.extend(group_rows())
        batches = self.comm.allgather(retired)
        return tuple(key for batch in batches for key in batch)

    def stage(self, candidate, cuts, retire_ids, version):
        """Record pending changes, without asserting that the solver applied them."""
        if self.pending is not None:
            raise LShapedProtocolError('A cut update is already awaiting application')
        additions = []
        for cut in cuts:
            if cut.eta_coefficients and cut.aggregation_group is None:
                self.entries.setdefault(cut.cut_id, InstalledCut(cut.scenario_id, None))
                additions.append(cut.cut_id)
        aggregation = getattr(self.owner, 'aggregation', None)
        if aggregation is not None:
            # combine() has already broadcast these IDs/group names, not vectors.
            for key in aggregation._pending_groups:
                self.entries.setdefault(key, InstalledCut(None, aggregation._group_for_id[key]))
                additions.append(key)
        local_retire = tuple(key for key in retire_ids if key in self.entries)
        if set(additions).intersection(local_retire):
            raise LShapedProtocolError('Cannot install and retire the same cut in one update')
        self.pending = (candidate.candidate_id, tuple(additions), local_retire, version)

    def acknowledge(self, candidate_id):
        """Commit the update only after successful persistent/model row changes."""
        if self.pending is None or candidate_id != self.pending[0]:
            raise LShapedProtocolError('Unexpected cut application ACK')
        _, additions, retired, version = self.pending
        aggregation = getattr(self.owner, 'aggregation', None)
        for key in additions:
            entry = self.entries[key]
            if entry.installed:
                raise LShapedProtocolError('Cut installation acknowledged twice')
            if entry.retired:
                entry.protected_version = version
                self.stats['reactivated'] += 1
            entry.installed, entry.age = True, 0
        for key in retired:
            entry = self.entries[key]
            if not entry.installed:
                raise LShapedProtocolError('Retirement acknowledged for an absent cut')
            entry.installed, entry.retired, entry.age = False, True, 0
            if entry.group is None:
                pool = self.owner.cut_pools[entry.scenario]
                pool.numeric_row(key).delivery = 'available'
                pool.touch(key)
            else:
                aggregation._known.discard(key)
                # The solver has acknowledged retirement. Release constituent
                # references now; a later reactivation rebuilds them in combine.
                # Keep the compact aging entry for the existing anti-cycling rule.
                for name, source in aggregation._local_sources.pop(key, ()):
                    pool = self.owner.cut_pools[name]
                    pool.touch(source)
                    pool.aggregation_history.pop(key, None)
                aggregation._group_for_id.pop(key, None)
            self.stats['retired'] += 1
        self.pending = None
        self.stats['acknowledged_updates'] += 1

    def cancel_pending(self):
        """After shutdown, discard a transaction without an application ACK.

        A terminal solve may have installed received additions while stopping;
        no further admission uses the abandoned transaction's state.
        """
        if self.pending is None:
            return
        _, additions, _, _ = self.pending
        for key in additions:
            entry = self.entries[key]
            if entry.group is None:
                self.owner.cut_pools[entry.scenario].numeric_row(key).delivery = 'available'
            else:
                self.owner.aggregation._known.discard(key)
        self.pending = None
