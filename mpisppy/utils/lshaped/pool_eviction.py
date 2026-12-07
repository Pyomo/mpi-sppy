###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Owner-side eviction of unused optimality cuts, on main rounds only."""

import numpy as np

from mpisppy import MPI
from mpisppy.utils.lshaped.defaults import DEFAULTS


def advance_pool_iteration(owner, iteration):
    """Advance the shared clock, evict locally, then prune dead group bundles.

    Row coefficients never enter collectives. Direct deliveries are protected
    by their per-recipient states. Aggregate constituents are protected by all
    recipient histories and pending sources; acknowledged retirement releases
    those references. Startup and feasibility rows remain protected in pools.
    """
    limit = owner.options.get('cut_pool_age_limit', DEFAULTS['cut_pool_age_limit'])
    if not limit:
        return

    protected = {name: set() for name in owner.cut_pools}
    for name, pool in owner.cut_pools.items():
        pool.coordinates.iteration = iteration
        for history in pool._aggregation_histories.values():
            protected[name].update(history.values())
    aggregations = getattr(owner, '_recipient_aggregations', {0: owner.aggregation})
    for aggregation in aggregations.values():
        if aggregation is not None:
            # combine(reserve=False) may already have prepared these maps.
            # Retired aggregates are removed only after their application ACK.
            for sources in aggregation._local_sources.values():
                for name, source in sources:
                    protected[name].add(source)
            for _, name, source in aggregation._pending_local:
                protected[name].add(source)
    removed = {name: pool.evict(protected[name]) for name, pool in owner.cut_pools.items()}
    owner._fresh_cut_ids = [(name, key) for name, key in getattr(owner, '_fresh_cut_ids', ())
                            if key not in removed[name]]
    evicted = any(removed.values())
    if evicted and not owner.context.aggregation_groups:
        remaining = {e for pool in owner.cut_pools.values() for e in pool.evaluation_rows}
        owner._evaluation_ids = [e for e in getattr(owner, '_evaluation_ids', ()) if e in remaining]
    if not owner.context.aggregation_groups or iteration < limit:
        return
    comm = owner.mpicomm
    if not comm.allreduce(evicted, op=MPI.LOR):
        return
    # Every hub rank has the same ordered evaluation IDs. An evaluation can be
    # forgotten globally once no complete group bundle remains. Keeping only
    # local IDs would misalign later scalar reductions, especially empty ranks.
    evaluations = tuple(getattr(owner, '_evaluation_ids', ()))
    groups = owner.context.aggregation_groups

    positions = {key: i for i, key in enumerate(evaluations)}
    send = np.zeros((len(groups), len(evaluations)), dtype=np.int64)
    for g, (_, members) in enumerate(groups):
        for name in members:
            pool = owner.cut_pools.get(name)
            if pool is not None:
                for evaluation in pool.evaluation_rows:
                    j = positions.get(evaluation)
                    if j is not None:
                        send[g, j] += 1
    total = np.empty_like(send)
    comm.Allreduce(send, total, op=MPI.SUM)

    complete = np.any(total == np.asarray([len(members) for _, members in groups])[:, None], axis=0)
    owner._evaluation_ids = [key for key, keep in zip(evaluations, complete) if keep]
    keep = set(owner._evaluation_ids)
    for pool in owner.cut_pools.values():
        pool.evaluation_rows = {e: key for e, key in pool.evaluation_rows.items() if e in keep}
