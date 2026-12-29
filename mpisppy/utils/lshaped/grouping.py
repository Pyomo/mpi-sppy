###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Fixed complete-link groups from relaxed wait-and-see first-stage solutions.

Features are exact, range-normalized decisions, not cut slopes or sketches.
Only coordinate slabs are replicated. Pair distances are computed on scenario
owners; only the O(scenarios**2) distance matrix reaches the clustering rank.
"""

import hashlib
import math
import time
from numbers import Real

import numpy as np

from mpisppy import MPI

COORDINATES_PER_BLOCK = 256


def solution_grouping_requested(options):
    return (options.get('cut_grouping') == 'solution'
            or options.get('cut_group_threshold') is not None
            or options.get('cut_group_max_count') is not None)


def validate_grouping_options(options):
    method = options.get('cut_grouping')
    if method not in (None, 'contiguous', 'solution'):
        raise ValueError('cut_grouping must be contiguous or solution')
    automatic = solution_grouping_requested(options)
    if not automatic:
        if method == 'contiguous' and options.get('cut_group_count') is None:
            raise ValueError('cut_grouping=contiguous requires cut_group_count')
        if options.get('cut_group_scales') is not None:
            raise ValueError('cut_group_scales requires solution grouping')
        return False
    if method == 'contiguous':
        raise ValueError('Solution grouping threshold/budget conflicts with cut_grouping=contiguous')
    if options.get('cut_aggregation') not in (None, 'groups'):
        raise ValueError('Solution grouping requires cut_aggregation=groups or an omitted mode')
    if options.get('cut_groups') is not None or options.get('cut_group_count') is not None:
        raise ValueError('Solution grouping conflicts with cut_groups and cut_group_count')
    threshold = options.get('cut_group_threshold')
    cap = options.get('cut_group_max_count')
    if threshold is None and cap is None:
        raise ValueError('Solution grouping needs cut_group_threshold or cut_group_max_count')
    if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, Real)
                                  or not math.isfinite(threshold) or threshold < 0):
        raise ValueError('cut_group_threshold must be finite and nonnegative')
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
        raise ValueError('cut_group_max_count must be a positive integer')
    return True


def _validate_scales(supplied):
    if not isinstance(supplied, (tuple, list)):
        raise ValueError('cut_group_scales must be a sequence aligned with first-stage variables')
    for i, value in enumerate(supplied):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Real)
                                  or not math.isfinite(value) or value < 0):
            raise ValueError(f'cut_group_scales[{i}] must be finite and nonnegative, or None')


def scale_manifest(supplied):
    """Compact agreement token; never replicate a nonant-length list per rank."""
    _validate_scales(supplied)
    # None maps to a canonical NaN marker; user NaNs are rejected above. Fixed
    # byte order and float normalization equate supported int/float scales.
    packed = np.asarray(supplied, dtype='<f8')
    packed[packed == 0] = 0.  # Canonicalize signed zero exclusions.
    return ('scale-sha256', len(supplied), hashlib.sha256(packed.tobytes()).hexdigest())


def coordinate_scales(bounds, supplied=None):
    """Return active indices and divisors, omitting fixed and zero-scale coordinates."""
    if supplied is not None:
        _validate_scales(supplied)
        if len(supplied) != len(bounds):
            raise ValueError('cut_group_scales must be a sequence aligned with first-stage variables')
    indices, scales = [], []
    for i, (lower, upper) in enumerate(bounds):
        explicit = supplied[i] if supplied is not None else None
        if explicit == 0:
            continue
        if lower is not None and upper is not None and lower == upper:
            continue
        scale = explicit if explicit is not None else (
            upper-lower if lower is not None and upper is not None else None)
        if scale is None or not math.isfinite(scale) or scale <= 0:
            raise ValueError(f'Solution grouping needs finite bound ranges or an explicit '
                             f'cut_group_scales[{i}] for first-stage coordinate {i}')
        indices.append(i)
        scales.append(scale)
    return np.asarray(indices, dtype=np.intp), np.asarray(scales, dtype='d')


def cluster_distances(names, distances, threshold=None, max_count=None):
    """Cut a complete-link tree; the budget takes precedence over similarity."""
    from scipy.cluster.hierarchy import cut_tree, linkage

    n = len(names)
    matrix = np.asarray(distances, dtype='d')
    if matrix.shape != (n, n):
        raise ValueError('Solution grouping distance matrix has the wrong shape')
    # np.allclose over the full square matrix creates several dense floating
    # temporaries. Bound validation workspace too, especially at thousands of
    # scenarios, and leave the caller's matrix unmodified.
    for start in range(0, n, COORDINATES_PER_BLOCK):
        block = matrix[start:start+COORDINATES_PER_BLOCK]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError('Solution grouping distances must be finite and nonnegative')
        if not np.allclose(block, matrix[:, start:start+COORDINATES_PER_BLOCK].T,
                           rtol=1e-12, atol=1e-15):
            raise ValueError('Solution grouping distance matrix must be symmetric')
    if n > 1:
        # Reconcile roundoff directly in SciPy's condensed format; avoid an
        # additional symmetrized N-by-N matrix coexisting with its input.
        condensed = np.empty(n*(n-1)//2, dtype='d')
        offset = 0
        for i in range(n-1):
            length = n-i-1
            row = condensed[offset:offset+length]
            np.add(matrix[i, i+1:], matrix[i+1:, i], out=row)
            row *= .5
            offset += length
        tree = linkage(condensed, method='complete')
        del condensed
        preferred = n-int(np.count_nonzero(tree[:, 2] <= threshold)) if threshold is not None else None
        count = min(preferred if preferred is not None else n,
                    max_count if max_count is not None else n)
        labels = cut_tree(tree, n_clusters=count).ravel()
        diameter = float(tree[n-count-1, 2]) if count < n else 0.
    else:
        preferred = n if threshold is not None else None
        count, labels, diameter = n, np.zeros(n, dtype=int), 0.
    width = len(str(max(0, count-1)))
    groups = tuple((f'group_{i:0{width}d}', tuple(s for j, s in enumerate(names) if labels[j] == i))
                   for i in range(count))
    diagnostics = dict(method='solution', metric='range_normalized_rms', linkage='complete',
        threshold=threshold, max_groups=max_count, threshold_group_count=preferred,
        group_count=count, cap_forced=preferred is not None and count < preferred,
        maximum_distance=diameter, groups=dict(groups))
    diagnostics['summary'] = (
        f'Solution grouping: threshold implies {preferred} groups; capped at {count}; '
        f'maximum within-group RMS distance {diameter:.6g}' if diagnostics['cap_forced'] else
        f'Solution grouping: {count} groups; maximum within-group RMS distance {diameter:.6g}')
    return groups, diagnostics


def distributed_solution_groups(comm, summaries, context, options):
    """Use already-solved scenario vectors, including zero-probability scenarios.

    Each rank computes rows of the distance matrix for its local scenarios.
    Numeric Allgatherv exchanges at most N*COORDINATES_PER_BLOCK doubles at a
    time, never N*nonants. Empty owners and the master join every collective.
    """
    started = time.perf_counter()
    names = tuple(s for s in context.scenario_names if s not in context.embedded_scenarios)
    local_names = tuple(s for s in names if s in summaries)
    root = comm.Get_size()-1

    try:
        from scipy.spatial.distance import cdist
    except ImportError as exc:
        raise ImportError('Solution-based L-shaped grouping requires scipy') from exc
    if len(context.first_stage_bounds) != len(context.variable_ids):
        raise ValueError('Solution grouping requires first-stage bounds')
    indices, scales = coordinate_scales(context.first_stage_bounds, options.get('cut_group_scales'))
    for name in local_names:
        bound, values = summaries[name]
        if bound is None or not math.isfinite(bound):
            raise ValueError(f'Solution grouping requires an optimal wait-and-see LP: {name}')
        if len(values) != len(context.variable_ids) or not np.isfinite(values).all():
            raise ValueError(f'Invalid wait-and-see solution for grouping: {name}')
    ownership = comm.allgather(local_names)
    order = tuple(s for batch in ownership for s in batch)

    if len(order) != len(names) or set(order) != set(names):
        raise ValueError('Solution grouping requires exactly one solution per scenario')
    n, local_n = len(names), len(local_names)
    block = min(COORDINATES_PER_BLOCK, len(indices))
    send, received = np.empty((local_n, block)), np.empty((n, block))
    distances, work = np.zeros((local_n, n)), np.empty((local_n, n))
    matrix = np.empty((n, n)) if comm.Get_rank() == root else None

    counts = np.asarray([len(batch) for batch in ownership], dtype=int)
    offsets = np.r_[0, np.cumsum(counts)[:-1]]
    for start in range(0, len(indices), COORDINATES_PER_BLOCK):
        end = min(start+COORDINATES_PER_BLOCK, len(indices))
        width = end-start
        # Reshape packed prefixes so the final short block remains contiguous.
        local = send.ravel()[:len(local_names)*width].reshape(len(local_names), width)
        global_block = received.ravel()[:len(names)*width].reshape(len(names), width)
        for row, name in enumerate(local_names):
            values = summaries[name][1]
            local[row] = [values[i] for i in indices[start:end]]
        local[:] /= scales[start:end]
        if not np.isfinite(local).all():
            raise ValueError('Nonfinite normalized solution-grouping coordinates')
        comm.Allgatherv(local, [global_block, counts*width, offsets*width, MPI.DOUBLE])
        cdist(local, global_block, metric='sqeuclidean', out=work)
        distances[:] += work
    if len(indices):
        distances[:] /= len(indices)
        np.sqrt(distances, out=distances)
    if not np.isfinite(distances).all():
        raise ValueError('Nonfinite solution grouping distances; check coordinate scales')
    comm.Gatherv(distances, [matrix, counts*len(names), offsets*len(names), MPI.DOUBLE]
                 if comm.Get_rank() == root else None, root=root)

    def cluster():
        if comm.Get_rank() != root:
            return None
        positions = {name: i for i, name in enumerate(order)}
        permutation = [positions[name] for name in names]
        # Release the permutation temporary before allocating linkage storage.
        # With canonical ownership order no permutation is needed at all.
        if permutation != list(range(len(names))):
            matrix[:] = matrix[np.ix_(permutation, permutation)]
        groups, diagnostics = cluster_distances(names, matrix,
            options.get('cut_group_threshold'), options.get('cut_group_max_count'))
        fixed = sum(lower is not None and upper is not None and lower == upper
                    for lower, upper in context.first_stage_bounds)
        diagnostics.update(active_coordinates=len(indices), fixed_coordinates=fixed,
                           excluded_coordinates=len(context.variable_ids)-len(indices)-fixed)
        return groups, diagnostics
    result = comm.bcast(cluster(), root=root)
    result[1]['seconds'] = comm.allreduce(time.perf_counter()-started, op=MPI.MAX)
    return result
