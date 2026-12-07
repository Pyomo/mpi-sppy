###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Numeric integer domains for L-shaped RENS searches; no model traversal."""

import hashlib
import math

import numpy as np


def rens_bounds(values, original_bounds, tolerance):
    """Snap each integer reference coordinate, then clip to its original domain.

    Inputs contain integer coordinates only, in matching order. Empty intervals
    are preserved so the caller can reject an inconsistent neighborhood through
    its normal solve/fallback path.
    """
    bounds = []
    for value, (lower, upper) in zip(values, original_bounds, strict=True):
        nearest = round(value)
        if abs(value-nearest) <= tolerance:
            lo = hi = nearest
        else:
            lo, hi = math.floor(value), math.ceil(value)
        lo = max(lo, math.ceil(lower)) if lower is not None else lo
        hi = min(hi, math.floor(upper)) if upper is not None else hi
        bounds.append((lo, hi))
    return tuple(bounds)


def widen_rens_bounds(neighborhoods):
    """Return the smallest bound box containing all supplied RENS boxes.

    Include ordinary RENS first. Each box must already be clipped to the same
    original bounds. For binaries this retains only common fixings; for general
    integers it also joins ranges. It is a box hull, not an intersection of
    feasible sets, and may contain policies outside every individual box.

    Consume the boxes one at a time; duplicates leave the result unchanged.
    Reject empty intervals, which do not define usable alternative references.
    """
    combined = None
    for bounds in neighborhoods:
        bounds = tuple(bounds)
        if any(lo > hi for lo, hi in bounds):
            raise ValueError('Cannot widen an empty RENS integer interval')
        if combined is None:
            combined = bounds
        else:
            combined = tuple((min(lo, other_lo), max(hi, other_hi))
                for (lo, hi), (other_lo, other_hi) in zip(combined, bounds, strict=True))
    if combined is None:
        raise ValueError('RENS widening requires at least one neighborhood')
    return combined


def neighborhood_signature(bounds):
    """Stable effective-domain signature shared by RENS and RINS.

    None denotes an unrestricted RINS coordinate. Preserve the existing numeric
    encoding so factoring this helper does not change retry/deduplication rules.
    """
    packed = np.asarray([(math.nan, math.nan) if b is None else b for b in bounds], dtype='d')
    return hashlib.sha256(packed.tobytes()).digest()
