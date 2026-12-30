###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Defaults shared by the distributed L-shaped API and Config adapter.

Iteration limits use None for no cap and zero to skip the corresponding work.
The optional neighborhood rank is deliberately opt-in. Solver-specific
tolerances, thread counts, and global wall limits remain application settings.
"""

import math

DEFAULTS = {
    'cut_anchor_rel_tol': 1e-8,
    'cut_cleanup_abs_tol': 1e-12,
    'cut_cleanup_max_loss': 1e-9,
    'cut_pool_age_limit': 30,
    'cut_pool_hash_digits': 8,
    'incumbent_mip_start': False,
    'incumbent_evaluator': False,
    'complete_recourse': False,
    'master_owns_first_stage_constraints': False,
    'aggregation_batch_size': 8,
    'max_iter': None,
    'max_stalled_iters': None,
    'abs_gap': 1e-6,
    'rel_gap': 1e-4,
    'lp_max_iter': None,
    'lp_stall_window': 0,
    'lp_recourse_rel_tol': 'auto',
    'stabilization_adaptive_alpha': True,
    'stabilization_progress_window': 5,
    'stabilization_progress_abs_tol': 1e-6,
    'stabilization_progress_rel_tol': 1e-6,
    'stabilization_progress_recourse_abs_tol': 1e-6,
    'stabilization_progress_recourse_rel_tol': 1e-4,
    'stabilization_reference': 'feasible_average',
    'stabilization_initial_reference': 'qp',
    'stabilization_initial_reference_economic_lp': False,
    'stabilization_initial_reference_weight': 0.,
    'stabilization_target_distance': 1e-4,
    'stabilization_refresh_window': 5,
    'stabilization_refresh_gap_fraction': .1,
    'stabilization_refresh_max_rounds': 3,
    'stabilization_initial_reference_time_limit': None,
    'stabilization_average_half_life': 2.,
    'neighborhood_strategy': 'rens_then_rins',
    'neighborhood_lp_restart': 'new_reference',
    'neighborhood_master_count': 1,
    'heuristic_mipgap_ratio': .5,
    'neighborhood_rens_widening': False,
    'neighborhood_rens_group_policy': 'feedback',
    'neighborhood_rens_band_rel': .001,
    'neighborhood_rens_band_abs': 1e-6,
    'neighborhood_rens_tilt': .25,
}


def resolve_heuristic_mipgap_ratio(options):
    """Validate shared or per-spoke gap controls before constructing models."""
    ratio = float(options.get('heuristic_mipgap_ratio', DEFAULTS['heuristic_mipgap_ratio']))
    if not math.isfinite(ratio) or not 0 <= ratio < 1:
        raise ValueError('heuristic_mipgap_ratio must be finite and in [0, 1)')
    return ratio


def validate_rens_widening_options(options):
    """Metadata-only validation, also used for individual spoke overrides."""
    enabled = options.get('neighborhood_rens_widening', False)
    if not isinstance(enabled, bool):
        raise ValueError('neighborhood_rens_widening must be boolean')
    if options.get('neighborhood_rens_group_policy', 'feedback') not in ('feedback', 'cyclic'):
        raise ValueError('neighborhood_rens_group_policy must be feedback or cyclic')
    if enabled and options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy']) == 'rotation':
        raise ValueError('RENS widening requires a RENS/RINS neighborhood strategy')
    for key in ('neighborhood_rens_band_rel', 'neighborhood_rens_band_abs', 'neighborhood_rens_tilt'):
        value = options.get(key, DEFAULTS[key])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'{key} must be finite and nonnegative')


def rens_feedback_enabled(options):
    return (options.get('neighborhood_rens_widening', False)
            and options.get('neighborhood_rens_group_policy', 'feedback') == 'feedback')


def neighborhood_master_count(options):
    """Number of optional singleton heuristic masters (currently one or two)."""
    count = options.get('neighborhood_master_count', DEFAULTS['neighborhood_master_count'])
    if isinstance(count, bool) or not isinstance(count, int) or count not in (1, 2):
        raise ValueError('neighborhood_master_count must be 1 or 2')
    return count if options.get('neighborhood_master', False) else 0


def resolve_lp_recourse_rel_tol(options):
    """Resolve once from the requested global gap, never a solver MIP gap."""
    value = options.get('lp_recourse_rel_tol', DEFAULTS['lp_recourse_rel_tol'])
    if isinstance(value, str) and value.strip().lower() == 'auto':
        gap = float(options.get('rel_gap', DEFAULTS['rel_gap']))
        if not math.isfinite(gap):
            raise ValueError('rel_gap must be finite')
        return None if gap < 0 else gap
    if value is None:
        return None
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError('lp_recourse_rel_tol must be auto, None, or finite and nonnegative')
    return value
