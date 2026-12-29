###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Owner-side admission on the current master-to-incumbent segment.

Scores are scalar affine evaluations of compact rows. Only selected rows are
materialized/aggregated; incumbent evaluation itself never implies delivery.
"""

from dataclasses import dataclass, replace

import numpy as np

from mpisppy import MPI
from mpisppy.utils.lshaped.aggregation import AggregationSelection
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, exact_id
from mpisppy.utils.lshaped.stabilization import stabilized_candidate


@dataclass(frozen=True)
class AdmissionAnchor:
    version: int
    values: np.ndarray
    eta_values: np.ndarray


@dataclass(frozen=True)
class GroupAdmission:
    feasibility: tuple


def retain_anchor(owner, candidate, certificates, version):
    """Retain weighted recourse costs from an already certified incumbent."""
    objectives = {r.scenario_id: r.objective for r in certificates}
    values = np.asarray(candidate.values, dtype='d')
    etas = np.asarray(owner.context.aggregate_recourse_costs(objectives), dtype='d')
    if not np.isfinite(etas).all():
        raise LShapedProtocolError('Invalid certified incumbent recourse costs')
    values.flags.writeable = etas.flags.writeable = False
    owner.admission_anchor = AdmissionAnchor(version, values, etas)


def screening_point(candidate):
    """The evaluation and screening points differ only during stabilization."""
    if candidate.screening_values or candidate.screening_eta_values:
        return np.asarray(candidate.screening_values), np.asarray(candidate.screening_eta_values)
    return np.asarray(candidate.values), np.asarray(candidate.eta_values)


def _allowance(absolute, relative, scale):
    if not np.isfinite(scale) or scale < 1.:
        raise LShapedProtocolError('Invalid admission anchor scale')
    result = absolute + relative*scale
    if not np.isfinite(result):
        raise LShapedProtocolError('Nonfinite admission anchor tolerance')
    return result


def _check_anchor(violation, anchor_violation, tolerance, feasibility_tolerance,
                  *, diagnostic=None, key=None, anchor_relative_tolerance=0.,
                  anchor_scale=None, scoring=False):
    """Validate the anchor and return its numerical allowance.

    Intersection screening needs the allowance even for a negative residual;
    validity-only callers can avoid computing its scale unless necessary.
    """
    nonfinite = not np.isfinite(violation) or not np.isfinite(anchor_violation)
    effective_tolerance = feasibility_tolerance
    if not nonfinite and anchor_relative_tolerance and (scoring or anchor_violation > feasibility_tolerance):
        # Callbacks use cached affine values or reduced scalar group scores,
        # never a new coefficient walk, model evaluation, or MPI reduction.
        scale = 1. if anchor_scale is None else anchor_scale(key)
        effective_tolerance = _allowance(feasibility_tolerance, anchor_relative_tolerance, scale)
    if nonfinite or anchor_violation > effective_tolerance:
        reason = ('Nonfinite admission score' if nonfinite else
                  'Optimality cut violates the certified admission anchor')
        details = (f'anchor_violation={anchor_violation:.17g}, '
                   f'feasibility_tolerance={feasibility_tolerance:.17g} (absolute), '
                   f'cut_anchor_rel_tol={anchor_relative_tolerance:.17g}, '
                   f'effective_anchor_tolerance={effective_tolerance:.17g}, '
                   f'master_violation={violation:.17g}, cut_tolerance={tolerance:.17g}')
        # Full diagnostics are error-only: no extra coefficient walks or MPI
        # reductions in successful admission rounds.
        if diagnostic is not None:
            details += '; ' + diagnostic(key)
        raise LShapedProtocolError(f'{reason}: {details}')
    return effective_tolerance


def intersection(violation, anchor_violation, tolerance, feasibility_tolerance,
                 *, diagnostic=None, key=None, anchor_relative_tolerance=0., anchor_scale=None):
    """Return movement from the master needed to satisfy a violated row."""
    _check_anchor(violation, anchor_violation, tolerance, feasibility_tolerance,
        diagnostic=diagnostic, key=key, anchor_relative_tolerance=anchor_relative_tolerance,
        anchor_scale=anchor_scale)
    if violation <= tolerance:
        return 0.
    # Only residuals within the anchor tolerance may place the anchor just
    # outside a valid row. Treat its endpoint violation as zero for screening.
    return violation / (violation - min(0., anchor_violation))


def choose_extra(scores, primary, tolerance, feasibility_tolerance,
                 *, diagnostic=None, primary_key=None, anchor_relative_tolerance=0.,
                 anchor_scale=None, master_scale=None, stats=None):
    """Require an extra's benefit to survive endpoint numerical uncertainty.

    scores contains (stable key, current violation, anchor violation). The
    primary may be already installed; its latest plausible intersection defines
    the screen. Extras must remain violated there after subtracting their own
    endpoint allowances, and are ranked by earliest plausible intersection.
    These allowances are numerical screening margins, not rigorous solver error
    bounds. They never change a cut, certify a point, or prevent primary delivery.
    """
    def count(name):
        if stats is not None:
            stats[name] += 1

    def allowances(key, violation, anchored):
        anchor_error = _check_anchor(violation, anchored, tolerance, feasibility_tolerance,
            diagnostic=diagnostic, key=key, anchor_relative_tolerance=anchor_relative_tolerance,
            anchor_scale=anchor_scale, scoring=True)
        scale = (1. if master_scale is None or not anchor_relative_tolerance
                 else master_scale(key, violation))
        master_error = _allowance(feasibility_tolerance, anchor_relative_tolerance, scale)
        return master_error, anchor_error

    count('selection_calls')
    movement = nominal_movement = 0.
    if primary is not None:
        violation, anchored = primary
        master_error, anchor_error = allowances(primary_key, violation, anchored)
        if violation > tolerance:
            nominal_movement = violation / (violation-min(0., anchored))
            # Raising both endpoint residuals moves the intersection toward the
            # anchor. An uncertain anchor endpoint conservatively gives 1.
            upper = violation + master_error
            movement = upper / (upper-min(0., anchored+anchor_error))
            if violation <= tolerance+master_error or anchored >= -anchor_error:
                count('primary_uncertain')
    best, furthest = None, movement
    for key, violation, anchored in scores:
        if np.isfinite(violation) and np.isfinite(anchored) and violation <= tolerance:
            continue
        # Validate before screening so ambiguity cannot hide materially invalid
        # rows or nonfinite scores, even when primary relief reaches the anchor.
        master_error, anchor_error = allowances(key, violation, anchored)
        count('extra_candidates')
        lower = violation-master_error
        if lower <= tolerance:
            count('ambiguous_extras')
            continue
        lower_anchor = min(0., anchored-anchor_error)
        residual = (1.-movement)*lower + movement*lower_anchor
        if residual <= tolerance:
            nominal_residual = (1.-nominal_movement)*violation + nominal_movement*min(0., anchored)
            if nominal_residual > tolerance:
                count('ambiguous_extras')
            continue
        fraction = lower / (lower-lower_anchor)
        if fraction > furthest:
            best, furthest = key, fraction
    if best is not None:
        count('extra_selected')
    return best


def _admission_stats(owner):
    if not hasattr(owner, 'lshaped_diagnostics'):
        owner.lshaped_diagnostics = {}
    return owner.lshaped_diagnostics.setdefault('cut_admission', dict(
        selection_calls=0, primary_uncertain=0, extra_candidates=0,
        ambiguous_extras=0, extra_selected=0))


def _feasibility(pool, values, tolerance):
    """One strongest violated feasibility row per scenario, outside eta budget."""
    best, maximum = None, tolerance
    for row in pool._rows:
        if row.eta_indices.size or row.delivery != 'available':
            continue
        violation = pool.affine_value(row.cut_id, values)
        if violation > maximum:
            best, maximum = row.cut_id, violation
    if best is None:
        return ()
    pool.mark_pending((best,))
    return (pool.record(best),)


def select_local(owner, candidate):
    """Primary first; at most one geometric extra per scenario eta."""
    adaptive = owner.options.get('stabilization_adaptive_alpha', DEFAULTS['stabilization_adaptive_alpha']) and stabilized_candidate(candidate)
    if adaptive:
        owner._alpha_cut_feedback = np.zeros(3, dtype='d')
    if not candidate.generate_cuts or not candidate.deliver_cuts:
        return ()
    values, etas = screening_point(candidate)
    limit = exact_id(owner.options.get('max_cuts_per_scenario', 1), 'cuts per shared eta', 1)
    tolerance = owner.options.get('cut_tolerance', 1e-7)
    feasibility_tolerance = owner.options.get('feasibility_tolerance', 1e-6)
    anchor_relative_tolerance = owner.options.get('cut_anchor_rel_tol', DEFAULTS['cut_anchor_rel_tol'])
    anchor = getattr(owner, 'admission_anchor', None)  # Immutable for this round.
    selected = []
    fresh = dict(getattr(owner, '_fresh_cut_ids', ()))
    grouped = bool(getattr(owner.context, 'aggregation_groups', ()))
    stats = _admission_stats(owner) if anchor is not None and limit > 1 and not grouped else None
    trial_values = np.asarray(candidate.values) if adaptive else None
    trial_etas = np.asarray(candidate.eta_values) if adaptive else None
    for name, pool in owner.cut_pools.items():
        selected.extend(_feasibility(pool, values, tolerance))
        if grouped:
            continue
        primary_id = fresh.get(name)
        primary = None
        admitted = []
        if primary_id is not None:
            row = pool.numeric_row(primary_id)
            if row.eta_indices.size:
                violation = pool.affine_value(primary_id, values) + float(np.dot(
                    row.eta_coefficients, etas[row.eta_indices]))
                if anchor is not None and limit > 1:
                    anchored = pool.anchor_value(primary_id, anchor) + float(np.dot(
                        row.eta_coefficients, anchor.eta_values[row.eta_indices]))
                    primary = (violation, anchored)
                # Install the common-point support before the economic LP,
                # even if its arbitrary QP eta seed already satisfies it.
                if (row.delivery == 'available' and
                        (violation > tolerance or candidate.source == 'startup_centered_xbar')):
                    admitted.append(primary_id)
                    if adaptive:
                        trial_violation = pool.affine_value(primary_id, trial_values) + float(np.dot(
                            row.eta_coefficients, trial_etas[row.eta_indices]))
                        owner._alpha_cut_feedback += (violation, trial_violation, 1.)
        if anchor is not None and limit > 1:
            def anchor_scale(key):
                row = pool.numeric_row(key)
                eta_term = float(np.dot(row.eta_coefficients, anchor.eta_values[row.eta_indices]))
                return max(1., abs(pool.anchor_value(key, anchor)), abs(eta_term))
            def master_scale(key, violation):
                row = pool.numeric_row(key)
                eta_term = float(np.dot(row.eta_coefficients, etas[row.eta_indices]))
                # Recover the already evaluated affine scalar; do not walk x
                # coefficients again just to compute a numerical allowance.
                return max(1., abs(violation-eta_term), abs(eta_term))
            def diagnostic(key):
                row = pool.numeric_row(key)
                affine = pool.anchor_value(key, anchor)
                eta_term = float(np.dot(row.eta_coefficients, anchor.eta_values[row.eta_indices]))
                scale = max(1., abs(affine), abs(eta_term))
                absolute_terms = abs(row.constant) + float(np.dot(
                    np.abs(row.coefficients), np.abs(anchor.values[row.indices]))) + abs(eta_term)
                return (f'scenario_id={name!r}, cut_id={key!r}, '
                        f'cut_candidate_id={row.candidate_id}, candidate_id={candidate.candidate_id}, '
                        f'role={"primary" if key == primary_id else "extra"}, anchor_version={anchor.version}, '
                        f'anchor_affine_value={affine:.17g}, anchor_eta_term={eta_term:.17g}, '
                        f'value_scale={scale:.17g}, scaled_anchor_violation={(affine+eta_term)/scale:.17g}, '
                        f'cut_constant={row.constant:.17g}, absolute_term_sum={absolute_terms:.17g}, '
                        f'coefficient_count={row.indices.size}')
            def scores():
                for row in pool._rows:
                    if not row.eta_indices.size or row.delivery != 'available' or row.cut_id == primary_id:
                        continue
                    current = pool.affine_value(row.cut_id, values) + float(np.dot(
                        row.eta_coefficients, etas[row.eta_indices]))
                    if not np.isfinite(current) or current > tolerance:
                        anchored = pool.anchor_value(row.cut_id, anchor) + float(np.dot(
                            row.eta_coefficients, anchor.eta_values[row.eta_indices]))
                        yield row.cut_id, current, anchored
            extra = choose_extra(scores(), primary, tolerance, feasibility_tolerance,
                diagnostic=diagnostic, primary_key=primary_id,
                anchor_relative_tolerance=anchor_relative_tolerance, anchor_scale=anchor_scale,
                master_scale=master_scale, stats=stats)
            if extra is not None:
                admitted.append(extra)
        pool.mark_pending(admitted)
        selected.extend(pool.record(key) for key in admitted)
    if adaptive and not np.isfinite(owner._alpha_cut_feedback).all():
        raise LShapedProtocolError('Nonfinite adaptive-alpha cut feedback')
    return GroupAdmission(tuple(selected)) if grouped else tuple(selected)


def select_refresh_local(owner, candidate):
    """One strongest pooled row per eta, without generating a new primary.

    Grouped refreshes combine each owner's strongest affine lower bound. The
    aggregate is screened/deduplicated by FixedAggregation before delivery.
    Feasibility rows retain their separate one-per-scenario budget. Subsequent
    evaluated candidates use the ordinary primary/geometric-extra admission.
    """
    values, etas = screening_point(candidate)
    tolerance = owner.options.get('cut_tolerance', 1e-7)
    grouped = bool(owner.context.aggregation_groups)
    feasibility, optimality, selected = [], {}, []
    for name, pool in owner.cut_pools.items():
        feasibility.extend(_feasibility(pool, values, tolerance))
        best, maximum = None, -np.inf if grouped else tolerance
        for row in pool._rows:
            if not row.eta_indices.size or (not grouped and row.delivery != 'available'):
                continue
            score = pool.affine_value(row.cut_id, values)
            if not grouped:
                score += float(np.dot(row.eta_coefficients, etas[row.eta_indices]))
            if not np.isfinite(score):
                raise LShapedProtocolError('Nonfinite pool-refresh score')
            if score > maximum:
                best, maximum = row.cut_id, score
        optimality[name] = () if best is None else (best,)
        if not grouped and best is not None:
            pool.mark_pending((best,))
            selected.append(pool.record(best))
    if grouped:
        return AggregationSelection(tuple(feasibility), optimality)
    return tuple(feasibility + selected)


def select_grouped(owner, candidate, selection):
    """Rank complete same-evaluation bundles using only scalar reductions.

    Every rank has the same evaluation sequence, including empty-work ranks.
    A count lane rejects incomplete group bundles. Membership uses canonical
    row IDs, so deduplication cannot erase a repeated evaluation's contribution.
    """
    state, comm = owner.aggregation, owner.mpicomm
    groups = tuple(state.groups.items())
    values, etas = screening_point(candidate)
    anchor = getattr(owner, 'admission_anchor', None)
    limit = owner.options.get('max_cuts_per_scenario', 1)
    tolerance = owner.options.get('cut_tolerance', 1e-7)
    feasibility_tolerance = owner.options.get('feasibility_tolerance', 1e-6)
    anchor_relative_tolerance = owner.options.get('cut_anchor_rel_tol', DEFAULTS['cut_anchor_rel_tol'])
    adaptive = (owner.options.get('stabilization_adaptive_alpha', DEFAULTS['stabilization_adaptive_alpha'])
                and stabilized_candidate(candidate))
    trial_values = np.asarray(candidate.values) if adaptive else None
    # No anchor/no extra slot: score only the current primary bundle.
    bundles = (tuple(owner._evaluation_ids) if anchor is not None and limit > 1
               else (candidate.candidate_id,))
    bundle_indices = {}
    # Group scores are replicated. Count each group decision on the leader
    # only; no reduction is needed to select or maintain these diagnostics.
    stats = _admission_stats(owner) if comm.Get_rank() == 0 else None
    def local_scores():
        scores = np.zeros((len(groups), len(bundles), 4 if adaptive else 3), dtype='d')
        for g, (_, members) in enumerate(groups):
            for name in members:
                pool = owner.cut_pools.get(name)
                if pool is None:
                    continue
                current_cache = {}
                for j, evaluation in enumerate(bundles):
                    key = pool.evaluation_rows.get(evaluation)
                    if key is None:
                        continue
                    if key not in current_cache:
                        current_cache[key] = pool.affine_value(key, values)
                    scores[g, j, 0] += current_cache[key]
                    if anchor is not None and limit > 1:
                        scores[g, j, 1] += pool.anchor_value(key, anchor)
                    scores[g, j, 2] += 1
                    if adaptive and evaluation == candidate.candidate_id:
                        scores[g, j, 3] += pool.affine_value(key, trial_values)
        return scores
    local = local_scores()
    total = np.empty_like(local)
    comm.Allreduce(local, total, op=MPI.SUM)
    primary_groups = set()
    def choose():
        optimality = dict.fromkeys(owner.cut_pools, ())
        for g, (group, members) in enumerate(groups):
            group_eta = etas[state.eta_index[group]]
            anchor_eta = (anchor.eta_values[state.eta_index[group]]
                          if anchor is not None else 0.)
            complete = [(evaluation, total[g, j, 0]-group_eta, total[g, j, 1]-anchor_eta)
                        for j, evaluation in enumerate(bundles) if total[g, j, 2] == len(members)]
            primary = next((row for row in complete if row[0] == candidate.candidate_id), None)
            chosen = ([primary[0]] if primary is not None and
                      (primary[1] > tolerance or candidate.source == 'startup_centered_xbar') else [])
            if chosen:
                primary_groups.add(groups[g][0])
            if anchor is not None and limit > 1:
                def anchor_scale(evaluation):
                    # Build once, only if geometric scoring needs relative allowances.
                    # Repeated linear searches would be quadratic in the pool size.
                    if not bundle_indices:
                        bundle_indices.update((e, j) for j, e in enumerate(bundles))
                    return max(1., abs(total[g, bundle_indices[evaluation], 1]), abs(anchor_eta))
                def master_scale(evaluation, violation):
                    return max(1., abs(violation+group_eta), abs(group_eta))
                def diagnostic(evaluation):
                    affine = total[g, bundles.index(evaluation), 1]
                    scale = max(1., abs(affine), abs(anchor_eta))
                    return (f'group_id={group!r}, group_size={len(members)}, '
                            f'bundle_evaluation_id={evaluation}, candidate_id={candidate.candidate_id}, '
                            f'role={"primary" if evaluation == candidate.candidate_id else "extra"}, '
                            f'anchor_version={anchor.version}, anchor_affine_value={affine:.17g}, '
                            f'anchor_eta_term={-anchor_eta:.17g}, value_scale={scale:.17g}, '
                            f'scaled_anchor_violation={(affine-anchor_eta)/scale:.17g}')
                extra = choose_extra((row for row in complete if row[0] != candidate.candidate_id),
                                     primary[1:] if primary is not None else None,
                                     tolerance, feasibility_tolerance, diagnostic=diagnostic,
                                     primary_key=primary[0] if primary is not None else None,
                                     anchor_relative_tolerance=anchor_relative_tolerance,
                                     anchor_scale=anchor_scale, master_scale=master_scale, stats=stats)
                if extra is not None:
                    chosen.append(extra)
            for name in members:
                if name in owner.cut_pools:
                    optimality[name] = tuple(owner.cut_pools[name].evaluation_rows[e] for e in chosen)
        return AggregationSelection(selection.feasibility, optimality)
    contributors = choose()
    # Coefficient reductions happen only now, for the selected bundles.
    screening = replace(candidate, values=tuple(values), eta_values=tuple(etas),
                        screening_values=(), screening_eta_values=())
    preview = state.combine(screening, contributors, comm,
                            limit=min(limit, 2), tolerance=tolerance, reserve=False,
                            force=candidate.source == 'startup_centered_xbar')
    def feedback():
        if not adaptive:
            return
        owner._alpha_cut_feedback = np.zeros(3, dtype='d')
        # Scalar group scores are replicated after Allreduce. Credit them once,
        # on the leader, so the driver's feedback reduction cannot multiply
        # the reward by the number of hub ranks. Extras and deduplicated rows
        # receive no credit even if a prior constituent happens to be new.
        if comm.Get_rank() == 0:
            emitted = {group for _, group, slot in preview.aggregate_slots
                       if slot == 0 and group in primary_groups}
            primary_index = bundles.index(candidate.candidate_id) if emitted else None
            for g, (group, members) in enumerate(groups):
                if group not in emitted:
                    continue
                raw = total[g, primary_index, 0] - etas[state.eta_index[group]]
                trial = total[g, primary_index, 3] - candidate.eta_values[state.eta_index[group]]
                owner._alpha_cut_feedback += (raw, trial, 1.)
        if not np.isfinite(owner._alpha_cut_feedback).all():
            raise LShapedProtocolError('Nonfinite grouped adaptive-alpha cut feedback')
    feedback()
    state.reserve(preview)
    return preview.cuts
