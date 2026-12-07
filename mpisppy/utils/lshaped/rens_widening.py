###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""One alternative master LP widens RENS; it never supplies a global bound.

Integer boxes contain ordinary RENS. The LP objective band is removed before
solving the neighborhood MIP, and RINS keeps its original LP reference.
Production diagnostics retain counters and only the last batch (O(1) records).
"""
import math
import time

import pyomo.environ as pyo

from mpisppy.utils.lshaped.group_feedback import select_feedback_group
from mpisppy.utils.lshaped.neighborhood import (
    neighborhood_signature,
    rens_bounds,
    widen_rens_bounds,
)


def _expansion_counts(before, after):
    """Measure an already validated box expansion using numeric bounds only.

    Width is upper minus lower in integer units, including newly released
    coordinates. These describe the bound box, not independent feasible choices.
    """
    unfixed_before = unfixed_after = released = expanded = added_width = 0
    for (lo, hi), (new_lo, new_hi) in zip(before, after, strict=True):
        old_free, new_free = lo != hi, new_lo != new_hi
        unfixed_before += old_free
        unfixed_after += new_free
        released += not old_free and new_free
        expanded += old_free and (new_lo < lo or new_hi > hi)
        added_width += (new_hi-new_lo) - (hi-lo)
    return dict(unfixed_before=unfixed_before, unfixed_after=unfixed_after,
                released_fixings=released, expanded_integer_ranges=expanded,
                integer_width_increase=added_width)


class RENSWidening:
    def __init__(self, owner, band_rel, band_abs, tilt, group_policy='feedback', trace=False):
        self.owner = owner
        self.group_policy = group_policy
        self.band_rel, self.band_abs, self.tilt = band_rel, band_abs, tilt
        self.key = None
        self.bounds = self.ordinary = None
        self.events = [] if trace else None
        self.stats = dict(batches=0, widened=0, outside_candidates=0, last_batch=None)
        owner.lshaped_diagnostics['rens_widening'] = self.stats
        if trace:
            owner.lshaped_diagnostics['multi_reference_rens'] = self.events

    def search_bounds(self, ordinary):
        owner = self.owner
        key = (owner._lp_version, owner._cut_revision)
        if key == self.key:
            return self.bounds, neighborhood_signature(self.bounds)
        self.key, self.ordinary, self.bounds = key, ordinary, ordinary
        etas = tuple(owner.descriptor.eta_variables.values())
        if len(etas) < 2:
            return ordinary, neighborhood_signature(ordinary)
        feedback = getattr(owner, '_lshaped_group_feedback_snapshot', None)
        group = (select_feedback_group(feedback) if self.group_policy == 'feedback'
                 else (owner._lp_version-1) % len(etas))
        ordinary_unfixed = sum(lo != hi for lo, hi in ordinary)
        event = dict(lp_version=key[0], cut_revision=key[1],
            group_policy=self.group_policy,
            group_id=None if group is None else owner.context.eta_ids[group], status='fallback',
            integer_coordinates=len(ordinary), ordinary_unfixed=ordinary_unfixed,
            widened_unfixed=ordinary_unfixed, integer_width_increase=0, alternative_solve_seconds=0.,
            released_fixings=0, expanded_integer_ranges=0,
            ordinary_signature=neighborhood_signature(ordinary).hex(),
            widened_signature=neighborhood_signature(ordinary).hex())
        self.stats['batches'] += 1
        self.stats['last_batch'] = event
        if self.events is not None:
            self.events.append(event)
        if self.group_policy == 'feedback':
            event.update(feedback_iteration=None if feedback is None else feedback.iteration,
                feedback_observation_iteration=None if feedback is None else feedback.observation_iteration,
                feedback_candidate_id=None if feedback is None else feedback.candidate_id,
                feedback_score=None if feedback is None or group is None else feedback.scores[group])
        if group is None:
            event['status'] = 'no_informative_feedback'
            return ordinary, neighborhood_signature(ordinary)
        state = owner.prepare_solver()
        objective = owner.validation_cache.objective
        original_expr = objective.expr
        model = state.model
        band = None
        registered = False
        started = time.perf_counter()
        try:
            if time.monotonic() >= owner.options.get('_solve_deadline', math.inf):
                event['status'] = 'deadline'
                return ordinary, neighborhood_signature(ordinary)
            state.start_lp_phase()
            state.iteration += 1
            # Own-model optimum: installed auxiliary cuts may differ from the
            # main LP. Do not scan main-point feasibility or borrow its bound.
            baseline = owner._solve_heuristic('lp_alternative_baseline')
            if baseline is None or baseline.termination != 'optimal':
                event['status'] = 'baseline_unusable'
                return ordinary, neighborhood_signature(ordinary)
            z = float(pyo.value(original_expr))
            delta = max(self.band_abs, self.band_rel*max(1., abs(z)),
                        owner.options.get('feasibility_tolerance', 1e-6)*max(1., abs(z)))
            event.update(baseline_objective=z, band_allowance=delta)
            if time.monotonic() >= owner.options.get('_solve_deadline', math.inf):
                event['status'] = 'deadline'
                return ordinary, neighborhood_signature(ordinary)
            model._lshaped_alternative_band = pyo.Constraint(expr=original_expr <= z+delta)
            band = model._lshaped_alternative_band
            if state.persistent:
                state.solver.add_constraint(band)
                registered = True
            objective.set_value(original_expr + self.tilt*etas[group])
            if state.persistent:
                state.solver.set_objective(objective)
            state.iteration += 1
            alternative_started = time.perf_counter()
            alternative = owner._solve_heuristic('lp_alternative')
            event['alternative_solve_seconds'] = time.perf_counter()-alternative_started
            if alternative is None or alternative.termination != 'optimal':
                event['status'] = 'alternative_unusable'
                return ordinary, neighborhood_signature(ordinary)
            alternate = rens_bounds((owner._policy[i].value for i in owner._integer_indices),
                                   owner._integer_original_bounds,
                                   owner.options.get('integrality_tolerance', 1e-5))
            try:
                combined = widen_rens_bounds((ordinary, alternate))
            except ValueError:
                event['status'] = 'invalid_integer_box'
                return ordinary, neighborhood_signature(ordinary)
            self.bounds = combined
            widened = combined != ordinary
            signature = neighborhood_signature(combined)
            event.update(status='widened' if widened else 'unchanged',
                alternative_original_objective=float(pyo.value(original_expr)),
                widened_signature=signature.hex())
            if widened:
                counts = _expansion_counts(ordinary, combined)
                event.update(widened_unfixed=counts['unfixed_after'],
                    released_fixings=counts['released_fixings'],
                    expanded_integer_ranges=counts['expanded_integer_ranges'],
                    integer_width_increase=counts['integer_width_increase'])
            self.stats['widened'] += int(widened)
            return combined, signature
        finally:
            # No near-optimal LP band in the MIP: its integrality gap may exceed
            # the band. Restore the same objective component used by validation.
            objective.set_value(original_expr)
            if state.persistent:
                state.solver.set_objective(objective)
            if band is not None:
                if registered:
                    state.solver.remove_constraint(band)
                model.del_component(band)
            state.finish_lp_phase()
            event['seconds'] = time.perf_counter()-started

    def record_candidate(self, candidate):
        owner = self.owner
        if (candidate is None or self.ordinary is None or self.stats['last_batch'] is None
                or owner.lshaped_diagnostics['neighborhood'].get('last_method') != 'rens'):
            return
        tolerance = owner.options.get('integrality_tolerance', 1e-5)
        outside = sum(candidate.values[i] < lo-tolerance or candidate.values[i] > hi+tolerance
                      for i, (lo, hi) in zip(owner._integer_indices, self.ordinary))
        # This is a proposal, not a recourse certificate; join candidate IDs to
        # RoundTrace evaluations when deciding whether it helped.
        event = dict(candidate_id=candidate.candidate_id, lp_version=self.key[0],
                     cut_revision=self.key[1], outside_ordinary_coordinates=outside)
        self.stats['outside_candidates'] += int(outside > 0)
        if self.events is not None:
            self.owner.lshaped_diagnostics.setdefault('multi_reference_candidates', []).append(event)
