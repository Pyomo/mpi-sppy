###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Synchronous separation with feasible startup and incumbent anchors."""

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from mpisppy import global_toc
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.stabilization_progress import StabilizationProgress

STABILIZED_SOURCE = 'stabilized_master'


@dataclass(frozen=True)
class AverageReference:
    count: int
    values: tuple
    eta_values: tuple
    startup_seen: bool = False
    iteration: int = 0
    weight: float = None

    def __post_init__(self):
        if self.weight is None:
            object.__setattr__(self, 'weight', float(self.count))


class FeasiblePointAverage:
    """Distinct policies, stored as weighted running means and small hashes.

    Callers certify original relaxed-master and all-scenario feasibility first.
    Eta coordinates contain evaluated, probability-weighted recourse costs.
    Convexity makes their average an epigraph upper estimate at the mean x;
    it is never an integer incumbent or a lower bound.
    """

    def __init__(self, startup_values=None, half_life=None):
        self.count = 0
        self.half_life = half_life
        self.iteration = 0
        self.weight = 0.
        self.values = self.etas = None
        self.seen = set()
        self.startup_key = None if startup_values is None else self.key(startup_values)
        self.startup_seen = False
        self.stats = dict(points=0, duplicates=0, sources={}, half_life=half_life,
                          iteration=0, weight=0.)

    def decay(self, elapsed):
        return 1. if self.half_life is None else 2. ** (-elapsed/self.half_life)

    def advance(self, iteration):
        """Age mass by main rounds only; the normalized point does not move."""
        if isinstance(iteration, bool) or not isinstance(iteration, (int, np.integer)) or iteration < self.iteration:
            raise ValueError('Feasible-average iteration must be a nondecreasing integer')
        self.weight *= self.decay(iteration-self.iteration)
        self.iteration = int(iteration)
        self.stats.update(iteration=self.iteration, weight=self.weight)

    @staticmethod
    def key(values):
        values = np.array(values, dtype='d')
        values[values == 0.] = 0.  # +0/-0 describe the same policy.
        return hashlib.sha256(values.tobytes()).digest()

    def add(self, values, etas, source, *, policy=None, iteration=None):
        if iteration is not None:
            self.advance(iteration)
        key = self.key(values if policy is None else policy)
        if key in self.seen:
            self.stats['duplicates'] += 1
            return False
        values, etas = np.asarray(values, dtype='d'), np.asarray(etas, dtype='d')
        if not np.isfinite(values).all() or not np.isfinite(etas).all():
            raise RuntimeError('Nonfinite feasible-point average contribution')
        self.seen.add(key)
        self.startup_seen |= key == self.startup_key
        # A reappearance of startup xbar transfers its iteration-zero mass
        # from the master's seed into this summary; it is not a fresh sample.
        incoming = self.decay(self.iteration) if key == self.startup_key else 1.
        self.weight += incoming
        self.count += 1
        if self.count == 1:
            self.values, self.etas = values.copy(), etas.copy()
        elif self.weight:
            fraction = incoming/self.weight
            self.values += fraction*(values-self.values)
            self.etas += fraction*(etas-self.etas)
        self.stats['points'] = self.count
        self.stats['weight'] = self.weight
        sources = self.stats['sources']
        sources[source] = sources.get(source, 0) + 1
        return True

    def snapshot(self):
        return (AverageReference(self.count, tuple(self.values), tuple(self.etas), self.startup_seen,
                                 self.iteration, self.weight)
                if self.count else None)


def validate_stabilization_options(options, embedded=()):
    removed = {'stabilization_retention', 'stabilization_stall_limit',
               'stabilization_stall_abs_tol', 'stabilization_ipopt_mu_target',
               'stabilization_ipopt_start', 'stabilization_ipopt_options',
               'stabilization_center_strength'} & options.keys()
    if removed:
        raise ValueError('Removed inactive L-shaped options: ' + ', '.join(sorted(removed)))
    compatible = not embedded
    enabled = options.setdefault('synchronous_stabilization', compatible)
    if not isinstance(enabled, bool):
        raise ValueError('synchronous_stabilization must be boolean')
    if enabled and not compatible:
        raise ValueError('Synchronous stabilization requires a master without embedded scenarios')
    initial = options.setdefault('stabilization_initial_reference', DEFAULTS['stabilization_initial_reference'])
    if initial not in ('qp', 'xbar', 'none'):
        raise ValueError('stabilization_initial_reference must be qp, xbar, or none; Ipopt modes were replaced by qp')
    economic = options.setdefault('stabilization_initial_reference_economic_lp',
                                  DEFAULTS['stabilization_initial_reference_economic_lp'])
    if not isinstance(economic, bool):
        raise ValueError('stabilization_initial_reference_economic_lp must be boolean')
    if not enabled:
        # Disabled stabilization (also the default for embedded scenarios)
        # must not run the reference search just because the enabled default does.
        options['stabilization_initial_reference'] = 'none'
    limit = options.setdefault('stabilization_initial_reference_time_limit',
                               DEFAULTS['stabilization_initial_reference_time_limit'])
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float))
                              or not math.isfinite(limit) or limit < 0):
        raise ValueError('stabilization_initial_reference_time_limit must be finite and nonnegative, or None')
    distance = options.setdefault('stabilization_target_distance', DEFAULTS['stabilization_target_distance'])
    if (isinstance(distance, bool) or not isinstance(distance, (int, float))
            or not math.isfinite(distance) or distance < 0):
        raise ValueError('stabilization_target_distance must be finite and nonnegative')
    weight = options.setdefault('stabilization_initial_reference_weight', DEFAULTS['stabilization_initial_reference_weight'])
    if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('stabilization_initial_reference_weight must be between zero and one')
    reference = options.setdefault('stabilization_reference', DEFAULTS['stabilization_reference'])
    if reference not in ('incumbent', 'feasible_average'):
        raise ValueError('stabilization_reference must be incumbent or feasible_average')
    half_life = options.setdefault('stabilization_average_half_life', DEFAULTS['stabilization_average_half_life'])
    if half_life is not None:
        if (isinstance(half_life, bool) or not isinstance(half_life, (int, float))
                or not math.isfinite(half_life) or half_life <= 0):
            raise ValueError('stabilization_average_half_life must be finite and positive, or None')
        options['stabilization_average_half_life'] = float(half_life)
    adaptive = options.setdefault('stabilization_adaptive_alpha', DEFAULTS['stabilization_adaptive_alpha'])
    if not isinstance(adaptive, bool):
        raise ValueError('stabilization_adaptive_alpha must be boolean')
    window = options.setdefault('stabilization_progress_window', DEFAULTS['stabilization_progress_window'])
    if isinstance(window, bool) or not isinstance(window, int) or window < 0:
        raise ValueError('stabilization_progress_window must be a nonnegative integer')
    for suffix in ('abs_tol', 'rel_tol', 'recourse_abs_tol', 'recourse_rel_tol'):
        key = 'stabilization_progress_' + suffix
        value = options.setdefault(key, DEFAULTS[key])
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f'{key} must be finite and nonnegative')
    for key, minimum in (('stabilization_refresh_window', 0), ('stabilization_refresh_max_rounds', 1)):
        value = options.setdefault(key, DEFAULTS[key])
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f'{key} must be an integer at least {minimum}')
    key = 'stabilization_refresh_gap_fraction'
    value = options.setdefault(key, DEFAULTS[key])
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{key} must be between zero and one')
    alpha = options.get('stabilization_alpha', .2)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('stabilization_alpha must be strictly between zero and one')
    options['stabilization_alpha'] = float(alpha)


def stabilized_candidate(candidate):
    return candidate.source == STABILIZED_SOURCE and candidate.phase != 'incumbent'


class AdaptiveAlpha:
    """Small, bounded search across existing rounds; no additional oracle calls.

    Explore near the initial weight first. After trying the initial grid,
    refine around the best weight every fourth reply. Every third exploration
    probes the upper limit or refreshes the least recently tried weight.
    Elapsed seconds are diagnostic only. Scores are
    heuristic evidence across changing segments, never certificates.
    """

    def __init__(self, initial):
        upper = max(initial, min(.95, 4*initial))
        self.grid = sorted({min(upper, initial*factor) for factor in (.25, .5, 1., 2., 4.)})
        self.index = self.grid.index(initial)
        # Store weights, not indices: refinement inserts into the sorted grid.
        self.order = [self.grid[i] for i in sorted(range(len(self.grid)),
                            key=lambda i: (abs(i-self.index), i))]
        self.upper = max(.9999, initial)
        self.replies = 0
        self.explorations = 0
        self.direction = -1
        self.stats = [self._new_stats(a) for a in self.grid]

    @staticmethod
    def _new_stats(alpha):
        return dict(alpha=alpha, trials=0, reward=None, seconds=0.,
                    fresh_cuts=0, mean_exclusion=0., last_trial=0)

    def _select(self, alpha):
        if alpha not in self.grid:
            index = next((i for i, value in enumerate(self.grid) if value > alpha), len(self.grid))
            self.grid.insert(index, alpha)
            # Keep this list object: the owner's diagnostics reference it.
            self.stats.insert(index, self._new_stats(alpha))
        self.index = self.grid.index(alpha)

    def _refine(self, best, direction):
        alpha = self.grid[best]
        neighbor = best+direction
        if not 0 <= neighbor < len(self.grid):
            if direction < 0:
                # The initial grid already explores below the configured start.
                return self.grid[min(best+1, len(self.grid)-1)]
            # Expand toward one without ever sampling it. Doubling limits the
            # jump when the user starts with a very small alpha.
            return min(self.upper, alpha+min(alpha, (1-alpha)/2))
        other = self.grid[neighbor]
        # A broad probe may already have inserted the cap. Refine a large
        # relative change in distance to one even when alpha spacing is small,
        # whether the current winner is above or below the interval.
        lower, upper = sorted((alpha, other))
        geometric = lower+min(lower, (1-lower)/2)
        if upper-lower < .02 and geometric < upper:
            return geometric
        # Bound refinement work and avoid repeatedly subdividing almost
        # identical weights. Revisit the neighbor once spacing reaches .01.
        return (alpha+other)/2 if abs(alpha-other) >= .02 else other

    @property
    def alpha(self):
        return self.grid[self.index]

    def observe(self, reward, seconds, fresh, exclusion, failure=None):
        row = self.stats[self.index]
        row['trials'] += 1
        row['seconds'] += seconds
        row['fresh_cuts'] += fresh
        row['mean_exclusion'] += (exclusion-row['mean_exclusion'])/row['trials']
        row['reward'] = reward if row['reward'] is None else .5*(row['reward']+reward)
        self.replies += 1
        row['last_trial'] = self.replies
        if failure is not None:
            if failure == 'infeasible':
                self.index = max(0, self.index-1)
            elif self.index+1 < len(self.grid):
                self._select(min(self.grid[self.index+1],
                                 self.alpha+min(self.alpha, (1-self.alpha)/2)))
            else:
                self._select(self._refine(self.index, 1))
            return
        untried = next((a for a in self.order if not self.stats[self.grid.index(a)]['trials']), None)
        if untried is not None:
            self._select(untried)
            return
        best = max(range(len(self.grid)), key=lambda i: self.stats[i]['reward'])
        self.index = best
        if self.replies % 4 == 0 and len(self.grid) > 1:
            self.explorations += 1
            if self.explorations % 3 == 0:
                # A noisy, changing reward need not be unimodal. Probe the far
                # end once, then refresh old evidence throughout the grid.
                if self.upper not in self.grid:
                    self._select(self.upper)
                else:
                    self.index = min(range(len(self.grid)),
                                     key=lambda i: self.stats[i]['last_trial'])
            else:
                self._select(self._refine(best, self.direction))
                self.direction *= -1


class SynchronousStabilizer:
    """Interpolate complete master snapshots toward a certified incumbent.

    Startup can supply a certified fixed interior reference. No per-round
    model discovery is needed.
    An external incumbent carries x/eta only: explicit master auxiliaries must
    come from a locally certified snapshot, never the unrelated current point.
    """

    def __init__(self, owner):
        self.owner = owner
        cache = owner.validation_cache
        self.variables = cache.variables
        self.reference = None
        self._retained_startup_reference = None
        self.anchor_objective = None
        self.raw_round_due = False
        self.progress = StabilizationProgress(owner)
        self.enabled = (owner.options.get('synchronous_stabilization', False) and cache.affine)
        self.adaptation = (AdaptiveAlpha(owner.options.get('stabilization_alpha', .2))
                           if self.enabled and owner.options.get('stabilization_adaptive_alpha', DEFAULTS['stabilization_adaptive_alpha']) else None)
        self._x_positions = tuple(cache._first_stage_positions.values())
        self._eta_positions = tuple(cache._eta_positions.values())
        self._distance_positions = {
            'x': np.asarray(self._x_positions, dtype=int),
            'eta': np.asarray(self._eta_positions, dtype=int),
        }
        self._cut_group_count = len(owner.context.aggregation_groups) or len(self._eta_positions)
        known = set(self._x_positions) | set(self._eta_positions)
        self._other_positions = tuple(i for i in range(len(self.variables)) if i not in known)
        self.average_mode = owner.options.get('stabilization_reference', DEFAULTS['stabilization_reference']) == 'feasible_average'
        self._local_average_only = any(not self.variables[i].fixed for i in self._other_positions)
        self._average = (FeasiblePointAverage(half_life=owner.options.get(
                            'stabilization_average_half_life', DEFAULTS['stabilization_average_half_life']))
                         if self.average_mode else None)
        self._average_count = 0
        self._average_startup = None
        eta_positions = set(self._eta_positions)
        self._policy_positions = np.asarray([i for i in range(len(self.variables))
                                            if i not in eta_positions], dtype=int)
        self.stats = dict(enabled=self.enabled, strategy='incumbent',
                          alpha=owner.options.get('stabilization_alpha', .2),
                          separation_rounds=0, anchor_updates=0, anchor_candidate_id=None,
                          recovery_rounds=0, infeasible_trials=0, no_cut_trials=0,
                          incomplete_anchors=0, reference_initialization='awaiting_incumbent')
        self.stats.update(anchor_kind=None, startup_anchor_status='unavailable')
        self.stats['trial_geometry'] = []
        self.stats['progress'] = self.progress.stats
        if self.average_mode:
            self.stats.update(strategy='feasible_average', average_points=0,
                average_half_life=self._average.half_life,
                reference_initialization='awaiting_feasible_point',
                average_scope='local_complete_snapshots' if self._local_average_only else 'all_evaluations')
        if self.adaptation is not None:
            self.stats['adaptive_alpha'] = self.adaptation.stats
        owner.lshaped_diagnostics = getattr(owner, 'lshaped_diagnostics', {})
        owner.lshaped_diagnostics['synchronous_stabilization'] = self.stats

    def initialize(self):
        """Use certified startup recourse only if the complete relaxed master fits.

        This is a relaxation anchor, never an incumbent, bound, or cutoff.
        Original master feasibility is checked once through cached handles.
        No solver call, model discovery, or auxiliary reconstruction is needed.
        """
        anchor = getattr(self.owner, 'startup_anchor', None)
        if not self.enabled or anchor is None:
            return
        if self.average_mode and self.owner.descriptor.validate_candidate is not None:
            # No extra callback invocation/auxiliary solve just to seed a mean.
            # Await an evaluated point approved by the ordinary candidate path.
            self.stats['startup_anchor_status'] = 'custom_validation_required'
            return
        values, etas = anchor
        if etas is None:
            self.stats['startup_anchor_status'] = 'infeasible_recourse'
            return
        interior = getattr(self.owner, 'startup_reference_data', None)
        snapshot = interior.get('snapshot') if interior else None
        if snapshot is None and any(not self.variables[i].fixed for i in self._other_positions):
            self.stats['startup_anchor_status'] = 'incomplete_auxiliaries'
            return
        point = np.empty(len(self.variables), dtype='d')
        point[list(self._x_positions)] = values
        point[list(self._eta_positions)] = etas
        for i in self._other_positions:
            point[i] = snapshot[self.variables[i]] if snapshot is not None else self.variables[i].value
        if not np.isfinite(point).all():
            raise RuntimeError('Nonfinite startup stabilization anchor')
        tolerance = self.owner.options.get('feasibility_tolerance', 1e-6)
        if any(v.fixed and abs(v.value-value) > tolerance
               for v, value in zip(self.variables, point)):
            self.stats['startup_anchor_status'] = 'infeasible_master'
            return
        original = tuple(v.value for v in self.variables)
        try:
            for variable, value in zip(self.variables, point):
                if not variable.fixed:
                    variable.set_value(float(value), skip_validation=True)
            # The reference belongs to the continuous relaxation even when
            # LP warm-starting is skipped. Do not change model/solver domains;
            # incumbent eligibility still checks all original integer variables.
            if not self.owner.validation_cache.feasible(tolerance, check_integrality=False):
                self.stats['startup_anchor_status'] = 'infeasible_master'
                return
            self.reference = np.asarray([v.value for v in self.variables], dtype='d')
        finally:
            for variable, value in zip(self.variables, original):
                if not variable.fixed:
                    variable.set_value(value, skip_validation=True)
        # anchor_objective tracks certified incumbents only: the first one
        # replaces xbar even when its cost exceeds the fractional anchor's.
        self.stats.update(anchor_kind='relaxation', startup_anchor_status='accepted',
                          reference_initialization='startup_xbar', anchor_updates=1)
        if snapshot is not None:
            self.stats['reference_initialization'] = 'startup_' + self.owner.options.get(
                'stabilization_initial_reference', 'qp')
        weight = self.owner.options.get('stabilization_initial_reference_weight',
                                        DEFAULTS['stabilization_initial_reference_weight'])
        if snapshot is None and self.owner.options.get('stabilization_initial_reference', 'xbar') != 'xbar':
            # A rejected interior proposal must not silently freeze ordinary
            # xbar. Keep the existing moving-reference fallback in that case.
            weight = 0.
            self.stats['startup_reference_fallback'] = 'moving_xbar'
        if weight:
            # Retain only a fully certified startup policy/eta snapshot. A
            # fixed contribution supplements, rather than slows, the ordinary
            # moving average and adds no new solves or model traversal.
            self._retained_startup_reference = self.reference.copy()
            self.stats['initial_reference_weight'] = weight
        if self.average_mode:
            self._average_startup = self.reference.copy()
            self._average.add(self.reference, (), 'startup_xbar', policy=values)
            self.stats['average_points'] = 1

    def _better_anchor(self, objective):
        return (self.anchor_objective is None or objective < self.anchor_objective
                or (objective == self.anchor_objective and self.reference is None))

    def _set_anchor(self, candidate_id, objective, values):
        if not self._better_anchor(objective):
            return
        if not math.isfinite(objective) or (values is not None and not np.isfinite(values).all()):
            raise RuntimeError('Nonfinite certified stabilization anchor')
        self.anchor_objective = objective
        self.reference = values
        self.stats['anchor_kind'] = 'incumbent' if values is not None else None
        self.stats['anchor_candidate_id'] = int(candidate_id)
        if values is None:
            self.stats['incomplete_anchors'] += 1
        else:
            self.stats['anchor_updates'] += 1
            self.stats['reference_initialization'] = 'certified_incumbent'

    def accept_reference(self, incumbent):
        """Accept a hub-certified x/eta message without changing loaded primals."""
        if (not self.enabled or self.average_mode or incumbent is None
                or incumbent.candidate_id == self.stats['anchor_candidate_id']):
            return
        objective = incumbent.master_cost + sum(incumbent.eta_values)
        if not self._better_anchor(objective):
            return
        # Fixed auxiliary values are safe; unfixed ones need a local snapshot.
        if any(not self.variables[i].fixed for i in self._other_positions):
            self._set_anchor(incumbent.candidate_id, objective, None)
            return
        values = np.empty(len(self.variables), dtype='d')
        values[list(self._x_positions)] = incumbent.values
        values[list(self._eta_positions)] = incumbent.eta_values
        for i in self._other_positions:
            values[i] = self.variables[i].value
        self._set_anchor(incumbent.candidate_id, objective, values)

    def accept_local(self, candidate, result):
        """Called after retain_incumbent loads true eta values into its snapshot."""
        if not self.enabled or self.average_mode or result['incumbent_id'] != candidate.candidate_id:
            return
        objective = candidate.master_cost + sum(self.variables[i].value for i in self._eta_positions)
        if self._better_anchor(objective):
            self._set_anchor(candidate.candidate_id, objective,
                             np.asarray([v.value for v in self.variables], dtype='d'))

    def accept_average(self, average):
        """Use the hub's complete running mean; coalesced messages lose no samples."""
        if (not self.enabled or not self.average_mode or self._local_average_only
                or average is None or average.count <= self._average_count):
            return
        values = np.empty(len(self.variables), dtype='d')
        values[list(self._x_positions)] = average.values
        values[list(self._eta_positions)] = average.eta_values
        for i in self._other_positions:
            values[i] = self.variables[i].value
        count = average.count
        weight = average.weight
        if self._average_startup is not None and not average.startup_seen:
            # Preserve the validated seed, but never double-weight a policy
            # subsequently included in the hub's distinct-policy average.
            seed_weight = self._average.decay(average.iteration)
            weight += seed_weight
            if weight:
                values += (seed_weight/weight)*(self._average_startup-values)
            count += 1
        self._average_count = average.count
        self.reference = values
        self.stats.update(anchor_kind='feasible_average', average_points=count,
                          average_iteration=average.iteration, average_weight=weight,
                          reference_initialization='feasible_average')
        self.stats['anchor_updates'] += 1

    def accept_evaluation(self, candidate, statuses, *, iteration=0):
        """Explicit master auxiliaries require complete local snapshots.

        Never attach another rank's x to unrelated auxiliary values. Locally
        solved points already passed original-row validation, and stabilized
        points are convex combinations of such complete affine snapshots.
        """
        if self.average_mode and self._local_average_only:
            self._average.advance(iteration)
        if (not self.enabled or not self.average_mode or not self._local_average_only
                or not candidate.reference_eligible
                or not statuses or any(s['status'] != 'optimal' for s in statuses)):
            return
        values = np.asarray([v.value for v in self.variables], dtype='d')
        costs = {s['scenario_id']: s['objective'] for s in statuses}
        values[list(self._eta_positions)] = self.owner.context.aggregate_recourse_costs(costs)
        if self._average.add(values, (), candidate.source, policy=candidate.values):
            self.reference = self._average.values.copy()
            self.stats.update(anchor_kind='feasible_average', average_points=self._average.count,
                              average_iteration=self._average.iteration, average_weight=self._average.weight,
                              reference_initialization='feasible_average')
            self.stats['anchor_updates'] += 1

    def observe_progress(self, candidate, statuses):
        if not self.enabled:
            return
        transition = self.progress.observe(candidate, statuses)
        if transition is not None:
            action = 'using raw master separation' if self.progress.active else 'ending progress recovery'
            detail = ''
            if self.progress.active:
                stats = self.progress.stats
                detail = (f'; bound improvement={stats["bound_improvement"]:.6g}'
                          f'; raw evaluation {stats["raw_candidate_id"]} recourse error={stats["raw_error"]:.6g}'
                          f' (relative={stats["raw_relative_error"]:.6g})')
            global_toc(f'L-shaped stabilization: {action}; {transition}{detail}', True)

    def feedback(self, cuts, statuses, *, separation=None, elapsed=None):
        if any(s['status'] != 'optimal' for s in statuses):
            self.stats['infeasible_trials'] += 1
            self.raw_round_due = True
        elif not cuts:
            self.stats['no_cut_trials'] += 1
            self.raw_round_due = True
        if self.adaptation is None or separation is None:
            return
        master_violation, trial_violation, fresh = separation
        if (elapsed is None or elapsed < 0 or not all(math.isfinite(v)
                for v in (*separation, elapsed)) or master_violation < 0
                or fresh != int(fresh) or not 0 <= fresh <= self._cut_group_count):
            raise RuntimeError('Invalid adaptive-alpha feedback')
        # The fresh primary rows are summed in their probability-weighted eta
        # convention. Interpolation recovers their aggregate anchor violation
        # from two owner-computed scalars, avoiding a master-side coefficient walk.
        alpha = self.adaptation.alpha
        residual = trial_violation-alpha*master_violation
        tol = self.owner.options.get('feasibility_tolerance', 1e-6)
        scale = max(1., abs(master_violation), abs(trial_violation))*max(1, fresh)
        # Check before dividing: near alpha=1, scalar cancellation must not
        # amplify a few ulps into a false feasible-anchor violation.
        roundoff = 8*np.finfo(float).eps*scale
        if residual > (1-alpha)*tol*scale + roundoff:
            raise RuntimeError('Adaptive-alpha primary cuts violate their feasible trial anchor')
        anchored = residual/(1-alpha)
        exclusion = (master_violation/(master_violation-min(0., anchored))
                     if master_violation > 0 else 0.)
        failure = ('infeasible' if any(s['status'] == 'infeasible' for s in statuses)
                   else 'no_fresh_cut' if not fresh else None)
        # Each observation is one distributed separation round. Do not charge
        # setup, communication, or scheduling delays to the alpha being tried.
        reward = (exclusion * fresh/max(1, self._cut_group_count)
                  if failure is None else 0.)
        self.adaptation.observe(reward, elapsed, int(fresh), exclusion, failure)
        self.stats['next_alpha'] = self.adaptation.alpha

    @property
    def raw_separation_due(self):
        return self.raw_round_due or self.progress.active

    @property
    def has_reference(self):
        return self.reference is not None or self._retained_startup_reference is not None

    def current_reference(self):
        """Return the effective, complete reference without changing the model."""
        reference = self.reference
        if self._retained_startup_reference is not None:
            weight = self.owner.options.get('stabilization_initial_reference_weight',
                                            DEFAULTS['stabilization_initial_reference_weight'])
            reference = (self._retained_startup_reference if reference is None or weight == 1.
                         else (1-weight)*reference + weight*self._retained_startup_reference)
        return None if reference is None else reference.copy()

    def install_refreshed_reference(self, snapshot, *, average_count=0):
        """Install a recourse-certified complete snapshot, never an incumbent.

        The reply carries the hub's sample count at certification. Average
        messages travel independently and can arrive later; only an average
        containing a subsequent distinct certified policy may replace this
        pushed point. Preserve a higher count if a newer mean already arrived.
        """
        self._average_count = max(self._average_count, average_count)
        self.reference = np.asarray([snapshot[v] for v in self.variables], dtype='d')
        if self._retained_startup_reference is not None:
            self._retained_startup_reference = self.reference.copy()
        self.raw_round_due = False
        self.progress.reset()
        self.stats.update(anchor_kind='refreshed', reference_initialization='reference_refresh')
        self.stats['anchor_updates'] += 1

    def apply(self, outcome):
        """Separate in LP and MIP mode; fall back without an anchor or on recovery.

        Convex combinations may be fractional in MIP mode. Continuous recourse
        still gives valid cuts; the driver separately evaluates the raw master
        point and checks original integrality before certifying any incumbent.
        """
        if not self.enabled or outcome.termination != 'optimal':
            return False
        if self.raw_separation_due:
            self.raw_round_due = False
            self.stats['recovery_rounds'] += 1
            return False
        if not self.has_reference:
            return False
        reference = self.current_reference()
        values = np.asarray([v.value for v in self.variables], dtype='d')
        # Changing only eta would evaluate exactly the same policy twice.
        if np.array_equal(values[self._policy_positions], reference[self._policy_positions]):
            return False
        alpha = self.adaptation.alpha if self.adaptation is not None else self.stats['alpha']
        self.stats['alpha'] = alpha
        raw_values = values.copy()
        values *= alpha
        values += (1-alpha)*reference
        geometry = dict(round=self.stats['separation_rounds']+1, alpha=alpha)
        for name, positions in self._distance_positions.items():
            raw, ref = raw_values[positions], reference[positions]
            # Use the same dimensionless scale for both distances. Separate
            # x and eta so thousands of nonants cannot drown out a few etas.
            scale = np.maximum(1., np.maximum(np.abs(raw), np.abs(ref)))
            for label, point in (('reference', ref), ('trial', values[positions])):
                delta = point/scale - raw/scale
                geometry[f'{label}_master_{name}_distance'] = (
                    float(np.linalg.norm(delta)/math.sqrt(len(delta))) if len(delta) else 0.)
        self.stats['trial_geometry'].append(geometry)
        for variable, value in zip(self.variables, values):
            if not variable.fixed:
                variable.set_value(float(value), skip_validation=True)
        self.stats['separation_rounds'] += 1
        return True
