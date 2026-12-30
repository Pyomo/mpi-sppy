###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""A secondary master, sharing the cut hub's recourse evaluators."""

import hashlib
import math
import time
from dataclasses import replace

import numpy as np
from pyomo.common.errors import ApplicationError

from mpisppy.opt.lshaped_driver import (
    _control_idle,
    _finish_master,
    _master_candidate,
    _pause,
    solve_master,
    tighten_mip_gap,
)
from mpisppy.opt.lshaped_models import LShapedMasterBase
from mpisppy.utils.lshaped.defaults import (
    DEFAULTS,
    neighborhood_master_count,
    resolve_heuristic_mipgap_ratio,
    validate_rens_widening_options,
)
from mpisppy.utils.lshaped.neighborhood import neighborhood_signature, rens_bounds
from mpisppy.utils.lshaped.protocol import LShapedProtocolError


class LShapedNeighborhoodModel(LShapedMasterBase):
    """Rotating neighborhoods, or RENS/RINS using cached relaxation references.

    This class deliberately has no global-bound publication method. All model,
    persistent solver, cut update, and certified-incumbent methods are shared.
    """

    def initialize_master(self):
        validate_rens_widening_options(self.options)
        self.options['heuristic_mipgap_ratio'] = resolve_heuristic_mipgap_ratio(self.options)
        descriptor = super().initialize_master()
        self._policy = tuple(descriptor.first_stage_variables.values())
        self._integer_indices = tuple(i for i, v in enumerate(self._policy)
                                      if v.is_integer() and not v.fixed)
        self._original_bounds = tuple((v, v.lb, v.ub) for v in self._policy)
        self._integer_original_bounds = tuple(self._original_bounds[i][1:]
                                              for i in self._integer_indices)
        self._rotation = 0
        self.reset_neighborhood()
        self._free_indices = set()
        self._seen_policies = set()
        self._main_mip_mode = False
        self._lp_reference = None
        self._lp_reference_kind = None
        self._lp_reference_id = None
        self._main_rens_signature = None
        self._cut_revision = 0
        self._refresh_reference_id = None
        self._refresh_main_mip_mode = None
        self._last_neighborhood_candidate = None
        self._infeasible_neighborhoods = set()
        self._lp_version = 0
        self._bootstrap_lp_id = None
        self._rens_version = self._rins_version = None
        self._lp_dirty = True
        self._feedback_rounds = 0
        self._rens_widening = None
        if self.options.get('neighborhood_rens_widening', False):
            from mpisppy.utils.lshaped.rens_widening import RENSWidening
            self._rens_widening = RENSWidening(self,
                self.options.get('neighborhood_rens_band_rel', DEFAULTS['neighborhood_rens_band_rel']),
                self.options.get('neighborhood_rens_band_abs', DEFAULTS['neighborhood_rens_band_abs']),
                self.options.get('neighborhood_rens_tilt', DEFAULTS['neighborhood_rens_tilt']),
                self.options.get('neighborhood_rens_group_policy', DEFAULTS['neighborhood_rens_group_policy']))
        self.lshaped_diagnostics['neighborhood'] = dict(
            solves=0, candidates=0, duplicates=0, rejected_solves=0)
        self.lshaped_diagnostics['neighborhood'].update(
            lp_refreshes=0, lp_refresh_seconds=0., main_lp_references=0,
            lp_same_neighborhood_references=0,
            rins_cached_lp_searches=0,
            rens_searches=0, rins_searches=0, integer_coordinates=len(self._integer_indices),
            lp_rens_searches=0, lp_rins_searches=0, mip_rens_searches=0, mip_rins_searches=0)
        self.lshaped_diagnostics['neighborhood'].update(
            pool_refreshes=0, pool_refresh_restarts=0, pool_refresh_empty=0,
            lp_restart_policy=self.options.get('neighborhood_lp_restart', DEFAULTS['neighborhood_lp_restart']))
        return descriptor

    @property
    def uses_relaxation_search(self):
        return self.options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy']) != 'rotation'

    def main_mip_started(self):
        if not self._main_mip_mode:
            self._main_mip_mode = True
            self.reset_neighborhood()

    def apply_cut_update(self, cuts, retired=()):
        cuts, retired = tuple(cuts), tuple(retired)
        installed = self.prepare_solver().installed_cut_ids
        changed = (any(c.cut_id not in installed for c in cuts)
                   or any(key in installed for key in retired))
        super().apply_cut_update(cuts, retired)
        if changed:
            self._lp_dirty = True
            self._cut_revision += 1
            if self.neighborhood_exhausted:
                self.reset_neighborhood()
            if retired:
                self._infeasible_neighborhoods.clear()
        return changed

    def pool_refresh_candidate(self, point, candidate_id):
        """At most one pool-only request per new main point, after exhaustion."""
        if (not self.uses_relaxation_search or not self._integer_indices
                or point is None or point.candidate_id == self._refresh_reference_id):
            return None
        self._refresh_reference_id = point.candidate_id
        self._refresh_main_mip_mode = self._main_mip_mode
        self.lshaped_diagnostics['neighborhood']['pool_refreshes'] += 1
        return replace(self._last_neighborhood_candidate or point,
            candidate_id=candidate_id, phase='cut_refresh', source='neighborhood',
            outer_bound=None, master_cost=None, incumbent_eligible=False,
            reference_eligible=False,
            generate_cuts=True, deliver_cuts=True,
            screening_values=(), screening_eta_values=())

    def finish_pool_refresh(self, changed):
        stats = self.lshaped_diagnostics['neighborhood']
        if changed:
            # Same integer domains, new recourse model: start a new sequence.
            # Keep attempt history and proven-infeasible restrictions; revision
            # bookkeeping admits previously exhausted, but still feasible work.
            self._rens_version = self._rins_version = None
            self._feedback_rounds = 0
            self.reset_neighborhood()
            stats['pool_refresh_restarts'] += 1
        else:
            # A phase notification can arrive while this reply is in flight.
            # Preserve its wakeup: MIP mode needs to bootstrap a secondary LP.
            if self._refresh_main_mip_mode is False and self._main_mip_mode:
                self.reset_neighborhood()
            else:
                self.neighborhood_exhausted = True
            stats['pool_refresh_empty'] += 1
        self._refresh_main_mip_mode = None

    def accept_reference(self, point, incumbent):
        """Return whether new reference information warrants a fresh work budget."""
        changed_incumbent = (incumbent is not None and incumbent.candidate_id !=
                             getattr(self, '_reference_incumbent_id', None))
        self.accept_incumbent_reference(incumbent)
        if (self.uses_relaxation_search and not self._main_mip_mode
                and point is not None and point.phase == 'lp'):
            changed = self._adopt_main_lp(point)
            changed_rins = False
            active = getattr(self, '_active_neighborhood_key', None)
            if not changed and incumbent is not None and active is not None and active[0] == 'rins':
                # Near-integral LP/incumbent values can change agreement at the
                # tolerance boundary even when RENS integer domains agree.
                _, signature = self._bounds_and_signature('rins', incumbent)
                changed_rins = ('rins', signature, incumbent.candidate_id) != active
            if changed_incumbent or changed_rins:
                self.reset_neighborhood()
            return changed or changed_incumbent or changed_rins
        self.reset_neighborhood()
        return True

    def _bounds_and_signature(self, method, incumbent):
        """Describe integer restrictions only; continuous LP movement is irrelevant."""
        tolerance = self.options.get('integrality_tolerance', 1e-5)
        if method == 'rens':
            bounds = rens_bounds((self._lp_reference[i] for i in self._integer_indices),
                                 self._integer_original_bounds, tolerance)
            return bounds, neighborhood_signature(bounds)
        bounds = []
        for i in self._integer_indices:
            value = self._lp_reference[i]
            bound = ((round(incumbent.values[i]),)*2
                     if abs(value-incumbent.values[i]) <= tolerance else None)
            if bound is not None:
                _, lower, upper = self._original_bounds[i]
                lo, hi = bound
                # Hash the effective integer domain, including original bounds.
                lo = max(lo, math.ceil(lower)) if lower is not None else lo
                hi = min(hi, math.floor(upper)) if upper is not None else hi
                bound = (lo, hi)
            bounds.append(bound)
        return tuple(bounds), neighborhood_signature(bounds)

    def _adopt_main_lp(self, point):
        if point.candidate_id == self._lp_reference_id and self._lp_reference_kind == 'main':
            return False
        was_main = self._lp_reference_kind == 'main'
        self._lp_reference = point.values
        self._lp_reference_id = point.candidate_id
        self._lp_reference_kind = 'main'
        _, signature = self._bounds_and_signature('rens', None)
        changed = not was_main or signature != self._main_rens_signature
        self._main_rens_signature = signature
        stats = self.lshaped_diagnostics['neighborhood']
        stats['main_lp_references'] += 1
        if not changed:
            stats['lp_same_neighborhood_references'] += 1
        restart = changed or self.options.get(
            'neighborhood_lp_restart', DEFAULTS['neighborhood_lp_restart']) == 'new_reference'
        if restart:
            self._lp_version += 1
            self._tried_neighborhoods.clear()
            self._feedback_rounds = 0
            self.reset_neighborhood()
        return restart

    def _solve_heuristic(self, kind):
        """Reject an unusable heuristic solve.

        A secondary solve supplies neither a global bound nor an infeasibility
        certificate. Its solver/solution failures only discard this attempt.
        Keep protocol errors and unexpected exception types fatal; callers' finally
        blocks restore temporary bounds/domains before taking the next work.
        """
        self._last_heuristic_infeasible = False
        try:
            outcome = solve_master(self)
        except LShapedProtocolError:
            raise
        except (RuntimeError, ApplicationError) as exc:
            reason = f'{type(exc).__name__}: {exc}'
        else:
            if outcome.has_primal and (kind != 'lp_refresh' or outcome.termination == 'optimal'):
                return outcome
            self._last_heuristic_infeasible = outcome.termination == 'infeasible'
            reason = f'{outcome.termination}: no usable heuristic solution'
        stats = self.lshaped_diagnostics['neighborhood']
        stats['rejected_solves'] += 1
        stats['last_rejected_solve'] = dict(kind=kind, reason=reason)
        return None

    def _refresh_lp(self, incumbent):
        """Relax the unrestricted secondary master in place; never publish a bound."""
        state = self.prepare_solver()
        stats = self.lshaped_diagnostics['neighborhood']
        started = time.monotonic()
        try:
            state.start_lp_phase()
            state.iteration += 1
            stats['lp_refreshes'] += 1
            outcome = self._solve_heuristic('lp_refresh')
            if outcome is None:
                self._lp_reference = self._lp_reference_kind = None
                self._lp_dirty = True
                self._restart_neighborhood = True
                self.neighborhood_exhausted = True
                return False
            self._lp_reference = tuple(float(v.value) for v in self._policy)
        finally:
            state.finish_lp_phase()
            stats['lp_refresh_seconds'] += time.monotonic()-started
        self._lp_reference_kind = 'secondary'
        self._lp_version += 1
        # Adopting this LP as a bootstrap reference can advance _lp_version.
        # Its identity changes only when we actually solve another LP.
        self._bootstrap_lp_id = -self._lp_version
        self._tried_neighborhoods.clear()
        self._lp_dirty = False
        self._feedback_rounds = 0
        self._restart_neighborhood = True
        return True

    def _search_bounds(self, method, incumbent):
        """Bounds for a new search, separately from reference-change detection."""
        bounds, signature = self._bounds_and_signature(method, incumbent)
        if method == 'rens' and self._rens_widening is not None:
            return self._rens_widening.search_bounds(bounds)
        return bounds, signature

    def _relaxation_bounds(self, point, incumbent, lp_mode):
        """Freeze one RENS/RINS neighborhood while its recourse model is refined."""
        stats = self.lshaped_diagnostics['neighborhood']
        strategy = self.options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy'])
        if lp_mode:
            if point is None:
                self.neighborhood_exhausted = True
                return None
            self._adopt_main_lp(point)
        else:
            due = self._feedback_rounds >= self.options.get('neighborhood_lp_refresh_interval', 5)
            follow_rens = (strategy == 'rens_then_rins' and incumbent is not None
                           and self._rens_version == self._lp_version
                           and self._rins_version != self._lp_version)
            if (self._lp_reference_kind != 'secondary'
                    or (self._lp_dirty and due and not follow_rens)):
                if not self._refresh_lp(incumbent):
                    return None
        if not self._restart_neighborhood:
            # Continuing recourse refinement consumes this model revision too;
            # a later empty/duplicate reply must not permit a redundant retry.
            self._tried_neighborhoods[self._active_neighborhood_key] = self._cut_revision
            return self._relaxation_neighborhood
        # A changed incumbent can release RINS fixings without a fresh LP.
        # The same restrictions are eligible again after installed cuts change
        # or the certified incumbent improves. Keep compact signatures/revisions,
        # not copies of x-sized bound vectors for every previous neighborhood.
        refreshed = False
        # At most RENS/RINS on the cached LP, then RENS/RINS after one refresh.
        for attempt in range(4):
            method = ('rens' if (lp_mode and strategy != 'rens_then_rins')
                      or strategy == 'rens' or incumbent is None
                      or (strategy == 'rens_then_rins' and self._rens_version != self._lp_version)
                      else 'rins')
            bounds, signature = self._search_bounds(method, incumbent)
            key = method, signature, incumbent.candidate_id if method == 'rins' else None
            infeasible = (method, signature) in self._infeasible_neighborhoods
            if infeasible:
                if method == 'rens' and strategy == 'rens_then_rins' and incumbent is not None:
                    self._rens_version = self._lp_version
                    continue
            if not infeasible and self._tried_neighborhoods.get(key) != self._cut_revision:
                break
            # A stale LP may define different restrictions after installing
            # cuts. Skip the known-infeasible MIP, not the dirty-LP fallback.
            if not lp_mode and self._lp_dirty and not refreshed:
                if not self._refresh_lp(incumbent):
                    return None
                refreshed = True
            else:
                self.neighborhood_exhausted = True
                return None
        else:
            self.neighborhood_exhausted = True
            return None
        if method == 'rins' and self._lp_reference_kind == 'secondary' and self._tried_neighborhoods:
            stats['rins_cached_lp_searches'] += 1
        self._tried_neighborhoods[key] = self._cut_revision
        self._active_neighborhood_key = key
        if method == 'rens':
            self._rens_version = self._lp_version
        else:
            self._rins_version = self._lp_version
        self._relaxation_neighborhood = tuple(bounds)
        stats[method+'_searches'] += 1
        stats[('lp_' if lp_mode else 'mip_')+method+'_searches'] += 1
        stats['last_method'] = method
        stats['fixed_integer_coordinates'] = sum(b is not None and b[0] == b[1] for b in bounds)
        return self._relaxation_neighborhood

    def reset_neighborhood(self):
        """New reference: reconsider neighborhoods using the updated information."""
        self._restart_neighborhood = True
        if not self.uses_relaxation_search or not hasattr(self, '_tried_neighborhoods'):
            self._tried_neighborhoods = {}
        self.neighborhood_exhausted = False

    def solve_neighborhood(self, point, incumbent, candidate_id):
        if self.neighborhood_exhausted or not self._integer_indices:
            self.neighborhood_exhausted = True
            return None
        if time.monotonic() >= self.options.get('_solve_deadline', math.inf):
            return None
        state = self.prepare_solver()
        # Apply controls before the bootstrap LP as well as later LP refreshes.
        state.current_solver_options['mipgap'] = self.options.get('neighborhood_mipgap', .05)
        limit = self.options.get('neighborhood_time_limit')
        if limit is not None:
            state.current_solver_options['time_limit'] = limit
        lp_mode = (point.phase == 'lp' if point is not None else
                   self.options.get('lp_max_iter', DEFAULTS['lp_max_iter']) != 0 and self.options.get('lp_time_limit') != 0)
        relaxation = self.uses_relaxation_search
        if relaxation and self._main_mip_mode:
            lp_mode = False
        if point is None and (lp_mode or (
                self.options.get('incumbent_evaluator', False) and not relaxation)):
            if not self.options.get('incumbent_evaluator', False):
                # An imported incumbent alone cannot define an LP RENS neighborhood.
                self.neighborhood_exhausted = True
                return None
            # Independent economic LP, never the centered warm-up solution.
            # This can seed RENS while the hub certifies its first reference.
            from types import SimpleNamespace
            if self._lp_reference is None or self._lp_dirty:
                if not self._refresh_lp(None):
                    return None
            point = SimpleNamespace(phase='lp', values=self._lp_reference,
                                    candidate_id=self._bootstrap_lp_id)
        use_incumbent = incumbent is not None and not lp_mode
        bounds = self._relaxation_bounds(point, incumbent, lp_mode) if relaxation else None
        if relaxation and bounds is None:
            return None
        tolerance = self.options.get('integrality_tolerance', 1e-5)
        free = set()
        if self._restart_neighborhood and not relaxation:
            # One RENS neighborhood, or a finite cycle of rotating free subsets.
            # Keep refining a subset while feedback supplies cuts; once spent,
            # do not resolve it repeatedly without a new reference.
            key = self._rotation if use_incumbent else None
            if key in self._tried_neighborhoods:
                self.neighborhood_exhausted = True
                return None
            self._tried_neighborhoods[key] = None
        if use_incumbent and not relaxation:
            if self._restart_neighborhood:
                size = len(self._integer_indices)
                count = max(1, math.ceil(size * self.options.get('neighborhood_free_fraction', .2)))
                self._free_indices = {self._integer_indices[(self._rotation+j) % size] for j in range(count)}
                self._rotation = (self._rotation + count) % size
            free = self._free_indices
        self._restart_neighborhood = False
        changed = []
        try:
            for position, i in enumerate(self._integer_indices):
                variable, lower, upper = self._original_bounds[i]
                if relaxation:
                    if bounds[position] is None:
                        continue
                    lo, hi = bounds[position]
                elif use_incumbent:
                    if i in free:
                        continue
                    lo = hi = round(incumbent.values[i])
                else:
                    value = point.values[i]
                    if abs(value-round(value)) <= tolerance:
                        lo = hi = round(value)
                    else:
                        lo, hi = math.floor(value), math.ceil(value)
                lo = max(lo, lower) if lower is not None else lo
                hi = min(hi, upper) if upper is not None else hi
                if lo > hi:
                    self._restart_neighborhood = True
                    return None
                changed.append((variable, lower, upper))
                variable.setlb(lo)
                variable.setub(hi)
                if state.persistent:
                    state.solver.update_var(variable)
            # The overall deadline stops new work; it does not interrupt an
            # in-flight MIP. Only an explicit per-solve limit caps that solve.
            if time.monotonic() >= self.options.get('_solve_deadline', math.inf):
                return None
            state.iteration += 1
            tighten_mip_gap(self, getattr(self, '_certified_result', None),
                ratio=self.options['heuristic_mipgap_ratio'],
                relative_cap=self.options.get('neighborhood_mipgap', .05),
                diagnostic_prefix='neighborhood')
            stats = self.lshaped_diagnostics['neighborhood']
            stats['solves'] += 1
            outcome = self._solve_heuristic('neighborhood')
            if outcome is None:
                if relaxation and self._last_heuristic_infeasible:
                    self._infeasible_neighborhoods.add(self._active_neighborhood_key[:2])
                self._restart_neighborhood = True
                return None
            source = stats['last_method'] if relaxation else 'local_search' if use_incumbent else 'rens'
            candidate = _master_candidate(self, candidate_id, outcome, None,
                phase='incumbent', source=source, deliver_cuts=True)
            if not candidate.incumbent_eligible:
                self._restart_neighborhood = True
                return None
            digest = hashlib.sha256(np.asarray((*candidate.values, candidate.master_cost), dtype='d').tobytes()).digest()
            self._last_neighborhood_candidate = candidate
            if digest in self._seen_policies:
                self._restart_neighborhood = True
                stats['duplicates'] += 1
                return None
            self._seen_policies.add(digest)
            stats['candidates'] += 1
            if self._rens_widening is not None:
                self._rens_widening.record_candidate(candidate)
            return candidate
        finally:
            for variable, lower, upper in changed:
                variable.setlb(lower)
                variable.setub(upper)
                if state.persistent:
                    state.solver.update_var(variable)


def neighborhood_driver(master):
    owner = master.opt
    owner.initialize_master()
    stride = 1 + max(1, neighborhood_master_count(owner.options))
    candidate_id = getattr(master, 'master_index', 1) - stride
    version = 0
    attempts = 0
    hub_drained = False
    budget = owner.options.get('neighborhood_max_evaluations')

    def controls():
        nonlocal hub_drained
        messages = master.take_controls()
        hub_drained |= any(c.get('kind') == 'hub_drained' for c in messages)
        for message in messages:
            if 'result' in message:
                owner._certified_result = message['result']
            if message.get('kind') == 'master_phase':
                if message.get('phase') != 'mip':
                    raise LShapedProtocolError('Invalid main-master phase notification')
                owner.main_mip_started()
        return [c for c in messages if c.get('kind') != 'master_phase']

    while True:
        master.progress()
        stop = next((c for c in controls() if c.get('kind') == 'stop'), None)
        if stop is not None:
            _finish_master(master, stop, hub_drained=hub_drained)
            return
        if master.reference_version != version:
            version = master.reference_version
            if owner.accept_reference(*master.reference):
                attempts = 0
        bootstrap = (owner.options.get('incumbent_evaluator', False) or
                     (owner.options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy']) != 'rotation'
                      and owner._main_mip_mode))
        if ((not bootstrap and (master.reference is None or all(point is None for point in master.reference)))
                or (budget is not None and attempts >= budget)
                or time.monotonic() >= owner.options.get('_solve_deadline', math.inf)):
            _pause()
            continue
        if owner.neighborhood_exhausted:
            candidate = (owner.pool_refresh_candidate(
                master.reference[0] if master.reference is not None else None, candidate_id+stride)
                if getattr(owner, 'uses_relaxation_search', False) else None)
            if candidate is None:
                _pause()
                continue
            candidate_id += stride
        else:
            attempts += 1
            candidate_id += stride
            candidate = owner.solve_neighborhood(
                *(master.reference or (None, None)), candidate_id)
        master.progress()
        stop = next((c for c in controls() if c.get('kind') == 'stop'), None)
        if stop is not None:
            _finish_master(master, stop, hub_drained=hub_drained)
            return
        if candidate is None:
            continue
        master.publish_candidate(candidate)
        evaluation = decision = None
        while evaluation is None or decision is None:
            if evaluation is None:
                evaluation = master.receive_evaluation()
            else:
                master.progress()
            for control in controls():
                if control.get('kind') in ('continue', 'stop'):
                    decision = control
                elif control.get('kind') != 'hub_drained':
                    raise LShapedProtocolError('Unexpected neighborhood coordinator control')
            if (decision is not None and decision['kind'] == 'stop' and evaluation is None
                    and (decision['result']['incumbent_id'] != candidate_id
                         or owner.options.get('_incumbent_evaluation_link') is not None)):
                _finish_master(master, decision, hub_drained=hub_drained)
                return
            if evaluation is None or decision is None:
                _pause()
        cuts, statuses = evaluation
        refresh = candidate.phase == 'cut_refresh'
        model_changed = owner.apply_cut_update(cuts, decision.get('retire_cut_ids', ()))
        if refresh:
            owner.finish_pool_refresh(model_changed)
        elif owner.uses_relaxation_search:
            owner._feedback_rounds += 1
            if (owner.options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy']) == 'rens_then_rins'
                    and owner.lshaped_diagnostics['neighborhood']['last_method'] == 'rens'
                    and decision['result']['incumbent_id'] is not None):
                # Give RENS one evaluated candidate on each refreshed LP, then
                # broaden to RINS using the best certified incumbent available.
                owner._restart_neighborhood = True
            elif decision['result']['incumbent_id'] == candidate_id:
                # An improving certified policy can define a new RINS search,
                # even when its agreement fixings happen to be unchanged.
                owner.reset_neighborhood()
        # Refine the same restricted master with its recourse feedback. Move
        # the free subset only when that search is exhausted or refreshed.
        if not model_changed:
            owner._restart_neighborhood = True
        if not refresh:
            owner.retain_incumbent(candidate, statuses, decision['result'])
        if 'cut_update_id' in decision:
            if decision['cut_update_id'] != candidate_id:
                raise LShapedProtocolError('Neighborhood cut update ID mismatch')
            master.send_control(dict(kind='cuts_applied', candidate_id=candidate_id))
            while not _control_idle(master):
                master.progress()
                _pause()
        if refresh:
            if decision['kind'] == 'stop':
                _finish_master(master, decision, hub_drained=hub_drained)
                return
            continue
        objective = candidate.master_cost + sum(s['objective'] for s in statuses) if all(
            s['objective'] is not None for s in statuses) else None
        owner.incumbent_evaluations.append(dict(source=candidate.source, candidate_id=candidate_id,
            status='accepted' if decision['result']['incumbent_id'] == candidate_id else 'not_improving',
            objective=objective if owner.is_minimizing or objective is None else -objective))
        if decision['kind'] == 'stop':
            _finish_master(master, decision, hub_drained=hub_drained)
            return
