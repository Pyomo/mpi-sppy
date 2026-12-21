###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Numeric recovery guard for weak stabilized separation near convergence."""

from collections import deque
import math

from mpisppy.utils.lshaped.defaults import DEFAULTS


class StabilizationProgress:
    """Pair main-round bounds with recourse error at their exact raw points.

    Evaluation replies can overlap the next master solve. Only candidate
    snapshots and their replies enter this state, never the loaded model or
    a newer published bound. Warm-up and heuristic points do not enter it.
    """

    def __init__(self, owner):
        self.options = owner.options
        self.context = owner.context
        self.sign = 1 if self.context.is_minimizing else -1
        self.window = self.option('window')
        self.bounds = deque(maxlen=self.window + 1)
        self.phase = None
        self.pending = None
        self.active = False
        self.recovery_bound = None
        self.had_stabilized = False
        self.stats = dict(active=False, recoveries=0, bound_improvement=None,
                          raw_candidate_id=None, raw_error=None, raw_relative_error=None)

    def option(self, suffix):
        key = 'stabilization_progress_' + suffix
        return self.options.get(key, DEFAULTS[key])

    def _improved(self, previous, current):
        return current - previous > (self.option('abs_tol')
            + self.option('rel_tol') * max(1., abs(previous), abs(current)))

    def _finish(self):
        self.active = False
        self.had_stabilized = False
        self.stats['active'] = False
        # Require a fresh full window before another recovery.
        if self.bounds:
            latest = self.bounds[-1]
            self.bounds.clear()
            self.bounds.append(latest)

    def _raw_error(self, candidate, statuses):
        groups = self.context.eta_groups
        names = {s for _, members in groups for s in members}
        by_name = {s['scenario_id']: s for s in statuses}
        if (not candidate.reference_eligible or candidate.master_cost is None
                or len(statuses) != len(names) or set(by_name) != names
                or len(candidate.eta_values) != len(groups)
                or any(s['status'] != 'optimal' or s['objective'] is None for s in statuses)):
            return None
        # Sum within a shared-eta group before taking positive parts. Error in
        # one group must not cancel an overestimate in another group.
        error = sum(max(0., sum(by_name[s]['objective'] for s in members) - eta)
                    for (_, members), eta in zip(groups, candidate.eta_values))
        evaluated = candidate.master_cost + sum(s['objective'] for s in statuses)
        estimated = candidate.master_cost + sum(candidate.eta_values)
        if not all(math.isfinite(v) for v in (error, evaluated, estimated)):
            return None
        return error, max(1., abs(evaluated), abs(estimated))

    def reset(self):
        """Give a newly certified reference a fresh progress window."""
        self._finish()
        self.bounds.clear()
        self.pending = None
        self.phase = None

    def observe(self, candidate, statuses):
        """Return an entry/exit reason, or None; never request extra evaluations."""
        if not self.window:
            return None
        transition = None
        if candidate.phase in ('lp', 'mip') and candidate.source in ('master', 'stabilized_master'):
            if self.phase != candidate.phase:
                self.bounds.clear()
                self.pending = None
                self.had_stabilized = False
                if self.active:
                    self._finish()
                    transition = 'master phase changed'
                self.phase = candidate.phase
            self.pending = None
            bound = candidate.outer_bound
            if bound is None or not math.isfinite(bound):
                self.bounds.clear()
                return transition
            bound *= self.sign
            if self.bounds:
                bound = max(bound, self.bounds[-1])
            self.bounds.append(bound)
            self.stats['bound_improvement'] = bound - self.bounds[0]
            if self.active and self._improved(self.recovery_bound, bound):
                self._finish()
                transition = 'certified bound improved'
            if candidate.source == 'stabilized_master':
                self.had_stabilized = True
                if candidate.screening_values and candidate.screening_eta_values:
                    self.pending = (candidate.candidate_id, candidate.screening_values,
                                    candidate.screening_eta_values)
                return transition
            if candidate.screening_values or candidate.screening_eta_values:
                return transition
        elif candidate.phase == 'incumbent' and candidate.source == 'master_evaluation':
            pending, self.pending = self.pending, None
            if (pending is None or candidate.candidate_id <= pending[0]
                    or (candidate.values, candidate.eta_values) != pending[1:]):
                return None
        else:
            return None
        measured = self._raw_error(candidate, statuses)
        self.stats.update(raw_candidate_id=candidate.candidate_id,
                          raw_error=None if measured is None else measured[0],
                          raw_relative_error=None if measured is None else measured[0]/measured[1])
        if measured is None:
            return transition
        error, scale = measured
        unresolved = error > self.option('recourse_abs_tol') + self.option('recourse_rel_tol')*scale
        if self.active and not unresolved:
            self._finish()
            return 'raw recourse error resolved'
        if (not self.active and self.had_stabilized and unresolved and len(self.bounds) == self.window + 1
                and not self._improved(self.bounds[0], self.bounds[-1])):
            self.active = True
            self.recovery_bound = self.bounds[-1]
            self.stats['active'] = True
            self.stats['recoveries'] += 1
            return 'weak bound progress with unresolved raw recourse error'
        return transition
