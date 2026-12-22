###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Occasional local margin repair of a moving, certified reference."""

from collections import deque
import math
import time

import numpy as np
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from mpisppy import global_toc
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.interior import propose_reference
from mpisppy.utils.lshaped.protocol import MasterCandidate


class ReferenceRefresh:
    """Gap history and a bounded proposal/certification lifecycle on the master."""

    def __init__(self, owner, stabilization):
        self.owner, self.stabilization = owner, stabilization
        self.window = self.option('window')
        self.history = deque(maxlen=self.window + 1)
        self.latest = None
        self.phase = None
        self.active = False
        self.last_signature = None
        self.data = {}
        self.stats = dict(attempts=0, accepted=0, skipped_unchanged=0, rounds=0,
                          feasibility_cuts=0, optimality_cuts=0, status='waiting')
        owner.lshaped_diagnostics['reference_refresh'] = self.stats

    def option(self, suffix):
        key = 'stabilization_refresh_' + suffix
        return self.owner.options.get(key, DEFAULTS[key])

    def observe(self, candidate, result):
        sign = 1 if self.owner.is_minimizing else -1
        lower, upper = result.get('outer_bound'), result.get('inner_bound')
        self._bank_bounds(None if lower is None else sign*lower,
                          None if upper is None else sign*upper)
        if candidate.phase not in ('lp', 'mip') or candidate.source not in ('master', 'stabilized_master'):
            return
        if self.phase != candidate.phase:
            self.history.clear()
            self.phase = candidate.phase
        self.history.append(self.latest)

    def _bank_bounds(self, lower=None, upper=None):
        """Retain certified improvements despite independent message delivery."""
        old_lower, old_upper = self.latest or (None, None)
        self.latest = (
            old_lower if lower is None else lower if old_lower is None else max(old_lower, lower),
            old_upper if upper is None else upper if old_upper is None else min(old_upper, upper))

    def observe_incumbent(self, incumbent):
        """Bank a hub-certified reference without advancing the round window.

        Candidate costs and certified eta values already use internal
        minimization sense, unlike the public bounds in result messages.
        """
        if incumbent is not None:
            self._bank_bounds(upper=incumbent.master_cost + sum(incumbent.eta_values))

    def ready(self):
        if (not self.window or self.active or len(self.history) != self.window+1
                or not self.stabilization.enabled or not self.stabilization.has_reference):
            return False
        old_lower, old_upper = self.history[0]
        lower, upper = self.latest
        if lower is None or old_lower is None:
            return False
        absolute = self.owner.options.get('stabilization_progress_abs_tol', DEFAULTS['stabilization_progress_abs_tol'])
        if upper is not None:
            # Bank the first incumbent rather than immediately refreshing on
            # history collected while the certified gap was infinite.
            if old_upper is None:
                self.history.clear()
                self.history.append(self.latest)
                return False
            old_gap, gap = old_upper-old_lower, upper-lower
            if gap <= 0:
                return False
            improvement = old_gap-gap
            allowance = absolute+self.option('gap_fraction')*old_gap
        else:
            improvement = lower-old_lower
            relative = self.owner.options.get('stabilization_progress_rel_tol', DEFAULTS['stabilization_progress_rel_tol'])
            allowance = absolute+relative*max(1., abs(old_lower), abs(lower))
        self.stats.update(improvement=improvement, improvement_allowance=allowance)
        return improvement <= allowance

    def _signature(self, reference):
        etas = {id(v) for v in self.owner.descriptor.eta_variables.values()}
        variables = self.owner.validation_cache.variables
        # Eta estimates/optimality rows do not change feasibility geometry.
        rows = tuple(id(row) for row in self.owner.descriptor.model.component_data_objects(pyo.Constraint, active=True)
                     if not any(id(v) in etas for v in identify_variables(row.body)))
        return (tuple(float(x) for v, x in zip(variables, reference) if id(v) not in etas),
                tuple((v.lb, v.ub, v.fixed) for v in variables if id(v) not in etas), rows)

    def begin(self):
        if not self.ready():
            return False
        reference = self.stabilization.current_reference()
        signature = self._signature(reference)
        self.history.clear()
        if signature == self.last_signature:
            self.stats['skipped_unchanged'] += 1
            return False
        self.last_signature = signature
        self.data.update(descriptor=self.owner.descriptor, cache=self.owner.validation_cache)
        self.proximity = pyo.ComponentMap(zip(self.stabilization.variables, reference))
        self.xbar = tuple(reference[i] for i in self.stabilization._x_positions)
        self.active = True
        self.attempt_rounds = 0
        self.stats['attempts'] += 1
        self.stats['status'] = 'searching'
        global_toc('L-shaped reference refresh: weak gap/bound improvement; repairing reference margins', True)
        return True

    def finish(self, status, *, continuing=True):
        self.active = False
        self.history.clear()
        self.data.pop('proposed_snapshot', None)
        self.stats['status'] = status
        global_toc(f'L-shaped reference refresh: {status}; '
                   + ('returning to regular rounds' if continuing else 'stopping'), True)

    def propose(self, candidate_id):
        deadline = self.owner.options.get('_solve_deadline', math.inf)
        remaining = None if math.isinf(deadline) else max(0., deadline-time.monotonic())
        point, info = propose_reference(self.data, self.xbar, self.owner.options, remaining,
                                        proximity=self.proximity)
        self.stats['last_proposal'] = info
        if point is None:
            self.finish(info['status'])
            return None
        snapshot = self.data['proposed_snapshot']
        etas = {id(v) for v in self.owner.descriptor.eta_variables.values()}
        tolerance = self.owner.options.get('feasibility_tolerance', 1e-6)
        if all(abs(snapshot[v]-self.proximity[v]) <= tolerance
               for v in self.stabilization.variables if id(v) not in etas):
            self.finish('unchanged')
            return None
        for variable, value in snapshot.items():
            if not variable.fixed:
                variable.set_value(value, skip_validation=True)
        self.attempt_rounds += 1
        self.stats['rounds'] += 1
        return MasterCandidate(candidate_id, point,
            tuple(float(v.value) for v in self.owner.descriptor.eta_variables.values()),
            phase='reference_refresh', source='reference_refresh',
            master_cost=float(self.owner.descriptor.actual_cost()),
            incumbent_eligible=False, reference_eligible=True)

    def accept(self, candidate, cuts, statuses, *, continuing=True):
        """Return a complete certified replacement, leaving installation to the driver."""
        self.stats['feasibility_cuts'] += sum(not cut.eta_coefficients for cut in cuts)
        self.stats['optimality_cuts'] += sum(bool(cut.eta_coefficients) for cut in cuts)
        names = set(self.owner.context.scenario_names)-set(self.owner.context.embedded_scenarios)
        costs = {s['scenario_id']: s['objective'] for s in statuses}
        feasible = (len(statuses) == len(names) and set(costs) == names
                    and all(s['status'] == 'optimal' and s['objective'] is not None
                            and math.isfinite(s['objective']) for s in statuses))
        if feasible and candidate.reference_eligible:
            snapshot = self.data.pop('proposed_snapshot')
            for variable, value in zip(self.owner.descriptor.eta_variables.values(),
                                       self.owner.context.aggregate_recourse_costs(costs)):
                snapshot[variable] = value
            cache = self.owner.validation_cache
            original = tuple(v.value for v in cache.variables)
            try:
                for variable, value in snapshot.items():
                    if not variable.fixed:
                        variable.set_value(value, skip_validation=True)
                valid = cache.feasible(self.owner.options.get('feasibility_tolerance', 1e-6),
                                       check_integrality=False)
            finally:
                for variable, value in zip(cache.variables, original):
                    if not variable.fixed:
                        variable.set_value(value, skip_validation=True)
            if not valid:
                self.finish('infeasible_reference', continuing=continuing)
                return None
            self.last_signature = self._signature(np.array([snapshot[v] for v in self.stabilization.variables]))
            self.stats['accepted'] += 1
            self.finish('accepted', continuing=continuing)
            return snapshot
        if not continuing:
            self.finish('stopped', continuing=False)
        elif any(s['status'] == 'interrupted' for s in statuses):
            self.finish('interrupted')
        elif self.attempt_rounds >= self.option('max_rounds'):
            self.finish('round_limit')
        elif not any(not cut.eta_coefficients for cut in cuts):
            self.finish('no_progress')
        return None
