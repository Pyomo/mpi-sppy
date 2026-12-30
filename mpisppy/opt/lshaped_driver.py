###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Synchronous certified L-shaped driver with temporary root LP warm-starting."""

import math
import time
from collections import Counter, deque
from dataclasses import dataclass, replace

import numpy as np
import pyomo.environ as pyo
from pyomo.core.base.componentuid import ComponentUID
from pyomo.repn.standard_repn import generate_standard_repn

from mpisppy import MPI, global_toc
from mpisppy.cylinders.lshaped_incumbent import LShapedIncumbentSpoke
from mpisppy.cylinders.spwindow import Field
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.admission import retain_anchor
from mpisppy.utils.lshaped.aging import CutAging
from mpisppy.utils.lshaped.defaults import (
    DEFAULTS,
    neighborhood_master_count,
    resolve_lp_recourse_rel_tol,
)
from mpisppy.utils.lshaped.incumbent import complete_policy, next_proposal
from mpisppy.utils.lshaped.interior import ReferenceWarmup
from mpisppy.utils.lshaped.protocol import (
    LShapedProtocolError,
    MasterCandidate,
    ScenarioCertificate,
    exact_id,
)
from mpisppy.utils.lshaped.reference_refresh import ReferenceRefresh
from mpisppy.utils.lshaped.stabilization import (
    STABILIZED_SOURCE,
    FeasiblePointAverage,
    SynchronousStabilizer,
    stabilized_candidate,
)
from mpisppy.utils.sputils import (
    bound_gaps,
    find_active_objective,
    not_good_enough_results,
)

NEIGHBORHOOD_SOURCES = ('neighborhood', 'rens', 'rins', 'local_search')
INCUMBENT_SOURCE_CHARS = {
    'master': '*', 'master_evaluation': '*', STABILIZED_SOURCE: 'A',
    'rens': 'E', 'rins': 'I', 'local_search': 'L', 'neighborhood': 'L',
}


@dataclass(frozen=True)
class MasterOutcome:
    termination: str
    outer_bound: float | None
    has_primal: bool
    point_feasible: bool = True


class MasterValidationCache:
    """Original-policy checks; discover Pyomo structure only during preparation.

    Added Benders rows are solver constraints, not additional original-policy
    feasibility conditions. They are not traversed/evaluated again for incumbent
    certification. The driver trusts the fresh solver solution record for its
    solved relaxation and checks original rows/domains against cached handles.
    """

    def __init__(self, descriptor):
        self.descriptor = descriptor
        model = descriptor.model
        self.variables = tuple(model.component_data_objects(pyo.Var))
        self.original_integer_variables = tuple(v for v in self.variables if v.is_integer())
        received = getattr(model, "_lshaped_received_cuts", None)
        self.rows = tuple(row for row in model.component_data_objects(pyo.Constraint, active=True)
                          if row.parent_component() is not received)
        self.snapshot_variables = tuple((str(ComponentUID(v)), v) for v in self.variables)
        self.by_cuid = dict(self.snapshot_variables)
        self.used = set()
        self.row_used = set()
        self.affine = True
        self.objective = find_active_objective(model)
        for index, expr in enumerate([row.body for row in self.rows] + [self.objective.expr]):
            repn = generate_standard_repn(expr)
            self.affine = self.affine and repn.is_linear()
            self.used.update(id(v) for v, coef in zip(repn.linear_vars, repn.linear_coefs) if coef != 0)
            self.used.update(id(v) for pair, coef in zip(repn.quadratic_vars, repn.quadratic_coefs)
                             if coef != 0 for v in pair)
            self.used.update(id(v) for v in repn.nonlinear_vars)
            if index == len(self.rows)-1:
                self.row_used = self.used.copy()
        self._original_used = self.used.copy()
        self._cut_used = {}
        self._position_ids = tuple(id(v) for v in self.variables)
        positions = {key: i for i, key in enumerate(self._position_ids)}
        self._first_stage_positions = {key: positions[id(var)]
                                       for key, var in descriptor.first_stage_variables.items()}
        self._eta_positions = {key: positions[id(var)] for key, var in descriptor.eta_variables.items()}
        self._cut_refcounts = np.zeros(len(self.variables), dtype=np.int64)
        self._cut_only = np.asarray([key not in self._original_used for key in self._position_ids])
        self._has_cut_only = bool(self._cut_only.any())

    def add_cut(self, cut):
        if cut.cut_id in self._cut_used:
            return
        # Original objective/constraint uses never disappear on cut retirement.
        # Usually no per-cut support bookkeeping is needed at all.
        if not self._has_cut_only:
            self._cut_used[cut.cut_id] = np.empty(0, dtype=np.intp)
            return
        def orphan_positions():
            for name, coef in zip(cut.variable_ids, cut.coefficients):
                position = self._first_stage_positions[name]
                if coef != 0 and self._cut_only[position]:
                    yield position
            for name, coef in cut.eta_coefficients:
                position = self._eta_positions[name]
                if coef != 0 and self._cut_only[position]:
                    yield position
        indices = np.unique(np.fromiter(orphan_positions(), dtype=np.intp))
        self._cut_used[cut.cut_id] = indices
        self._cut_refcounts[indices] += 1
        self.used.update(self._position_ids[i] for i in indices)

    def remove_cut(self, cut_id):
        """Update numeric use counts without walking any Pyomo expression."""
        indices = self._cut_used.pop(cut_id)
        self._cut_refcounts[indices] -= 1
        for i in indices[self._cut_refcounts[indices] == 0]:
            key = self._position_ids[i]
            if key not in self._original_used:
                self.used.discard(key)

    def clear_unfixed_values(self):
        for variable in self.variables:
            if not variable.fixed:
                variable.set_value(None)

    def complete_unused_variables(self, used=None):
        used = self.used if used is None else used
        for variable in self.variables:
            if variable.value is None and id(variable) not in used:
                value = max(0., variable.lb) if variable.lb is not None else 0.
                if variable.is_integer():
                    value = math.ceil(value)
                if variable.ub is not None and value > variable.ub:
                    value = math.floor(variable.ub) if variable.is_integer() else variable.ub
                variable.set_value(value, skip_validation=True)

    def feasible(self, tolerance, integrality_tolerance=1e-5, *, check_integrality=True):
        for variable in self.variables:
            if variable.value is None or not math.isfinite(variable.value):
                return False
            value = variable.value
            if variable.lb is not None and value < variable.lb - tolerance:
                return False
            if variable.ub is not None and value > variable.ub + tolerance:
                return False
            if check_integrality and variable.is_integer() and abs(value - round(value)) > integrality_tolerance:
                return False
        for row in self.rows:
            value = pyo.value(row.body)
            if not math.isfinite(value):
                return False
            if row.has_lb() and value < pyo.value(row.lower) - tolerance:
                return False
            if row.has_ub() and value > pyo.value(row.upper) + tolerance:
                return False
        return True

    def original_domains_feasible(self, integrality_tolerance=1e-5):
        return all(v.value is not None and math.isfinite(v.value)
                   and abs(v.value - round(v.value)) <= integrality_tolerance
                   for v in self.original_integer_variables)

    def snapshot(self):
        return tuple((name, float(variable.value)) for name, variable in self.snapshot_variables
                     if variable.value is not None)

    def restore(self, values):
        for name, value in values:
            self.by_cuid[name].set_value(value, skip_validation=True)


def solve_master(owner):
    """Inspect termination and fresh solution records before loading any values.

    Traditional persistent interfaces load variables through their solver;
    ordinary Pyomo/HiGHS interfaces load the returned solution. Old model values
    never count as a new candidate after a solve without a primal result.
    """
    if not hasattr(owner, "validation_cache"):
        if owner.descriptor is None:
            owner.prepare()
        owner.validation_cache = MasterValidationCache(owner.descriptor)
        for cut in getattr(owner, "initial_cuts", ()):
            owner.validation_cache.add_cut(cut)
    state = owner.prepare_solver()
    validation = owner.validation_cache
    progress = owner.options.get('display_progress', False)
    timing = owner.options.get('display_timing', False)
    if progress or timing:
        index = getattr(owner, '_lshaped_master_index', 0)
        role = f'neighborhood master {index}' if index else 'main master'
        phase = 'LP' if getattr(state, 'lp_phase', False) or not state.has_integers else 'MIP'
        label = f'L-shaped {role} {phase} solve {state.iteration}'
        if progress:
            global_toc(f'{label}: starting', True)
    started = time.perf_counter() if timing else None
    result = state.solve(load_solutions=False)
    seconds = time.perf_counter() - started if timing else None
    has_primal = not not_good_enough_results(result)
    condition = result.solver.termination_condition if result is not None else None
    if progress or timing:
        duration = f'; {seconds:.3f}s' if timing else ''
        global_toc(f'{label}: {condition}; usable primal={has_primal}{duration}', True)
    if result is not None and pyo.check_optimal_termination(result):
        termination = "optimal"
    elif condition == pyo.TerminationCondition.infeasible:
        return MasterOutcome("infeasible", None, False)
    elif condition == pyo.TerminationCondition.unbounded:
        return MasterOutcome("unbounded_relaxation", None, False)
    elif condition == pyo.TerminationCondition.infeasibleOrUnbounded:
        return MasterOutcome("ambiguous_master", None, False)
    else:
        # Shared result validation decides whether a primal or bound is usable.
        # Solver status labels alone do not distinguish limits from failures.
        termination = "limit"
    bound = state.outer_bound(result)
    if bound == math.inf:
        raise RuntimeError("Master returned an infinite lower bound without proving infeasibility")
    if bound is not None and not math.isfinite(bound):
        bound = None
    if termination == "optimal" and bound is None:
        raise RuntimeError("Optimal master solve did not supply a finite outer bound")
    if not has_primal:
        if termination == "optimal":
            raise RuntimeError("Optimal master solve did not supply a fresh primal solution")
        return MasterOutcome("master_limit", bound, False)
    validation.clear_unfixed_values()
    if state.persistent:
        state.solver.load_vars()
    else:
        state.model.solutions.load_from(result)
    validation.complete_unused_variables()
    tolerance = owner.options.get("feasibility_tolerance", 1e-6)
    # Compare the solver's bound with its own primal, before numerical cleanup
    # changes the candidate. Candidate costs are evaluated after clipping.
    objective = pyo.value(validation.objective)
    if bound is not None and bound > objective + tolerance * max(1., abs(objective)):
        raise RuntimeError("Master solver bound exceeds its primal objective")
    # A tolerated bound overshoot can become a large infeasible recourse RHS.
    # Clipped points can still generate cuts, but need original-row feasibility
    # before serving as incumbents or stabilization references.
    clipped = False
    for variable in validation.variables:
        if variable.fixed or variable.value is None:
            continue
        value = variable.value
        lower, upper = variable.bounds
        if lower is not None and 0 < lower-value <= tolerance:
            variable.set_value(lower, skip_validation=True)
            clipped = True
        elif upper is not None and 0 < value-upper <= tolerance:
            variable.set_value(upper, skip_validation=True)
            clipped = True
    point_feasible = not clipped or validation.feasible(tolerance, check_integrality=False)
    return MasterOutcome(termination, bound, True, point_feasible)


def _control_idle(comm):
    return comm._on_leader(lambda: not comm.endpoint.senders[Field.LSHAPED_CONTROL].busy)


def _pause():
    time.sleep(.001)


def _master_candidate(owner, candidate_id, outcome, bound, *, phase, source, generate_cuts=True,
                      deliver_cuts=True):
    """Describe the currently loaded point, including master-only decisions."""
    descriptor = owner.descriptor
    values = tuple(float(v.value) for v in descriptor.first_stage_variables.values())
    tolerance = owner.options.get("integrality_tolerance", 1e-5)
    eligible = all(abs(values[i] - round(values[i])) <= tolerance
                   for i in owner.options.get("original_integer_indices", ()))
    eligible = (eligible and outcome.point_feasible
                and owner.validation_cache.original_domains_feasible(tolerance))
    if descriptor.validate_candidate is not None:
        eligible = eligible and bool(descriptor.validate_candidate())
    # Trust unchanged solver points; modified points must pass original rows.
    # A custom callback may reject for reasons
    # other than integrality, or may not run for fractional points. Neither is
    # a certificate for a stabilization reference.
    reference_eligible = outcome.point_feasible and (descriptor.validate_candidate is None or eligible)
    return MasterCandidate(candidate_id, values,
        tuple(float(v.value) for v in descriptor.eta_variables.values()),
        phase=phase, master_cost=float(descriptor.actual_cost()), outer_bound=bound,
        solve_status=outcome.termination, incumbent_eligible=eligible,
        source=source, generate_cuts=generate_cuts, deliver_cuts=deliver_cuts,
        reference_eligible=reference_eligible)


def _finish_master(master, decision, latest_bound=None, *, hub_drained=False):
    warmup = getattr(master.opt, 'reference_warmup', None)
    if warmup is not None and warmup.active:
        warmup.finish(decision['result'].get('termination') or 'stopped', continuing=False)
    refresh = getattr(master.opt, 'reference_refresh', None)
    if refresh is not None and refresh.active:
        refresh.finish(decision['result'].get('termination') or 'stopped', continuing=False)
    # Local senders being idle says nothing about the hub's outgoing reply.
    # Keep acknowledging even a discarded evaluation until the hub confirms
    # every outgoing chunk has drained, then announce our own exit.
    while True:
        _, busy = master.progress()
        hub_drained |= any(control.get("kind") == "hub_drained"
                           for control in master.take_controls())
        if hub_drained and not busy:
            break
        _pause()
    master.send_control(dict(kind="stopped", outer_bound=latest_bound))
    while True:
        _, busy = master.progress()
        master.take_controls()
        if not busy:
            break
        _pause()
    if master.opt.solver_state is not None:
        master.opt.solver_state.finish_lp_phase()
    master.result = decision["result"]
    if getattr(master.opt, "best_master_solution", None) is not None:
        master.opt.validation_cache.restore(master.opt.best_master_solution)


def tighten_master_mip_gap(owner, result, *, retry=False):
    """Tighten only the main solve, using scalar certified bounds and shared options."""
    ratio = owner.options.get('master_mipgap_ratio', .5)
    tighten_mip_gap(owner, result, ratio=ratio, retry=retry)


def tighten_mip_gap(owner, result, *, ratio, retry=False,
                    relative_cap=None, diagnostic_prefix='master'):
    """Apply a monotone absolute gap cap using certified overall bounds.

    Neighborhoods supply their own relative ceiling, independent of the main
    master's solver gap. Disable relative stopping once the absolute target is
    installed: solvers normally stop when either gap criterion is satisfied.
    """
    if not ratio or result is None:
        return
    inner, outer = result.get('inner_bound'), result.get('outer_bound')
    if inner is None or outer is None or not all(math.isfinite(v) for v in (inner, outer)):
        return
    gap, _ = bound_gaps(inner, outer, owner.is_minimizing)
    state = owner.prepare_solver()
    # Read the configured schedule, excluding our preceding runtime override.
    configured = dict(state.solver_options)
    configured.update(sputils.fold_solver_options_layers(state.solver_options_layers, state.iteration))
    if relative_cap is not None:
        # Override the inherited generic master gap, while preserving the
        # translator's precedence for explicitly configured native controls.
        configured['mipgap'] = relative_cap
    configured_native = sputils.translate_solver_options(configured, state.solver_name)
    configured = {k.lower(): v for k, v in configured_native.items()}
    # Unit values identify gap-bearing controls; translation may also set
    # companion cutoff controls to zero (not themselves gap tolerances).
    relative_keys = [k for k, v in sputils.translate_solver_options(
        {'mipgap': 1.}, state.solver_name).items() if v == 1.]
    try:
        absolute_keys = [k for k, v in sputils.translate_solver_options(
            {'absgap': 1.}, state.solver_name).items() if v == 1.]
    except ValueError:
        absolute_keys = []  # E.g. GLPK: exact relative stopping is the safe fallback.
    # When no relative tolerance is configured, use a 1e-4 starting cap.
    relative = min((float(configured[k.lower()]) for k in relative_keys
                    if k.lower() in configured), default=1e-4)
    # Zero absolute gap normally accompanies a positive relative criterion;
    # it does not require exact solves under the solver's OR semantics.
    absolute = min((float(configured[k.lower()]) for k in absolute_keys
                    if k.lower() in configured and float(configured[k.lower()]) > 0), default=math.inf)
    scale = max(1e-10, min(abs(inner), abs(outer)))
    # Preserve an absolute-only configuration (relative=0, positive absolute).
    cap = absolute if relative == 0 and math.isfinite(absolute) else min(relative * scale, absolute)
    target = min(ratio * max(0., gap), cap)
    if not absolute_keys:
        target = 0.
    gap_attribute = f'_{diagnostic_prefix}_absolute_gap'
    previous = getattr(owner, gap_attribute, None)
    if previous is not None:
        target = min(target, previous * (.1 if retry else 1.))
    setattr(owner, gap_attribute, target)
    # Translate separately so dynamic native keys override explicit native
    # controls in the configured layers. Never use an objective cutoff as a gap.
    gap_options = {'mipgap': 0., **({'absgap': target} if absolute_keys else {})}
    native = sputils.translate_solver_options(gap_options, state.solver_name)
    # Cover aliases differing only in case, such as Gurobi's MIPGap/mipgap,
    # regardless of their insertion order in an application option dictionary.
    normalized = {k.lower(): v for k, v in native.items()}
    for key in configured_native.keys() | state.current_solver_options.keys():
        if key.lower() in normalized:
            state.current_solver_options[key] = normalized[key.lower()]
    state.current_solver_options.update(native)
    owner.lshaped_diagnostics.setdefault(f'{diagnostic_prefix}_mip_gaps', []).append(dict(
        iteration=state.iteration, certified_absolute_gap=gap,
        absolute_target=target, retry=retry))


def master_driver(master):
    owner, options = master.opt, master.opt.options
    descriptor = owner.initialize_master()
    state = owner.prepare_solver()
    master_started = time.monotonic()
    lp_limit = options.get("lp_time_limit")
    lp_deadline = None
    if lp_limit is not None:
        lp_deadline = options.get('_lp_deadline')
        if lp_deadline is None:
            # Directly constructed owners use SPBase's run clock too. The
            # prepared wheel supplies a deadline that already includes startup.
            elapsed = time.perf_counter() - owner.start_time
            lp_deadline = time.monotonic() + max(0., lp_limit - elapsed)
    lp_expired = lp_deadline is not None and time.monotonic() >= lp_deadline
    if options.get('lp_max_iter', DEFAULTS['lp_max_iter']) != 0 and lp_limit != 0:
        if not lp_expired:
            state.start_lp_phase()
    stabilization = SynchronousStabilizer(owner)
    stabilization.initialize()
    warmup = ReferenceWarmup(owner)
    owner.reference_warmup = warmup
    refresh = ReferenceRefresh(owner, stabilization)
    owner.reference_refresh = refresh
    owner.best_master_solution = None
    owner.best_candidate_id = None
    candidate_id, latest_bound = 0, None
    explicit_pending = next_solve = None
    owner.lshaped_diagnostics['master_point_evaluations'] = 0
    phase_stats = owner.lshaped_diagnostics['master_phases'] = dict(lp_solves=0, mip_solves=0)
    if lp_expired and options.get('lp_max_iter', DEFAULTS['lp_max_iter']) != 0:
        phase_stats.update(lp_time_limit_reached=True, lp_switch_reason='time_limit')
    hub_drained = False
    pending_controls = []
    certified_result = None
    retry_gap = False

    def next_master_solve():
        nonlocal retry_gap
        # Check only before a new master solve: finish the current LP round
        # and keep its phase/certificates intact even if it overruns the budget.
        if (getattr(state, 'lp_phase', False) and lp_deadline is not None
                and time.monotonic() >= lp_deadline):
            state.finish_lp_phase()
            phase_stats['lp_time_limit_reached'] = True
            phase_stats['lp_switch_reason'] = 'time_limit'
        if getattr(state, 'lp_phase', False):
            phase_stats['lp_solves'] += 1
        elif getattr(state, 'has_integers', False):
            if phase_stats['mip_solves'] == 0 and options.get('neighborhood_master', False):
                # Deliver the phase change before blocking in the first MIP:
                # the secondary can refresh its LP even without a MIP candidate.
                while not _control_idle(master):
                    master.progress()
                    _pause()
                master.send_control(dict(kind='master_phase', phase='mip'))
                while not _control_idle(master):
                    master.progress()
                    _pause()
                # A stop can arrive while the notification is acknowledged,
                # including during an overlapping incumbent evaluation.
                # Preserve every control for the normal candidate/shutdown loop.
                pending_controls.extend(master.take_controls())
                if (any(c.get('kind') == 'stop' for c in pending_controls)
                        or time.monotonic() >= options.get('_solve_deadline', math.inf)):
                    return MasterOutcome('master_limit', None, False)
            phase_stats['mip_solves'] += 1
            phase_stats.setdefault('first_mip_seconds', time.monotonic() - master_started)
        # Policy completions/reference initialization are not master rounds.
        # Count here, including a prefetched solve, so each real master solve
        # gets its own option layer and reusing its result does not advance it.
        state.iteration += 1
        if not getattr(state, 'lp_phase', False) and getattr(state, 'has_integers', False):
            tighten_master_mip_gap(owner, certified_result, retry=retry_gap)
            retry_gap = False
        return solve_master(owner)

    def take_controls():
        # A drain notification belongs to shutdown, not an individual
        # candidate. It can arrive while an application ACK is draining or
        # while the master solves; retain it across every control consumer.
        nonlocal hub_drained, certified_result, retry_gap
        controls = pending_controls + master.take_controls()
        pending_controls.clear()
        for control in controls:
            if 'result' in control:
                certified_result = control['result']
            retry_gap |= control.get('tighten_master_gap', False)
        hub_drained |= any(c.get('kind') == 'hub_drained' for c in controls)
        return controls

    while True:
        master.progress()
        controls = take_controls()
        stop = next((c for c in controls if c.get("kind") == "stop"), None)
        if stop is not None:
            _finish_master(master, stop, latest_bound, hub_drained=hub_drained)
            return
        if (options.get('max_iter', DEFAULTS['max_iter']) == 0 or options.get("time_limit") == 0
                or options.get("startup_termination") is not None
                or (options.get("_solve_deadline") is not None
                    and time.monotonic() >= options["_solve_deadline"])):
            _pause()
            continue
        if getattr(master, 'reference', None) is not None:
            stabilization.accept_reference(master.reference[1])
            refresh.observe_incumbent(master.reference[1])
        average = getattr(master, 'stabilization_average', None)
        if average is not None:
            stabilization.accept_average(average)
        if not warmup.active and explicit_pending is None and refresh.begin():
            # A prefetched solve predates the cuts this refresh may generate.
            next_solve = None
        warming, refreshing = warmup.active, refresh.active
        if warming or refreshing:
            search = warmup if warming else refresh
            candidate = search.propose(candidate_id + 1 + neighborhood_master_count(options))
            if candidate is None:
                continue
            candidate_id = candidate.candidate_id
            background = stabilized = False
            proposal = None
            cost = candidate.master_cost
        else:
            background = explicit_pending is not None
            proposal = None
            if background:
                explicit, point_snapshot = explicit_pending
                explicit_pending = None
                owner.validation_cache.restore(point_snapshot)
            else:
                proposal = next_proposal(owner)
                if proposal is None:
                    if next_solve is None:
                        outcome = next_master_solve()
                    else:
                        outcome, snapshot, _ = next_solve
                        next_solve = None
                        owner.validation_cache.restore(snapshot)
            if proposal is not None:
                outcome, rejection = complete_policy(owner, proposal)
                if rejection is not None:
                    owner.incumbent_evaluations.append(dict(source=proposal.source, status=rejection))
                    continue
            if not background and proposal is None and outcome.outer_bound is not None:
                latest_bound = owner.published_bound(outcome, latest_bound)
            # A time-limited hub may have stopped while this solver call ran.
            master.progress()
            stop = next((c for c in take_controls() if c.get("kind") == "stop"), None)
            if stop is not None:
                _finish_master(master, stop, latest_bound, hub_drained=hub_drained)
                return
            if not background and not outcome.has_primal:
                master.send_control(dict(kind="master_outcome", termination=outcome.termination,
                                         outer_bound=latest_bound))
                while True:
                    master.progress()
                    stop = next((c for c in take_controls() if c.get("kind") == "stop"), None)
                    if stop is not None:
                        _finish_master(master, stop, latest_bound, hub_drained=hub_drained)
                        return
                    _pause()
            candidate_id += 1 + neighborhood_master_count(options)
            if getattr(master, 'reference', None) is not None:
                stabilization.accept_reference(master.reference[1])
            stabilization.accept_average(getattr(master, 'stabilization_average', None))
            original = None
            # Capture only numeric screening coordinates before stabilization moves
            # the loaded master variables. No second Pyomo validation traversal.
            screening = None
            if (not background and proposal is None and stabilization.enabled
                    and stabilization.has_reference and not stabilization.raw_separation_due):
                if options.get('evaluate_master_point', True):
                    original = _master_candidate(owner, candidate_id, outcome,
                        None, phase='incumbent', source='master_evaluation', deliver_cuts=False)
                    point_snapshot = owner.validation_cache.snapshot()
                    screening = original.values, original.eta_values
                else:
                    screening = (
                        tuple(float(v.value) for v in descriptor.first_stage_variables.values()),
                        tuple(float(v.value) for v in descriptor.eta_variables.values()))
            stabilized = not background and proposal is None and stabilization.apply(outcome)
            candidate = (replace(explicit, candidate_id=candidate_id) if background else
                _master_candidate(owner, candidate_id, outcome,
                    latest_bound if proposal is None else None,
                    phase='incumbent' if proposal is not None else 'lp' if getattr(state, 'lp_phase', False) else 'mip',
                    source=proposal.source if proposal is not None else STABILIZED_SOURCE if stabilized else 'master',
                    generate_cuts=True, deliver_cuts=proposal is None))
            if stabilized:
                candidate = replace(candidate, screening_values=screening[0], screening_eta_values=screening[1])
            cost = candidate.master_cost
            if stabilized and original is not None and (
                    original.values != candidate.values or original.master_cost != candidate.master_cost
                    or original.incumbent_eligible != candidate.incumbent_eligible):
                explicit_pending = original, point_snapshot
        separation_started = time.monotonic() if stabilized and stabilization.adaptation is not None else None
        if warming or refreshing:
            master.progress()
            stop = next((c for c in take_controls() if c.get('kind') == 'stop'), None)
            if stop is not None:
                _finish_master(master, stop, latest_bound, hub_drained=hub_drained)
                return
        master.publish_candidate(candidate)
        evaluation, decision = None, None
        overlap_started = False
        if background:
            owner.lshaped_diagnostics['master_point_evaluations'] += 1
        while evaluation is None or decision is None:
            if evaluation is None:
                evaluation = master.receive_evaluation()
            else:
                master.progress()
            for control in take_controls():
                if control.get("kind") == "stop":
                    decision = control
                elif control.get("kind") == "continue":
                    decision = control
                elif control.get("kind") == "hub_drained":
                    # Payload ACKs can precede receive_evaluation returning
                    # the reply (it also waits for the candidate's ACK).
                    hub_drained = True
                else:
                    raise LShapedProtocolError("Unexpected coordinator control message")
            # Deliver the entire explicit point before blocking in the solver.
            # receive_evaluation services chunk ACKs and retains partial replies.
            # The hub evaluates that one point while this rank solves once.
            if (background and not overlap_started
                    and (decision is None or decision['kind'] != 'stop')
                    and master._on_leader(lambda: not master.endpoint.senders[Field.LSHAPED_CANDIDATE].busy)
                    and time.monotonic() < options.get('_solve_deadline', math.inf)):
                overlap_started = True
                following = next_master_solve()
                next_solve = (following, owner.validation_cache.snapshot(),
                              bool(getattr(state, 'lp_phase', False)))
                owner.validation_cache.restore(point_snapshot)
                if following.outer_bound is not None:
                    latest_bound = owner.published_bound(following, latest_bound)
            # Stops caused by wall time need not wait for a complete evaluation.
            if (decision is not None and decision["kind"] == "stop" and evaluation is None
                    and (decision["result"]["incumbent_id"] != candidate_id
                         or (candidate.phase == 'incumbent'
                             and options.get('_incumbent_evaluation_link') is not None))):
                _finish_master(master, decision, latest_bound, hub_drained=hub_drained)
                return
            if evaluation is None or decision is None:
                _pause()
        cuts, statuses = evaluation
        stabilization.observe_progress(candidate, statuses)
        if stabilized:
            stabilization.feedback(cuts, statuses, separation=decision.get('alpha_feedback'),
                elapsed=None if separation_started is None else time.monotonic()-separation_started)
        state = owner.prepare_solver()
        owner.apply_cut_update(cuts, decision.get('retire_cut_ids', ()))
        if master.reference is not None:
            owner.accept_incumbent_reference(master.reference[1])
        if 'cut_update_id' in decision:
            if decision['cut_update_id'] != candidate_id:
                raise LShapedProtocolError('Cut update does not match the evaluated master')
            master.send_control(dict(kind='cuts_applied', candidate_id=candidate_id))
            # Drain this application ACK before another candidate can overtake
            # it on the independent bulk channel, including tiny control chunks.
            while not _control_idle(master):
                master.progress()
                _pause()
        owner.retain_incumbent(candidate, statuses, decision['result'])
        refreshed = None
        if warming:
            warmup.accept(candidate, cuts, statuses, continuing=decision['kind'] != 'stop')
            if not warmup.active and warmup.stats['status'] == 'accepted':
                stabilization.initialize()
        elif refreshing:
            refreshed = refresh.accept(candidate, cuts, statuses, continuing=decision['kind'] != 'stop')
        else:
            stabilization.accept_local(candidate, decision['result'])
            stabilization.accept_evaluation(candidate, statuses, iteration=decision['result']['iterations'])
        stabilization.accept_average(getattr(master, 'stabilization_average', None))
        if refreshed is not None:
            stabilization.install_refreshed_reference(refreshed,
                average_count=decision.get('stabilization_average_count', 0))
        refresh.observe(candidate, decision['result'])
        if proposal is not None or background:
            failures = [s["status"] for s in statuses if s["status"] != "optimal"]
            status = ("accepted" if decision["result"]["incumbent_id"] == candidate_id else
                      failures[0] if failures else "not_improving")
            objective = None if failures else cost + sum(s["objective"] for s in statuses)
            if objective is not None and not owner.is_minimizing:
                objective = -objective
            owner.incumbent_evaluations.append(dict(source=candidate.source, status=status,
                                                   objective=objective, candidate_id=candidate_id))
        elif not warming and not refreshing:
            owner._source_due = True
        if decision["kind"] == "stop":
            _finish_master(master, decision, latest_bound, hub_drained=hub_drained)
            return
        if decision.get("switch_to_mip", False):
            state.finish_lp_phase()
            # A raw evaluation may trigger the switch while the next LP was
            # prefetched. Never publish that fractional solve as a MIP solve.
            if next_solve is not None and next_solve[2]:
                next_solve = None
            phase_stats.setdefault('lp_switch_reason', decision.get('lp_switch_reason'))


class Coordinator:
    """All bound arithmetic uses internal minimization sense."""

    def __init__(self, owner):
        self.owner = owner
        self.options = owner.options
        # Preparation resolves the public API's automatic value; also support
        # low-level owners constructing a coordinator directly. Freeze it here
        # rather than following adaptive solver tolerances during the run.
        self.options['lp_recourse_rel_tol'] = resolve_lp_recourse_rel_tol(self.options)
        self.lower = self.options.get("startup_outer_bound")
        self.lp_points = deque(maxlen=self.options.get('lp_stall_window', DEFAULTS['lp_stall_window']) + 1)
        self.lp_coordinate_widths = None
        self.lp_iterations = 0
        self.retry_master_gap = False
        self._master_gap_retry_used = False
        self.lp_recourse_streak = 0
        self.lp_recourse_groups = None
        self._lp_pending_raw = None
        self.switch_to_mip = False
        self.lp_switch_reason = None
        self.upper = None
        self.incumbent_id = None
        self.incumbent_owner = 0
        self.anchor_version = 0
        self.incumbent_source = None
        self.values = None
        self.iterations = 0
        self.termination = self.options.get("startup_termination")
        self.started = time.monotonic()
        if self.options.get('initial_outer_bound') is not None:
            self.update_bound(self.options['initial_outer_bound'])

    def update_bound(self, external):
        if external is None:
            return
        if not math.isfinite(external):
            raise LShapedProtocolError("A published outer bound must be finite")
        internal = external if self.owner.is_minimizing else -external
        self.lower = internal if self.lower is None else max(self.lower, internal)

    def gap_met(self):
        if self.lower is None or self.upper is None:
            return False
        absolute, relative = bound_gaps(self.upper, self.lower)
        # Use signed thresholds just like the shared hub. Negative gaps need
        # not meet a tighter negative tolerance used for debugging.
        absolute_limit = self.options.get("abs_gap", 1e-6)
        relative_limit = self.options.get("rel_gap", 1e-4)
        return absolute <= absolute_limit or relative <= relative_limit

    def expired(self):
        deadline = self.options.get("_solve_deadline")
        if deadline is not None:
            return time.monotonic() >= deadline
        limit = self.options.get("time_limit")
        return limit is not None and time.monotonic() - self.started >= limit

    def _lp_solution_stable(self, candidate, recourse_feasible):
        """Check a numeric window of raw master points, never smoothed trials.

        Bounded x coordinates use their domain width as relative scale; other
        coordinates and eta use observed magnitude (at least one). Coordinate
        ranges across the whole window detect cycles with matching endpoints.
        """
        window = self.options.get('lp_stall_window', DEFAULTS['lp_stall_window'])
        if not window:
            return False
        values = np.asarray(candidate.screening_values or candidate.values, dtype='d')
        etas = np.asarray(candidate.screening_eta_values or candidate.eta_values, dtype='d')
        self.lp_points.append((values, etas, recourse_feasible))
        if len(self.lp_points) <= window or not all(p[2] for p in self.lp_points):
            return False
        if self.lp_coordinate_widths is None:
            bounds = getattr(getattr(self.owner, 'context', None), 'first_stage_bounds', ())
            self.lp_coordinate_widths = np.asarray([
                upper-lower if lower is not None and upper is not None and upper > lower
                else np.nan for lower, upper in bounds], dtype='d') if bounds else np.full(values.size, np.nan)
        absolute = self.options.get('lp_stall_abs_tol', 1e-6)
        relative = self.options.get('lp_stall_rel_tol', 1e-4)
        for index in (0, 1):
            points = np.stack([p[index] for p in self.lp_points])
            if not np.isfinite(points).all():
                return False
            lower, upper = points.min(axis=0), points.max(axis=0)
            scale = np.maximum(1., np.maximum(np.abs(lower), np.abs(upper)))
            if index == 0:
                scale = np.where(np.isfinite(self.lp_coordinate_widths), self.lp_coordinate_widths, scale)
            if np.any(upper-lower > absolute + relative*scale):
                return False
        return True

    def _lp_recourse_accurate(self, candidate, results, recourse_feasible):
        """Use existing same-point certificates; never solve or inspect Pyomo here."""
        relative = self.options.get('lp_recourse_rel_tol', DEFAULTS['lp_recourse_rel_tol'])
        if relative is None:
            return False
        self.lp_recourse_streak += 1
        error = scale = None
        # A stabilized trial is not an evaluation of the raw master LP point.
        raw = (candidate.source == 'master' and not candidate.screening_values
               and not candidate.screening_eta_values)
        if raw and recourse_feasible and results is not None and candidate.master_cost is not None:
            if self.lp_recourse_groups is None:
                context = self.owner.context
                self.lp_recourse_names = tuple(s for s in context.scenario_names
                                              if s not in context.embedded_scenarios)
                self.lp_recourse_groups = context.eta_groups
            by_name = {r.scenario_id: r for r in results}
            if (len(results) == len(self.lp_recourse_names)
                    and len(candidate.eta_values) == len(self.lp_recourse_groups)
                    and set(by_name) == set(self.lp_recourse_names)
                    and all(r.status.value == 'optimal' and r.objective is not None for r in results)):
                eta = dict(zip((key for key, _ in self.lp_recourse_groups), candidate.eta_values))
                # Shared-eta groups must be summed before taking positive parts.
                error = sum(max(0., sum(by_name[s].objective for s in members)-eta[key])
                            for key, members in self.lp_recourse_groups)
                evaluated = candidate.master_cost + sum(r.objective for r in results)
                estimated = candidate.master_cost + sum(candidate.eta_values)
                if not all(math.isfinite(v) for v in (error, evaluated, estimated)):
                    raise LShapedProtocolError('Nonfinite LP recourse underestimation')
                scale = max(1., abs(evaluated), abs(estimated))
        if error is None or error > self.options.get('lp_recourse_abs_tol', 0.) + relative*scale:
            self.lp_recourse_streak = 0
        if hasattr(self.owner, 'lshaped_diagnostics'):
            self.owner.lshaped_diagnostics['lp_recourse'] = dict(
                candidate_id=int(candidate.candidate_id), positive_error=error,
                relative_error=None if error is None else error/scale,
                relative_tolerance=relative,
                absolute_tolerance=self.options.get('lp_recourse_abs_tol', 0.),
                consecutive_rounds=self.lp_recourse_streak)
        return self.lp_recourse_streak >= self.options.get('lp_recourse_window', 3)

    def observe(self, candidate, violated=False, *, heuristic=False, recourse_feasible=True,
                results=None, recipient=0):
        """Count a fresh master candidate once, before any late certificate."""
        attribute = '_observed_heuristic_id' if heuristic else '_observed_candidate_id'
        if heuristic and recipient > 1:
            attribute += f'_{recipient}'
        if candidate.candidate_id <= getattr(self, attribute, 0):
            raise LShapedProtocolError("Candidate observation must increase exactly once per master")
        setattr(self, attribute, candidate.candidate_id)
        if heuristic and (candidate.outer_bound is not None or candidate.phase != 'incumbent'):
            raise LShapedProtocolError('Neighborhood masters cannot publish global bounds or master rounds')
        if candidate.phase != "incumbent":
            self.iterations += 1
        self.switch_to_mip = False
        self.lp_switch_reason = None
        if not heuristic:
            self.update_bound(candidate.outer_bound)
        # The raw point after a stabilized LP round is evaluated separately,
        # without incrementing the main-round count or certifying fractional x.
        if not heuristic and candidate.source == 'master_evaluation' and self._lp_pending_raw is not None:
            values, etas = self._lp_pending_raw
            self._lp_pending_raw = None
            matching = candidate.values == values and candidate.eta_values == etas
            if self._lp_recourse_accurate(replace(candidate, source='master'), results,
                                         recourse_feasible and matching):
                self.switch_to_mip = True
                self.lp_switch_reason = 'recourse_underestimation'
        if candidate.phase == "lp":
            self.lp_iterations += 1
            stable = self._lp_solution_stable(candidate, recourse_feasible)
            if self._lp_pending_raw is not None:
                self.lp_recourse_streak = 0  # The preceding raw evaluation never arrived.
            self._lp_pending_raw = None
            if (stabilized_candidate(candidate) and candidate.screening_values
                    and self.options.get('evaluate_master_point', True)
                    and self.options.get('lp_recourse_rel_tol', DEFAULTS['lp_recourse_rel_tol']) is not None):
                self._lp_pending_raw = candidate.screening_values, candidate.screening_eta_values
                accurate = False  # Defer this round's recourse test to its raw evaluation.
            else:
                accurate = self._lp_recourse_accurate(candidate, results, recourse_feasible)
            if not violated and recourse_feasible:
                self.lp_switch_reason = 'no_cuts'
            elif accurate:
                self.lp_switch_reason = 'recourse_underestimation'
            elif stable:
                self.lp_switch_reason = 'solution_stable'
            elif (self.options.get('lp_max_iter', DEFAULTS['lp_max_iter']) is not None
                  and self.lp_iterations >= self.options['lp_max_iter']):
                self.lp_switch_reason = 'iteration_limit'
            self.switch_to_mip = self.lp_switch_reason is not None
            if self.switch_to_mip:
                self._lp_pending_raw = None

    def certify(self, candidate, results):
        """Accept complete same-point certificates without changing LP history."""
        statuses = [r.status.value for r in results]
        if "unbounded" in statuses:
            self.termination = "unbounded_recourse"
        elif "interrupted" in statuses:
            # Optional policies can fail certification without ending main
            # separation, just as their auxiliary master solves can fail.
            if candidate.phase not in ('incumbent', 'warmup', 'reference_refresh'):
                self.termination = "recourse_limit"
        elif all(s == "optimal" for s in statuses) and candidate.incumbent_eligible:
            if candidate.master_cost is None:
                raise LShapedProtocolError("Incumbent evaluation requires actual master-owned cost")
            objective = candidate.master_cost + sum(r.objective for r in results)
            if not math.isfinite(objective):
                raise LShapedProtocolError("Nonfinite incumbent objective")
            self.accept_incumbent(candidate, objective)

    def accept_incumbent(self, candidate, objective, owner_index=0):
        """Record an already certified incumbent and its solution owner."""
        if self.upper is not None and objective >= self.upper:
            return False
        self.upper, self.values = objective, candidate.values
        self.incumbent_id = candidate.candidate_id
        self.incumbent_owner = owner_index
        self.anchor_version += 1
        self.incumbent_source = candidate.source
        return True

    def conclude(self, candidate, expired=False, violated=False):
        self.retry_master_gap = False
        if candidate.phase == 'mip' and violated:
            self._master_gap_retry_used = False
        if self.gap_met():
            self.termination = "optimal"
        elif self.termination is None:
            if expired:
                self.termination = "time_limit"
            elif (self.options.get('max_iter', DEFAULTS['max_iter']) is not None
                  and self.iterations >= self.options['max_iter']):
                self.termination = "iteration_limit"
            else:
                if not violated and candidate.phase == "mip" and not stabilized_candidate(candidate):
                    if (self.options.get('master_mipgap_ratio', .5)
                            and not self._master_gap_retry_used
                            and self.lower is not None and self.upper is not None
                            and self.upper > self.lower):
                        self.retry_master_gap = self._master_gap_retry_used = True
                    else:
                        self.termination = "master_limit" if candidate.solve_status == "limit" else "no_progress"

    def record(self, candidate, results, expired=False, violated=False):
        self.observe(candidate, violated,
                     recourse_feasible=all(r.status.value == 'optimal' for r in results), results=results)
        self.certify(candidate, results)
        self.conclude(candidate, expired, violated)

    def as_dict(self, include_first_stage=True):
        sign = 1 if self.owner.is_minimizing else -1
        return dict(termination=self.termination, iterations=self.iterations,
                    outer_bound=None if self.lower is None else sign*self.lower,
                    inner_bound=None if self.upper is None else sign*self.upper,
                    incumbent_id=self.incumbent_id, anchor_version=self.anchor_version,
                    incumbent_source=self.incumbent_source,
                    first_stage=None if self.values is None or not include_first_stage else list(self.values))


def _report_evaluation(hub, coordinator, candidate, results, cut_counts, worker_times):
    """Report existing certificates and scalar statistics on the hub leader."""
    if hub.global_rank != 0:
        return
    owner = hub.opt
    label = (f'L-shaped evaluation {candidate.candidate_id} '
             f'({candidate.phase}, {candidate.source}, round {coordinator.iterations})')
    if candidate.phase in ('warmup', 'reference_refresh') or owner.options.get('display_progress', False):
        counts = Counter(result.status.value for result in results)
        outcomes = ', '.join(f'{status}={count}' for status, count in sorted(counts.items()))
        global_toc(f'{label}: {outcomes or "no decomposed scenarios"}; '
                   f'cuts selected: optimality={cut_counts[0]}, feasibility={cut_counts[1]}', True)
        recourse = owner.lshaped_diagnostics.get('lp_recourse', {})
        if recourse.get('candidate_id') == candidate.candidate_id and recourse.get('positive_error') is not None:
            global_toc(f'L-shaped LP recourse error: absolute={recourse["positive_error"]:.6g}, '
                       f'relative={recourse["relative_error"]:.6g}, '
                       f'consecutive acceptable rounds={recourse["consecutive_rounds"]}', True)
    if candidate.phase in ('warmup', 'reference_refresh') or owner.options.get('display_timing', False):
        if worker_times:
            global_toc(f'{label}: recourse evaluation seconds across {len(worker_times)} active ranks: '
                       f'min={min(worker_times):.3f}, mean={sum(worker_times)/len(worker_times):.3f}, '
                       f'max={max(worker_times):.3f}', True)
        else:
            global_toc(f'{label}: no active recourse ranks', True)


def hub_driver(hub):
    owner = hub.opt
    incumbent_evaluator = owner.options.get('_incumbent_evaluation_link')
    coordinator = Coordinator(owner)
    progress = owner.options.get('display_progress', False)
    timing = owner.options.get('display_timing', False)
    # No group work unless an auxiliary requests feedback-selected widening.
    group_feedback = getattr(owner, '_lshaped_group_feedback_collector', None)
    if group_feedback is None:
        from mpisppy.utils.lshaped.defaults import rens_feedback_enabled
        if owner.options.get('_lshaped_rens_feedback', rens_feedback_enabled(owner.options)):
            from mpisppy.utils.lshaped.group_feedback import GroupFeedbackCollector
            group_feedback = GroupFeedbackCollector(owner.context)
            owner.lshaped_diagnostics['group_feedback'] = group_feedback.stats
    channels = [hub]
    if owner.options.get('neighborhood_master', False):
        channels.extend(getattr(hub, 'heuristic_channels', (hub.heuristic_channel,)))
        owner.select_recipient(0)
    aging = [CutAging(owner, hub.cylinder_comm, heuristic=bool(i), recipient=i)
             for i in range(len(channels))]
    pending = [None] * len(channels)
    decisions = [None] * len(channels)
    stopped = [False] * len(channels)
    stopping = [False] * len(channels)
    drained = [False] * len(channels)
    references = [False] * len(channels)
    reference_point = incumbent = None
    reference_ready = not owner.options.get('_reference_warmup', False)
    average = None
    if (owner.options.get('synchronous_stabilization', False)
            and owner.options.get('stabilization_reference') == 'feasible_average'):
        average = FeasiblePointAverage(getattr(owner.oracle, 'startup_average_values', None),
            half_life=owner.options.get('stabilization_average_half_life', DEFAULTS['stabilization_average_half_life']))
        owner.lshaped_diagnostics['stabilization_average'] = average.stats
    mip_notification_pending = [False] * len(channels)
    next_heuristic = 1
    if owner.options.get('max_iter', DEFAULTS['max_iter']) == 0:
        coordinator.termination = 'iteration_limit'

    _publish_bounds(hub, coordinator)
    if hub.global_rank == 0:
        hub.screen_trace()
        if timing:
            global_toc(f'L-shaped startup and wheel setup: {time.perf_counter()-owner.start_time:.3f}s', True)

    def recipient(index):
        if len(channels) > 1:
            owner.select_recipient(index)

    while True:
        # Poll the main channel first, then the heuristic channels. All hub
        # ranks agree on a complete candidate before entering any solve.
        if incumbent_evaluator is not None:
            incumbent_evaluator.progress()
            for certificate in incumbent_evaluator.take_certificates(hub.cylinder_comm):
                candidate = certificate.candidate
                if coordinator.accept_incumbent(candidate, certificate.objective,
                                                 incumbent_evaluator.master_count + 1):
                    retain_anchor(owner, candidate, certificate.scenarios, coordinator.anchor_version)
                    costs = {r.scenario_id: r.objective for r in certificate.scenarios}
                    incumbent = replace(candidate, outer_bound=None, phase='incumbent',
                        eta_values=owner.context.aggregate_recourse_costs(costs),
                        screening_values=(), screening_eta_values=())
                    references = [True] * len(channels)
                    _publish_bounds(hub, coordinator)
                    if coordinator.gap_met():
                        coordinator.termination = 'optimal'
        for i, channel in enumerate(channels):
            recipient(i)
            candidate = channel.receive_candidate()
            if candidate is not None:
                if pending[i] is not None:
                    raise LShapedProtocolError('Multiple pending candidates from one master')
                pending[i] = candidate
                if not i and candidate.outer_bound is not None:
                    if candidate.candidate_id % len(channels) != 0:
                        raise LShapedProtocolError('Candidate ID does not belong to its master')
                    # The solve certifies this bound independently of recourse
                    # at its trial point. Publish it and test the retained
                    # incumbent before starting any more evaluations.
                    previous_bound = coordinator.lower
                    coordinator.update_bound(candidate.outer_bound)
                    if coordinator.lower != previous_bound:
                        _publish_bounds(hub, coordinator)
                        hub.send_boundsout()
                        if hub.global_rank == 0:
                            hub.screen_trace()
                    if coordinator.gap_met():
                        coordinator.termination = 'optimal'
            for control in channel.take_controls():
                kind = control.get('kind')
                if i and control.get('outer_bound') is not None:
                    raise LShapedProtocolError('Neighborhood master attempted to publish a global bound')
                if kind == 'stopped':
                    if not i:
                        coordinator.update_bound(control.get('outer_bound'))
                    stopped[i] = True
                elif kind == 'cuts_applied':
                    aging[i].acknowledge(
                        exact_id(control['candidate_id'], 'cut update ID', 1))
                elif kind == 'master_phase' and not i:
                    if control.get('phase') != 'mip' or len(channels) < 2:
                        raise LShapedProtocolError('Invalid main-master phase notification')
                    mip_notification_pending[1:] = [True] * (len(channels)-1)
                elif kind == 'master_outcome' and not i:
                    coordinator.update_bound(control.get('outer_bound'))
                    termination = control['termination']
                    if termination == 'infeasible' and coordinator.upper is not None:
                        raise LShapedProtocolError('Infeasible master contradicts retained incumbent')
                    coordinator.termination = 'optimal' if coordinator.gap_met() else termination
                else:
                    raise LShapedProtocolError('Unexpected master control message')
        # Poll and retain any newly certified bounds first, but do not start
        # another candidate after expiration. All evaluators agree before
        # branching into recourse collectives or the existing shutdown path.
        if coordinator.termination is None and hub._on_leader(coordinator.expired):
            coordinator.termination = 'time_limit'
        # Main work retains priority. Alternate ready heuristics so a fast
        # ordinary RENS stream cannot starve the additional search (or vice versa).
        order = [0, *range(next_heuristic, len(channels)), *range(1, next_heuristic)]
        i = next((j for j in order if pending[j] is not None and not stopping[j]
                  and (incumbent_evaluator is None or incumbent_evaluator.ready(
                      pending[j], hub.cylinder_comm))), None)
        if i:
            next_heuristic = i % (len(channels)-1) + 1
        if (i is not None and coordinator.termination is None
                and pending[i].phase == 'cut_refresh'):
            channel = channels[i]
            recipient(i)
            candidate, pending[i] = pending[i], None
            if not i or candidate.candidate_id % len(channels) != i:
                raise LShapedProtocolError('Pool refresh requires a neighborhood candidate ID')
            # This is admission only: no scenario solve, certification, aging
            # observation, iteration increment or convergence/LP-switch signal.
            selected = owner.select_cuts(candidate)
            selected = owner.aggregate_selected(candidate, selected)
            has_rows = hub.cylinder_comm.allreduce(bool(selected), op=MPI.LOR)
            if has_rows and aging[i].limit > 0:
                aging[i].stage(candidate, selected, (),
                    coordinator.anchor_version)
            channel.submit_evaluations((), selected_cuts=selected)
            decisions[i] = dict(kind='continue', result=coordinator.as_dict())
            if has_rows and aging[i].limit > 0:
                decisions[i].update(cut_update_id=candidate.candidate_id, retire_cut_ids=())
            i = None
        if i is not None and coordinator.termination is None:
            channel = channels[i]
            recipient(i)
            candidate, pending[i] = pending[i], None
            if i and (candidate.outer_bound is not None or candidate.phase != 'incumbent'
                      or candidate.source not in NEIGHBORHOOD_SOURCES):
                raise LShapedProtocolError('Invalid neighborhood candidate or global-bound publication')
            if candidate.candidate_id % len(channels) != i:
                raise LShapedProtocolError('Candidate ID does not belong to its master')
            owner._lshaped_iteration = coordinator.iterations + (candidate.phase != 'incumbent')
            remote = incumbent_evaluator is not None and candidate.phase == 'incumbent'
            if not i and candidate.phase != 'incumbent':
                from mpisppy.utils.lshaped.pool_eviction import advance_pool_iteration
                advance_pool_iteration(owner, owner._lshaped_iteration)
            if not remote and getattr(owner, 'extensions', None) is not None:
                owner.extobject.pre_solve_loop()
            warmup_round = candidate.phase in ('warmup', 'reference_refresh')
            report_progress, report_timing = progress or warmup_round, timing or warmup_round
            if report_progress and hub.global_rank == 0:
                action = 'processing completed incumbent evaluation' if remote else 'starting recourse evaluation'
                global_toc(f'L-shaped evaluation {candidate.candidate_id} '
                           f'({candidate.phase}, {candidate.source}): {action}', True)
            started = time.perf_counter() if report_timing else None
            if remote:
                local_results, seconds = incumbent_evaluator.take(candidate, owner)
            else:
                local_results = owner.evaluate_local(candidate, save_solution=False)
                seconds = time.perf_counter() - started if report_timing else None
            if not remote and getattr(owner, 'extensions', None) is not None:
                owner.extobject.post_solve_loop()
            certificates = tuple(ScenarioCertificate(r.scenario_id, r.candidate_id, r.status, r.objective)
                                 for r in local_results)
            if report_timing:
                # Piggyback elapsed durations on the existing certificate
                # exchange; no additional collective or per-scenario records.
                reports = hub.cylinder_comm.allgather((certificates, seconds))
                results = tuple(r for group, _ in reports for r in group)
                worker_times = tuple(seconds for group, seconds in reports if group)
            else:
                results = tuple(r for group in hub.cylinder_comm.allgather(certificates) for r in group)
                worker_times = None
            if not remote:
                coordinator.certify(candidate, results)
            elif any(r.status.value == 'unbounded' for r in results):
                coordinator.termination = 'unbounded_recourse'
            # By default the centered point certifies the reference. The
            # optional economic stage postpones that gate until its evaluation.
            certified_reference = (candidate.reference_eligible
                and not (candidate.source == 'startup_centered_xbar' and owner.options.get(
                    'stabilization_initial_reference_economic_lp', DEFAULTS['stabilization_initial_reference_economic_lp']))
                and all(r.status.value == 'optimal' for r in results))
            if certified_reference:
                if not reference_ready and len(channels) > 1 and hub.global_rank == 0:
                    global_toc('L-shaped: first reference certified; enabling heuristic search', True)
                reference_ready = True
            if average is not None and certified_reference:
                # Native master solves validate original rows already; affine
                # interpolation preserves them. Fractionality alone does not
                # disqualify a relaxation reference. No new Pyomo model scan.
                costs = {r.scenario_id: r.objective for r in results}
                if average.add(candidate.values,
                        owner.context.aggregate_recourse_costs(costs), candidate.source,
                        iteration=owner._lshaped_iteration):
                    references[0] = True
            if not remote and coordinator.incumbent_id == candidate.candidate_id:
                retain_anchor(owner, candidate, results, coordinator.anchor_version)
                objective = coordinator.upper if owner.is_minimizing else -coordinator.upper
                owner.update_best_solution_if_improving(objective)
                costs = {r.scenario_id: r.objective for r in results}
                incumbent = replace(candidate, outer_bound=None, phase='incumbent',
                    eta_values=owner.context.aggregate_recourse_costs(costs),
                    screening_values=(), screening_eta_values=())
                if len(channels) > 1:
                    references = [True] * len(channels)
            # Warm-up points seed stabilization only. Heuristic neighborhoods
            # use ordinary master solutions, without the margin restrictions.
            if (not i and candidate.phase not in ('incumbent', 'warmup', 'reference_refresh') and len(channels) > 1
                    and reference_ready):
                reference_point = replace(candidate, outer_bound=None,
                    values=candidate.screening_values or candidate.values,
                    eta_values=candidate.screening_eta_values or candidate.eta_values,
                    screening_values=(), screening_eta_values=())
                references[1:] = [True] * (len(channels)-1)
            retire_ids = aging[i].plan(candidate, coordinator.anchor_version)
            selected_cuts = owner.select_cuts(candidate)
            if getattr(owner.context, 'aggregation_groups', ()):
                selected_cuts = owner.aggregate_selected(candidate, selected_cuts)
            # Preserve one scalar reduction while distinguishing feasibility
            # separation (including pooled cuts at the raw screening point).
            local_separation = 2 if any(not cut.eta_coefficients for cut in selected_cuts) else int(bool(selected_cuts))
            alpha_feedback = None
            adaptive = (owner.options.get('stabilization_adaptive_alpha', DEFAULTS['stabilization_adaptive_alpha'])
                        and stabilized_candidate(candidate))
            cut_counts = None
            if adaptive or report_progress:
                # Same collective as ordinary separation, with three extra scalar
                # feedback lanes when adaptive, plus optional reporting counts.
                lanes = [local_separation == 2, local_separation != 0]
                if adaptive:
                    lanes.extend(owner._alpha_cut_feedback)
                if report_progress:
                    feasibility = sum(not cut.eta_coefficients for cut in selected_cuts)
                    lanes.extend((len(selected_cuts)-feasibility, feasibility))
                local = np.array(lanes, dtype='d')
                total = np.empty_like(local)
                hub.cylinder_comm.Allreduce(local, total, op=MPI.SUM)
                separation = 2 if total[0] else int(total[1] > 0)
                if adaptive:
                    alpha_feedback = total[2:5].tolist()
                if report_progress:
                    cut_counts = tuple(int(count) for count in total[-2:])
            else:
                separation = hub.cylinder_comm.allreduce(local_separation, op=MPI.MAX)
            has_rows = bool(separation)
            violated = has_rows or stabilized_candidate(candidate)
            expired = channel._on_leader(coordinator.expired)
            coordinator.observe(candidate, violated, heuristic=bool(i), recipient=i,
                recourse_feasible=separation != 2 and all(r.status.value == 'optimal' for r in results),
                results=results)
            # A stabilized no-cut trial requests ordinary separation next;
            # it is not progress that can reset the MIP-gap retry guard.
            coordinator.conclude(candidate, expired, has_rows)
            if not i and group_feedback is not None:
                group_feedback.observe(candidate, results, coordinator.iterations)
            _publish_bounds(hub, coordinator)
            # Warm-up objectives are not bounds; useful feasibility cuts can
            # leave both reported bounds unchanged without indicating a stall.
            if candidate.phase not in ('incumbent', 'warmup', 'reference_refresh'):
                if hub.determine_termination(screen_trace=False) and coordinator.termination is None:
                    coordinator.termination = 'optimal' if coordinator.gap_met() else 'stalled'
            if getattr(owner, 'extensions', None) is not None:
                owner.extobject.sync_with_spokes()
            if report_progress or report_timing:
                _report_evaluation(hub, coordinator, candidate, results, cut_counts, worker_times)
            # Incumbent-only evaluations can occur many times between main
            # rounds. Report those only when a certified bound has improved.
            if (hub.global_rank == 0
                    and (candidate.phase != 'incumbent'
                         or hub.latest_ib_char is not None or hub.latest_ob_char is not None)):
                hub.screen_trace()
            update = aging[i].limit > 0 and coordinator.termination is None and (has_rows or bool(retire_ids))
            if update:
                aging[i].stage(candidate, selected_cuts, retire_ids,
                    coordinator.anchor_version)
            channel.submit_evaluations(local_results, selected_cuts=selected_cuts)
            local_results = selected_cuts = ()
            decisions[i] = dict(kind='stop' if coordinator.termination else 'continue',
                result=coordinator.as_dict(include_first_stage=bool(coordinator.termination)),
                switch_to_mip=coordinator.switch_to_mip if not i else False)
            if candidate.phase == 'reference_refresh' and average is not None:
                # The reference bulk channel may still carry older means.
                # Couple this watermark to certification, not message arrival.
                decisions[i]['stabilization_average_count'] = average.count
            if not i and coordinator.retry_master_gap:
                decisions[i]['tighten_master_gap'] = True
            if alpha_feedback is not None:
                decisions[i]['alpha_feedback'] = alpha_feedback
            if not i and coordinator.switch_to_mip:
                decisions[i]['lp_switch_reason'] = coordinator.lp_switch_reason
            if update:
                decisions[i].update(cut_update_id=candidate.candidate_id, retire_cut_ids=retire_ids)
        if coordinator.termination is None and hub._on_leader(coordinator.expired):
            coordinator.termination = 'time_limit'
        if coordinator.termination is not None and incumbent_evaluator is not None:
            incumbent_evaluator.stop()
        for i, channel in enumerate(channels):
            recipient(i)
            if coordinator.termination is not None and not stopping[i]:
                decisions[i] = dict(kind='stop', result=coordinator.as_dict())
            if decisions[i] is not None and _control_idle(channel):
                channel.send_control(decisions[i])
                stopping[i] = decisions[i]['kind'] == 'stop'
                decisions[i] = None
            if (i and reference_ready and mip_notification_pending[i] and not stopping[i]
                    and _control_idle(channel)):
                channel.send_control(dict(kind='master_phase', phase='mip'))
                mip_notification_pending[i] = False
            if (references[i] and (not i or reference_ready)
                    and not stopping[i] and channel.reference_idle()):
                if i == 0 and average is not None:
                    # The main master needs the mean, not its own last x again.
                    # Send the latest total so coalescing cannot lose samples.
                    channel.send_reference(None, incumbent, average.snapshot())
                else:
                    if i and group_feedback is not None:
                        # Piggyback only on ordinary reference updates: feedback
                        # alone must not restart an active RENS/RINS search.
                        channel.send_reference(reference_point, incumbent, feedback=group_feedback.snapshot())
                    else:
                        channel.send_reference(reference_point, incumbent)
                references[i] = False
            if stopping[i]:
                # receive_candidate already progresses all fields; the next
                # round consumes any control that arrives after this check.
                if channel.outgoing_idle():
                    if stopped[i]:
                        aging[i].cancel_pending()
                    elif not drained[i]:
                        channel.send_control(dict(kind='hub_drained'))
                        drained[i] = True
        _publish_bounds(hub, coordinator)
        hub.send_boundsout()
        if all(stopped) and all(drained):
            if incumbent_evaluator is not None and not incumbent_evaluator.finish(hub.cylinder_comm):
                _pause()
                continue
            if coordinator.gap_met():
                coordinator.termination = 'optimal'
            hub.result = coordinator.as_dict()
            recipient(0)
            return
        _pause()


def _publish_bounds(hub, coordinator):
    """Publish only globally certified bounds, using standard source tracking."""
    sign = 1 if hub.opt.is_minimizing else -1
    if coordinator.lower is not None:
        hub.BestOuterBound = hub.OuterBoundUpdate(sign * coordinator.lower)
    if coordinator.upper is not None:
        char = INCUMBENT_SOURCE_CHARS.get(coordinator.incumbent_source, 'U')
        if coordinator.incumbent_owner:
            hub.BestInnerBound = hub.InnerBoundUpdate(sign * coordinator.upper,
                cls=LShapedIncumbentSpoke, idx=coordinator.incumbent_owner)
        else:
            hub.BestInnerBound = hub.InnerBoundUpdate(sign * coordinator.upper, char=char)
