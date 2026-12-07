###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# base class for hub and for spoke strata

import inspect
import logging
import math
import os
import pathlib
import random
import time
import warnings
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, List, Optional

import numpy as np
import pyomo.environ as pyo
from pyomo.common.collections import ComponentSet
from pyomo.opt import SolverFactory

import mpisppy.utils.sputils as sputils
from mpisppy import MPI
from mpisppy.extensions.extension import (
    INFER_BOUND,
    Extension,
    SubproblemSolveOutcome,
)
from mpisppy.opt.presolve import SPPresolve
from mpisppy.spbase import SPBase

logger = logging.getLogger("SPOpt")
logger.setLevel(logging.WARN)


def _record_termination_condition(subproblem, results):
    """Record termination metadata without requiring complete results."""
    try:
        subproblem._mpisppy_data.termination_condition = (
            None if results is None
            else str(results.solver.termination_condition))
    except (AttributeError, KeyError, IndexError):
        subproblem._mpisppy_data.termination_condition = None


class _SolveFailureStage(Enum):
    SOLVER_CALL = auto()
    RESULT_CLASSIFICATION = auto()
    SOLUTION_LOAD = auto()


@dataclass
class _SubproblemSolveAttempt:
    """State recorded by one call to an extension's ``subproblem_solve``."""

    results: Any = None
    classification: Optional[bool] = None
    outcome: Optional[SubproblemSolveOutcome] = None
    exception: Optional[BaseException] = None
    failure_stage: Optional[_SolveFailureStage] = None


@dataclass
class _SubproblemSolveInvocation:
    """Callable implementing one fully configured subproblem solve."""

    subproblem: Any
    solve_keyword_args: dict
    log_stream_path: Optional[str]
    outer_bound_only: bool
    need_solution: bool
    attempts: List[_SubproblemSolveAttempt] = field(
        default_factory=list, init=False)

    def __call__(self):
        attempt = _SubproblemSolveAttempt()
        self.attempts.append(attempt)

        try:
            # Keep the logging context and solver call under the same handler:
            # failures entering or leaving the context have historically been
            # treated as solver-call failures.
            with sputils.solver_log_stream(
                    self.log_stream_path, self.solve_keyword_args):
                attempt.results = self.subproblem._solver_plugin.solve(
                    self.subproblem,
                    **self.solve_keyword_args,
                    load_solutions=False,
                )
        except Exception as error:
            # The raw solve did not complete as a usable attempt. Clear prior
            # metadata before exposing the exception to an extension wrapper.
            _record_termination_condition(self.subproblem, None)
            attempt.exception = error
            attempt.failure_stage = _SolveFailureStage.SOLVER_CALL
            raise

        # Match solve_one's historical ordering: callbacks that classify or
        # load this attempt must see the termination condition it just produced.
        _record_termination_condition(self.subproblem, attempt.results)

        solution_available = False
        if not self.outer_bound_only:
            try:
                attempt.classification = sputils.not_good_enough_results(
                    attempt.results)
            except Exception as error:
                attempt.exception = error
                attempt.failure_stage = (
                    _SolveFailureStage.RESULT_CLASSIFICATION)
                raise

        if not self.outer_bound_only and not attempt.classification:
            try:
                if sputils.is_persistent(
                        self.subproblem._solver_plugin):
                    self.subproblem._solver_plugin.load_vars()
                else:
                    self.subproblem.solutions.load_from(attempt.results)
            except Exception as error:
                if self.need_solution:
                    attempt.exception = error
                    attempt.failure_stage = _SolveFailureStage.SOLUTION_LOAD
                    raise
            else:
                solution_available = True

        # Preserve the established default behavior for classified failures:
        # their bounds are unavailable unless an extension explicitly asks
        # SPOpt to infer them from the non-optimal results object.
        bound_value = (
            INFER_BOUND
            if self.outer_bound_only or not attempt.classification
            else None
        )
        attempt.outcome = SubproblemSolveOutcome(
            attempt.results,
            solution_available=solution_available,
            outer_bound=bound_value,
            inner_bound=bound_value,
        )
        return attempt.outcome

    def attempt_for_exception(self, error):
        for attempt in reversed(self.attempts):
            if attempt.exception is error:
                return attempt
        return None

    def classification_for_results(self, results):
        for attempt in reversed(self.attempts):
            if (
                attempt.results is results
                and attempt.classification is not None
            ):
                return attempt.classification
        return None

@dataclass(frozen=True)
class _SolveExecution:
    """Normalized result of invoking the configured subproblem solve."""

    subproblem_solve: _SubproblemSolveInvocation
    outcome: SubproblemSolveOutcome
    solver_exception: Optional[BaseException] = None
    deferred_exception: Optional[BaseException] = None

    @property
    def results(self):
        return self.outcome.results


class SPOpt(SPBase):
    """ Defines optimization methods for hubs and spokes """

    def __init__(
            self,
            options,
            all_scenario_names,
            scenario_creator,
            scenario_denouement=None,
            all_nodenames=None,
            mpicomm=None,
            extensions=None,
            extension_kwargs=None,
            scenario_creator_kwargs=None,
            variable_probability=None,
            E1_tolerance=1e-5,
            *,
            local_scenarios=None,
            defer_presolve=False,
    ):
        super().__init__(
            options,
            all_scenario_names,
            scenario_creator,
            scenario_denouement=scenario_denouement,
            all_nodenames=all_nodenames,
            mpicomm=mpicomm,
            scenario_creator_kwargs=scenario_creator_kwargs,
            variable_probability=variable_probability,
            local_scenarios=local_scenarios,
        )
        self._save_active_objectives()
        # Algorithms with a separate preparation communicator can defer the
        # shared presolve pass until all scenario owners participate. Preserve
        # options['presolve'] for extension configuration in that case.
        if options.get("presolve", False) and not defer_presolve:
            # NOTE: This creates another representation
            #       of each scenario subproblem in C++
            #       to presolve the model on. For large
            #       models, it is imperative we allow this
            #       object to get garbage collected to
            #       free the memory the C++ model uses.
            SPPresolve(self, options.get("presolve_options",None)).presolve()
        self._create_fixed_nonant_cache()

        # solver_options_layers is the source of truth for
        # per-iteration solver options; _effective_solver_options(k)
        # folds them and overlays current_solver_options as a final
        # "dynamic overrides" layer (back-compat path for external
        # mutators).
        self.solver_options_layers = list(options.get("solver_options_layers") or [])
        if not self.solver_options_layers:
            # Caller bypassed cfg_vanilla and supplied only the legacy
            # iter0/iterk dicts (tests, ciutils, examples/hydro
            # fixtures). Synthesize the equivalent layers so the fold
            # matches what the legacy dicts described.
            _iter0_dict = options.get("iter0_solver_options") or {}
            _iterk_dict = options.get("iterk_solver_options") or {}
            if (_iter0_dict or _iterk_dict) and self.cylinder_rank == 0:
                # One print per cylinder (hub plus each spoke);
                # without the gate every MPI rank would emit its own
                # first-occurrence copy, flooding HPC runs.
                warnings.warn(
                    "Constructing PHBase with options['iter0_solver_options'] "
                    "and/or options['iterk_solver_options'] is deprecated. "
                    "Build options['solver_options_layers'] instead "
                    "(typically via mpisppy.utils.cfg_vanilla.shared_options "
                    "or sputils.solver_options_layer). The legacy dicts are "
                    "still honored for now.",
                    DeprecationWarning,
                    stacklevel=2,
                )
            if _iter0_dict:
                self.solver_options_layers.append(
                    sputils.solver_options_layer("iter0", _iter0_dict))
            if _iterk_dict:
                self.solver_options_layers.append(
                    sputils.solver_options_layer("iterk", _iterk_dict))
        # Reserved layer for runtime-adaptive extensions (Gapper
        # auto-mode writes its mipgap into this layer's options
        # dict). Appended last so the fold of solver_options_layers
        # picks it up after every CLI-configured layer.
        self._dynamic_solver_options_layer = sputils.solver_options_layer(
            "default", {})
        self.solver_options_layers.append(
            self._dynamic_solver_options_layer)
        # Back-compat dynamic-overrides dict. New code should write
        # into _dynamic_solver_options_layer["options"] instead.
        self.current_solver_options = {}

        self.extensions = extensions
        self.extension_kwargs = extension_kwargs

        self._subproblem_solve_index = {}

        if self.options.get("solver_log_dir", None):
            if self.global_rank == 0:
                # create the directory if not there
                directory = self.options["solver_log_dir"]
                try:
                    pathlib.Path(directory).mkdir(parents=True, exist_ok=False)
                except FileExistsError:
                    raise FileExistsError(f"solver-log-dir={directory} already exists!")

        if (self.extensions is not None):
            if self.extension_kwargs is None:
                self.extobject = self.extensions(self)
            else:
                self.extobject = self.extensions(
                    self, **self.extension_kwargs
                )

    def _check_staleness(self, s):
        # check for staleness in *scenario* s
        # Look at the feasible scenarios. If we have any stale non-anticipative
        # variables, complain. Otherwise the user will hit this issue later when
        # we attempt to access the variables `value` attribute (see Issue #170).
        for v in s._mpisppy_data.nonant_indices.values():
            if (not v.fixed) and v.stale:
                if self.is_zero_prob(s, v) and v._value is None:
                    raise RuntimeError(
                            f"Non-anticipative zero-probability variable {v.name} "
                            f"on scenario {s.name} reported as stale and has no value. "
                             "Zero-probability variables must have a value (e.g., fixed).")
                else:
                    try:
                        float(pyo.value(v))
                    except Exception:
                        raise RuntimeError(
                            f"Non-anticipative variable {v.name} on scenario {s.name} "
                            "reported as stale. This usually means this variable "
                            "did not appear in any (active) components, and hence "
                            "was not communicated to the subproblem solver. ")


    def _subproblem_file_stem(self, k):
        """Filename stem for per-subproblem output files.

        Shared by the solver-log path (solve_one) and the IIS path
        (write_iis_on_xhatter_infeasible) so their naming conventions
        stay in sync. `k` is a subproblem name or scenario-tree node name.
        """
        return f"{self._get_cylinder_name()}_{k}"


    def _effective_solver_options(self, k):
        """Effective solver options for iteration *k*.

        Folds solver_options_layers (each layer's "when" predicate
        decides whether it applies at iteration k; last write wins
        per key), then overlays self.current_solver_options as a
        final "dynamic overrides" layer so Gapper auto-mode mutations
        (legacy path) continue to surface in the solve.

        Args:
            k (int): iteration number (0 for iter0).

        Returns:
            dict: merged options for the solver.
        """
        folded = sputils.fold_solver_options_layers(
            self.solver_options_layers, k)
        if self.current_solver_options:
            folded.update(self.current_solver_options)
        return folded


    def _run_subproblem_solve(
            self, s, solve_keyword_args, log_stream_path, *,
            outer_bound_only, need_solution):
        """Invoke the configured solve and normalize its escaped state."""
        subproblem_solve = _SubproblemSolveInvocation(
            subproblem=s,
            solve_keyword_args=solve_keyword_args,
            log_stream_path=log_stream_path,
            outer_bound_only=outer_bound_only,
            need_solution=need_solution,
        )

        try:
            if self.extensions is None:
                outcome = subproblem_solve()
            else:
                outcome = self.extobject.solve_subproblem(
                    s,
                    subproblem_solve,
                    outer_bound_only=outer_bound_only,
                )
        except Exception as error:
            failed_attempt = subproblem_solve.attempt_for_exception(error)
            if failed_attempt is None:
                # Exceptions from extension logic or result processing are not
                # solver failures and must not be retried.
                raise
            if (
                failed_attempt.failure_stage
                is _SolveFailureStage.SOLVER_CALL
            ):
                results = None
                solver_exception = error
                deferred_exception = None
            elif failed_attempt.failure_stage in (
                    _SolveFailureStage.RESULT_CLASSIFICATION,
                    _SolveFailureStage.SOLUTION_LOAD,
            ):
                results = failed_attempt.results
                solver_exception = None
                deferred_exception = error
            else:
                raise
            outcome = SubproblemSolveOutcome(
                results,
                solution_available=False,
                outer_bound=INFER_BOUND,
                inner_bound=INFER_BOUND,
            )
        else:
            if not isinstance(outcome, SubproblemSolveOutcome):
                raise TypeError(
                    "solve_subproblem must return SubproblemSolveOutcome")
            results = outcome.results
            # An override may deliberately catch a failed subproblem solve,
            # classification, or load and provide its own final outcome.
            solver_exception = None
            deferred_exception = None

        return _SolveExecution(
            subproblem_solve=subproblem_solve,
            outcome=outcome,
            solver_exception=solver_exception,
            deferred_exception=deferred_exception,
        )


    def _apply_outer_bound_only_outcome(
            self, s, execution, gripe):
        # No solution is loaded, so the Vars still hold whatever they held
        # before this solve. Record that explicitly for staleness checks and
        # PRIOR_SOLUTION warmstarts.
        s._mpisppy_data.solution_available = False

        # A subproblem stopped by a time limit or gap can still report the
        # bound requested here, so use no_outer_bound_results rather than
        # not_good_enough_results.
        outer_bound = execution.outcome.outer_bound
        if outer_bound is INFER_BOUND:
            outer_bound = None
            if not sputils.no_outer_bound_results(execution.results):
                try:
                    if self.is_minimizing:
                        outer_bound = execution.results.Problem[0].Lower_bound
                    else:
                        outer_bound = execution.results.Problem[0].Upper_bound
                except Exception:
                    # Not a solve already known to be bound-less, so this is
                    # a surprise and not a routine outcome.
                    print (f"[{self._get_cylinder_name()}] Outer bound not found for scenario {s.name}")
                    print ("status=", execution.results.solver.status)
                    print ("TerminationCondition=",
                           execution.results.solver.termination_condition)
                    raise

        if outer_bound is None:
            # The outer bound was cleared before the solve. Leaving it as None
            # lets Ebound's missing-bound check fire.
            if gripe:
                print (f"[{self._get_cylinder_name()}] No outer bound for scenario {s.name}")
                if execution.results is not None:
                    print ("status=", execution.results.solver.status)
                    print ("TerminationCondition=",
                           execution.results.solver.termination_condition)
            if execution.solver_exception is not None:
                raise execution.solver_exception
        else:
            s._mpisppy_data.outer_bound = outer_bound


    def _apply_failed_solve_outcome(
            self, s, execution, *, gripe):
        # A failed subproblem solve computed no bound, so outer_bound stays at
        # the None assigned before the solve. A replacement extension may
        # report usable state explicitly or ask for bounds to be inferred.
        outcome = execution.outcome
        results = execution.results
        s._mpisppy_data.solution_available = outcome.solution_available
        if outcome.outer_bound is INFER_BOUND:
            outer_bound = None
            if not sputils.no_outer_bound_results(results):
                if self.is_minimizing:
                    outer_bound = results.Problem[0].Lower_bound
                else:
                    outer_bound = results.Problem[0].Upper_bound
            s._mpisppy_data.outer_bound = outer_bound
        elif outcome.outer_bound is not INFER_BOUND:
            s._mpisppy_data.outer_bound = outcome.outer_bound

        if outcome.inner_bound is INFER_BOUND:
            if results is None:
                inner_bound = None
            elif self.is_minimizing:
                inner_bound = results.Problem[0].Upper_bound
            else:
                inner_bound = results.Problem[0].Lower_bound
            s._mpisppy_data.inner_bound = inner_bound
        elif outcome.inner_bound is not INFER_BOUND:
            s._mpisppy_data.inner_bound = outcome.inner_bound

        reported_bound = (
            s._mpisppy_data.outer_bound is not None
            or s._mpisppy_data.inner_bound is not None
        )
        if gripe and not outcome.solution_available and not reported_bound:
            print (f"[{self._get_cylinder_name()}] Solve failed for scenario {s.name}")
            if results is not None:
                print ("status=", results.solver.status)
                print ("TerminationCondition=",
                       results.solver.termination_condition)
            elif execution.solver_exception is not None:
                print("no results object, so solving agin with tee=True")
                solve_keyword_args = (
                    execution.subproblem_solve.solve_keyword_args)
                solve_keyword_args["tee"] = True
                with sputils.solver_log_stream(
                        execution.subproblem_solve.log_stream_path,
                        solve_keyword_args):
                    s._solver_plugin.solve(
                        s,
                        **solve_keyword_args,
                        load_solutions=False,
                    )
            else:
                print("no results object")

        if execution.solver_exception is not None:
            raise execution.solver_exception


    def _apply_successful_solve_outcome(self, s, execution):
        outcome = execution.outcome
        results = execution.results
        s._mpisppy_data.solution_available = outcome.solution_available
        if outcome.outer_bound is INFER_BOUND:
            if self.is_minimizing:
                s._mpisppy_data.outer_bound = results.Problem[0].Lower_bound
            else:
                s._mpisppy_data.outer_bound = results.Problem[0].Upper_bound
        else:
            s._mpisppy_data.outer_bound = outcome.outer_bound

        if outcome.inner_bound is INFER_BOUND:
            if self.is_minimizing:
                s._mpisppy_data.inner_bound = results.Problem[0].Upper_bound
            else:
                s._mpisppy_data.inner_bound = results.Problem[0].Lower_bound
        else:
            s._mpisppy_data.inner_bound = outcome.inner_bound


    def _apply_subproblem_solve_outcome(
            self, s, execution, *, gripe):
        if execution.subproblem_solve.outer_bound_only:
            self._apply_outer_bound_only_outcome(s, execution, gripe)
        else:
            results_not_good_enough = (
                execution.subproblem_solve.classification_for_results(
                    execution.results))
            if results_not_good_enough is None:
                results_not_good_enough = (
                    sputils.not_good_enough_results(execution.results))

            if results_not_good_enough:
                self._apply_failed_solve_outcome(
                    s,
                    execution,
                    gripe=gripe,
                )
            else:
                self._apply_successful_solve_outcome(s, execution)

        # TBD: get this ready for IPopt (e.g., check incumbent_prob every time)
        if s._mpisppy_data.solution_available:
            self._check_staleness(s)


    def solve_one(self, solver_options, k, s,
                  dtiming=False,
                  gripe=False,
                  tee=False,
                  verbose=False,
                  disable_pyomo_signal_handling=False,
                  update_objective=True,
                  need_solution=True,
                  warmstart=sputils.WarmstartStatus.FALSE,
                  *,
                  outer_bound_only=False,
                  return_outcome=False,
                  ):
        """ Solve one subproblem.

        Args:
            solver_options (dict or None):
                The scenario solver options.
            k (str):
                Subproblem name.
            s (ConcreteModel with appendages):
                The subproblem to solve.
            dtiming (boolean, optional):
                If True, reports timing values. Default False.
            gripe (boolean, optional):
                If True, outputs a message when a solve fails. Default False.
            tee (boolean, optional):
                If True, displays solver output. Default False.
            verbose (boolean, optional):
                If True, displays verbose output. Default False.
            disable_pyomo_signal_handling (boolean, optional):
                True for asynchronous PH; ignored for persistent solvers.
                Default False.
            update_objective (boolean, optional):
                If True, and a persistent solver is used, update
                the persistent solver's objective
            need_solution (boolean, optional):
                If True, raises an exception if a solution is not available.
                Default True
            warmstart (bool, optional):
                If True, warmstart the subproblem solves. Default False.
            outer_bound_only (boolean, optional):
                If True, populate outer_bound *only*; no solution is loaded, so
                need_solution must be False. If the solve reports no bound,
                outer_bound is cleared to None rather than left at its previous
                value: a stale bound cannot be mixed with fresh ones in the
                expectation that Ebound forms.
                Keyword-only. Default False.
            return_outcome (boolean, optional):
                Return the final SubproblemSolveOutcome instead of elapsed
                time. Pyomo solves only. This lets certificate-producing
                algorithms inspect the final extension-managed solve without
                retaining large SolverResults on every scenario. Default False.

        Note:
            The subproblem's outer_bound is cleared before the solve is
            dispatched, on the agnostic path as well as the Pyomo one, so a
            solve that reports no bound leaves None behind rather than the
            bound some earlier solve computed. A guest's solve callout is held
            to the same contract: record a bound when the solve produces one.

        Returns:
            float or SubproblemSolveOutcome:
                Pyomo solve time in seconds, or the requested final outcome.
        """


        def _vb(msg):
            if verbose and self.cylinder_rank == 0:
                print ("(rank0) " + msg)
        # Not an assert: python -O strips those, and this guard earns its keep
        # exactly there. It is what catches a caller that slid an argument into
        # outer_bound_only, whose silent form is bound-only solves in code that
        # needs the solution.
        if need_solution and outer_bound_only:
            raise ValueError(
                f"solve_one for scenario {s.name} got outer_bound_only=True "
                "with need_solution=True; if you only need the outer bound, "
                "you don't need the solution, so pass need_solution=False")
        if return_outcome and getattr(self, 'Ag', None) is not None:
            raise ValueError('return_outcome requires the Pyomo solve path')
        # if using a persistent solver plugin,
        # re-compile the objective due to changed weights and x-bars
        # high variance in set objective time (Feb 2023)?
        if update_objective and (sputils.is_persistent(s._solver_plugin)):
            set_objective_start_time = time.time()
            active_objective = sputils.find_active_objective(s)
            s._solver_plugin.set_objective(active_objective)
            set_objective_time = time.time() - set_objective_start_time
        else:
            set_objective_time = 0

        if self.extensions is not None:
            results = self.extobject.pre_solve(s)

        solve_start_time = time.time()

        # Switch the solver's log destination BEFORE writing other
        # solver options. For persistent Gurobi, setParam writes a
        # "Set parameter X to value Y" line at parameter-set time to
        # whatever LogFile is currently active. If we set MIPGap and
        # other options first and then redirect LogFile, the
        # parameter-set lines for THIS iteration land in the PREVIOUS
        # iteration's still-open log file — which mis-attributes
        # parameters to the wrong iteration and breaks log-driven
        # debugging of per-iteration options.
        solve_keyword_args = dict()
        log_path = None
        log_stream_path = None
        if self.options.get("solver_log_dir", None):
            if k not in self._subproblem_solve_index:
                self._subproblem_solve_index[k] = 0
            dir_name = self.options["solver_log_dir"]
            file_name = f"{self._subproblem_file_stem(k)}_{self._subproblem_solve_index[k]}.log"
            log_path = os.path.join(dir_name, file_name)
            if getattr(self, "Ag", None) is not None:
                # The guest does the solve, not s._solver_plugin, so the
                # host plugin's log mechanism does not apply; hand the guest
                # the path.
                solve_keyword_args["logfile"] = log_path
            else:
                log_stream_path = sputils.set_solver_log_file(
                    s._solver_plugin, self.options.get("solver_name"),
                    log_path, solve_keyword_args)
            self._subproblem_solve_index[k] += 1

        if (solver_options):
            # Translate canonical option keys to the solver's native
            # spelling at the latest moment, so stored options on
            # PHBase / spokes remain solver-agnostic.
            translated_options = sputils.translate_solver_options(
                solver_options, self.options.get("solver_name"))
            _vb("Using sub-problem solver options="
                + str(translated_options))
            for option_key,option_value in translated_options.items():
                s._solver_plugin.options[option_key] = option_value

        if self.cylinder_rank == 0:
            if tee is not None and tee is True:
                solve_keyword_args["tee"] = True
        if (sputils.is_persistent(s._solver_plugin)):
            solve_keyword_args["save_results"] = False
        if self.options.get("warmstart_subproblems", False):
            if warmstart == sputils.WarmstartStatus.USER_SOLUTION:
                warmstart = self.options.get("user_warmstart", False)
            elif warmstart == sputils.WarmstartStatus.PRIOR_SOLUTION:
                warmstart = getattr(s._mpisppy_data, "solution_available", False)
            else:
                assert isinstance(warmstart, (sputils.WarmstartStatus, bool))
                warmstart = bool(warmstart)
            solve_keyword_args["warmstart"] = warmstart
        if disable_pyomo_signal_handling:
            # solve_keyword_args["use_signal_handling"] = False
            pass

        # Whatever outer bound this subproblem holds came from an earlier
        # solve, so it stops describing the subproblem the moment this one
        # starts. Clearing it here makes "this solve produced no bound" the
        # outcome a path has to overwrite, rather than one every path has to
        # remember to write, and it is the only way to cover the agnostic
        # branch below: a guest records a bound when its solve succeeds and
        # returns without touching one when it fails (pyomo_guest, ampl_guest
        # and gams_guest all do), and a guest written outside this repo cannot
        # be fixed here at all.
        #
        # Keeping the previous value would be wrong even though it was a valid
        # bound when it was computed: Ebound sums p_s * outer_bound_s across
        # scenarios, and a Lagrangian bound is only valid as a *sum* when every
        # scenario uses weights from one generation satisfying
        # sum_s p_s W_s = 0. Mixing a stale bound with fresh ones gives
        # sum_s p_s L_s(W'_s) <= OPT + (sum_s p_s W'_s)^T xbar*, whose trailing
        # term does not vanish -- so the result is not an outer bound at all,
        # and nothing downstream can tell. None instead lets Ebound's
        # missing-bound check fire and the spoke decline to send.
        #
        # Every branch below that reaches a bound assigns one, so a solve with
        # a bound to report does not lose it.
        s._mpisppy_data.outer_bound = None

        Ag = getattr(self, "Ag", None)  # agnostic
        # Keep Python records buffered until all outcome handling completes.
        # In particular, a legacy solver may recreate its logfile during the
        # gripe=True diagnostic retry in _apply_failed_solve_outcome.
        with sputils.solver_log_python_logging(log_path):
            if Ag is not None:
                if self.extensions is not None:
                    if hasattr(self.extobject, "_solve_subproblem_extension"):
                        solve_extension = (
                            self.extobject._solve_subproblem_extension)
                    else:
                        solve_extension = self.extobject
                    if (
                        solve_extension is not None
                        and type(solve_extension).solve_subproblem
                        is not Extension.solve_subproblem
                    ):
                        raise RuntimeError(
                            "solve_subproblem overrides are not supported with "
                            "Agnostic solves; choose one solve-replacement "
                            "mechanism")
                assert not disable_pyomo_signal_handling, "Not thinking about agnostic APH yet"
                kws = {"s": s, "solve_keyword_args": solve_keyword_args, "gripe": gripe, "tee": tee, "need_solution": need_solution}
                Ag.callout_agnostic(kws)  # not going to use the return values
            else:
                #  didcallout = False  (returned true by the callout, but not used)
                execution = self._run_subproblem_solve(
                    s,
                    solve_keyword_args=solve_keyword_args,
                    log_stream_path=log_stream_path,
                    outer_bound_only=outer_bound_only,
                    need_solution=need_solution,
                )
                results = execution.results

                # Record this before raising a deferred classification or loading
                # exception so callers retain the solver's termination metadata.
                _record_termination_condition(s, results)

                # Keep solution-loading failures outside the solver-failure path,
                # matching solve_one's established behavior: retain the solve's
                # termination metadata and do not retry or alter availability.
                if execution.deferred_exception is not None:
                    raise execution.deferred_exception

                self._apply_subproblem_solve_outcome(
                    s,
                    execution,
                    gripe=gripe,
                )

        # end of Agnostic bypass

        # Time capture moved down August 2023
        pyomo_solve_time = time.time() - solve_start_time

        if self.extensions is not None:
            self.extobject.post_solve(s, results)

        if return_outcome:
            return execution.outcome
        return pyomo_solve_time + set_objective_time  # set_objective_time added Feb 2023


    def solve_loop(self, solver_options=None,
                   dtiming=False,
                   gripe=False,
                   disable_pyomo_signal_handling=False,
                   tee=False,
                   verbose=False,
                   need_solution=True,
                   warmstart=sputils.WarmstartStatus.FALSE,
                   *,
                   outer_bound_only=False,
                   ):
        """ Loop over `local_scenarios` and solve them in a manner
        dictated by the arguments.

        In addition to changing the Var values in the scenarios, this function
        also updates the `_PySP_feas_indictor` to indicate which scenarios were
        feasible/infeasible.

        Args:
            solver_options (dict, optional):
                The scenario solver options.
            dtiming (boolean, optional):
                If True, reports solve timing information. Default is False.
            gripe (boolean, optional):
                If True, output a message when a solve fails. Default is False.
            disable_pyomo_signal_handling (boolean, optional):
                True for asynchronous PH; ignored for persistent solvers.
                Default False.
            tee (boolean, optional):
                If True, displays solver output. Default False.
            verbose (boolean, optional):
                If True, displays verbose output. Default False.
            need_solution (boolean, optional):
                If True, raises an exception if a solution is not available.
                Default True
            warmstart (bool, optional):
                If True, warmstart the subproblem solves. Default False.
            outer_bound_only (boolean, optional):
                If True, populate outer_bound *only*; no solution is loaded, so
                need_solution must be False. If the solve reports no bound,
                outer_bound is cleared to None rather than left at its previous
                value: a stale bound cannot be mixed with fresh ones in the
                expectation that Ebound forms.
                Keyword-only. Default False.
        """

        """ Developer notes:

        This function assumes that every scenario already has a
        `_solver_plugin` attached.

        I am not sure what happens with solver_options None for a persistent
        solver. Do options persist?

        set_objective takes care of W and prox changes.
        """
        def _vb(msg):
            if verbose and self.cylinder_rank == 0:
                print ("(rank0) " + msg)
        _vb("Entering solve_loop function.")
        logger.debug(f"  early solve_loop for rank={self.cylinder_rank}")

        if self.extensions is not None:
            self.extobject.pre_solve_loop()

        pyomo_solve_times = list()
        for k,s in self.local_scenarios.items():
            logger.debug(f"  in loop solve_loop k={k}, rank={self.cylinder_rank}")
            if tee:
                print(f"Tee solve for {k} on global rank {self.global_rank}")
            pyomo_solve_times.append(
                self.solve_one(
                    solver_options,
                    k,
                    s,
                    dtiming=dtiming,
                    verbose=verbose,
                    tee=tee,
                    gripe=gripe,
                    disable_pyomo_signal_handling=disable_pyomo_signal_handling,
                    need_solution=need_solution,
                    outer_bound_only=outer_bound_only,
                    warmstart=warmstart,
                )
            )

        if self.extensions is not None:
            self.extobject.post_solve_loop()

        if dtiming:
            all_pyomo_solve_times = self.mpicomm.gather(pyomo_solve_times, root=0)
            if self.cylinder_rank == 0:
                apst = [pst for l_pst in all_pyomo_solve_times for pst in l_pst]
                print("Pyomo solve times (seconds):")
                print(f"\tmin={np.min(apst):4.2f}@{np.argmin(apst)} mean={np.mean(apst):4.2f} "
                      f"max={np.max(apst):4.2f}@{np.argmax(apst)}")


    def Eobjective(self, verbose=False):
        """ Compute the expected objective function across all scenarios.

        Note:
            Assumes the optimization is done beforehand,
            therefore DOES NOT CHECK FEASIBILITY or NON-ANTICIPATIVITY!
            This method uses whatever the current value of the objective
            function is.

        Args:
            verbose (boolean, optional):
                If True, displays verbose output. Default False.

        Returns:
            float:
                The expected objective function value
        """
        local_Eobjs = []
        for k,s in self.local_scenarios.items():
            objfct = self.saved_objectives[k]  # if bundling?
            Ag = getattr(self, "Ag", None)
            if Ag is None:
                local_Eobjs.append(s._mpisppy_probability * pyo.value(objfct))
            else:
                # Agnostic will have attached the objective (and doesn't bundle as of Aug 2023)
                local_Eobjs.append(s._mpisppy_probability * s._mpisppy_data.inner_bound)
            if verbose:
                print ("caller", inspect.stack()[1][3])
                print (f"E_Obj Scenario {k}, prob={s._mpisppy_probability}, Obj={pyo.value(objfct)}, ObjExpr={objfct.expr}")

        local_Eobj = np.array([math.fsum(local_Eobjs)])
        global_Eobj = np.zeros(1)
        self.mpicomm.Allreduce(local_Eobj, global_Eobj, op=MPI.SUM)

        return global_Eobj[0]


    def Ebound(self, verbose=False, extra_sum_terms=None):
        """ Compute the expected outer bound across all scenarios.

        Note:
            Assumes the optimization is done beforehand.
            Uses whatever bound is currently  attached to the subproblems.

        Args:
            verbose (boolean):
                If True, displays verbose output. Default False.
            extra_sum_terms: (None or iterable)
                If iterable, additional terms to put in the floating-point
                sum reduction

        Returns:
            float or None:
                The expected objective outer bound, or None if any scenario is
                missing its outer bound (see below).
        """
        # A subproblem whose latest solve produced no outer bound holds None
        # ("not computed"), not a number. The expectation over scenarios cannot
        # be formed if any scenario is missing its bound, so report None -- which
        # callers treat as "no bound to offer" -- rather than folding a
        # placeholder into the sum. The check is collective: a missing bound on
        # any rank spoils the global expectation, and every rank must agree to
        # return None (or not) so the Allreduce below stays matched.
        local_missing = np.array(
            [any(s._mpisppy_data.outer_bound is None
                 for s in self.local_scenarios.values())],
            dtype='d')
        global_missing = np.zeros(1)
        self.mpicomm.Allreduce(local_missing, global_missing, op=MPI.MAX)
        if global_missing[0]:
            return (None, None) if extra_sum_terms is not None else None

        local_Ebounds = []
        for k,s in self.local_scenarios.items():
            logger.debug(f"  in loop Ebound k={k}, rank={self.cylinder_rank}")
            try:
                eb = s._mpisppy_probability * float(s._mpisppy_data.outer_bound)
            except:
                print(f"eb calc failed for {s._mpisppy_probability} * {s._mpisppy_data.outer_bound}")
                raise
            local_Ebounds.append(eb)
            if verbose:
                print ("caller", inspect.stack()[1][3])
                print (f"E_Bound Scenario {k}, prob={s._mpisppy_probability}, bound={s._mpisppy_data.outer_bound}")

        if extra_sum_terms is not None:
            local_Ebound_list = [math.fsum(local_Ebounds)] + list(extra_sum_terms)
        else:
            local_Ebound_list = [math.fsum(local_Ebounds)]

        local_Ebound = np.array(local_Ebound_list)
        global_Ebound = np.zeros(len(local_Ebound_list))

        self.mpicomm.Allreduce(local_Ebound, global_Ebound, op=MPI.SUM)

        if extra_sum_terms is None:
            return global_Ebound[0]
        else:
            return global_Ebound[0], global_Ebound[1:]


    def _update_E1(self):
        """ Add up the probabilities of all scenarios using a reduce call.
            then attach it to the PH object as a float.
        """
        localP = np.zeros(1, dtype='d')
        globalP = np.zeros(1, dtype='d')

        for k,s in self.local_scenarios.items():
            localP[0] +=  s._mpisppy_probability

        self.mpicomm.Allreduce([localP, MPI.DOUBLE],
                           [globalP, MPI.DOUBLE],
                           op=MPI.SUM)

        self.E1 = float(globalP[0])


    def incumbent_prob(self):
        """ Compute the total probability of all scenarios with a solution available.

        This function can be used to check whether all scenarios have a solution available
        by comparing the return value to one.

        Note:
            This function assumes the scenarios have a boolean
            `_mpisppy_data.solution_available` attribute.

        Returns:
            float:
                Sum of the scenario probabilities over all scenarios with an available solution.
                This value equals E1 if all scenarios have a solution available.
        """

        # locals[0] is E_feas and locals[1] is E_1
        localP = np.zeros(1, dtype='d')
        globalP = np.zeros(1, dtype='d')

        for k,s in self.local_scenarios.items():
            if s._mpisppy_data.solution_available:
                localP[0] += s._mpisppy_probability

        self.mpicomm.Allreduce([localP, MPI.DOUBLE],
                           [globalP, MPI.DOUBLE],
                           op=MPI.SUM)

        return float(globalP[0])


    def no_incumbent_prob(self):
        """ Sum the total probability for all scenarios with no solution available.

        Note:
            This function assumes the scenarios have a boolean
            `_mpisppy_data.solution_available` attribute.

        Returns:
            float:
                Sum of the scenario probabilities over all scenarios with no solution available.
                This value equals 0 if all scenarios are feasible and have a solution available.
        """

        localP = np.zeros(1, dtype='d')
        globalP = np.zeros(1, dtype='d')

        for k,s in self.local_scenarios.items():
            if not s._mpisppy_data.solution_available:
                localP[0] += s._mpisppy_probability

        self.mpicomm.Allreduce([localP, MPI.DOUBLE],
                           [globalP, MPI.DOUBLE],
                           op=MPI.SUM)

        return float(globalP[0])


    def _base_solver_name(self):
        """The configured solver name with a persistent/direct suffix
        stripped (e.g. ``gurobi_persistent`` -> ``gurobi``), since the
        IIS facilities want the base solver."""
        name = self.options.get("solver_name") or ""
        for suffix in ("_persistent", "_direct"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name


    def _resolve_iis_method(self):
        """Resolve the ``xhatter_iis_method`` option, expanding ``auto``.

        ``auto`` picks ``ilp`` when the configured solver is one of the
        commercial solvers with a native IIS engine (cplex/gurobi/xpress),
        otherwise ``explanation`` (which works with any solver).
        """
        method = self.options.get("xhatter_iis_method", "auto")
        if method == "auto":
            if self._base_solver_name() in ("cplex", "gurobi", "xpress"):
                return "ilp"
            return "explanation"
        return method


    def write_iis_on_xhatter_infeasible(self, model=None, label=None):
        """Emit an IIS for an infeasible xhatter subproblem, at most once.

        Opt-in via ``options['xhatter_write_iis']``. An xhatter
        (incumbent-finder) fixes the non-anticipative variables at a
        candidate solution and solves every scenario subproblem; when one
        is infeasible the candidate is silently rejected. For a model that
        is supposed to have (relatively) complete recourse, that silence
        hides a model or data bug. This writes an IIS (irreducible
        infeasible set) for the offending subproblem via
        ``pyomo.contrib.iis`` to expose it.

        Fires AT MOST ONCE per cylinder (per MPI rank): a guard on this
        object prevents any repeat, so the (expensive) IIS computation
        cannot turn into a per-iteration storm. In a parallel run you may
        therefore get up to one IIS file per rank that hit an infeasible
        local scenario, each named by its scenario. See doc/src/iis.rst.

        Never raises: any failure is reported and the guard is set anyway.

        Args:
            model (ConcreteModel or Block, optional): the infeasible model
                to explain. When None, the first local scenario with no
                solution available is used.
            label (str, optional): name used in the output file name;
                defaults to the scenario name when ``model`` is None.

        NOTE:
            Must be called while the offending model still carries the
            infeasible configuration (e.g. before ``_restore_nonants``),
            because the IIS facility re-solves the model.
        """
        if not self.options.get("xhatter_write_iis", False):
            return
        if getattr(self, "_xhatter_iis_written", False):
            return

        if model is None:
            for k, s in self.local_scenarios.items():
                if not s._mpisppy_data.solution_available:
                    model, label = s, k
                    break
            else:
                # No infeasible local scenario on this rank: do NOT trip
                # the guard, so a later infeasibility on this rank can
                # still be explained (the offending scenario may live on
                # another rank this time).
                return

        # Trip the guard before the work, so neither a failure nor an
        # expensive success can ever be retried.
        self._xhatter_iis_written = True
        try:
            self._emit_iis(model, label)
        except Exception as e:
            print(f"[{self._get_cylinder_name()}] IIS emission for {label} "
                  f"failed: {e}")


    def _emit_iis(self, model, label):
        """Compute and write an IIS for ``model``; see
        ``write_iis_on_xhatter_infeasible`` for the contract.

        File naming follows the ``--solver-log-dir`` convention
        (``_subproblem_file_stem``); the index is dropped because the
        feature runs once. Files land in ``xhatter_iis_dir`` (default cwd).
        """
        # Lazy import: keep pyomo.contrib.iis off the non-feature path.
        from pyomo.contrib.iis import (
            compute_infeasibility_explanation,
            write_iis,
        )

        method = self._resolve_iis_method()
        out_dir = self.options.get("xhatter_iis_dir") or "."
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.join(out_dir, self._subproblem_file_stem(label))
        cyl = self._get_cylinder_name()

        if method == "ilp":
            fname = stem + ".ilp"
            # write_iis needs a *persistent* commercial interface (it appends
            # "_persistent"). Use the configured solver when its persistent
            # interface is installed; otherwise let write_iis pick any
            # available one (solver=None).
            base = self._base_solver_name()
            if base and pyo.SolverFactory(
                    base + "_persistent").available(exception_flag=False):
                iis_solver = base
            else:
                iis_solver = None
            # Report the path write_iis actually wrote: some solver writers
            # append their own extension (e.g. xpress appends ".lp", yielding
            # "<stem>.ilp.lp"), so the requested name is not always the result.
            written = write_iis(model, fname, solver=iis_solver)
            print(f"[{cyl}] wrote IIS for {label} to {written}")
        elif method == "explanation":
            fname = stem + ".iis.log"
            # compute_infeasibility_explanation reports to a logger; route
            # it to our file so the explanation is captured, not scrolled.
            iis_logger = logging.getLogger("mpisppy.spopt.xhatter_iis")
            iis_logger.setLevel(logging.INFO)
            iis_logger.propagate = False
            handler = logging.FileHandler(fname, mode="w")
            handler.setLevel(logging.INFO)
            iis_logger.addHandler(handler)
            try:
                compute_infeasibility_explanation(
                    model, self.options.get("solver_name"), logger=iis_logger)
            finally:
                handler.close()
                iis_logger.removeHandler(handler)
            print(f"[{cyl}] wrote infeasibility explanation for {label} "
                  f"to {fname}")
        else:
            raise ValueError(
                f"Unknown xhatter_iis_method={method!r}; expected "
                "'auto', 'ilp', or 'explanation'.")


    def avg_min_max(self, compstr):
        """ Can be used to track convergence progress.

        Args:
            compstr (str):
                The name of the Pyomo component. Should not be indexed.

        Returns:
            tuple:
                Tuple containing

                avg (float):
                    Average across all scenarios.
                min (float):
                    Minimum across all scenarios.
                max (float):
                    Maximum across all scenarios.

        Note:
            WARNING: Does a Allreduce.
            Not user-friendly. If you give a bad compstr, it will just crash.
        """
        firsttime = True
        localavg = np.zeros(1, dtype='d')
        localmin = np.zeros(1, dtype='d')
        localmax = np.zeros(1, dtype='d')
        globalavg = np.zeros(1, dtype='d')
        globalmin = np.zeros(1, dtype='d')
        globalmax = np.zeros(1, dtype='d')

        v_cuid = pyo.ComponentUID(compstr)

        for k,s in self.local_scenarios.items():

            compv = pyo.value(v_cuid.find_component_on(s))


            ###compv = pyo.value(getattr(s, compstr))
            localavg[0] += s._mpisppy_probability * compv
            if compv < localmin[0] or firsttime:
                localmin[0] = compv
            if compv > localmax[0] or firsttime:
                localmax[0] = compv
            firsttime = False

        self.comms["ROOT"].Allreduce([localavg, MPI.DOUBLE],
                                     [globalavg, MPI.DOUBLE],
                                     op=MPI.SUM)
        self.comms["ROOT"].Allreduce([localmin, MPI.DOUBLE],
                                     [globalmin, MPI.DOUBLE],
                                     op=MPI.MIN)
        self.comms["ROOT"].Allreduce([localmax, MPI.DOUBLE],
                                     [globalmax, MPI.DOUBLE],
                                     op=MPI.MAX)
        return (float(globalavg[0]),
                float(globalmin[0]),
                float(globalmax[0]))


    def _put_nonant_cache(self, cache):
        """ Put the value in the cache for nonants *for all local scenarios*
        Args:
            cache (np vector) to receive the nonant's for all local scenarios

        """
        ci = 0 # Cache index
        for sname, model in self.local_scenarios.items():
            if model._mpisppy_data.nonant_cache is None:
                raise RuntimeError(f"Rank {self.global_rank} Scenario {sname}"
                                   " nonant_cache is None"
                                   " (call _save_nonants first?)")
            for i,_ in enumerate(model._mpisppy_data.nonant_indices):
                assert(ci < len(cache))
                model._mpisppy_data.nonant_cache[i] = cache[ci]
                ci += 1


    def _restore_original_fixedness(self):
        # We are going to hack a little to get the original fixedness, but current values
        # (We are assuming that algorithms are not fixing anticipative vars; but if they
        # do, they had better put their fixedness back to its correct state.)
        self._save_nonants()
        for k,s in self.local_scenarios.items():
            for ci, _ in enumerate(s._mpisppy_data.nonant_indices):
                s._mpisppy_data.fixedness_cache[ci] = s._mpisppy_data.original_fixedness[ci]
            Ag = getattr(self, "Ag", None)
            if Ag is not None:
                Ag.callout_agnostic({"s": s})
        self._restore_nonants()


    def _fix_nonants(self, cache):
        """ Fix the Vars subject to non-anticipativity at given values.
            Loop over the scenarios to restore, but loop over subproblems
            to alert persistent solvers.
        Args:
            cache (ndn dict of list or numpy vector): values at which to fix
        WARNING:
            We are counting on Pyomo indices not to change order between
            when the cache_list is created and used.
        NOTE:
            You probably want to call _save_nonants right before calling this
        """
        rounding_bias = self.options.get("rounding_bias", 0.0)
        for k,s in self.local_scenarios.items():

            persistent_solver = None
            if (sputils.is_persistent(s._solver_plugin)):
                persistent_solver = s._solver_plugin

            nlens = s._mpisppy_data.nlens
            for node in s._mpisppy_node_list:
                ndn = node.name
                if ndn not in cache:
                    raise RuntimeError(f"Could not find {ndn} in {cache}")
                if cache[ndn] is None:
                    raise RuntimeError(f"Empty cache for scen={k}, node={ndn}")
                if len(cache[ndn]) != nlens[ndn]:
                    raise RuntimeError(f"Needed {nlens[ndn]} nonant Vars for {ndn}, got {len(cache[ndn])}")
                for i in range(nlens[ndn]):
                    this_vardata = node.nonant_vardata_list[i]
                    if this_vardata in node.surrogate_vardatas:
                        continue
                    if this_vardata.is_binary() or this_vardata.is_integer():
                        this_vardata._value = round(cache[ndn][i] + rounding_bias)
                    else:
                        this_vardata._value = cache[ndn][i]
                    this_vardata.fix()
                    if persistent_solver is not None:
                        persistent_solver.update_var(this_vardata)

            Ag = getattr(self, "Ag", None)
            if Ag is not None:
                Ag.callout_agnostic({"s": s})

    def _fix_root_nonants(self,root_cache):
        """ Fix the 1st stage Vars subject to non-anticipativity at given values.
            Loop over the scenarios to restore, but loop over subproblems
            to alert persistent solvers.
            Useful for multistage to find feasible solutions with a given scenario.
        Args:
            root_cache (numpy vector): values at which to fix
        WARNING:
            We are counting on Pyomo indices not to change order between
            when the cache_list is created and used.
        NOTE:
            You probably want to call _save_nonants right before calling this
        """
        rounding_bias = self.options.get("rounding_bias", 0.0)
        for k,s in self.local_scenarios.items():

            persistent_solver = None
            if (sputils.is_persistent(s._solver_plugin)):
                persistent_solver = s._solver_plugin

            nlens = s._mpisppy_data.nlens

            rootnode = None
            for node in s._mpisppy_node_list:
                if node.name == 'ROOT':
                    rootnode = node
                    break

            if rootnode is None:
                raise RuntimeError(f"Could not find a 'ROOT' node in scen {k}")
            if root_cache is None:
                raise RuntimeError(f"Empty root cache for scen={k}")
            if len(root_cache) != nlens['ROOT']:
                raise RuntimeError("Needed {} nonant Vars for 'ROOT', got {}"\
                                   .format(nlens['ROOT'], len(root_cache)))

            for i in range(nlens['ROOT']):
                this_vardata = node.nonant_vardata_list[i]
                if this_vardata in node.surrogate_vardatas:
                    continue
                if this_vardata.is_binary() or this_vardata.is_integer():
                    this_vardata._value = round(root_cache[i] + rounding_bias)
                else:
                    this_vardata._value = root_cache[i]
                this_vardata.fix()
                if persistent_solver is not None:
                    persistent_solver.update_var(this_vardata)

            Ag = getattr(self, "Ag", None)
            if Ag is not None:
                Ag.callout_agnostic({"s": s})


    def _restore_nonants(self, update_persistent=True):
        """ Restore nonanticipative variables to their original values.

        This function works in conjunction with _save_nonants.

        We loop over the scenarios to restore variables, but loop over
        subproblems to alert persistent solvers.

        Warning:
            We are counting on Pyomo indices not to change order between save
            and restoration.

        Note:
            Bundles need nothing special here, contrary to a warning this
            docstring carried from 2019 to 2026. That warning was about the
            *loose* bundles of the time, which were not subproblems in their
            own right; loose bundling was removed, and a proper bundle is a
            first-class entry in ``local_scenarios`` carrying its own
            ``nonant_indices``. So this loop and ``_save_nonants`` walk
            exactly the same variables in the same order for a bundle as for
            a plain scenario. Re-verified when checkpointing was validated on
            ``--scenarios-per-bundle`` (design section 8.1).
        """
        for k,s in self.local_scenarios.items():

            persistent_solver = None
            if (update_persistent and sputils.is_persistent(s._solver_plugin)):
                persistent_solver = s._solver_plugin

            for ci, vardata in enumerate(s._mpisppy_data.nonant_indices.values()):
                vardata._value = s._mpisppy_data.nonant_cache[ci]
                vardata.fixed = s._mpisppy_data.fixedness_cache[ci]

                if persistent_solver is not None:
                    persistent_solver.update_var(vardata)

            Ag = getattr(self, "Ag", None)
            if Ag is not None:
                Ag.callout_agnostic({"s": s})


    def _save_nonants(self):
        """ Save the values and fixedness status of the Vars that are
        subject to non-anticipativity.

        Note:
            Assumes nonant_cache is on the scenarios and can be used
            as a list, or puts it there.
        Warning:
            We are counting on Pyomo indices not to change order before the
            restoration. We also need the Var type to remain stable.
        Note:
            The value cache is np because it might be transmitted
        """
        for k,s in self.local_scenarios.items():
            nlens = s._mpisppy_data.nlens
            if not hasattr(s._mpisppy_data,"nonant_cache"):
                clen = sum(nlens[ndn] for ndn in nlens)
                s._mpisppy_data.nonant_cache = np.zeros(clen, dtype='d')
                s._mpisppy_data.fixedness_cache = [None for _ in range(clen)]

            for ci, xvar in enumerate(s._mpisppy_data.nonant_indices.values()):
                s._mpisppy_data.nonant_cache[ci]  = xvar._value
                s._mpisppy_data.fixedness_cache[ci]  = xvar.is_fixed()


    def _save_original_nonants(self):
        """ Save the current value of the nonanticipative variables.

        Values are saved in the `_PySP_original_nonants` attribute. Whether
        the variable was fixed is stored in `_PySP_original_fixedness`.
        """
        for k,s in self.local_scenarios.items():
            if not hasattr(s._mpisppy_data,"nonant_cache"):
                # uses nonant cache to signal other things have not
                # been created
                # TODO: combine cache creation (or something else)
                clen = len(s._mpisppy_data.nonant_indices)
                s._mpisppy_data.original_fixedness = [None] * clen
                s._mpisppy_data.original_nonants = np.zeros(clen, dtype='d')

            for ci, xvar in enumerate(s._mpisppy_data.nonant_indices.values()):
                s._mpisppy_data.original_fixedness[ci]  = xvar.is_fixed()
                s._mpisppy_data.original_nonants[ci]  = xvar._value


    def _restore_original_nonants(self):
        """ Restore nonanticipative variables to their original values.

        This function works in conjunction with _save_original_nonants.

        We loop over the scenarios to restore variables, but loop over
        subproblems to alert persistent solvers.

        Warning:
            We are counting on Pyomo indices not to change order between save
            and restoration.
        """
        for k,s in self.local_scenarios.items():

            persistent_solver = None
            if sputils.is_persistent(s._solver_plugin):
                persistent_solver = s._solver_plugin
            for ci, vardata in enumerate(s._mpisppy_data.nonant_indices.values()):
                vardata._value = s._mpisppy_data.original_nonants[ci]
                vardata.fixed = s._mpisppy_data.original_fixedness[ci]
                if persistent_solver is not None:
                    persistent_solver.update_var(vardata)


    def _save_active_objectives(self):
        """ Save the active objectives for use in PH and calculation """
        self.saved_objectives = dict()

        for sname, scenario_instance in self.local_scenarios.items():
            self.saved_objectives[sname] = sputils.find_active_objective(scenario_instance)


    def FormEF(self, scen_dict, EF_name=None):
        """ Make the EF for a list of scenarios.

        This function is mainly to build bundles. To build (and solve) the
        EF of the entire problem, use the EF class instead.

        Args:
            scen_dict (dict):
                Subset of local_scenarios; the scenarios to put in the EF. THe
                dictionary maps sccneario names (strings) to scenarios (Pyomo
                concrete model objects).
            EF_name (string, optional):
                Name for the resulting EF model.

        Returns:
            :class:`pyomo.environ.ConcreteModel`:
                The EF with explicit non-anticipativity constraints.

        Raises:
            RuntimeError:
                If the `scen_dict` is empty, or one of the scenarios in
                `scen_dict` is not owned locally (i.e. is not in
                `local_scenarios`).

        Note:
            We attach a list of the scenario names called _PySP_subsecen_names
        Note:
            We deactivate the objective on the scenarios.
        Note:
            The scenarios are sub-blocks, so they naturally get the EF solution
            Also the EF objective references Vars and Parms on the scenarios
            and hence is automatically updated when the scenario
            objectives are. THIS IS ALL CRITICAL to bundles.
            xxxx TBD: ask JP about objective function transmittal to persistent solvers
        Note:
            Objectives are scaled (normalized) by _mpisppy_probability
        """
        # The individual scenario instances are sub-blocks of the binding
        # instance. Needed to facilitate bundles + persistent solvers
        if len(scen_dict) == 0:
            raise RuntimeError("Empty scenario list for EF")

        if len(scen_dict) == 1:
            sname, scenario_instance = list(scen_dict.items())[0]
            if EF_name is not None:
                print ("WARNING: EF_name="+EF_name+" not used; singleton="+sname)
                print ("MAJOR WARNING: a bundle of size one encountered; if you try to compute bounds it might crash (Feb 2019)")
            return scenario_instance

        EF_instance = sputils._create_EF_from_scen_dict(scen_dict, EF_name=EF_name,
                        nonant_for_fixed_vars=False)
        return EF_instance



    def _create_solvers(self, presolve=True):

        dtiming = ("display_timing" in self.options) and self.options["display_timing"]
        local_sit = [] # Local set instance time for time tracking
        for sname, s in self.local_scenarios.items(): # solver creation
            s._solver_plugin = SolverFactory(self.options["solver_name"])
            if (sputils.is_persistent(s._solver_plugin)):
                if dtiming:
                    set_instance_start_time = time.time()

                set_instance_retry(s, s._solver_plugin, sname)

                if dtiming:
                    local_sit.append( time.time() - set_instance_start_time )
            else:
                if dtiming:
                    local_sit.append(0.0)

        if dtiming:
            all_set_instance_times = self.mpicomm.gather(local_sit,
                                                     root=0)
            if self.cylinder_rank == 0:
                asit = [sit for l_sit in all_set_instance_times for sit in l_sit]
                if len(asit) == 0:
                    print("Set instance times not available.")
                else:
                    print(f"Set instance times: \tmin={np.min(asit):4.2f} mean={np.mean(asit):4.2f} max={np.max(asit):4.2f}")

    def _create_fixed_nonant_cache(self):
        self._initial_fixed_varibles = ComponentSet()
        for s in self.local_scenarios.values():
            for v in s._mpisppy_data.nonant_indices.values():
                if v.fixed:
                    self._initial_fixed_varibles.add(v)

    def _restore_fixed_nonant_baseline(self, names_by_scenario):
        """Rebuild `_initial_fixed_varibles` from checkpointed variable names.

        `_create_fixed_nonant_cache` records vardata *objects*, so the cache
        does not survive a resume that replaces the scenario models: every
        reloaded nonant is a different object, and `_can_update_best_bound`
        would treat each one as newly fixed and refuse to update the bound for
        the rest of the run. Rebuilding by name restores the original meaning
        -- which nonants were already fixed when the run first started -- so a
        nonant that a fixing extension pinned mid-run is still correctly
        recognized as *not* part of the baseline.

        `names_by_scenario` maps scenario name to that scenario's fixed-nonant
        names. Pyomo component names are not scenario-qualified -- every
        scenario's ``x[3]`` is named ``x[3]`` -- so matching against a flat
        name set would smear a nonant fixed in one scenario onto all of them,
        admitting best-bound updates the uninterrupted run refuses.
        """
        self._initial_fixed_varibles = ComponentSet()
        for sname, s in self.local_scenarios.items():
            wanted = set(names_by_scenario.get(sname, ()))
            for v in s._mpisppy_data.nonant_indices.values():
                if v.name in wanted:
                    self._initial_fixed_varibles.add(v)

    def was_initially_fixed(self, xvar):
        """True if this nonant was already fixed when the *run* started.

        The distinction extensions need and `xvar.fixed` cannot make: a
        nonant fixed by the modeler in the scenario_creator is off limits,
        while one an extension fixed mid-run is that extension's own doing and
        may be unfixed again.

        Reading `xvar.fixed` at setup answers the question correctly only for
        a run that starts from scratch. A run resumed from a checkpoint starts
        with every mid-run fixing already applied -- that is the point of the
        checkpoint -- so an extension building its baseline that way would
        record everything it had fixed before the stop as the modeler's, and
        never touch it again. This set is built once, at construction, and
        rebuilt by name on a resume, so it means the same thing either way.
        """
        return xvar in self._initial_fixed_varibles

    def _can_update_best_bound(self):
        for s in self.local_scenarios.values():
            for v in s._mpisppy_data.nonant_indices.values():
                if v.fixed:
                    if v not in self._initial_fixed_varibles:
                        return False
        return True


# these parameters should eventually be promoted to a non-PH
# general class / location. even better, the entire retry
# logic can be encapsulated in a sputils.py function.
MAX_ACQUIRE_LICENSE_RETRY_ATTEMPTS = 5

def set_instance_retry(subproblem, solver_plugin, subproblem_name):

    sname = subproblem_name
    # this loop is required to address the sitution where license
    # token servers become temporarily over-subscribed / non-responsive
    # when large numbers of ranks are in use.

    num_retry_attempts = 0
    while True:
        try:
            solver_plugin.set_instance(subproblem)
            if num_retry_attempts > 0:
                print(f"Acquired solver license (call to set_instance() for scenario={sname}) after {num_retry_attempts} retry attempts")
            break
        # pyomo presently has no general way to trap a license acquisition
        # error - so we're stuck with trapping on "any" exception. not ideal.
        except Exception:
            if num_retry_attempts == 0:
                print(f"Failed to acquire solver license (call to set_instance() for scenario={sname}) after first attempt")
            else:
                print(f"Failed to acquire solver license (call to set_instance() for scenario={sname}) after {num_retry_attempts} retry attempts")
            if num_retry_attempts == MAX_ACQUIRE_LICENSE_RETRY_ATTEMPTS:
                raise RuntimeError(f"Failed to acquire solver license - call to set_instance() for scenario={sname} failed after {num_retry_attempts} retry attempts")
            else:
                sleep_time = random.random()
                print(f"Sleeping for {sleep_time:.2f} seconds before re-attempting")
                time.sleep(sleep_time)
                num_retry_attempts += 1
