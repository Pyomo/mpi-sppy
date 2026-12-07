###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################

# This module defines a presolver, which is used like an extension to an
# SPBase object. However, it may be useful for this presolver extension
# to be called by *other* extensions (like a fixer extension); hence it
# is defined separately.

# For now, this mainly serves as a wrapper around Pyomo's feasibility-based
# bounds tightening capability. However, if more advanced presolving capabilities
# are added it would make sense to include them as part of this module.

import abc
import weakref

import numpy as np
import pyomo.environ as pyo
from pyomo.common.errors import DeferredImportError, InfeasibleConstraintException
from pyomo.contrib.alternative_solutions.obbt import obbt_analysis
from pyomo.contrib.appsi.fbbt import IntervalTightener

from mpisppy import MPI, global_toc

_INF = 1e100


class _SPPresolver(abc.ABC):
    """Defines a presolver for distributed stochastic optimization problems

    Args:
        spbase (SPBase): an SPBase object
    """

    def __init__(self, spbase, verbose=False):
        self._opt = None
        self.opt = spbase
        self.verbose = verbose

    @abc.abstractmethod
    def presolve(self) -> bool:
        """should return `True` if modifications are made, `False` otherwise"""

    @property
    def opt(self):
        if self._opt is None:
            return None
        return self._opt()

    @opt.setter
    def opt(self, value):
        if self._opt is None:
            self._opt = weakref.ref(value)
        else:
            raise RuntimeError("SPPresolve.opt should only be set once")

    def _check_infeasibility(self, message):
        """Report detected infeasibility as a shared presolve result."""
        comm = self.opt.mpicomm
        source = comm.allreduce(comm.Get_rank() if message is not None else comm.Get_size(),
                                op=MPI.MIN)
        if source < comm.Get_size():
            raise InfeasibleConstraintException(comm.bcast(message, root=source))


class _SPIntervalTightenerBase(_SPPresolver):
    """Interval Tightener Base Class (feasibility-based bounds tightening OR optimization-based bounds tightening)
    """

    def __init__(self, spbase, verbose=False):
        super().__init__(spbase, verbose)

        self._lower_bound_cache = {}
        self._upper_bound_cache = {}

        self.printed_warning = False
        self._node_nlens = {}
        local_nlens = dict(getattr(spbase, '_presolve_nlens', {}))
        for scenario in spbase.local_scenarios.values():
            local_nlens.update(scenario._mpisppy_data.nlens)
        self._variables = {
            id(s): tuple(s.component_data_objects(pyo.Var, active=True))
            for s in spbase.local_scenarios.values()}
        # Empty workers still belong to the node communicator and must enter
        # exactly the same bound reductions as workers owning scenarios.
        for name in sorted(spbase.comms):
            self._node_nlens[name] = spbase.comms[name].allreduce(
                local_nlens.get(name, 0), op=MPI.MAX)

    @abc.abstractmethod
    def _tighten_intervals(self) -> bool:
        """Tighten local models; the caller performs collective convergence."""
        raise NotImplementedError

    @property
    def subproblem_tighteners(self):
        """ return the dictionary of subproblem tighteners """
        raise NotImplementedError

    def presolve(self):
        """Run the interval tightener (FBBT/OBBT):
        1. FBBT/OBBT on each subproblem
        2. Narrow bounds on the nonants across all subproblems
        3. If the bounds are updated, go to (1)
        """
        global_toc(f"Start {self.__class__.__name__}")

        update = False

        same_nonant_bounds, global_lower_bounds, global_upper_bounds = (
            self._compare_nonant_bounds()
        )

        def apply_bounds():
            if not same_nonant_bounds:
                # update the bounds if changed
                for k, s in self.opt.local_scenarios.items():
                    feas_tol = self.subproblem_tighteners[k].config.feasibility_tol
                    for node in s._mpisppy_node_list:
                        node_comm = self.opt.comms[node.name]
                        for var, lb, ub in zip(
                            node.nonant_vardata_list,
                            global_lower_bounds[node.name],
                            global_upper_bounds[node.name],
                            # strict=True, # TODO: this is a Python 3.10+ feature
                        ):
                            if ub - lb <= -feas_tol:
                                msg = f"Nonant {var.name} has lower bound greater than upper bound; lb: {lb}, ub: {ub}"
                                raise InfeasibleConstraintException(msg)
                            if (
                                (not self.printed_warning or self.verbose)
                                and (lb, ub) != var.bounds
                                and (node_comm.Get_rank() == 0)
                            ):
                                if not self.printed_warning:
                                    msg = f"WARNING: {self.__class__.__name__} found different bounds on nonanticipative variables from different scenarios."
                                    if self.verbose:
                                        print(msg + " See below.")
                                    else:
                                        print(msg + " Use verbose=True to see details.")
                                    self.printed_warning = True
                                if self.verbose:
                                    print(
                                        f"Tightening bounds on nonant {var.name} in scenario {k} from {var.bounds} to {(lb, ub)} based on global bound information."
                                    )
                            if np.isnan(lb) or lb <= -_INF:
                                lb = None
                            if np.isnan(ub) or ub >= _INF:
                                ub = None
                            var.bounds = (lb, ub)

        while True:
            update = update or not same_nonant_bounds
            infeasibility = None
            try:
                apply_bounds()
                self._tighten_intervals()
            except InfeasibleConstraintException as exc:
                infeasibility = str(exc)
            self._check_infeasibility(infeasibility)
            # A single FBBT sweep can tighten a nonant. Always exchange its
            # final bounds before deciding that distributed presolve is done.
            same_nonant_bounds, global_lower_bounds, global_upper_bounds = (
                self._compare_nonant_bounds()
            )

            if same_nonant_bounds:
                # The nonant bounds did not change, so it is unlikely
                # that further rounds of FBBT/OBBT will do any good.
                break

            update = True

        local_changed = any(
            not np.array_equal(self._lower_bound_cache[k, node.name],
                               np.fromiter(_lb_generator(node.nonant_vardata_list), dtype=float))
            or not np.array_equal(self._upper_bound_cache[k, node.name],
                                  np.fromiter(_ub_generator(node.nonant_vardata_list), dtype=float))
            for k, scenario in self.opt.local_scenarios.items()
            for node in scenario._mpisppy_node_list)
        update = self.opt.allreduce_or(update or local_changed)
        bounds_tightened = self._print_bound_movement() if update else 0
        global_toc(f"{self.__class__.__name__} tightend {bounds_tightened} nonanticipative variable bound(s).")

        return update

    def _compare_nonant_bounds(self):
        local_lower = {n: np.full(size, -_INF, dtype=float)
                       for n, size in self._node_nlens.items()}
        local_upper = {n: np.full(size, _INF, dtype=float)
                       for n, size in self._node_nlens.items()}
        scenario_bounds = []

        for name, scenario in self.opt.local_scenarios.items():
            for node in scenario._mpisppy_node_list:
                ndn = node.name
                lower = np.fromiter(_lb_generator(node.nonant_vardata_list),
                                    dtype=float, count=self._node_nlens[ndn])
                upper = np.fromiter(_ub_generator(node.nonant_vardata_list),
                                    dtype=float, count=self._node_nlens[ndn])
                if (name, ndn) not in self._lower_bound_cache:
                    self._lower_bound_cache[name, ndn] = lower.copy()
                    self._upper_bound_cache[name, ndn] = upper.copy()
                np.maximum(local_lower[ndn], lower, out=local_lower[ndn])
                np.minimum(local_upper[ndn], upper, out=local_upper[ndn])
                scenario_bounds.append((ndn, lower, upper))
        global_lower, global_upper = {}, {}
        for ndn, size in self._node_nlens.items():
            global_lower[ndn] = np.empty(size, dtype=float)
            global_upper[ndn] = np.empty(size, dtype=float)
            self.opt.comms[ndn].Allreduce(local_lower[ndn], global_lower[ndn], op=MPI.MAX)
            self.opt.comms[ndn].Allreduce(local_upper[ndn], global_upper[ndn], op=MPI.MIN)
        # Compare every scenario, not only the local intersection: otherwise
        # local iteration order can hide a scenario whose bounds are looser.
        different = any(not np.allclose(lower, global_lower[ndn])
                        or not np.allclose(upper, global_upper[ndn])
                        for ndn, lower, upper in scenario_bounds)
        return not self.opt.allreduce_or(different), global_lower, global_upper

    def _check_bounds(self, model):
        for var in self._variables[id(model)]:
                lb = var.lb
                ub = var.ub

                if lb is not None and ub is not None:
                    if lb > ub:
                        delta = lb - ub
                        lb = lb - delta
                        ub = ub + delta

                        # update revised bounds
                        var.lb = lb
                        var.ub = ub

    def _print_bound_movement(self):
        lower_bound_movement = {n: np.zeros(size) for n, size in self._node_nlens.items()}
        upper_bound_movement = {n: np.zeros(size) for n, size in self._node_nlens.items()}

        global_lower_bound_movement = {n: np.zeros(size) for n, size in self._node_nlens.items()}
        global_upper_bound_movement = {n: np.zeros(size) for n, size in self._node_nlens.items()}

        for k, s in self.opt.local_scenarios.items():
            for node in s._mpisppy_node_list:
                ndn = node.name
                nlen = s._mpisppy_data.nlens[ndn]

                original_lower_bounds = self._lower_bound_cache[k, ndn]

                current_lower_bounds = np.fromiter(
                    _lb_generator(node.nonant_vardata_list),
                    dtype=float,
                    count=nlen,
                )

                scenario_lower_bound_movement = (
                    current_lower_bounds - original_lower_bounds
                )
                np.maximum(
                    lower_bound_movement[ndn],
                    scenario_lower_bound_movement,
                    out=lower_bound_movement[ndn],
                )

                original_upper_bounds = self._upper_bound_cache[k, ndn]

                current_upper_bounds = np.fromiter(
                    _ub_generator(node.nonant_vardata_list),
                    dtype=float,
                    count=nlen,
                )

                scenario_upper_bound_movement = (
                    original_upper_bounds - current_upper_bounds
                )
                np.maximum(
                    upper_bound_movement[ndn],
                    scenario_upper_bound_movement,
                    out=upper_bound_movement[ndn],
                )

        # reduce lower bounds
        for ndn, local_bounds in lower_bound_movement.items():
            self.opt.comms[ndn].Allreduce(
                [local_bounds, MPI.DOUBLE],
                [global_lower_bound_movement[ndn], MPI.DOUBLE],
                op=MPI.MAX,
            )

        # reduce upper bounds
        for ndn, local_bounds in upper_bound_movement.items():
            self.opt.comms[ndn].Allreduce(
                [local_bounds, MPI.DOUBLE],
                [global_upper_bound_movement[ndn], MPI.DOUBLE],
                op=MPI.MAX,
            )

        printed_nodes = set()
        bounds_tightened = 0
        for k, s in self.opt.local_scenarios.items():
            for node in s._mpisppy_node_list:
                ndn = node.name
                if ndn in printed_nodes:
                    continue
                node_comm = self.opt.comms[ndn]
                for original_lower_bound, lower_bound_move, var in zip(
                    self._lower_bound_cache[k, ndn],
                    global_lower_bound_movement[ndn],
                    node.nonant_vardata_list,
                ):
                    if (
                        (lower_bound_move > 1e-6)
                        and (node_comm.Get_rank() == 0)
                    ):
                        bounds_tightened += 1
                        if self.verbose:
                            print(
                                f"Tightened lower bound for {var.name} from {original_lower_bound} to {var.lb}"
                            )
                for original_upper_bound, upper_bound_move, var in zip(
                    self._upper_bound_cache[k, ndn],
                    global_upper_bound_movement[ndn],
                    node.nonant_vardata_list,
                ):
                    if (
                        (upper_bound_move > 1e-6)
                        and (node_comm.Get_rank() == 0)
                    ):
                        bounds_tightened += 1
                        if self.verbose:
                            print(
                                f"Tightened upper bound for {var.name} from {original_upper_bound} to {var.ub}"
                            )

                printed_nodes.add(ndn)
        return bounds_tightened


class SPFBBT(_SPIntervalTightenerBase):

    def __init__(self, spbase, verbose=False):

        super().__init__(spbase, verbose)

        self._subproblem_tighteners = {}
        infeasibility = None
        try:
            for k, s in self.opt.local_scenarios.items():
                try:
                    self._subproblem_tighteners[k] = it = IntervalTightener()
                except DeferredImportError as e:
                    raise ImportError(f"presolve needs the APPSI extensions for pyomo: {e}")
                it.set_instance(s)
        except InfeasibleConstraintException as exc:
            infeasibility = str(exc)
        self._check_infeasibility(infeasibility)

    @property
    def subproblem_tighteners(self):
        return self._subproblem_tighteners

    def _tighten_intervals(self):
        for k, it in self.subproblem_tighteners.items():
            it.perform_fbbt(self.opt.local_scenarios[k])
            self._check_bounds(self.opt.local_scenarios[k])


class SPOBBT(_SPIntervalTightenerBase):

    def __init__(self, spbase, fbbt, verbose=False, obbt_options=None):
        super().__init__(spbase, verbose)

        self.fbbt = weakref.ref(fbbt)
        # we expect this in OBBT, so don't warn
        self.printed_warning = True

        if obbt_options is None:
            obbt_options = {}

        # Pyomo's OBBT helper owns a separate solver, independent of the
        # algorithm's later persistent scenario solver instances.
        self.solver = obbt_options.get("solver_name", self.opt.options["solver_name"])
        self.solver_options = obbt_options.get("solver_options")
        if self.solver_options is None:
            self.solver_options = {}
        self.nonant_variables = obbt_options.get("nonant_variables_only", True)

    @property
    def subproblem_tighteners(self):
        return self.fbbt().subproblem_tighteners

    def _tighten_intervals(self):

        for k, it in self.fbbt().subproblem_tighteners.items():
            s = self.opt.local_scenarios[k]
            it.perform_fbbt(self.opt.local_scenarios[k])
            self._check_bounds(self.opt.local_scenarios[k])

            from mpisppy.utils.sputils import translate_solver_options
            variables = s._mpisppy_data.nonant_indices.values() if self.nonant_variables else None
            bounds = obbt_analysis(s, variables=variables, solver=self.solver,
                                   solver_options=translate_solver_options(self.solver_options, self.solver),
                                   warmstart=False)
            # Pyomo returns a ComponentMap keyed by VarData in either mode.
            # Iterating it also avoids rescanning every variable for nonant-only
            # tightening. Disable helper solution-history caching in both modes.
            for variable, (lower, upper) in bounds.items():
                variable.bounds = (lower, upper)
            it.perform_fbbt(s)
            self._check_bounds(s)


def _lb_generator(var_iterable):
    for v in var_iterable:
        lb = v.lb
        if lb is None:
            yield -_INF
        else:
            yield lb


def _ub_generator(var_iterable):
    for v in var_iterable:
        ub = v.ub
        if ub is None:
            yield _INF
        else:
            yield ub


class SPPresolve(_SPPresolver):
    """Default a presolver for distributed stochastic optimization problems

    Args:
        spbase (SPBase): an SPBase object
    """

    def __init__(self, spbase, presolve_options=None, verbose=False):
        super().__init__(spbase, verbose)
        if presolve_options is None:
            presolve_options = {}

        self.fbbt = SPFBBT(spbase, verbose)
        if presolve_options.get("obbt", False):
            self.obbt = SPOBBT(spbase, self.fbbt, verbose, presolve_options.get("obbt_options", None))
        else:
            self.obbt = None

    def presolve(self):
        changes_made = self.fbbt.presolve()
        if self.obbt is not None:
            changes_made = self.obbt.presolve() or changes_made
        return changes_made
