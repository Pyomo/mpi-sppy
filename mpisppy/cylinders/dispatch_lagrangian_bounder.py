###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Lagrangian outer bound spoke whose solves are done in C++ (--lagrangian-dispatch).

The subproblems are read from MPS and nonant JSON files by the compiled module
mpisppy_dispatch (mpisppy/cpp/dispatch), which is optional and not built by a
normal install.  In each pass, at one W, every subproblem is solved once on
whichever of the spoke's ranks is free.  This side receives W and nonant bounds
from the hub and sends it the bound; its scenarios are Pyomo models with only
the nonants.
"""

import os

import pyomo.environ as pyo

import mpisppy.phbase as ph_base
import mpisppy.utils.sputils as sputils
from mpisppy import MPI, global_toc
from mpisppy.cylinders.spoke import OuterBoundWSpoke
from mpisppy.cylinders.spwindow import Field
from mpisppy.opt.aphfw import _build_help
from mpisppy.problem_io.mps_module import attach_tree_from_json


def import_mpisppy_dispatch(solver_name):
    """Import the compiled module, and check that it was built for solver_name."""
    try:
        import mpisppy_dispatch
    except ImportError as e:
        help_text = _build_help(user="--lagrangian-dispatch", module="mpisppy_dispatch")
        raise RuntimeError(f"{help_text}\n(import failed: {e})") from e
    built_for = mpisppy_dispatch.solver_name
    # Substring, since built_for is a family: appsi_highs, gurobi_persistent.
    if not solver_name or built_for not in solver_name:
        raise RuntimeError(
            f"The spoke for --lagrangian-dispatch is to use {solver_name}, but "
            f"mpisppy_dispatch was built for {built_for}. Give "
            f"--lagrangian-solver-name {built_for}, or rebuild it with "
            "python -m mpisppy.cpp.build --solver <solver>.")
    return mpisppy_dispatch


def check_dispatch_files(files_dir, names):
    """Raise unless files_dir has the MPS and nonant files of every name."""
    for name in names:
        for ending in (".mps", "_nonants.json"):
            path = os.path.join(files_dir, name + ending)
            if not os.path.exists(path):
                raise RuntimeError(f"--lagrangian-dispatch needs the file {path} "
                                   "(the spoke does not read .lp files)")


def _is_maximization(mps_path):
    """Whether the MPS file has an OBJSENSE section (or line) that says to
    maximize: solvers read MAX, MAXIMIZE, MAXIMISE and MAXIMUM.  The C++ checks
    what its solver read, too."""
    in_objsense = False
    with open(mps_path) as f:
        for line in f:
            words = line.upper().split()
            if not words or words[0].startswith("*"):
                continue
            if words[0] == "ROWS":
                return False  # OBJSENSE comes before it
            if words[0] == "OBJSENSE":
                in_objsense = True
                words = words[1:]
            elif line[0] not in " \t" and not words[0].startswith("MAX"):
                in_objsense = False
            if in_objsense and words and words[0].startswith("MAX"):
                return True
    return False


def skeleton_creator(sname, files_dir=None):
    """scenario_creator for the spoke: the nonants, their tree and the
    probability, from {sname}_nonants.json.  No bounds: the C++ keeps those of
    the MPS file where it is told nothing tighter.
    """
    prefix = os.path.join(files_dir, sname)
    if _is_maximization(prefix + ".mps"):
        raise RuntimeError("--lagrangian-dispatch supports only minimization; "
                           f"{prefix}.mps is a maximization.")
    model = pyo.ConcreteModel(sname)
    model.nonants = pyo.Var(pyo.Any, dense=False)
    attach_tree_from_json(model, prefix + "_nonants.json",
                          lambda names: [model.nonants.add(n) for n in names])
    model.objective = pyo.Objective(expr=0.0, sense=pyo.minimize)
    return model


class _DispatchLagrangianMixin:
    """The passes, apart from the communication with the hub.  self.opt is a
    PHBase whose scenarios come from skeleton_creator."""

    def lagrangian_prep(self, kill_check=None):
        """Make the W Params and start the C++.  Collective over the cylinder."""
        options = dict(self.opt.options["dispatch_options"])
        files_dir = options.pop("files_dir")
        seconds = options.pop("kill_check_seconds")
        module = import_mpisppy_dispatch(self.opt.options["solver_name"])
        self._solver_family = module.solver_name
        self.opt.attach_Ws_and_prox()  # for W; there is no objective to put it in
        for s in self.opt.local_scenarios.values():
            s._solver_plugin = None  # receive_nonant_bounds looks at it
        self._passes = 0
        self._names_of_failures = set()
        self._told_of_no_bound = False
        self._solver_options = self._solver_options_for(1)
        self._dispatcher = module.Dispatcher()
        self._dispatcher.init(self.opt.mpicomm, files_dir,
                              list(self.opt.local_scenarios),
                              dict(options, solver_options=self._solver_options))
        if kill_check is not None:
            self._dispatcher.set_kill_check(kill_check, seconds)

    def _solver_options_for(self, k):
        """What --lagrangian would give its solver at iteration k, as strings."""
        options = sputils.translate_solver_options(
            self.opt._effective_solver_options(k), self._solver_family)
        return {name: str(value) for name, value in options.items()}

    def lagrangian(self, write_id=0):
        """One pass at the W now in the scenarios.  Collective.

        Returns the bound, or None if the pass has none.
        """
        self._passes += 1
        solver_options = self._solver_options_for(self._passes)
        if solver_options != self._solver_options:
            self._dispatcher.set_solver_options(solver_options)
            self._solver_options = solver_options

        inf = float("inf")
        W, lb, ub = [], [], []
        for s in self.opt.local_scenarios.values():
            nonants = s._mpisppy_data.nonant_indices
            W.append([s._mpisppy_model.W[ndn_i]._value for ndn_i in nonants])
            lb.append([-inf if v.lb is None else v.lb for v in nonants.values()])
            ub.append([inf if v.ub is None else v.ub for v in nonants.values()])
        result = self._dispatcher.run_pass("lagrangian", write_id, W, lb, ub)
        self.last_pass = result

        for failure in result["failures"]:
            name = failure.split(":")[0]
            if name not in self._names_of_failures:  # once for each subproblem
                self._names_of_failures.add(name)
                print(f"WARNING: {type(self).__name__}: the solve of {failure}; "
                      "a pass with a failed solve gives no bound", flush=True)
        if result["without_value"] > 0 and not self._told_of_no_bound:
            self._told_of_no_bound = True
            global_toc(f"WARNING: {type(self).__name__}: "
                       f"{result['without_value']} solves stopped at a limit with "
                       "no bound; a pass with such a solve gives no bound (not "
                       "reported again before the end)",
                       self.opt.cylinder_rank == 0)
        return result["value"] if result["complete"] else None

    def finish_dispatch(self):
        """End the C++ and return its statistics.  Collective."""
        stats = self._dispatcher.final_statistics()
        self._dispatcher.finalize()
        return stats


def format_statistics(stats, skipped_W):
    """The lines the spoke prints at the end of a run."""
    def total(name):
        return stats[name]["sum"]

    def count(name):
        return int(total(name))

    def spread(name):
        s = stats[name]
        return f"{s['sum']:.2f} s ({s['min']:.2f} to {s['max']:.2f} per rank)"

    def mean(amount, number):
        return amount / number if number else 0.0

    passes = count("passes")
    claims = count("claims")
    lines = [
        f"passes: {passes}; W values from the hub skipped: {skipped_W}",
        f"seconds per pass: mean {mean(total('pass_seconds'), passes):.3f}, "
        f"min {stats['pass_seconds']['min']:.3f}, max {stats['pass_seconds']['max']:.3f}",
        f"solving, share of the workers' time in passes: "
        f"{100 * total('utilization'):.0f}%",
        f"seconds from the first idle rank to the end of a pass: "
        f"mean {mean(total('tail_seconds'), passes):.3f}, "
        f"max {stats['tail_seconds']['max']:.3f}",
        f"solves: {count('finished')} finished, "
        f"{count('stopped_with_incumbent')} stopped by a limit with a solution, "
        f"{count('stopped_without_incumbent')} without one "
        f"({count('without_value')} of the stopped solves had no bound), "
        f"{count('interrupted')} interrupted at the end, {count('failed')} failed",
        f"solve time: {spread('solve_seconds')}",
        f"models: {count('solves_held')} solves on one in memory, "
        f"{count('solves_loaded')} read again ({total('load_seconds'):.2f} s)",
        f"taken from other pods: {count('solves_stolen')} solves in "
        f"{count('steal_attempts')} attempts; {total('stolen_bytes') / 1e6:.1f} MB "
        f"read in {total('stolen_load_seconds'):.2f} s",
        f"startup: {count('slots')} model slots made in "
        f"{total('slot_seconds'):.2f} s; first reading {total('startup_load_seconds'):.2f} s; "
        f"{total('copy_bytes') / 1e6:.1f} MB copied to the nodes in "
        f"{stats['copy_seconds']['max']:.2f} s",
        f"claims: {claims}, mean "
        f"{1e6 * mean(total('claim_seconds'), claims):.1f} microseconds, "
        f"max {1e6 * stats['max_claim_seconds']['max']:.1f}",
    ]
    return "\n".join("  " + line for line in lines)


class DispatchLagrangianOuterBound(_DispatchLagrangianMixin, OuterBoundWSpoke):

    converger_spoke_char = 'D'

    def _hub_has_ended(self):
        """Called by the C++ during a pass, so nothing collective here."""
        buf = self.receive_buffers[self._make_key(Field.SHUTDOWN, 0)]
        self.get_receive_buffer(buf, Field.SHUTDOWN, 0, synchronize=False)
        return bool(buf[0] == 1.0)

    def main(self):
        self.lagrangian_prep(kill_check=self._hub_has_ended)
        last_id = None
        skipped = 0
        while not self.got_kill_signal():
            if not self.update_Ws():
                continue
            write_id = self._nonant_len_receive_buffer.id()
            if last_id is not None:
                skipped += max(0, write_id - last_id - 1)
            last_id = write_id

            self.opt.W_from_flat_list(self.localWs)
            if self._dual_source_is_asynchronous:
                # ranks may hold W of different iterations: name the newest
                write_id = self.opt.mpicomm.allreduce(write_id, op=MPI.MAX)
                ph_base.project_W_to_zero_sum(self.opt)
            self.receive_nonant_bounds()
            bound = self.lagrangian(write_id)
            if bound is not None:
                self.send_bound(bound)

        stats = self.finish_dispatch()
        global_toc("--lagrangian-dispatch statistics:\n"
                   + format_statistics(stats, skipped), self.cylinder_rank == 0)

    def finalize(self):
        self.final_bound = self.bound
        return self.final_bound
