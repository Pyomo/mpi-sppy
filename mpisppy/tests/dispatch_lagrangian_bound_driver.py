###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Driver for test_dispatch_lagrangian.py: the Python and the C++ Lagrangian
bounds of the scenarios in a directory of MPS and nonant files, at the same W.

    mpiexec -np N python -m mpi4py dispatch_lagrangian_bound_driver.py \
        files_dir W_scale solver_name [lower upper]

Two passes: at a fixed W times W_scale, and at the same W times W_scale + 5.
If lower and upper are given, the second pass also has lower as a bound on the
second nonant of every scenario and upper on the first, as if the hub had sent
them.  A multistage tree must have branching factors 3 3.  Prints one JSON line:
the Python bounds, and for each set of dispatcher options the C++ ones and the
sums of the final statistics.
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import mpisppy.phbase as phbase
from mpisppy import MPI
from mpisppy.cylinders.dispatch_lagrangian_bounder import (
    _DispatchLagrangianMixin,
    format_statistics,
    skeleton_creator,
)
from mpisppy.cylinders.lagrangian_bounder import _LagrangianMixin
from mpisppy.cylinders.spcommunicator import SPCommunicator
from mpisppy.cylinders.spwindow import Field
from mpisppy.problem_io import mps_module
from mpisppy.utils import sputils

GAP = 1e-6

CASES = {
    "all in memory": {},
    "one model in memory": {"models_in_memory": 1},
    "two threads": {"simultaneous_solves": 2, "models_in_memory": 2},
    "pods of one": {"pod_size": 1},
    "no starts": {"mip_starts_kept": 0},
    "node-local copies": {"node_local_dir": None},  # filled in below
}


def make_opt(creator, kwargs, names, solver_name, all_nodenames, **options):
    return phbase.PHBase(
        dict({"solver_name": solver_name, "PHIterLimit": 1, "defaultPHrho": 1.0,
              "convthresh": 0.0, "verbose": False, "display_progress": False,
              "display_timing": False,
              # a bundle's file names the nonants after its first scenario
              "turn_off_names_check": names[0].startswith("Bundle"),
              "iter0_solver_options": {"mipgap": GAP, "threads": 1},
              "iterk_solver_options": {"mipgap": GAP, "threads": 1}}, **options),
        names, creator, scenario_creator_kwargs=kwargs, all_nodenames=all_nodenames)


def set_W(opt, scale):
    """A fixed W, projected so that its mean is zero at every tree node."""
    order = {name: k for k, name in enumerate(opt.all_scenario_names)}
    for name, s in opt.local_scenarios.items():
        for i, ndn_i in enumerate(s._mpisppy_data.nonant_indices):
            s._mpisppy_model.W[ndn_i]._value = \
                scale * math.sin(1.0 + 3.7 * order[name] + 1.3 * i)
    phbase.project_W_to_zero_sum(opt)


def tighten(opt, lower, upper):
    """SPCommunicator.receive_nonant_bounds, with a hub that has sent lower for
    the second nonant and upper for the first."""
    n = len(next(iter(opt.local_scenarios.values()))._mpisppy_data.nonant_indices)
    lbs, ubs = [-math.inf] * n, [math.inf] * n
    ubs[0], lbs[1] = upper, lower
    SPCommunicator.receive_nonant_bounds(SimpleNamespace(
        opt=opt, cylinder_rank=1,
        receive_field_spcomms={Field.NONANT_LOWER_BOUNDS: [(0, None, lbs)],
                               Field.NONANT_UPPER_BOUNDS: [(0, None, ubs)]},
        get_receive_buffer=lambda buf, field, idx: True))


def bounds_of_passes(lagrangian, scale, bounds):
    """Two passes, the second at another W and, if given, with tighter bounds."""
    set_W(lagrangian.opt, scale)
    found = [lagrangian.lagrangian()]
    set_W(lagrangian.opt, scale + 5.0)
    if bounds:
        tighten(lagrangian.opt, *bounds)
    return found + [lagrangian.lagrangian()]


def main(files_dir, scale, solver_name, *bounds):
    names = mps_module.scenario_names_creator(None)

    class PythonLagrangian(_LagrangianMixin):
        def __init__(self, opt):
            self.opt = opt

        def receive_nonant_bounds(self):
            pass  # there is no hub

    class CppLagrangian(_DispatchLagrangianMixin):
        def __init__(self, opt):
            self.opt = opt

    nodenames = None
    if "ROOT_1" in all_nodes(files_dir, names):
        nodenames = sputils.create_nodenames_from_branching_factors([3, 3])
    python = PythonLagrangian(make_opt(
        mps_module.scenario_creator,
        {"cfg": SimpleNamespace(mps_files_directory=files_dir)}, names, solver_name,
        nodenames))
    python.lagrangian_prep()
    python.opt._PHIter = 1
    out = {"python": bounds_of_passes(python, scale, bounds), "cases": {},
           "scenarios": len(names)}

    for case, options in CASES.items():
        options = dict(options)
        if "node_local_dir" in options:
            options["node_local_dir"] = os.path.dirname(files_dir)
        cpp = CppLagrangian(make_opt(
            skeleton_creator, {"files_dir": files_dir}, names, solver_name, nodenames,
            dispatch_options=dict(
                {"files_dir": files_dir, "kill_check_seconds": 1.0}, **options)))
        cpp.lagrangian_prep()
        found = bounds_of_passes(cpp, scale, bounds)
        stats = cpp.finish_dispatch()
        format_statistics(stats, 0)
        out["cases"][case] = {"bounds": found,
                              "stats": {k: v["sum"] for k, v in stats.items()}}
    if MPI.COMM_WORLD.Get_rank() == 0:
        print("RESULT " + json.dumps(out), flush=True)


def all_nodes(files_dir, names):
    nodes = set()
    for name in names:
        with open(os.path.join(files_dir, name + "_nonants.json")) as f:
            nodes |= set(json.load(f)["treeData"]["nodes"])
    return nodes


if __name__ == "__main__":
    mps_module.mps_files_directory = sys.argv[1]
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], *map(float, sys.argv[4:]))
