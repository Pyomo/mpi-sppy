###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Tests for the Lagrangian spoke that solves in C++ (--lagrangian-dispatch).

They need the compiled module mpisppy_dispatch, built by
python -m mpisppy.cpp.build, and mpiexec; without them they fail rather than
skip, except the tests in TestWithoutTheModule, which need neither.

The Pyomo solver is $MPISPPY_APHFW_TEST_SOLVER, else gurobi.  It must be the
solver that mpisppy_dispatch was built for.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mpisppy.cylinders.dispatch_lagrangian_bounder as bounder
import mpisppy.utils.cfg_vanilla as vanilla
import mpisppy.utils.config as config
from mpisppy.generic.parsing import add_driver_args
from mpisppy.phbase import PHBase
from mpisppy.tests.utils import REPO_ROOT, aphfw_test_solver, subprocess_env

SOLVER = aphfw_test_solver()
DRIVER = os.path.join(REPO_ROOT, "mpisppy", "tests",
                      "dispatch_lagrangian_bound_driver.py")
FARMER = (os.path.join(REPO_ROOT, "examples", "farmer"),
          ["--module-name", "farmer", "--farmer-with-integers"])
SSLP = (os.path.join(REPO_ROOT, "examples", "sslp"),
        ["--module-name", "sslp", "--instance-name", "sslp_5_25_50",
         "--sslp-data-path", "./data"])
HYDRO = (os.path.join(REPO_ROOT, "examples", "hydro"), ["--module-name", "hydro"])


def run(argv, cwd, np=None):
    """Run a Python module or script; return its output."""
    start = [sys.executable, "-m", "mpi4py"]
    if np is not None:
        start = ["mpiexec", "-np", str(np)] + start
    done = subprocess.run(start + argv, cwd=cwd, env=subprocess_env(), text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=600)
    if done.returncode != 0:
        raise AssertionError(f"{argv} returned {done.returncode}:\n{done.stdout}")
    return done.stdout


def cylinders(argv, cwd, np=None):
    return run(["-m", "mpisppy.generic_cylinders"] + argv, cwd, np)


class FilesTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dispatch_test_")
        self.addCleanup(shutil.rmtree, self.tmp)
        self.files = os.path.join(self.tmp, "files")

    def write_files(self, model, extra=()):
        where, args = model
        cylinders(args + list(extra) + [
            "--default-rho", "1", "--write-scenario-lp-mps-files-dir", self.files], where)

    def ef_optimum(self, model, extra=()):
        where, args = model
        out = cylinders(args + list(extra) + [
            "--EF", "--EF-solver-name", SOLVER, "--EF-mipgap", "1e-6"], where)
        return float(re.search(r"EF objective: (\S+)", out).group(1))


class TestBounds(FilesTestCase):
    """The EF, the Python Lagrangian and the C++ Lagrangian."""

    def compare(self, W_scale, ef, bounds=()):
        out = run([DRIVER, self.files, str(W_scale), SOLVER, *map(str, bounds)],
                  self.tmp, np=4)
        result = json.loads(re.search(r"^RESULT (.*)$", out, re.M).group(1))
        python = result["python"]
        tol = 1e-5 * abs(python[0])
        self.assertGreater(abs(python[0] - python[1]), 10 * tol)  # two different W
        for k, reference in enumerate(python):
            if k == 0 or not bounds:  # the bounds may cut off the optimum
                self.assertLessEqual(reference, ef + tol)
            for case, found in result["cases"].items():
                with self.subTest(case=case, W_scale=W_scale, which=k):
                    self.assertIsNotNone(found["bounds"][k])
                    self.assertAlmostEqual(found["bounds"][k], reference, delta=tol)
        for case, found in result["cases"].items():
            with self.subTest(case=case, W_scale=W_scale):
                self.assertEqual(found["stats"]["finished"], 2 * result["scenarios"])
                self.assertEqual(found["stats"]["failed"], 0)
        cases = result["cases"]
        # the cases did what they are named for
        self.assertGreater(cases["one model in memory"]["stats"]["solves_loaded"], 0)
        self.assertGreater(cases["node-local copies"]["stats"]["copy_bytes"], 0)
        self.assertGreater(cases["pods of one"]["stats"]["steal_attempts"], 0)
        self.assertEqual(os.listdir(self.tmp), ["files"])  # no copies left behind
        return python

    def test_farmer(self):
        self.write_files(FARMER, ["--num-scens", "9"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "9"])
        for scale in (0.0, 30.0):
            _, plain = self.compare(scale, ef)
        # Each of the two bounds matters.
        _, lower = self.compare(30.0, ef, bounds=(400.0, 500.0))
        _, both = self.compare(30.0, ef, bounds=(400.0, 10.0))
        self.assertGreater(lower, plain + 10.0)
        self.assertGreater(both, lower + 10.0)

    def test_farmer_bundles(self):
        # bundle files written beforehand are read as if they were scenarios
        self.write_files(FARMER, ["--num-scens", "12", "--scenarios-per-bundle", "2"])
        self.compare(0.0, self.ef_optimum(FARMER, ["--num-scens", "12"]))

    def test_sslp(self):
        self.write_files(SSLP)
        self.compare(0.0, self.ef_optimum(SSLP))

    def test_three_stages(self):
        extra = ["--branching-factors", "3 3"]
        self.write_files(HYDRO, extra)
        self.compare(1.0, self.ef_optimum(HYDRO, extra))


class TestRun(FilesTestCase):
    """generic_cylinders with the spoke."""

    # the spoke's letter in the table of iterations
    SENT_A_BOUND = r"(?m)^\[ *[\d.]+\] +\d+ +D"

    def run_farmer(self, extra=(), np=6):
        out = cylinders(
            ["--mps-files-directory", self.files, "--solver-name", SOLVER,
             "--default-rho", "1", "--max-solver-threads", "1",
             "--linearize-proximal-terms",  # HiGHS has no MIQP
             "--lagrangian-dispatch", "--xhatshuffle"] + list(extra), self.tmp, np)
        last = out.split("Statistics at termination")[-1].splitlines()[2].split()
        return out, float(last[-4]), float(last[-3])

    def test_farmer_closes_the_gap(self):
        self.write_files(FARMER, ["--num-scens", "6"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "6"])
        out, bound, incumbent = self.run_farmer(
            ["--max-iterations", "300", "--rel-gap", "0.002"])
        self.assertAlmostEqual(incumbent, ef, delta=0.002 * abs(ef))
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))
        self.assertGreaterEqual(bound, ef - 0.003 * abs(ef))
        self.assertIn("--lagrangian-dispatch statistics:", out)
        self.assertRegex(out, self.SENT_A_BOUND)
        self.assertIn(" 0 failed", out)

    def test_bundle_files(self):
        self.write_files(FARMER, ["--num-scens", "12", "--scenarios-per-bundle", "2"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "12"])
        _, bound, incumbent = self.run_farmer(
            ["--max-iterations", "50", "--rel-gap", "0.002", "--turn-off-names-check"])
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))
        self.assertGreaterEqual(bound, ef - 0.01 * abs(ef))
        self.assertGreaterEqual(incumbent, ef - 1e-5 * abs(ef))

    def test_solves_stopped_at_once(self):
        self.write_files(FARMER, ["--num-scens", "6"])
        out, _, _ = self.run_farmer(
            ["--max-iterations", "3", "--lagrangian-solver-options", "time_limit=1e-9"])
        self.assertIn("solves: 0 finished", out)
        self.assertIn("solves stopped at a limit with no bound", out)
        self.assertNotRegex(out, self.SENT_A_BOUND)

    def test_bounds_from_the_hub(self):
        self.write_files(FARMER, ["--num-scens", "6"])
        ef = self.ef_optimum(FARMER, ["--num-scens", "6"])
        _, bound, incumbent = self.run_farmer(
            ["--max-iterations", "30", "--rel-gap", "0.002",
             "--reduced-costs", "--rc-fixer"], np=8)
        self.assertLessEqual(bound, ef + 1e-5 * abs(ef))
        self.assertGreaterEqual(incumbent, ef - 1e-5 * abs(ef))

    def test_unknown_solver_option(self):
        self.write_files(FARMER, ["--num-scens", "3"])
        args = ["--max-iterations", "3",
                "--lagrangian-solver-options", "no_such_option=1"]
        if "cplex" in SOLVER:  # takes only a few options, and ignores the others
            out, _, _ = self.run_farmer(args, np=3)
            self.assertIn("ignores the cplex option 'no_such_option'", out)
        else:
            with self.assertRaisesRegex(AssertionError, "no_such_option"):
                self.run_farmer(args, np=3)


class _FakeOpt:
    """One rank's skeleton scenarios, with W."""

    def __init__(self, files_dir):
        self.phbase = PHBase(
            {"solver_name": "none", "PHIterLimit": 1, "defaultPHrho": 1.0,
             "convthresh": 0.0, "verbose": False, "display_progress": False,
             "iter0_solver_options": {}, "iterk_solver_options": {}},
            ["s0", "s1"], bounder.skeleton_creator,
            scenario_creator_kwargs={"files_dir": files_dir})
        self.phbase.attach_Ws_and_prox()


class _SpokeWithoutAHub(bounder.DispatchLagrangianOuterBound):
    """The spoke's own main(), with everything it calls recorded."""

    cylinder_rank = 1

    def __init__(self, opt, asynchronous, publications, bounds):
        self.opt = opt
        self._dual_source_is_asynchronous = asynchronous
        self._publications = list(publications)
        self._bounds = list(bounds)
        self._nonant_len_receive_buffer = SimpleNamespace(id=lambda: self._write_id)
        self.calls, self.Ws, self.sent = [], [], []

    localWs = property(lambda self: self._W)

    def got_kill_signal(self):
        return not self._publications

    def update_Ws(self):
        self._write_id, self._W = self._publications.pop(0)
        return self._W is not None

    def receive_nonant_bounds(self):
        self.calls.append("bounds")

    def lagrangian_prep(self, kill_check=None):
        self.kill_check = kill_check

    def lagrangian(self, write_id=0):
        self.calls.append(("pass", write_id))
        self.Ws.append([[w._value for w in s._mpisppy_model.W.values()]
                        for s in self.opt.local_scenarios.values()])
        return self._bounds.pop(0)

    def finish_dispatch(self):
        return None

    def send_bound(self, bound):
        self.sent.append(bound)


class TestWithoutTheModule(unittest.TestCase):
    """What is checked before the C++ is needed."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="dispatch_test_")
        self.addCleanup(shutil.rmtree, self.tmp)

    def write(self, name, mps="NAME x\nROWS\n", two_stage=False):
        with open(os.path.join(self.tmp, name + ".mps"), "w") as f:
            f.write(mps)
        tree = {"scenarioData": {"scenProb": 0.5},
                "treeData": {"globalNodeCount": 2, "nodes": {
                    "ROOT": {"serialNumber": 0, "condProb": 1.0,
                             "nonAnts": ["x(1)", "x(2)"]},
                    "ROOT_0": {"serialNumber": 1, "condProb": 0.5,
                               "nonAnts": ["y"]}}}}
        if two_stage:
            del tree["treeData"]["nodes"]["ROOT_0"]
        with open(os.path.join(self.tmp, name + "_nonants.json"), "w") as f:
            json.dump(tree, f)

    def spoke(self, **values):
        cfg = config.Config()
        add_driver_args(cfg)
        cfg.add_to_config("mps_files_directory", "", str, None)
        for name, value in dict({"lagrangian_dispatch": True, "solver_name": "gurobi",
                                 "mps_files_directory": self.tmp,
                                 "default_rho": 1.0}, **values).items():
            cfg[name] = value
        module = SimpleNamespace(solver_name="gurobi")
        with patch.dict(sys.modules, {"mpisppy_dispatch": module}):
            return vanilla.dispatch_lagrangian_spoke(cfg, None, None, ["s0", "s1"])

    def test_skeleton(self):
        self.write("s0")
        model = bounder.skeleton_creator("s0", files_dir=self.tmp)
        self.assertEqual(model._mpisppy_probability, 0.5)
        self.assertEqual([n.name for n in model._mpisppy_node_list], ["ROOT", "ROOT_0"])
        self.assertEqual([[v.index() for v in n.nonant_vardata_list]
                          for n in model._mpisppy_node_list], [["x(1)", "x(2)"], ["y"]])

    def test_maximization_is_refused(self):
        for text in ("NAME x\nOBJSENSE\n    MAX\nROWS\n", "NAME x\nOBJSENSE MAXIMIZE\nROWS\n",
                     "NAME x\nOBJSENSE\n  Maximise\nROWS\n",
                     "NAME x\nOBJSENSE\nMAXIMUM\nROWS\n"):
            with self.subTest(text=text):
                self.write("s0", mps=text)
                with self.assertRaisesRegex(RuntimeError, "only minimization"):
                    bounder.skeleton_creator("s0", files_dir=self.tmp)
        self.write("s0", mps="* MAX\nNAME MAX\nOBJSENSE\n    MIN\nROWS\n N MAX\n")
        bounder.skeleton_creator("s0", files_dir=self.tmp)

    def test_spoke_dict(self):
        self.write("s0")
        self.write("s1")
        spoke = self.spoke(dispatch_pod_size=3)
        self.assertIs(spoke["spoke_class"], bounder.DispatchLagrangianOuterBound)
        options = spoke["opt_kwargs"]["options"]
        self.assertEqual(options["dispatch_options"]["pod_size"], 3)
        self.assertFalse(options["presolve"])

    def test_missing_files(self):
        self.write("s0")
        with self.assertRaisesRegex(RuntimeError, r"s1\.mps"):
            self.spoke()

    def test_options_it_cannot_take(self):
        self.write("s0")
        self.write("s1")
        for values, text in (
                ({"mps_files_directory": None}, "--mps-files-directory"),
                ({"cvar": True}, "--cvar"),
                ({"scenarios_per_bundle": 2}, "--scenarios-per-bundle"),
                ({"lagrangian_starting_mipgap": 0.1}, "--lagrangian-starting-mipgap"),
                ({"solver_name": "cplex"}, "built for gurobi")):
            with self.subTest(values=values):
                with self.assertRaisesRegex(RuntimeError, text):
                    self.spoke(**values)
        self.spoke(solver_name="cplex", lagrangian_solver_name="gurobi_persistent")

    def run_main(self, asynchronous):
        for name in ("s0", "s1"):
            self.write(name, two_stage=True)
        opt = _FakeOpt(self.tmp).phbase
        spoke = _SpokeWithoutAHub(
            opt, asynchronous,
            [(0, None), (1, [1.0, 2.0, 3.0, 6.0]), (4, [5.0, 5.0, -5.0, -5.0])],
            [None, -7.5])
        with patch.object(bounder, "format_statistics",
                          lambda stats, skipped: f"skipped {skipped}"), \
                patch.object(bounder, "global_toc") as toc:
            spoke.main()
        self.assertIn("skipped 2", toc.call_args[0][0])
        self.assertEqual(spoke.calls, ["bounds", ("pass", 1), "bounds", ("pass", 4)])
        self.assertEqual(spoke.sent, [-7.5])  # and nothing for the pass without one
        return spoke

    def test_main(self):
        spoke = self.run_main(asynchronous=False)
        self.assertEqual(spoke.Ws, [[[1.0, 2.0], [3.0, 6.0]],
                                    [[5.0, 5.0], [-5.0, -5.0]]])

    def test_asynchronous_W_is_projected(self):
        # else the bound is not valid: the first W has means 2 and 4
        spoke = self.run_main(asynchronous=True)
        self.assertEqual(spoke.Ws, [[[-1.0, -2.0], [1.0, 2.0]],
                                    [[5.0, 5.0], [-5.0, -5.0]]])

    def test_kill_check_reads_the_shutdown_buffer(self):
        spoke = self.run_main(asynchronous=False)
        self.assertEqual(spoke.kill_check, spoke._hub_has_ended)
        buffer = [0.0]
        spoke.receive_buffers = {("SHUTDOWN", 0): buffer}
        spoke._make_key = lambda field, origin: (field.name, origin)
        hub = {"value": 0.0}

        def get_receive_buffer(buf, field, origin, synchronize):
            self.assertFalse(synchronize)  # other ranks may be in a solve
            buf[0] = hub["value"]

        spoke.get_receive_buffer = get_receive_buffer
        self.assertFalse(spoke._hub_has_ended())
        hub["value"] = 1.0
        self.assertTrue(spoke._hub_has_ended())

    def test_missing_module(self):
        with patch.dict(sys.modules, {"mpisppy_dispatch": None}):
            with self.assertRaisesRegex(RuntimeError, "mpisppy_dispatch"):
                bounder.import_mpisppy_dispatch("gurobi")


if __name__ == "__main__":
    unittest.main()
