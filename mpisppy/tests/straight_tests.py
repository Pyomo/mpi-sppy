###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# straight smoke tests (with no unittest, which is a bummer but we need mpiexec)
# For coverage: python straight_tests.py --python-args="-m coverage run --parallel-mode --source=mpisppy"

import os
import shlex
import shutil
import subprocess
import sys

from mpisppy.tests.utils import get_solver

# Parse --python-args (extra args inserted after "python" in subcommands, e.g. for coverage)
python_args = ""
_remaining = []
_i = 1
while _i < len(sys.argv):
    if sys.argv[_i].startswith("--python-args="):
        python_args = sys.argv[_i].split("=", 1)[1]
    elif sys.argv[_i] == "--python-args" and _i + 1 < len(sys.argv):
        _i += 1
        python_args = sys.argv[_i]
    else:
        _remaining.append(sys.argv[_i])
    _i += 1
sys.argv = [sys.argv[0]] + _remaining

solver_available, solver_name, persistent_available, persistent_solver_name = get_solver()

badguys = []

_tests_dir = os.path.dirname(os.path.abspath(__file__))


def _doone(cmdstr: str) -> bool:
    """Run a shell command. Return True on success, False on failure.
    Write stdout/stderr to mpisppy/tests/last_mpiexec.log for debugging.
    """
    print("testing:", cmdstr)

    log = os.path.join(_tests_dir, "last_mpiexec.log")

    # Use bash so the redirection and quoting behave predictably.
    script = (
        "set +e\n"
        "echo '=== preflight ==='\n"
        "echo 'pwd:' $(pwd)\n"
        "echo 'python:' $(command -v python)\n"
        "echo 'python -V:' $(python -V 2>&1)\n"
        "echo 'sys.executable:' " + shlex.quote(sys.executable) + "\n"
        "echo 'mpiexec:' $(command -v mpiexec || echo MISSING)\n"
        "echo 'mpiexec --version:'\n"
        "mpiexec --version 2>&1 || true\n"
        "echo '=== command ==='\n"
        f"echo {shlex.quote(cmdstr)}\n"
        "echo '=== output ==='\n"
        f"{cmdstr}\n"
        "rc=$?\n"
        "echo '=== done; rc='${rc}\n"
        "exit ${rc}\n"
    )

    # Look bash up on PATH: on Windows a bare "bash" is found in System32
    # first, and that one is the WSL launcher, not Git Bash.
    bash = shutil.which("bash")
    if bash is None:
        raise RuntimeError("straight_tests.py needs bash on PATH")
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run([bash, "-lc", script], stdout=f, stderr=subprocess.STDOUT)

    if p.returncode != 0:
        # include tail of log for convenience
        try:
            with open(log, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            tail = "".join(lines[-200:])
        except Exception as e:
            tail = f"(Could not read log {log}: {e})\n"

        badguys.append(
            f"Test failed with code {p.returncode}:\n{cmdstr}\n"
            f"--- log (tail) {log} ---\n{tail}\n"
        )
        return False

    return True


#####################################################
# aircond
example_dir = os.path.join(_tests_dir, "..", "..", "examples", "aircond")
fpath = os.path.join(example_dir, "aircond_cylinders.py")
jpath = os.path.join(example_dir, "lagranger_factors.json")

# PH and lagranger rescale factors w/ FWPH
fwphSaveFile = os.path.join(_tests_dir, "fwph_trace.txt")

# Use the exact interpreter running this test (important for CI/conda/venv)
pyexe = shlex.quote(sys.executable)

# -W: escalate any RuntimeWarning from the buffer inspector to a hard error,
# so a healthy run with --inspect-buffers-on-shutdown is also a buffer health
# check. (Doubles as a general multi-stage cylinder health check.)
# Must come before python_args -- when python_args is "-m coverage run ...",
# -W after it gets parsed by coverage instead of by Python.
warning_filter = "-W error::RuntimeWarning:mpisppy.cylinders.spoke"
cmdstr = (
    f"mpiexec -np 4 {pyexe} {warning_filter} {python_args} -m mpi4py {shlex.quote(fpath)} "
    f"--bundles-per-rank=0 --max-iterations=5 --default-rho=1 "
    f"--solver-name={shlex.quote(solver_name)} "
    f'--branching-factors "4 3 2" '
    f"--Capacity 200 --QuadShortCoeff 0.3 --BeginInventory 50 "
    f"--rel-gap 0.01 --mu-dev 0 --sigma-dev 40 "
    f"--max-solver-threads 2 --start-seed 0 "
    f"--lagranger --lagranger-rho-rescale-factors-json {shlex.quote(jpath)} "
    f"--fwph --fwph-save-file {shlex.quote(fwphSaveFile)} --xhatshuffle "
    f"--inspect-buffers-on-shutdown"
)

ok = _doone(cmdstr)

# If the run succeeded, verify that FWPH wrote the file; then delete it.
if ok:
    if os.path.exists(fwphSaveFile):
        try:
            os.remove(fwphSaveFile)
        except OSError as e:
            badguys.append(f"Test wrote {fwphSaveFile} but could not delete it: {e}\n{cmdstr}")
    else:
        badguys.append(f"Test failed to write {fwphSaveFile}:\n{cmdstr}")


#####################################################
# generic_cylinders with MMW CI (farmer, wheel-based xhat)
gc_path = os.path.abspath(os.path.join(_tests_dir, "..", "..", "mpisppy", "generic_cylinders.py"))
farmer_module = os.path.abspath(os.path.join(_tests_dir, "..", "..", "examples", "farmer", "farmer"))

cmdstr = (
    f"mpiexec -np 2 {pyexe} {python_args} -m mpi4py {shlex.quote(gc_path)} "
    f"--module-name {shlex.quote(farmer_module)} "
    f"--num-scens 3 "
    f"--solver-name {shlex.quote(solver_name)} "
    f"--max-solver-threads 1 "
    f"--default-rho 1 "
    f"--max-iterations 3 "
    f"--xhatshuffle "
    f"--mmw-num-batches 2 "
    f"--mmw-batch-size 3 "
    f"--mmw-start 4"
)

_doone(cmdstr)


#####################################################
# mrp_generic: cylinder xhat generator (farmer, PH + lagrangian)
mrp_cyl_path = os.path.abspath(os.path.join(_tests_dir, "test_mrp_cylinders.py"))

cmdstr = (
    f"mpiexec -np 3 {pyexe} {python_args} -m mpi4py {shlex.quote(mrp_cyl_path)}"
)

_doone(cmdstr)


#####################################################
# generic_cylinders with both Jensen's flags (farmer)
# Exercises the outer-bound and xhat Jensen's paths inside the
# lagrangian and xhatshuffle spokes' main() bodies.
cmdstr = (
    f"mpiexec -np 3 {pyexe} {python_args} -m mpi4py {shlex.quote(gc_path)} "
    f"--module-name {shlex.quote(farmer_module)} "
    f"--num-scens 3 "
    f"--solver-name {shlex.quote(solver_name)} "
    f"--max-solver-threads 1 "
    f"--default-rho 1 "
    f"--max-iterations 2 "
    f"--lagrangian --xhatshuffle "
    f"--lagrangian-try-jensens-first --xhatshuffle-try-jensens-first"
)

_doone(cmdstr)


#####################################################
# generic_cylinders with --grad-rho and --ph-xfeas-spoke (issue #876).
# GradRho also runs on the ph_xfeas spoke, and with --eval-at-xhat it reads
# BEST_XHAT there, so the spoke has to register its extensions' fields.
cmdstr = (
    f"mpiexec -np 3 {pyexe} {python_args} -m mpi4py {shlex.quote(gc_path)} "
    f"--module-name {shlex.quote(farmer_module)} "
    f"--num-scens 3 "
    f"--solver-name {shlex.quote(solver_name)} "
    f"--max-solver-threads 1 "
    f"--default-rho 1 "
    f"--max-iterations 3 "
    f"--xhatshuffle --ph-xfeas-spoke --grad-rho --eval-at-xhat"
)

_doone(cmdstr)


#####################################################
# --grad-rho with no xhat spoke (issue #973). Without --eval-at-xhat GradRho
# never reads the incumbent, so it must not ask for a BEST_XHAT buffer.
cmdstr = (
    f"mpiexec -np 2 {pyexe} {python_args} -m mpi4py {shlex.quote(gc_path)} "
    f"--module-name {shlex.quote(farmer_module)} "
    f"--num-scens 3 "
    f"--solver-name {shlex.quote(solver_name)} "
    f"--max-solver-threads 1 "
    f"--default-rho 1 "
    f"--max-iterations 3 "
    f"--ph-dual --ph-primal-hub --grad-rho"
)

_doone(cmdstr)


#####################################################
# Distributed L-shaped with a multi-rank hub and a separate master.
# Use moving references so this smoke test does not require Ipopt.
lshaped_path = os.path.abspath(
    os.path.join(_tests_dir, "..", "..", "examples", "farmer", "farmer_lshapedhub.py")
)

cmdstr = (
    f"mpiexec -np 3 {pyexe} {python_args} -m mpi4py {shlex.quote(lshaped_path)} "
    f"--num-scens 3 "
    f"--bundles-per-rank=0 "
    f"--max-iterations=50 "
    f"--solver-name={shlex.quote(solver_name)} "
    f"--max-solver-threads 1 "
    f"--rel-gap=0.0 "
    f"--lshaped-stabilization-initial-reference xbar "
    f"--lshaped-stabilization-initial-reference-weight 0"
)

_doone(cmdstr)

# Preserve the legacy embedded-scenario indexing regression (issue #551).
cmdstr = (
    f"mpiexec -np 3 {pyexe} {python_args} -m mpi4py -m unittest "
    "mpisppy.tests.test_lshaped_standard_l1.TestStandardL1LShapedSolve."
    "test_embedded_farmer_scenario_on_multiple_ranks"
)

_doone(cmdstr)


#######################################################
if badguys:
    print("\nstraight_tests.py failed commands:")
    for msg in badguys:
        print(msg)
    raise RuntimeError("straight_tests.py had failed commands")
else:
    print("straight_test.py: all OK.")
