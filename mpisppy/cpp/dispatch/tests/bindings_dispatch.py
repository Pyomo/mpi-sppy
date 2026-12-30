###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""mpisppy_dispatch from Python, with stand-in models.

Run with mpiexec and -m mpi4py; exits non-zero on failure.
"""

import time

import mpisppy_dispatch
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.Get_rank(), comm.Get_size()
HOMES = 3
NAMES = [f"s{rank * HOMES + k}" for k in range(HOMES)]


def dispatcher(stand_in, **options):
    lib = mpisppy_dispatch.Dispatcher()
    lib.init(comm, "unused", NAMES, dict(options, stand_in=stand_in))
    return lib


def arrays(value):
    return [np.full(2, float(value)) for _ in NAMES]


def expect_error(kind, f, text):
    try:
        f()
    except kind as e:
        assert text in str(e), str(e)
    else:
        raise AssertionError(f"no {kind.__name__}")


def test_passes():
    lib = dispatcher({"solve_seconds": 0.001, "probability": 0.5},
                     pod_size=2, simultaneous_solves=2)
    for p in range(10):
        r = lib.run_pass("lagrangian", p, arrays(rank), arrays(1), arrays(p))
        # see StandInSlot::solve
        expected = 0.5 * HOMES * sum(p + 2 * q + 2 * 1 + 4 * p for q in range(size))
        assert r["complete"] and not r["killed"] and r["failed"] == 0, r
        assert abs(r["value"] - expected) < 1e-9, (r["value"], expected)
        solved = sorted(s["name"] for row in comm.allgather(r["solves"]) for s in row)
        assert solved == sorted(f"s{k}" for k in range(HOMES * size)), solved
    stats = lib.final_statistics()
    assert stats["passes"]["sum"] == 10
    assert stats["finished"]["sum"] == 10 * HOMES * size
    lib.finalize()


def test_kill():
    # The check is Python, called while run_pass has released the GIL.
    lib = dispatcher({"solve_seconds": 30.0})
    start = time.time()
    lib.set_kill_check(lambda: time.time() > start + 0.2, 0.01)
    r = lib.run_pass("lagrangian", 0, arrays(0), arrays(0), arrays(0))
    assert r["killed"] and not r["complete"], r
    assert time.time() - start < 10
    lib.finalize()


def test_mistakes():
    expect_error(ValueError, lambda: dispatcher({}, pods=3), "pods")
    expect_error(ValueError, lambda: dispatcher({"sleep": 3}), "sleep")
    lib = dispatcher({})
    a = arrays(0)
    expect_error(ValueError, lambda: lib.run_pass("xhat", 0, a, a, a), "xhat")
    expect_error(ValueError, lambda: lib.run_pass("lagrangian", 0, None, a, a), "needs W")
    expect_error(ValueError, lambda: lib.run_pass("lagrangian", 0, a[1:], a, a), "W has 2")
    lib.finalize()


test_passes()
test_kill()
test_mistakes()
if rank == 0:
    print("OK")
