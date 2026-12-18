###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Write split.mps and split_nonants.json, a market split instance, to the
current directory: m equality rows over n binaries, with a planted 0/1
solution so it is feasible, and a cost for each binary.

    python make_split.py 20 3 1

makes the fixture of test_solver_layer.cpp (optimum 144).
"""

import json
import random
import sys


def main(n, m, seed):
    r = random.Random(seed)
    A = [[r.randint(0, 99) for _ in range(n)] for _ in range(m)]
    planted = [r.randint(0, 1) for _ in range(n)]
    b = [sum(A[i][j] * planted[j] for j in range(n)) for i in range(m)]
    c = [r.randint(1, 20) for _ in range(n)]

    lines = ["NAME          SPLIT", "ROWS", " N  OBJ"]
    lines += [f" E  R{i}" for i in range(m)]
    lines += ["COLUMNS", "    MARK0     'MARKER'                 'INTORG'"]
    for j in range(n):
        lines.append(f"    X{j+1:<8} OBJ       {c[j]}")
        for i in range(m):
            if A[i][j]:
                lines.append(f"    X{j+1:<8} R{i:<8} {A[i][j]}")
    lines += ["    MARK1     'MARKER'                 'INTEND'", "RHS"]
    lines += [f"    RHS1      R{i:<8} {b[i]}" for i in range(m)]
    lines += ["BOUNDS"]
    lines += [f" UP BND1      X{j+1:<8} 1" for j in range(n)]
    lines += ["ENDATA"]
    with open("split.mps", "w") as f:
        f.write("\n".join(lines) + "\n")

    nonants = {"scenarioData": {"name": "split", "scenProb": 1.0},
               "treeData": {"globalNodeCount": 1,
                            "nodes": {"ROOT": {"serialNumber": 0,
                                               "condProb": 1.0,
                                               "nonAnts": ["X1", "X2"]}}}}
    with open("split_nonants.json", "w") as f:
        json.dump(nonants, f, indent=2)
    print("planted solution's cost:", sum(c[j] * planted[j] for j in range(n)))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
