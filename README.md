mpi-sppy
========

[![A COIN-OR Project](https://coin-or.github.io/coin-or-badge.png)](https://www.coin-or.org)

Optimization under uncertainty for [Pyomo](https://pyomo.org) and other models.

[Documentation is available at readthedocs](https://mpi-sppy.readthedocs.io/en/latest/) and
there is a [paper](https://link.springer.com/article/10.1007/s12532-023-00247-3).

mpi-sppy decomposes scenario-based stochastic programs and solves the
pieces in parallel. It provides progressive hedging (synchronous and
asynchronous), Frank-Wolfe progressive hedging, L-shaped decomposition,
and subgradient methods, with bounding and heuristic procedures running
alongside. Scenario models can come from Pyomo, from AMPL or GAMS, or as
MPS, LP, or SMPS files. See `INSTALL` for installation and `AUTHORS` for
the authors.

Project web page, support, and bug reports
------------------------------------------

- Project web page: https://github.com/Pyomo/mpi-sppy
- Bug reports, feature requests, and questions: open an issue at
  https://github.com/Pyomo/mpi-sppy/issues
- Project maintainer: David L. Woodruff, DLWoodruff@UCDavis.edu
- Code of conduct: https://www.coin-or.org/code-of-conduct/

Dependencies
------------

- Required (installed by pip): [Pyomo](https://pyomo.org) and numpy.
- A Pyomo-compatible solver, which is not installed automatically.
  Open-source choices include HiGHS, Cbc, Ipopt, and SCIP; commercial
  choices are CPLEX, Gurobi, and Xpress.
- For parallel runs: an MPI implementation (e.g., OpenMPI or MPICH) and
  mpi4py (the `[mpi]` extra).
- Optional (the `[extras]` extra): scipy, pandas, matplotlib, dill, and
  python-mip (`mip`, which reads MPS, LP, and SMPS files using Cbc).
- The proprietary bridges for AMPL and GAMS models need amplpy or gams,
  which are not installed by any extra.

Status for internal tests
-------------------------

[![pyo tracker](https://github.com/Pyomo/mpi-sppy/actions/workflows/pyotracker.yml/badge.svg)](https://github.com/Pyomo/mpi-sppy/actions/workflows/pyotracker.yml)

MPI
---

A recent version of MPI and a compatible version of mpi4py are needed.

Here are two methods that seem to work well for installation, at least when considering non-HPC platforms.

1. Install OpenMPI and mpi4py using conda. Keep the order.
    ```
    conda install openmpi
    conda install mpi4py
    ```
2. If you already have an existing version of MPI, it may be better compile mpi4py against it.
   This can be done by installing mpi4py though pip.
   ```
   CC=mpicc python -m pip install --verbose --force-reinstall --no-binary=mpi4py mpi4py
   ```
3. It is also possible to automate mpi4py installation through pip as an optional dependency when
   installing mpi-sppy from pip or from source by adding the `[mpi]` extras flag.
   ```shell
   pip install -e .[mpi]
   ```
   Run the line above after cloning and moving to the repo root directory.
   If you plan to run the tests or contribute, use `pip install -e ".[mpi,dev]"`
   instead to also get every optional feature package plus the test,
   documentation, and linting tools (the docs describe all of the extras).
4. For multi-node runs from a checkout on Linux or macOS, build mpi4py and the
   native MPI progress worker with the same MPI compiler in your virtualenv:
   ```shell
   python -m pip install "setuptools>=68" wheel
   CC=mpicc python -m pip install --verbose --force-reinstall --no-binary=mpi4py mpi4py
   CC=mpicc python -m pip install --no-build-isolation -e ".[mpi]"
   ```

When the MPI compiler probe succeeds, the extension is installed in that
virtualenv, even when several virtualenvs share the same checkout. MPI installs
remain usable without the extension for single-node wheels, including on Windows.
Multi-node wheels require either the mpi-sppy progress worker or MVAPICH native
async progress from a version newer than 2.3.7 on every rank. Setting
`MPISPPY_MPI_PROGRESS_THREAD=1` requires the worker and fails at startup if it
is missing, unless native async progress from MVAPICH newer than 2.3.7 is enabled with
`MVAPICH_ASYNC_PROGRESS=1`. See
[MPI installation](doc/src/install_mpi.rst) for the full commands.

To check the MPI runtime without importing mpi-sppy by default, run this
command (once mpi-sppy is installed it works from any directory):

```
mpirun -n 2 python -m mpi4py -m mpi_one_sided_test
```

With `MPISPPY_MPI_PROGRESS_THREAD` unset or set to `0`, this checks the MPI
runtime's passive-target RMA progress. Set it to `1` to run the same test with
mpi-sppy's progress worker active while the target is idle. The worker can
make the test pass even when the native runtime check fails.

If you don't see any error messages, you might have an MPI
installation that will work. Note that even if there is
an error message, mpi-sppy may still execute and return correct
results. Per the comment below, the run-times may just be 
unnecessarily inflated. If you're on an HPC, run this across two
nodes, with one rank on each node.

Installing mpi-sppy
-------------------

It is possible to pip install mpi-sppy; however, most users are better off
getting the software from Github because it is under active development.

Command-line programs
---------------------

Installing mpi-sppy — whether with `pip install mpi-sppy` or with
`pip install -e .` from a clone (the recommended way to work from source) —
puts a few console scripts on your `PATH`, so you can run the main drivers
without locating the files in your environment:

- `mpi-sppy-generic-cylinders` — the general-purpose driver, equivalent to
  `python -m mpisppy.generic_cylinders` (see the `generic_cylinders` docs).
- `mpi-sppy-mrp-generic` — the sequential-sampling (MRP) driver, equivalent
  to `python -m mpisppy.mrp_generic`.
- `mpi-sppy-one-sided-test` — the MPI one-sided diagnostic shown above.

For multi-rank parallel runs, the `python -m mpi4py` module form is still
recommended (e.g. `mpiexec -np 3 python -m mpi4py -m
mpisppy.generic_cylinders ...`) so that mpi4py installs its
abort-on-exception handler; a bare `mpiexec -np 3 mpi-sppy-generic-cylinders
...` runs, but a failure on one rank may leave the others hanging.

Citing mpi-sppy
---------------
If you find mpi-sppy useful in your work, we kindly request that you cite the following
[paper](https://link.springer.com/article/10.1007/s12532-023-00247-3):

```
 @article{mpi-sppy,
   title={A Parallel Hub-and-Spoke System for Large-Scale Scenario-Based Optimization Under Uncertainty},
   author={Bernard Knueven and David Mildebrath and Christopher Muir and John D Siirola and Jean-Paul Watson and David L Woodruff},
   journal = {Math. Prog. Comp.},
   volume = {15}, 
   pages = {591-–619},
   year={2023}
 }
```

AN IMPORTANT NOTE FOR MPICH USERS ON HPC PLATFORMS
--------------------------------------------------

At least on some US Department of Energy (e.g., at Lawrence Livermore
National Laboratory) compute clusters, users of mpi-sppy that are
using an MPICH implementation of MPI may need to set the following in
order for both (1) proper execution of the one-sided test referenced
above and (2) rapid results when running any of the algorithms shipped
with mpi-sppy:

```
export MPICH_ASYNC_PROGRESS=1
```

Without this setting, we have observed run-times increase by a factor
of between 2 and 4, due to non-blocking point-to-point calls
apparently being treated as blocking.

Further, without this setting and in situations with a large number of
ranks (e.g., >> 10), we have observed mpi-sppy stalling once scenario
instances are created.

2026 NOTICE: per-spoke solver-options now overlay the global dict
-----------------------------------------------------------------

The per-spoke solver-options flags (``--lagrangian-solver-options``,
``--reduced-costs-solver-options``, etc.) now **overlay** the
global ``--solver-options`` dict for that spoke instead of
**replacing** it. The spoke flag's keys win on the keys it names;
the global flag's other keys survive. Previously the spoke flag
wiped the global dict for that spoke.

In the unlikely event you relied on the spoke flag dropping a
global key, re-spell every key you want in the spoke options or
omit the global flag.
See the ``solver-options`` section of the generic_cylinders docs
for the worked example.

2022 NOTICE
-----------

There was a disruptive change on August 11, 2022 concerning how
options are accessed. See the file ``disruptions.txt`` for more
information. If you are a new user, this will not affect you,
regardless of how you install. If you are an
existing user, you should consider the disruption before updating to
the latest mpi-sppy. The documentation on readthedocs
probably refers to the newest version.
