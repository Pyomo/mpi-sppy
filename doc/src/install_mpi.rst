.. _Install mpi4py:

Install mpi4py
==============

A recent version of MPI and a compatible version of ``mpi4py`` are needed for parallel operation and ``mpi4py`` is assumed to be available for import by most of
the code-base (an exception is :ref:`sputils.create_EF`).

Here are two methods that seem to work well for installation, at least when considering non-HPC platforms.

#. Install OpenMPI and mpi4py using conda.

   * ``conda install openmpi; conda install mpi4py``  (in that order)
  
#. If you already have an existing version of MPI, it may be better to compile mpi4py against it. This can be done by installing mpi4py through pip.

   * ``CC=mpicc python -m pip install --verbose --force-reinstall --no-binary=mpi4py mpi4py``

#. It is also possible to automate mpi4py installation through pip as an optional dependency when installing mpi-sppy from pip or from source by adding the `[mpi]` extras flag.

   * ``pip install -e .[mpi]`` (after cloning and moving to the repo root directory)

Native MPI progress worker
^^^^^^^^^^^^^^^^^^^^^^^^^^

With some MPI runtimes (such as mvapich <= 2.3.7, openmpi 4.1), passive-target
one-sided RMA can cause heap violations and/or hangs preventing solver progress.
On some HPC systems, this was intermittent and no runtime option/configuration
was found as a workaround. The MPI Progress Thread (aka native progress worker)
is a dedicated thread managed by mpi-sppy to handle asynchronous RMA progress
reliably across different MPI runtimes. **Users who are on a shared memory system
probably do not need this option.** The native progress worker adds negligible
overhead but requires the worker to be compiled following the steps below.

Installing the Native MPI progress worker
-----------------------------------------

The native MPI progress worker is only built when a supported configuration is
available: an existing MPI runtime, ``mpi4py``, linux or macOS, and a C/C++ compiler.
**The MPI runtime and compiler used to build the progress worker must match the runtime
used by mpi4py.** This is checked automatically when the extension is compiled, but
it might not catch all cases.
The native MPI progress worker is not currently supported on Windows.

After installing MPI following one of the methods from above, mpi-sppy needs to
be built from source to properly detect the MPI runtime for the worker. The ``[mpi]``
extra alone does not enable the native progress worker as pip cannot resolve the
MPI runtime in its build environment. Use one of the following methods to install
mpi-sppy with the MPI progress worker:

* Installing from a local source (editable install)::

   python -m pip install "setuptools>=68" wheel
   CC=mpicc python -m pip install --force-reinstall --no-binary=mpi4py mpi4py
   CC=mpicc python -m pip install --verbose --no-build-isolation ".[mpi]"

* Installing from a PyPI release::

   python -m pip install "setuptools>=68" wheel
   CC=mpicc python -m pip install --force-reinstall --no-binary=mpi4py mpi4py
   CC=mpicc python -m pip install --verbose --no-build-isolation --no-binary=mpi-sppy "mpi-sppy[mpi]"

It is recommended to install mpi-sppy with the ``--verbose`` option to verify the
MPI progress worker was compiled correctly during the build.

Using the Native MPI progress worker
------------------------------------

After it is installed, the native MPI progress worker can be enabled by setting
``MPISPPY_MPI_PROGRESS_THREAD=1`` before running mpi-sppy. Without that environment
variable set, the progress worker will not be used.

Note that when using the native MPI progress worker, mpi-sppy should be launched
with an additional rank to cover the progress thread.

**For MVAPICH >2.3.7:** for newer MVAPICH versions, mpi-sppy will check if
``MVAPICH_ASYNC_PROGRESS=1`` is set. If so, mpi-sppy will favor the MPI runtime
progress thread over its own progress thread, so ``MPISPPY_MPI_PROGRESS_THREAD=1``
will be ignored.

By default, the native MPI progress worker polls at a default frequency of 500
microseconds. This can be changed if needed by setting
``MPISPPY_MPI_PROGRESS_INTERVAL_US`` to specify the desired polling frequency
in microseconds.

Verifying MPI install
^^^^^^^^^^^^^^^^^^^^^

To check the MPI runtime without importing mpi-sppy by default, give this
command (once mpi-sppy is installed it works from any directory):

``mpirun -n 2 python -m mpi4py -m mpi_one_sided_test``

With ``MPISPPY_MPI_PROGRESS_THREAD`` unset or set to ``0``, this checks the MPI
runtime's passive-target RMA progress. Set it to ``1`` to check the same operation with
mpi-sppy's progress worker active while the target is idle. The worker might
cause the test to pass if the native runtime check failed.

If you don't see any error messages, you might have an MPI
installation that will work well. Note that even if there is
an error message, mpi-sppy may still execute and return correct
results. 

no MPI?
^^^^^^^

If you can't get MPI and mpi4py, some functionality is still
available. In particular, it is possible to solve the EF
directly. (See :ref:`no mpi4py` for a little more
information.)  However, most of the examples and most of the
documentation assumes you have mpi4py installed and running correctly.


AN IMPORTANT NOTE FOR MPICH USERS ON HPC PLATFORMS
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
At least on some US Department of Energy (e.g., at Lawrence Livermore National Laboratory) compute clusters, users of mpi-sppy that are using an MPICH implementation of MPI may need to set the following in order for both (1) proper execution of the one-sided test referenced above and (2) rapid results when running any of the algorithms shipped with mpi-sppy:

export MPICH_ASYNC_PROGRESS=1

Without this setting, we have observed run-times increase by a factor of between 2 and 4, due to non-blocking point-to-point calls apparently being treated as blocking.

Further, without this setting and in situations with a large number of ranks (e.g., >> 10), we have observed mpi-sppy stalling once scenario instances are created.


Other pip extras
^^^^^^^^^^^^^^^^

In addition to ``[mpi]``, mpi-sppy declares other ``pip`` extras that can
be combined with it (with commas, e.g. ``pip install -e ".[mpi,dev]"``):

* ``extras`` -- every pip-installable optional feature of the library
  itself: ``scipy`` (confidence intervals, quadratic prox approximation,
  kkt utilities), ``pandas`` (rho CSV utilities, W tracking),
  ``matplotlib`` (plotting), ``dill`` (pickled scenario bundles), and
  ``mip`` (MPS/LP/SMPS file input).
* ``test`` -- everything in ``extras`` plus the tools the test suite and
  the examples need beyond a solver (``pytest``, ``coverage``,
  ``addheader``, and ``gridx-egret`` for the unit commitment examples).
* ``doc`` -- Sphinx and the theme used to build the documentation.
* ``dev`` -- the one-stop shop for contributors: everything in ``test``
  and ``doc`` plus ``ruff`` (linting).

Solvers (e.g. cplex, gurobipy, xpress) are deliberately in no extra:
which one to install is a licensing decision, so install your solver of
choice separately.
