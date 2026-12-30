.. _sec-dispatch:

Lagrangian bound with solves dispatched in C++
==============================================

``--lagrangian-dispatch`` adds an outer bound spoke that computes Lagrangian
bounds, as ``--lagrangian`` does (see :ref:`Spokes`), but divides the solves
among its ranks differently. The scenarios can be LPs or MIPs. The bounds the two
spokes send need not be equal: they can use different W, and a MIP solve that
stops within its gap can stop at a different bound.

With ``--lagrangian``, each rank of the spoke solves its own scenarios, so
every bound waits for the slowest rank, and each rank holds a Pyomo model and a
solver model of each of its scenarios. The wait is longest when some scenarios
take much longer to solve than others, as MIPs often do. With
``--lagrangian-dispatch``:

* a rank that has run out of work solves scenarios of the spoke's other ranks;
* a rank can solve several scenarios at once, each in its own thread;
* a rank need not keep all its solver models in memory, and does not have full Pyomo
  models.

The bound is sent to the hub when every scenario has been solved at the same W.
Hub iterations that end in the meantime are skipped.

The spoke needs the compiled module ``mpisppy_dispatch``. It is optional, a
normal mpi-sppy install does not build it, and only this spoke uses it. It is
built by the same command as the FW-APH hub's module, from a clone of mpi-sppy,
for one solver; see :ref:`sec-aphfw` for what that takes. The FW-APH hub does not
use ``mpisppy_dispatch``, and the spoke does not need the FW-APH hub.

Running it
----------

The spoke reads its scenarios from MPS files, so the run must too. Write them
first, then run from them::

   python -m mpisppy.generic_cylinders --module-name farmer --num-scens 6 \
       --farmer-with-integers --default-rho 1 \
       --write-scenario-lp-mps-files-dir farmer_files

   mpiexec -np 6 python -m mpi4py -m mpisppy.generic_cylinders \
       --mps-files-directory farmer_files --solver-name gurobi \
       --default-rho 1 --max-iterations 100 --rel-gap 0.001 \
       --lagrangian-dispatch --xhatshuffle

The solver must be the one the module was built for. If the other cylinders use
a different solver, give the spoke's with ``--lagrangian-solver-name``.

For bundles, write the files with ``--scenarios-per-bundle``, then run from them
without that option and with ``--turn-off-names-check`` (the files of different
bundles have different variable names).

Options
-------

``--lagrangian-dispatch-rank-ratio``
   Ranks of the spoke relative to the hub (see :ref:`flexible_ranks`).

``--dispatch-simultaneous-solves``
   Scenarios a rank solves at once (default 1). Each solve also uses the
   solver's own threads, so a rank needs at least this number times the
   solver's ``threads`` option as its number of cores.

``--dispatch-models-in-memory``
   Solver models a rank keeps in memory. It must be at least
   ``--dispatch-simultaneous-solves``. The default, 0, keeps all of the rank's
   own scenarios and one more model for each simultaneous solve. With fewer,
   the others are read from their files for each solve, and the models kept are
   the ones that take longest to read compared with their solve time.

``--dispatch-pod-size``
   The ranks of the spoke are divided into pods. The ranks of a pod share one
   list of scenarios, and a rank takes scenarios from other pods only when its
   own pod's list is empty. The default, 0, makes each compute node a pod.

``--dispatch-mip-starts-kept``
   How many earlier solutions of each scenario to keep as MIP starts for its next
   solve (default 1; 0 keeps none). With HiGHS, a value above 1 does not help:
   HiGHS accepts only one MIP start for a solve, so it gets the most recent
   solution and the older ones are not used.

``--dispatch-node-local-dir``
   A directory that each compute node has to itself. If given, each rank copies
   the files of its own scenarios there at startup, and they are read from there
   when a model is read again. The copies are removed at the end of the run, but a run
   that stops on an error can leave them behind, in a directory named
   ``mpisppy_dispatch_`` and six characters. The files of scenarios taken from other compute nodes are read from
   ``--mps-files-directory``.

``--dispatch-kill-check-seconds``
   How often the spoke checks, during its solves, whether the hub has ended the
   run (default 1.0).

The spoke uses the options of the Lagrangian spoke for its solves:
``--lagrangian-solver-name``, ``--lagrangian-solver-options`` and
``--lagrangian-iterk-mipgap``, and the options for all cylinders, such as ``--max-solver-threads``. They are passed on under the
solver's own names, and a name that the solver does not know is an error. A
CPLEX build takes only the relative MIP gap, the time limit and the number of
threads, and ignores other options with a warning.

A solve that stops at a time limit still gives a valid bound if the solver has
one. If the solve of any scenario gives no bound, the spoke sends none for that W,
and the first time this happens it prints a warning.

Statistics
----------

At the end of a run the spoke prints statistics that help to choose the
options: the length of a pass (one solve of every scenario), the share of the time
spent solving, how long the ranks waited for the last solve, how many models were
read again, and how many scenarios were taken from other pods.

Limitations
-----------

* Only minimization. A maximization file is refused.
* The files must be MPS files; ``.lp`` files are not read.
* ``--scenarios-per-bundle`` cannot be used in the same run (see above).
* It has no solve at iteration 0, so options for iteration 0 do not apply to it.
* ``--cvar`` cannot be used in the same run. Write the files with it, then run
  from them without it.
* ``--solver-log-dir`` and ``--tee-rank0-solves`` do nothing for this spoke; its
  solves print no log.
* Extensions do not apply to it.
* ``--lagrangian-starting-mipgap``, ``--lagrangian-mipgaps-json`` and
  ``--lagrangian-try-jensens-first`` are errors unless ``--lagrangian`` is also
  given, and then only that spoke uses them.
