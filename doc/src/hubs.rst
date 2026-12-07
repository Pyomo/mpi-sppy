.. _Hubs:

Hubs
====

In this section we describe some of the hub classes that are part of
the ``mpi-sppy`` release. When using ``generic_cylinders.py``
(see :ref:`generic_cylinders`), the hub algorithm is selected with a
command-line flag. The default hub is PH; alternatives include
``--APH``, ``--subgradient-hub``, ``--fwph-hub``, ``--ph-primal-hub``, and
``--aphfw-hub``.

Many of these hubs have hooks for extension
and modification provided in the form of :ref:`Extensions`.  Many of
the algorithms can be run in stand-alone mode (not as a hub with
spokes), which is briefly described in :ref:`Drivers`.  Most hubs have
an internal convergence metric, but the threshold option
(``--intra-hub-conv-thresh`` on the command line, ``intra_hub_conv_thresh``
in a ``Config`` object) is often set to a negative number so internal
convergence is ignored in favor of the threshold on the gap between
upper and lower bounds as computed by the spokes (``rel_gap`` and
``abs_gap`` in ``Config`` object).  Most hubs can be terminated
based on an iteration limit (``max_iterations`` in a ``Config`` object),
or a time limit in seconds (``time_limit`` in a ``Config`` object).

Slurm-aware shutdown
--------------------

``--slurm-buffer-seconds S`` reserves the final ``S`` seconds of a Slurm
allocation for completing an in-progress iteration and shutting down cleanly.
It reads Slurm's absolute job end time from ``SLURM_JOB_END_TIME`` and stops the
hub at the first ordinary time-limit check when ``S`` or fewer seconds remain.
The option is inactive by default. PH applies it to the hub; the distributed L-shaped
driver shares the resulting deadline with its main and heuristic masters.
It can be used without ``--time-limit``; the Slurm allocation supplies the
overall deadline in that case.

The buffer, ``S``, should be large enough for the longest plausible solve or iteration,
plus any checkpointing, synchronization, reporting, and other shutdown work.
Like ``--time-limit``, this is a soft iteration-boundary check: it does not
interrupt a solve, protect the iteration-0 solve, or guarantee that a buffer
which is too small will beat Slurm's termination. If both options are given,
the earlier of the mpi-sppy time limit and the Slurm-derived deadline ends the
run. Setting ``--slurm-buffer-seconds`` when ``SLURM_JOB_END_TIME`` is absent is
an error; when the option is omitted, mpi-sppy does not inspect Slurm at all.

For the distributed L-shaped driver, the effective deadline includes scenario
construction and startup as well as the main solve loop. It uses the existing
``time_limit`` shutdown path and does not impose native solver time limits.
The direct Python API accepts ``options['slurm_buffer_seconds']``; generic
cylinders forwards the command-line option automatically.

An additional gap-based termination option is supported by
``Config`` and ``cfg_vanilla.py``: ``max_stalled_iters``
(``--max-stalled-iters`` on the command line) that specifies how many
iterations can pass without an improvement to the gap between upper
and lower bounds.

PH
--

The PH implementation can be used with most spokes because it can
supply x and/or W values at every iteration and numerous extensions
are in the release.  It supports a full set of extension callout points.

.. _linearize_proximal:

Linearize proximal terms
^^^^^^^^^^^^^^^^^^^^^^^^

The proximal term can be approximated linearly using the PHoption
`linearize_proximal_terms` (which is included as
``--linearize-proximal-terms``). If this option is specified, then the
option `proximal_linearization_tolerance` (which is
``--proximal-linearization-tolerance`` on the command line) is a parameter.
A cut will be added if the proximal term approximation is looser than
this value (default 1e-1).


If only the binary terms should be 
approximated, the option `linearize_binary_proximal_terms` can be used. 

PHPrimal
--------
This is exactly like the PH hub, except it does not send W values.
It can be useful when some other cylinder is providing W values
(e.g., PHDualSpoke, RelaxedPHSpoke).


lshaped
-------

The L-shaped algorithm decomposes by stage and the current implementation is
for linear two-stage problems with continuous recourse and continuous or
integer first-stage variables. The distributed cut hub automatically adds its
required master spoke; the additional neighborhood heuristic is opt-in.
See :doc:`lshaped` for installation, defaults and application contracts.

cross_scen_hub
--------------

The cross scenario hub supports only two-stage problems at this time.

APH
---

An implementation of Asynchronous Projective Hedging as described in an OR
paper by Eckstein, Watson, and Woodruff.

FW-APH
------

Asynchronous projective hedging with Frank-Wolfe subproblem solves, selected
with ``--aphfw-hub``. The algorithm is C++ and needs an optional compiled
module, built from a clone of the repository; see :ref:`sec-aphfw`.

Subgradient
-----------

The Subgradient implemenation can be used with most spokes becuase it
also supplies x and/or W values at every iteration, and is largely based
on the PH implementation. It utilizes a constant step size rule based on
`rho` unless modified by an extension.

FWPH
----

The Frank-Wolfe progressive hedging hub can be used with most spokes
because it supplies x and/or W values as part of its solution process.
While FWPH is not known to converge to a primal solution for a SMIP, it
often discovers excellent incumbent values along the way (when paired with
an xhat spoke).

FWPH solves two kinds of subproblems: the scenario MIP/LP subproblems and
the proximal QP subproblems. By default both use ``--solver-name``, which
forces the user to pick a solver that can do both. To pair an LP/MIP-only
solver (such as ``glpk`` or ``cbc``) with an open-source QP solver (such as
``ipopt``), set ``--fwph-mip-solver-name`` and ``--fwph-qp-solver-name``
separately, e.g.::

   --fwph-hub --solver-name glpk --fwph-qp-solver-name ipopt

Either option falls back to ``--solver-name`` when it is not given, so
``--fwph-mip-solver-name`` is usually redundant with ``--solver-name``.

Hub Convergers
--------------

Execution of mpi-sppy programs can be terminated based on a variety of criteria.
The simplest is hub iteration count and the most common is probably relative
gap between upper and lower bounds. It is also possible to terminate
based on convergence within the hub; furthermore, convergence metrics within
the hub can be helpful for tuning algorithms.

The scenario decomposition methods (PH and APH) allow for optional
metrics to be used as plug-ins. From ``generic_cylinders.py`` the
``NormRhoConverger`` is wired in automatically when the
``--use-norm-rho-updater`` flag is set. The underlying hand-wired
pattern is preserved in the archived
``examples/farmer/archive/farmer_cylinders.py``, which contains::

   from mpisppy.convergers.norm_rho_converger import NormRhoConverger

and optionally passes ``NormRhoConverger`` to the hub constructor. Note that you can observe
the behavior of the hub converger using the option ``--with-display-convergence-detail``,
and can request subproblem-solve timing diagnostics (requires one subproblem per
rank) with ``--display-timing``.

Unfortunately, the word "converger" is also used to describe spokes that return bounds
for the purpose of measuring overall convergence (as opposed to convergence within the hub
algorithm.)  This word is used fairly deep in the code to distinguish spokes
that return bounds.

.. _checkpointing_your_converger:

Checkpointing your converger
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you write your own converger and use :ref:`checkpointing`, it has to say
what happens to its state across a stop and a resume, the same way an
extension does (see :ref:`checkpointing_your_extension`). A converger that
keeps history between iterations, such as an earlier iterate it compares
against, implements ``checkpoint_state()`` and ``restore_state(state)``. One
that recomputes everything from the current iterate implements them too, with
``checkpoint_state`` returning None and ``restore_state`` doing nothing. The
convergers shipped with mpi-sppy do the latter.

A converger that does neither, or only one, is refused when a checkpointed run
starts. Because the converger decides when the run stops, a fresh start could
end a resumed run at a different iteration than an uninterrupted run would.
