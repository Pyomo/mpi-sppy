.. _lshaped:

L-shaped decomposition
======================

The distributed L-shaped method supports linear two-stage stochastic programs
with continuous recourse and continuous or integer first-stage variables. It
automatically reserves one rank for the required master spoke; all remaining
ranks generate cuts and evaluate incumbent solutions. Optional heuristic masters
and a dedicated incumbent evaluator can reserve additional cylinders.

Scenarios must have one active linear objective and one scenario-tree node
named ``ROOT``, with the same ordered nonanticipative variable schema and
scenario-independent first-stage objective coefficients. Constraints must be
linear, recourse variables continuous, and SOS constraints are unsupported.
Register finite nonnegative scenario probabilities (or ``"uniform"``) through
the usual scenario interface; see :doc:`scenario_creator`.

Installation and first run
--------------------------

Install mpi-sppy and a working MPI implementation as described in
:doc:`quick_start` and :doc:`install_mpi`. The scenario solver must provide
optimal LP solutions and duals; the master solver must support the model's
LP or MIP. Xpress, Gurobi, CPLEX and HiGHS interfaces are exercised in tests,
but solver availability, licensing and performance remain environment-dependent.

The default startup reference search requires the selected master solver
(``root_solver``) to support continuous convex QPs. It uses that solver for
margin and xbar-proximity QPs; an additional economic LP is optional. No Ipopt
executable or fallback solver is used. Unsupported interfaces report an error. Set
``--lshaped-stabilization-initial-reference none`` to skip reference search.

Run this example from ``examples/farmer`` (or use your own importable model
module). For three scenarios, four ranks give
one scenario per hub rank:

.. code-block:: bash

    mpiexec -np 4 python -m mpi4py -m mpisppy.generic_cylinders \
        --module-name farmer --num-scens 3 \
        --solver-name highs --lshaped-hub

At least two ranks are required. The neighborhood master is **opt-in**:
``--lshaped-neighborhood-master`` reserves one additional singleton rank,
requiring at least three ranks in total. For three scenarios, use five ranks
to keep one scenario per hub rank with both masters. Selecting a neighborhood
strategy or its solver options alone does not enable it. Other spoke flags
(such as ``--xhatlshaped``) are rejected on this path before model construction.

Add ``--lshaped-incumbent-evaluator`` to run incumbent evaluations on a separate
cylinder. This is off by default. With it enabled, the rank count must be
``2 * E + M``, where ``E >= 1`` is the number of ranks in each evaluator cylinder
and ``M`` is the total number of singleton masters. For example, 12 ranks in
each evaluator plus the main and one neighborhood master require 26 ranks.
The two evaluator cylinders use matching scenario ownership and each holds a
full distributed copy of the recourse models and solver state. The option
does not itself enable a neighborhood master.

Dedicated incumbent evaluation (opt-in)
--------------------------------------

``--lshaped-incumbent-evaluator`` (Python ``incumbent_evaluator=True``) assigns
raw-master, imported-policy, and RENS/RINS candidate evaluations to the extra
cylinder. The cut hub keeps main LP/MIP separation, warm-up, and reference
refresh. The incumbent cylinder serves ready producers in round-robin order;
it can work while the hub is solving recourse. Master request sequencing stays
the same: the main master still waits for its raw-point evaluation before
submitting the next separation candidate, while overlapping a master solve.

Scenario construction overlaps main preparation. Once the main wait-and-see
points are available, the extra cylinder prepares its own recourse solvers and
evaluates those scenario-local points while the main cylinder starts reference
warm-up. These distinct points initialize solver state; they do not certify an
incumbent. Each rank warms its local scenarios independently, checking stop
notifications and the deadline between solves. The cylinder begins candidate
evaluation after all local warm-up work has completed or stopped.
The extra cylinder uses ``sp_solver`` and its options, with solver
logs in the ``incumbent_evaluator`` subdirectory when logging is enabled.
Solver-option layers advance with this cylinder's own candidate evaluations.
Its ``local_diagnostics['incumbent_evaluator']`` reports the evaluation count,
recourse solve time, warm-up time, and last retained candidate ID on each rank.
Extensions run independently on both sets of scenario models, with the same
evaluation context and solve lifecycle. Scenario metadata and first-stage
coordinates must match; generated rows and local solution caches remain
independent.

When a neighborhood master is enabled, it may solve its own unrestricted
economic LP and start RENS before the first stabilization reference is certified.
The centered warm-up point is not used as a RENS reference. This early search
is enabled only with the dedicated evaluator.

The evaluator spoke certifies incumbents using complete same-point results from
all its scenario owners and the producing master's actual cost and eligibility.
It retains only its best certified scenario solution, independently of hub
progress. A compact certificate reports the objective and scenario costs to the
hub and lets the producing master retain matching auxiliary and embedded-scenario
values. The hub owns global bound comparisons, cut admission, aggregation, and
delivery; generated cuts still enter its shared pools.

At shutdown, completed in-flight evaluations can improve the final incumbent.
The winning evaluator cylinder writes its own retained scenario solution; the
producing master writes any embedded scenarios. Scenario primals are never
transferred to the hub. Public solution exports include only these winning owners.

Both cylinders stop taking new candidates at the overall deadline. Solves and
candidate evaluations already underway finish, and shutdown drains their
messages. The ordinary shared-evaluator configuration is unchanged when the
option is absent.

The private communicator uses matched nonblocking receives, so polling a
visible message does not wait for its entire payload. This isolates the traffic
but does not guarantee background MPI progress while a rank is inside a solver;
that depends on the MPI implementation. Pending transfers resume as ranks
return to MPI calls, and shutdown completes outstanding transfers.

Python API and explicit masters
-------------------------------

The hub uses SPOpt application extensions for scenario solves,
including startup solves. Cylinder factories only declare configuration;
models and solvers are built when the wheel runs, after extensions and the
module's ``hub_and_spoke_dict_callback`` have been applied. That callback sees
the required master in the spoke list and can set its ``master_creator`` and
``master_creator_kwargs`` under ``opt_kwargs``. Master ``opt_kwargs['options']``
override hub options during preparation.

The direct entry point is collective over the supplied communicator (by
default ``MPI.COMM_WORLD``). For example, run the following as a script from
``examples/farmer`` on four ranks:

.. code-block:: python

    import farmer
    from mpisppy.opt.lshaped import solve_lshaped

    result = solve_lshaped(
        farmer.scenario_names_creator(3),
        farmer.scenario_creator,
        options={"root_solver": "highs", "sp_solver": "highs"},
    )
    result.wheel.write_first_stage_solution("first_stage.csv")
    result.wheel.write_tree_solution("scenario_solutions")

A runnable wheel driver is ``examples/farmer/farmer_lshapedhub.py``.
From ``examples/farmer``, run:

.. code-block:: bash

    mpiexec -np 4 python -m mpi4py farmer_lshapedhub.py \
        --num-scens 3 --solver-name highs --display-progress

``examples/uc/uc_lshaped.py`` provides a unit-commitment driver using the same
method. Run it from ``examples/uc`` with the same arguments. It includes all
shared commitment, startup and shutdown decisions in the first-stage vector,
preserving their integrality while leaving continuous recourse.

The result retains the completed ``WheelSpinner`` and its local models. Use
``result.wheel`` for standard mpi-sppy solution writers and custom callbacks;
call writers collectively on all participating ranks. ``result.first_stage``,
``inner_bound`` and ``outer_bound`` provide the policy and certified bounds.
A run without a certified incumbent has no first-stage solution to export.
``scenario_denouement`` receives restored incumbent values, original objectives
and original variable domains. Internal fixing/elastic columns are omitted by
the default scenario writers.

``result.local_scenario_solutions`` is an optional, noncollective accessor. It
constructs and caches local ComponentUID-to-value dictionaries only on explicit
access. ``result.write_scenario_solutions(filename)`` explicitly gathers them
for a single JSON export; this can be expensive for large models. Prefer the
standard distributed tree writer at scale. Do not expect a compact result
object to release the models while ``result.wheel`` remains referenced.

``mpisppy.utils.lshaped.prepare.lshaped_cylinders`` exposes the same deferred
hub/spoke construction for applications managing ``WheelSpinner`` directly.
Import ``MasterModel`` from ``mpisppy.utils.lshaped.master`` when supplying
an explicit ``master_creator``.

The split uses the full active scenario objective and first-stage variable
list, **not** the scenario-tree root's registered cost expression. For
``c*x + d_s*y_s + k_s``, the master owns ``c*x`` and decomposed scenario ``s``
owns ``p_s*(d_s*y_s + k_s)``. Each eta already represents weighted recourse and
enters the master objective with coefficient one. Maximization is converted
internally to minimization. Constants stay in decomposed recourse; a zero eta
lower bound is therefore not generally valid. Without supplied
``valid_eta_lb`` values, bounded relaxed wait-and-see startup provides the
initial recourse bounds/cuts. Supplied bounds must be scenario-indexed,
probability-weighted, in internal minimization sense, and include constants.

An explicit ``master_creator(**master_creator_kwargs)`` returns a
``MasterModel`` containing the application's model and first-stage variable
mapping. The callback runs once on each master rank during startup, concurrently
with scenario construction and startup work on evaluator ranks. It receives no
startup context, so it can build immediately.

The model must have one active objective containing master-owned costs in the
original objective sense. Supply the application's first-stage domains and
constraints, including any auxiliary decisions needed to express them. Map
``ROOT:0``, ``ROOT:1``, etc. to variables in the same order as the scenario
nonant list. For example, a master without embedded scenarios:

.. code-block:: python

    import pyomo.environ as pyo
    from mpisppy.utils.lshaped.master import MasterModel

    def master_creator(capacity_limit, investment_cost):
        model = pyo.ConcreteModel()
        model.capacity = pyo.Var(bounds=(0, capacity_limit))
        model.obj = pyo.Objective(expr=investment_cost * model.capacity)
        return MasterModel(model, {"ROOT:0": model.capacity})

Pass application data through ``master_creator_kwargs``. mpi-sppy adds one
recourse variable per resolved scenario group, assigns its startup lower bound,
normalizes the objective to minimization, and adds the recourse variables with
unit coefficients. It also tightens first-stage bounds using the scenario
intersection and installs startup cuts. Inferred masters use the same
finalization. Applications do not create eta variables or supply an
``actual_cost`` callback; mpi-sppy retains the master-owned objective expression
for evaluating candidates.

Once grouping and bounds are available, the main and neighborhood ranks finalize
their masters concurrently while evaluators generate startup cuts. Neighborhood
finalization does not wait for the main master's QP reference initialization.

For embedded scenarios, include their constraints and probability-weighted
recourse costs and constants in the supplied objective. Set
``MasterModel.embedded_scenarios`` to their names and provide
``scenario_solution_variables`` mapping each name to a dictionary of original
scenario variable names and master variables for solution output. Costs and
constants belonging to decomposed scenarios remain in their subproblems.
An optional ``validate_candidate`` callback can complete or check master-only
decisions before accepting a candidate.

Defaults and stopping
---------------------

The distributed L-shaped API and generic driver share these defaults:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Control
     - Default
   * - Global stopping gap
     - Relative 1e-4 (0.01%), absolute 1e-6
   * - Overall iterations, stalled rounds, wall time
     - No limit
   * - LP warm-start iteration/time limits
     - No limit
   * - LP-to-MIP switch
     - Recourse error at most the requested overall relative gap (1e-4 by default), for 3 consecutive raw evaluations
   * - LP solution-stability switch
     - Disabled (window 0)
   * - Stabilization
     - Enabled for affine masters without embedded scenarios, including grouped cuts; initial alpha .2, adaptive
   * - Reference initialization
     - Moving certified reference with occasional margin repair; absolute target distance 1e-5
   * - Neighborhood master
     - Off; when enabled, RENS then RINS, relative gap ceiling .05 with automatic absolute-gap tightening
   * - Cut aging / admission
     - Age limit 10; at most 1 cut per eta, or 2 with the neighborhood master
   * - Unused pooled-cut eviction
     - After 30 main rounds without selection; protected rows are retained
   * - Explicit incumbent MIP starts / RENS widening
     - Both off

Set ``--max-iterations``, ``--max-stalled-iters``, or ``--time-limit`` to impose
global limits. ``--lshaped-lp-max-iter 0`` skips the LP phase; ``none`` removes
its iteration cap. ``--lshaped-lp-time-limit`` sets the elapsed run time for
switching to MIP, using the same clock origin as ``--time-limit``, including
scenario construction, startup and master preparation. For example,
``--time-limit 300 --lshaped-lp-time-limit 150`` switches at the first master
solve after 150 run seconds, unless another criterion switches earlier.
In-flight work finishes; startup exhausting the LP budget skips the LP phase.
The LP timer also works without an overall time limit.
``--lshaped-lp-recourse-rel-tol auto`` is the default: it resolves once to the
requested overall ``--rel-gap`` (1e-4 by default), independently of master and
heuristic solver MIP tolerances. A negative overall relative gap disables this
automatic signal; zero uses zero. An explicit nonnegative number overrides it.
Three consecutive qualifying raw LP evaluations are required.
``--lshaped-lp-recourse-rel-tol none`` disables the
recourse-error switch. The error is the positive underestimation summed over
shared eta groups, scaled by the larger of one and the absolute evaluated and
master objective values. Only feasible raw master evaluations count.
An LP round with feasible recourse and no violated cuts also switches to MIP;
the configured iteration, time and optional solution-stability triggers can
switch earlier than the recourse-error signal.

Grouping and cut aggregation
-----------------------------

Algorithm controls use the ``--lshaped-`` prefix, including
``--lshaped-lp-max-iter``, ``--lshaped-cut-age-limit`` (zero disables aging),
``--lshaped-max-cuts-per-scenario`` (per shared eta), and
``--lshaped-cut-aggregation multicut|single|groups``.
For balanced arbitrary groups, specify ``--lshaped-cut-group-count 30`` alone.
This enables grouped cuts and splits the scenario order into contiguous blocks,
with group sizes differing by at most one, independently of MPI rank placement.
The first groups receive any extra scenarios. This preserves adjacency when
nearby scenarios have similar recourse behavior.
Embedded scenarios are excluded. The count must be positive and cannot exceed
the decomposed scenario count. It conflicts with a group mapping/file or an
explicit ``single``/``multicut`` mode. Without a count or mode, multicut remains
the default. This groups by scenario order; it does not cluster startup cuts.

For automatic groups based on relaxed wait-and-see first-stage solutions, use
``--lshaped-cut-group-threshold 0.05 --lshaped-cut-group-max-count 20``.
Either option enables solution grouping; ``--lshaped-cut-grouping solution``
can also make the choice explicit. At least one threshold or cap is required.
The metric is the RMS difference after dividing coordinates by their global
bound widths and excluding fixed coordinates. Complete linkage limits the
largest pairwise distance in each group. The cap takes precedence over the
threshold and imposes no size balancing; cap-only chooses that many groups
(or fewer when there are fewer decomposed scenarios). These options conflict
with contiguous group counts, explicit group mappings/files, and explicit
``single``/``multicut`` modes. Membership stays fixed for the run.

Coordinate scales can be supplied through
``--lshaped-cut-group-scales-file scales.json``: a JSON list in nonant order,
with ``null`` entries using bound widths, positive finite entries specifying
divisors, and zero entries excluding coordinates from both the distance and
the RMS denominator. For example, ``[null, 0, 100]`` uses the first variable's
bound width, excludes the second variable, and divides the third by 100.
Unbounded coordinates require a positive finite scale or zero to exclude them.
If all coordinates are fixed or excluded, all distances are zero.
Python users can supply ``cfg.lshaped_cut_group_scales`` using ``None`` for
``null``. Exclusion affects only grouping distances; the variables remain in
the models and cuts. Automatic grouping uses existing startup LP
solutions, adds no solves, and requires SciPy. Its diagnostics report the
threshold-implied count, actual count, whether the cap forced merges, and
the resulting maximum distance. A threshold of 0.05 means 5% of variable
ranges in an RMS sense; it does not bound each coordinate separately.
Probabilities weight the resulting cuts but do not weight this distance.
If every resulting group contains one scenario, the run uses ordinary multicut
delivery with no grouped-cut metadata exchange or coefficient reductions.
Grouping requires optimal wait-and-see LP solutions. Computing exact pairwise
distances takes work proportional to the square of the scenario count times
the number of first-stage variables. The preparation master stores a distance
matrix quadratic in the scenario count, plus clustering workspace. A smaller
group-count cap does not reduce this startup cost.

``--lshaped-aggregation-batch-size`` (default 8; positive integer) caps group
coefficient vectors per MPI reduction. A value of 1 uses one-row
reductions. Consecutive blocks of this many groups are assigned round-robin
to evaluator ranks. Each owner constructs and publishes its aggregate rows;
reductions use the existing evaluator communicator and batch rows by owner.
Reusable send buffers hold at most this many vectors per rank, with a bounded
receive buffer on each active group owner; small selections use less capacity.
For explicit membership, use ``--lshaped-cut-aggregation groups`` with a JSON
object supplied through ``--lshaped-cut-groups-file groups.json`` (group
names mapped to lists of scenario names), or a Python mapping through
``cfg.lshaped_cut_groups`` or the callback's ``cut_groups`` option. The groups
must partition the decomposed scenarios.

Stabilization and interior references
-------------------------------------

``--lshaped-stabilization true|false`` overrides the conditional stabilization default. Stabilization defaults on for
affine masters without embedded scenarios, throughout LP and MIP mode, including
runs that skip LP warm-starting. MIP separation points may be fractional:
they generate valid continuous-recourse cuts but must satisfy all original
integrality requirements to qualify as incumbents. The raw master point is
also evaluated by default for incumbent certification. Missing references and
recovery rounds still use ordinary separation. Aggregated masters have one
eta per group; explicit-master callbacks use ``context.eta_ids`` and
``context.master_eta_lower_bounds`` for their eta variables. The underlying
scenario lower-bound inputs remain probability-weighted and scenario-indexed.

When the hub receives a main candidate, it publishes any improved certified
master bound and checks the gap against the retained incumbent before starting
recourse. If the gap is met, pending evaluations are skipped and the retained
incumbent is returned. Bound updates can therefore appear before the associated
recourse evaluation finishes; the iteration count still tracks evaluated main
rounds.

The
``--lshaped-stabilization-adaptive-alpha`` flag adapts the trial weight between
existing separation rounds without additional recourse solves; it defaults on.
After the initial five-weight sweep, it explores every fourth reply. Two out
of three explorations refine alternately around the best weight, with minimum
new spacing 0.01 in ordinary interior intervals. Near one, geometric
refinement halves the remaining distance to the master point, so useful
weights can be closer than 0.01. The default upper cap is 0.9999. Every third exploration probes that
upper cap once and then revisits the least recently tried weight. An explicitly
larger initial alpha is allowed; alpha one is never sampled. Selection uses
the segment-exclusion reward; elapsed time is diagnostic only.
The boolean algorithm controls also accept ``--no-lshaped-...`` (or ``--disable-lshaped-...``),
for example ``--no-lshaped-stabilization-adaptive-alpha`` for fixed alpha,
``--no-lshaped-evaluate-master-point`` to disable the second evaluation.

Stabilization also monitors certified bound progress and same-point raw recourse
error. ``--lshaped-stabilization-progress-window`` defaults to five main-round
intervals (six bound samples); zero disables this guard. If improvement over
that window is at most ``stabilization_progress_abs_tol`` (default ``1e-6``)
plus ``stabilization_progress_rel_tol`` (default ``1e-6``) times the larger of
one and the endpoint bound magnitudes, recovery is eligible. It starts only
when the matching raw point's recourse underestimation also exceeds
``stabilization_progress_recourse_abs_tol`` (default ``1e-6``) plus
``stabilization_progress_recourse_rel_tol`` (default ``1e-4``) times the larger
of one and the absolute evaluated/estimated total objectives. Each option is
available with the ``--lshaped-`` prefix and hyphens in place of underscores.
Shared-eta scenario costs are summed before taking positive error; errors
cannot cancel between separate eta groups.

Recovery uses ordinary raw master separation, including cut delivery. It
continues until the certified bound improves beyond its entry value by the
progress tolerance, or a raw evaluation satisfies the recourse-error tolerance.
A change between LP and MIP starts a fresh window. Tiny admitted cuts do not
reset the guard. Warm-up, heuristic and advisory evaluations do not advance the
bound window; advisory replies supply only the error for their matching raw
point. No extra evaluation is requested: if raw evaluation is disabled or its
certificate is missing, ineligible or unsuccessful, that reply cannot trigger
this guard. The existing infeasible/no-cut trial fallback still applies.
This changes separation strategy, not gap termination or incumbent eligibility.
``global_toc`` reports recovery transitions, and the master's
``synchronous_stabilization.progress`` diagnostics report the latest raw error,
bound improvement and recovery count.

The default separation reference is a **moving, recourse-certified average**,
seeded by ``--lshaped-stabilization-initial-reference qp``, with
``--lshaped-stabilization-target-distance 1e-4`` and
``--lshaped-stabilization-initial-reference-weight 0``.

Startup first solves each scenario's full wait-and-see LP relaxation. It then
converts that same model to recourse, fixes the first-stage variables at that
scenario's own wait-and-see solution, and resolves for fixing-row duals. Both
the original wait-and-see bound cuts and these supporting cuts are retained.
Persistent scenario solvers are reused. These distinct local policies are not
a certified common reference or incumbent. Their probability-weighted mean,
xbar, becomes the target for centering.

After the wheel starts, reference search runs as the main loop's ``warmup``
phase. Each evaluated proposal counts as one main iteration and uses the normal
evaluation and cut-delivery channels. Warm-up reports its rounds, scenario
statuses, cut counts and recourse times even with ``display_progress`` and
``display_timing`` disabled. Each round repeats:

#. Relax master integrality and solve a QP minimizing the sum of squared margin
   shortfalls. A slack ``s`` has a nonnegative shortfall ``u >= distance - s``.
   Finite variable bounds and feasibility inequalities use absolute model units;
   margins are not scaled by row or variable magnitudes. Temporary shortfalls
   are expressed as fractions of the target to keep small margins numerically
   visible to the QP solver. Equalities and fixed variables remain hard.
   Eta bounds and optimality cuts are excluded from the margin penalties because
   they describe cost, not policy feasibility.
#. Preserve each achieved margin, capped at the target distance (with a
   feasibility-tolerance allowance), and minimize squared first-stage distance
   to the probability-weighted wait-and-see xbar. Master auxiliaries satisfy
   the original constraints; there is no averaged auxiliary target.
#. Evaluate this centered xbar in every recourse problem. Install its fresh
   optimality cuts (even if not violated) and selected feasibility cuts. If
   infeasible, rebuild the margins with the new cuts and repeat centering.
#. Once certified, install the centered point, its complete master snapshot,
   and evaluated recourse costs as the initial reference and end warm-up.

For comparison, ``--lshaped-stabilization-initial-reference-economic-lp``
(Python option ``stabilization_initial_reference_economic_lp=True``) retains
the additional economic search. It defaults to false and applies only to
``qp`` initialization. With it enabled, the centered point supplies cuts first;
then the ordinary economic objective is minimized as an LP under the same
preserved margins. Original constraints and bounds remain in force, and the
margin QP is not repeated for this transition. The economic point is evaluated
and certified as the final reference. If infeasible, its feasibility cuts are
installed and the margin-QP/economic-LP search repeats.

The centered evaluation uses source ``startup_centered_xbar``; the economic
evaluation uses ``startup_reference``. By default, the certified centered point
seeds the moving reference average and satisfies the reference prerequisite for
heuristic search. With the economic option enabled, those actions wait for the
economic point's certification. Neither warm-up point is sent as a RENS/RINS
neighborhood reference.
Original model domains and objectives are restored between all proposals.

These master solves use ``root_solver`` and its configured options, including
iteration-zero option layers. Continuous convex QP support is required; there
is no automatic fallback. For HiGHS 1.15 and later, proximity QPs
default to its interior-point method: its active-set initializer can discard
tiny hard margins. An explicitly configured method takes precedence.
Temporary margin rows, auxiliary variables, integer
relaxations and objective changes are removed after each proposal. The
optional restricted economic LP's objective is **not a global bound**. Reference search
leaves the wait-and-see bound unchanged. This procedure seeks an interior
reference; it does not guarantee a relative-interior point of projected recourse.

Only a point with feasible recourse in every scenario becomes a reference.
The policy, master auxiliaries and evaluated recourse costs are retained
together. Warm-up does not publish incumbents. Generated cuts are banked in the
scenario pools and delivered to the main master, including the final round's
cuts and completed cuts from an interrupted batch. Neighborhood masters use
the ordinary runtime cut-delivery path. Grouped optimality cuts retain full scenario
coverage, using baseline rows for scenarios without a new optimality cut.

Heuristic search waits for a first certified reference. The warm-up point seeds
stabilization only; it is not sent to RENS/RINS as a neighborhood reference.
In LP mode, heuristic search waits for a regular master LP point. In MIP mode,
the neighborhood master can solve its own LP relaxation.
``global_toc`` reports
when warm-up switches to regular L-shaped rounds. Warm-up counts toward
``max_iter`` and the overall time limit, but not bound-stall accounting,
the LP-to-MIP switching history or ``lp_max_iter``. The existing LP wall-clock
budget still includes warm-up.

``--lshaped-stabilization-initial-reference-time-limit`` budgets the warm-up
phase after wheel setup, including QP/LP solves and recourse certification.
It defaults to ``none`` (only the overall solve limit applies); zero skips the
search. Master solves receive remaining-time controls. A dispatched recourse
batch uses the ordinary subproblem controls and may finish after this budget;
no further warm-up proposal starts once it expires.
Failure to find a reference is not a declaration of stochastic infeasibility;
the ordinary algorithm proceeds without an uncertified startup anchor, and
heuristics keep waiting until an eligible evaluated point is certified. The
``complete_recourse`` assertion still raises on infeasible recourse.

Select ``none`` to skip reference search, or ``xbar`` to explicitly evaluate the
averaged wait-and-see policy without a QP. An infeasible xbar is not retained.
Disabled stabilization also skips reference search. Custom candidate-validation
callbacks and non-affine masters skip QP proposals. The previous ``ipopt``,
``center`` and ``proximity`` modes and their Ipopt/centering controls have been
removed; use ``qp`` and ``stabilization_target_distance`` instead.

The retained fraction is configurable: 0.1 mixes 10% of the retained certified
snapshot with 90% of the moving reference; zero (the default) uses startup as an
ordinarily decaying seed. A successful refresh replaces a retained snapshot too.
A complete retained snapshot remains usable even if a later
incumbent message lacks explicit-master auxiliaries.

Periodic reference refreshes repair margins while staying close to the current
effective reference. ``--lshaped-stabilization-refresh-window`` defaults to five
regular main-round intervals; zero disables refresh. If the starting certified
absolute gap is ``G0`` and the current gap is ``G1``, progress is weak when
``G0 - G1 <= stabilization_progress_abs_tol + stabilization_refresh_gap_fraction * G0``.
``--lshaped-stabilization-refresh-gap-fraction`` defaults to ``0.1`` (10%). Both bound
and incumbent improvements count, including an incumbent found by an advisory
evaluation before a scheduled refresh starts. Before a finite gap exists, the
existing absolute/relative bound-progress tolerances apply. The first incumbent
starts a new gap window. Warm-up, refresh and heuristic/advisory evaluations do
not advance the window; LP/MIP phase changes restart it. Small raw recourse error
does not suppress reference refresh, unlike the separate raw-separation guard.

A refresh runs the margin QP on the current master, including installed
feasibility cuts, with the same ``stabilization_target_distance`` as startup.
It preserves the achieved margins and then minimizes squared displacement of
the physical variables, including master auxiliaries, from the current reference.
Eta variables and optimality cuts are excluded from the margin/proximity
objectives, while all original rows and installed cuts remain constraints.
All recourse problems certify the proposed replacement. Additional feasibility
cuts are installed before retrying; optimality cuts are banked in the scenario
pools and delivered under the ordinary runtime admission rules.
``--lshaped-stabilization-refresh-max-rounds`` defaults to three certification
rounds per attempt. The overall time and iteration limits still apply.

Refresh evaluations use phase/source ``reference_refresh`` and are reported by
``global_toc`` even with timing/progress output disabled. They never publish an
incumbent or outer bound, advance LP-switch or bound-stall counters, or seed
RENS/RINS. The previous certified reference remains until a complete replacement
is certified. On failure or the round limit, regular separation resumes with
the previous reference and any generated cuts. A successful refresh resets the
raw-separation guard so stabilization can try the repaired point. Each attempt
restarts the gap window; later stalls can trigger another attempt. Identical
references with unchanged feasibility geometry skip repeating the QPs.
``reference_refresh`` diagnostics report attempts, acceptance, cuts and status.

The underlying ``--lshaped-stabilization-reference feasible_average`` policy
is used for the moving portion and fallback. It takes an iteration-decayed
mean of distinct globally feasible policies, including non-improving heuristic
solutions and feasible fractional raw/trial evaluations. Repeated policies
count once; policies and their certified recourse costs receive identical
weights. Averaged recourse costs give feasible epigraph heights by convexity,
not necessarily exact costs at the averaged policy. No per-round Pyomo model
traversal or extra optimization solve is used to update the mean.

``--lshaped-stabilization-average-half-life`` defaults to 2 main cut-generation
iterations. A point first observed in round k has weight
``2**(-(current_round-k)/half_life)``. Heuristic evaluations do not advance
this clock; repeats do not refresh a point's age. The startup reference enters
at iteration zero. Use ``none`` for cumulative averaging or select
``--lshaped-stabilization-reference incumbent`` for the moving best-incumbent
reference. With retained weight one, this underlying moving policy does not
change the separation reference. Without new points the mean stays unchanged.
For custom candidate-validation callbacks, only approved evaluated points may
seed/update the moving reference; no extra callback/completion solve is made
solely for averaging.

Diagnostics in ``interior_reference`` report acceptance, target distance,
QP/LP solve time, total search time, rounds, recourse evaluations, delivered
feasibility and optimality cuts, displacement from xbar, and recourse cost.
Startup logs identify each master solve and report the final search status.

Explicit masters with unfixed auxiliary variables outside the shared first-stage
vector use complete local snapshots for the average. They do not combine remote
policies with unrelated local auxiliary values. Other masters use all eligible
hub evaluations, with coalesced numeric mean/count updates. Diagnostics report
``average_scope`` and ``average_points`` on the main master, and per-source
distinct-point/duplicate counts under the hub's ``stabilization_average``.
The mean approximates an interior reference only to the extent that sampled
points explore different parts of the feasible region. It supplies no integer
incumbent or global bound and does not require recourse primal vectors.

Cut admission, aging and numerical tolerances
---------------------------------------------

The cut-admission anchor check allows ``feasibility_tolerance`` plus
``--lshaped-cut-anchor-rel-tol`` (default ``1e-8``) times the larger of one,
the absolute cut affine value, and the absolute eta term at the certified
anchor. This accommodates cancellation at large cost scales without changing
candidate feasibility checks or the cut-violation threshold. Set the relative
tolerance to zero for an absolute-only check. Residuals within the
allowance are clamped only for geometric scoring; the cut itself is unchanged.
Material anchor violations and nonfinite scores remain errors. The check uses
cached numeric scores, including already reduced values for grouped cuts.

Optional extra-cut admission accounts for uncertainty near convergence. It
uses the same absolute-plus-relative allowance at each segment endpoint,
scaled by that endpoint's affine and eta terms. The primary is assumed to move
the solution to its latest plausible intersection. An extra must still have
violation above ``cut_tolerance`` there after subtracting its own endpoint
allowances. Qualifying extras are ranked by their earliest plausible
intersection. These margins are a screening policy, not certified solver error
bounds. The primary cut is delivered; ambiguous extras remain available in
the pool for later rounds. Material anchor inconsistencies still raise errors.

Hub ``local_diagnostics['cut_admission']`` holds cumulative counters:
``selection_calls``, ``primary_uncertain`` (master separation or anchor slack
within its numerical margin), ``extra_candidates`` (violated pooled rows),
``ambiguous_extras`` (separation or incremental benefit lost to uncertainty),
and ``extra_selected``. Counts cover both master recipients before aggregate
deduplication. Multicut decisions are counted on scenario owners; replicated
group decisions are counted only on hub rank zero, so summing hub counters
does not multiply grouped decisions. There is no per-iteration console output.

Owner-side cut cleanup substitutes globally fixed first-stage variables and
removes coefficients of magnitude at most ``--lshaped-cut-cleanup-abs-tol``
(default ``1e-12``), compensating the constant with each term's minimum over
the global bounds. ``--lshaped-cut-cleanup-max-loss`` (default ``1e-9``) caps
the **total** worst-case weakening per scenario row, including compensation
roundoff. This is a numerical approximation, not exact floating-point equality.
Tiny-term cleanup requires both bounds finite. If the tiny terms exceed the
cap, retain them and try fixed-term substitution alone; if its compensation
cannot meet the cap either, retain the original row. A zero maximum loss
disables cleanup; a zero coefficient threshold leaves fixed-term cleanup only.

Cleanup applies before pool deduplication and delivery to either master,
including startup and feasibility rows. It uses globally valid context bounds,
never temporary heuristic neighborhood bounds. The budget uses existing row
units, already probability-weighted for optimality cuts; budgets add when
scenario cuts are grouped. Recourse objective values and incumbent certificates
are unchanged. Hub ``local_diagnostics['cut_cleanup']`` reports
``rows_cleaned``, ``fixed_terms_removed``, ``tiny_terms_removed``, and
``max_weakening`` for unique retained rows. It uses numeric arrays without
extra model scans, recourse solves, or collectives.

Owner-pool eviction is separate from master row retirement.
``--lshaped-cut-pool-age-limit`` (default 30; zero disables) frees unused,
uninstalled optimality rows after that many main rounds. Selection restarts
their window; acknowledged master retirement grants a full new window.
Heuristic evaluations do not advance this clock. Installed/pending rows and
aggregate constituents needed by either master, startup rows and feasibility
rows are protected.

Compact history fingerprints survive eviction. A regenerated matching cut
becomes permanently non-evictable. ``--lshaped-cut-pool-hash-digits`` (default
8, range 0--15) rounds to significant digits **only for this history**; zero
uses exact fingerprints. Stored coefficients and exact deduplication are
unchanged. Near-matches can fall across rounding boundaries; a rounded match
can also protect a distinct row conservatively. Support, constant and eta
terms participate in the fingerprint. Protected rows and history can grow,
so this is not a hard memory cap. Hub ``local_diagnostics['cut_pool_eviction']``
reports ``evicted``, cumulative numeric ``bytes_freed``,
``regenerated_protected`` and ``rounded_regenerations``.

Explicit incumbent MIP starts are opt-in for both the main and neighborhood
masters: use ``--lshaped-incumbent-mip-start`` (Python option
``incumbent_mip_start=True``). The default is false: submitting the existing
incumbent can concentrate MIP search near that policy and reduce the variety
of cuts generated. Masters remain free to explore policies worse than the
current incumbent; incumbent updates do not add objective-cutoff constraints.
This setting controls explicit MIP-start submission; persistent solver state
and the initial LP phase retain their separate behavior.

Application contracts and presolve
-----------------------------------

``--lshaped-initial-solution-file`` imports
a first-stage policy. Imported policies preserve originally fixed master values:
differences within ``feasibility_tolerance`` use the original fixed value before
completing auxiliary and embedded decisions; larger differences are rejected.
Standard wheel solution writers and application writer
callbacks use the retained certified incumbent, including distributed embedded
scenario output. ``--presolve`` runs mpi-sppy's distributed FBBT before startup
solves. Its standard ``--obbt``, ``--full-obbt``, ``--obbt-solver``, and
``--obbt-solver-options`` settings are also available; OBBT is disabled by
default and uses Pyomo's separate bound-analysis solver helper. Extensions
with embedded scenarios are unsupported.

``--lshaped-complete-recourse`` asserts that recourse is feasible at every
evaluated first-stage point. It raises an error identifying the scenario,
candidate and solver termination condition instead of constructing the lazy
feasibility model or generating feasibility cuts. This includes scenario-local
bootstrap solves, fractional LP/stabilization points and incumbent proposals. An ambiguous
``infeasibleOrUnbounded`` result also raises; no feasibility solve is used to
disambiguate it. The default is off, preserving feasibility cut generation.
The Python option is ``complete_recourse=True``; the retained legacy L-shaped
driver also honors it.

``--lshaped-master-owns-first-stage-constraints`` is a separate opt-in assertion
that the main master and every heuristic master enforce all scenarios'
first-stage-only constraints. The Python option is
``master_owns_first_stage_constraints=True``. Original unchanged first-stage
rows remain in the startup LPs, then are deactivated for recourse. Legacy
persistent solver models are rebuilt rather than deleting rows individually;
automatic-persistent interfaces use their normal structural synchronization. This avoids repeated feasibility checks on fixed, tolerance-feasible
master points. No constraints are transferred to a master automatically by
this option: a representative scenario must cover all restrictions, or the
application must supply them in its master. Mixed rows and extension-added or
changed rows remain in recourse. This option applies to the distributed
L-shaped driver.

Neighborhood heuristic (opt-in)
-------------------------------

With ``--lshaped-neighborhood-master``, the optional
``--lshaped-neighborhood-strategy`` accepts ``rens``, ``rens_rins``, and
``rens_then_rins`` (default), and ``rotation``. The ``rens``
strategy always uses RENS. The ``rens_rins`` strategy uses RENS during LP warm
start, then RINS when an incumbent exists (otherwise RENS) in MIP mode.
In both phases, ``rens_then_rins`` starts with RENS before RINS. During warm
start it reuses the raw main LP point without another LP solve. By default,
``--lshaped-neighborhood-lp-restart new_reference`` restarts RENS on every fresh
main LP reference, even if its effective integer restrictions are unchanged.
Use ``--lshaped-neighborhood-lp-restart changed_neighborhood`` to preserve
sequence progress across unchanged restrictions, including continuous-coordinate
movement and fractional movement within the same integer intervals. Repeated
delivery of the same reference ID does not restart either policy.
The sequential policy moves to RINS after one RENS candidate evaluation, or
after that RENS attempt is exhausted, provided an incumbent is available.
``--lshaped-neighborhood-lp-refresh-interval`` (default 5) limits reuse across
feedback rounds when the secondary cut model changes. A changed incumbent
can rebuild RINS without a new LP solve; exhausted neighborhoods also permit
refreshing a changed LP. Sequential RENS gets its RINS follow-up before a
budget-triggered refresh. Duplicate fixing patterns wait for new information
or refresh a changed LP. These cached LP points are heuristic references only.

Add ``--lshaped-neighborhood-rens-widening`` to widen RENS on the existing
neighborhood spoke; it adds no MPI rank. Widening is off by default and requires
``--lshaped-neighborhood-master`` with a RENS/RINS strategy, rather than
``rotation``. One alternative LP emphasizes a shared eta group, and the RENS
integer box contains the boxes from the ordinary and alternative points.
RINS continues to use the ordinary LP reference.

``--lshaped-neighborhood-rens-group-policy feedback`` is the default when
widening is enabled. It selects the largest smoothed recourse underestimation
observed at raw main-master points; missing, stale, or negligible feedback skips
the alternative solve. ``cyclic`` rotates through the groups instead. At least
two decomposed eta groups are needed; single-cut masters use ordinary RENS.
The alternative LP's original-objective allowance is controlled by
``--lshaped-neighborhood-rens-band-rel`` (default 0.001) and
``--lshaped-neighborhood-rens-band-abs`` (default 1e-6), with a numerical floor.
``--lshaped-neighborhood-rens-tilt`` (default 0.25) adds that fraction to the
selected eta's objective weight. The objective band is removed before the
neighborhood MIP, which optimizes the original objective. Reference generation
requires no extra recourse solves, and cut-admission quotas are unchanged.
Python option names omit the ``lshaped_`` prefix and use underscores, e.g.,
``neighborhood_rens_widening=True``.

While RINS is active, new installed cuts permit further refinement of the same
neighborhood. An improving certified incumbent permits another RINS search,
including when its agreement fixings are unchanged. Once neither useful model
changes nor incumbent improvement remains, that work becomes exhausted until
a reference restart or cut refresh provides another opportunity. Fresh LP
candidate IDs restart the sequence and reset the optional evaluation-attempt
cap by default; unchanged restrictions do neither under ``changed_neighborhood``.
Duplicate cut deliveries do not count as model changes. Neighborhood diagnostics
include ``lp_restart_policy`` and ``lp_same_neighborhood_references``; the latter
counts unchanged restrictions under either policy, even when eager restarts
are enabled. Signatures use cached integer coordinates, not Pyomo model
scans, and no extra LP or recourse solves are needed to compare references.

An exhausted search can request a pool-only cut refresh once per new main
reference. Scenario owners screen the last heuristic solution (or the main
point if no heuristic solution exists), returning at most one strongest
retained optimality row per eta, plus selected feasibility rows. Grouped
refreshes aggregate the strongest local contributors and screen/deduplicate
the resulting row. No recourse solves or incumbent certification occur.
Useful installed cuts restart RENS then RINS even when the integer domains
are unchanged; an empty reply waits for another main reference. Active RINS
is not interrupted by this refresh mechanism. The optional attempt cap and
overall deadline still apply. Proven-infeasible restriction patterns are not
retried after adding cuts; retirement clears that cache because it relaxes
the model. Diagnostics count ``pool_refreshes``, ``pool_refresh_restarts``
and ``pool_refresh_empty``.

An unusable neighborhood solve or heuristic LP refresh is discarded, including
a solver result that fails primal validation. Temporary bounds and domains are
restored; the heuristic tries another available neighborhood or waits for a new
reference. A failed LP refresh waits for new work instead of retrying in a loop.
``local_diagnostics['neighborhood']`` records ``rejected_solves`` and the most
recent ``last_rejected_solve`` (kind and reason). Rejected attempts publish no
candidate or bound. Solver exceptions in main-master and recourse solves remain
fatal, as do protocol errors and failures updating the solver model. A solver
limit during optional candidate recourse evaluation rejects that attempt and
allows the main solve to continue.

``--lshaped-integrality-tolerance`` (default 1e-5) controls integer feasibility,
candidate eligibility, RENS rounding, and RINS agreement. Checks on constructed
points use the separate ``--lshaped-feasibility-tolerance`` (default 1e-6).
Master solver solutions use mpi-sppy's shared result validation. Variable-bound
overshoots within the feasibility tolerance are clipped before candidate
evaluation. Clipped points are checked against the original master rows;
points that fail can still generate cuts but cannot become incumbents or
stabilization references. Unmodified solver points are not rescanned.
These controls do not change native solver options automatically.

``--lshaped-master-mipgap-ratio`` (default 0.5; zero disables) tightens the
main master's absolute MIP tolerance as the certified global gap closes,
capped by configured starting accuracy. The runtime override disables
relative solver stopping and takes precedence over explicit native gap
options. Without certified bounds, configured solve accuracy is retained.
A MIP point with no violated cuts and an open gap gets one tighter retry
before ``no_progress``. Neighborhood solve effort has its own controls.
Global gap stopping compares the signed gaps directly: stop when
``absolute_gap <= abs_gap`` or ``relative_gap <= rel_gap``. Negative tolerances
are valid debugging thresholds, not disable flags. A negative reported gap
can continue until it meets one of those thresholds; there is no separate
stop solely because bounds crossed. To continue past zero, both tolerances
must be negative. Reported bounds and signed gaps are preserved, and native
solver MIP gaps are unchanged. Time, iteration, stall, and other termination
conditions still apply.

Solver settings, limits and compatibility
-----------------------------------------

The standard global solver settings apply to all roles. Use
``--lshaped-master-solver-name`` and ``--lshaped-subproblem-solver-name`` for
separate solvers, and their ``-solver-options`` / ``-solver-options-file``
variants for role overrides. Both support the usual iteration layers and
``-iter0-mipgap`` / ``-iterk-mipgap`` controls. The optional neighborhood master
inherits the main master's solver settings; override them with
``--lshaped-neighborhood-solver-name``, ``--lshaped-neighborhood-solver-options``,
and ``--lshaped-neighborhood-solver-options-file``. Its initial relative gap ceiling uses
``--lshaped-neighborhood-mipgap`` (default .05), rather than neighborhood
``-iter0-mipgap`` / ``-iterk-mipgap`` flags. Once certified global bounds are
available, the heuristic automatically tightens its absolute MIP tolerance to
at most ``heuristic_mipgap_ratio`` times the current global absolute gap, capped
by its configured initial accuracy. ``--lshaped-heuristic-mipgap-ratio`` defaults
to ``0.5`` and accepts finite values in ``[0, 1)``; zero disables automatic
tightening and retains the configured neighborhood gap. This ratio is independent
of ``--lshaped-master-mipgap-ratio``. As for the main master, the runtime gap
override takes precedence over native gap controls.
``--lshaped-neighborhood-time-limit`` is unset by default. Xpress
neighborhoods default to ``keepbasis=0``; explicit solver options override it.
The first elastic feasibility solve disables basis reuse for Xpress/CPLEX only
when no explicit ``keepbasis``/``advance`` option is set. Explicit settings,
including active iteration layers, also apply to that first solve.
``--max-solver-threads`` caps all roles. ``--solver-log-dir`` records scenario and master solves;
``--hub-only-solver-logs`` excludes solves on the master rank.

Startup is iteration zero. Normal master rounds advance the solver-option
schedule; extra incumbent evaluations do not. The standard hub bounds and gap
table is always printed, independently of ``--display-progress``.
Its incumbent-update letter identifies the evaluated policy that improved the
bound: ``*`` for the master point, ``A`` for the in-out stabilization point,
``E`` for RENS, ``I`` for RINS, and ``L`` for rotating local search around an
incumbent. ``U`` denotes a user-supplied or file-loaded policy. Neighborhood
candidates retain their method as ``rens``, ``rins``, or ``local_search`` in
the result's source diagnostics. These letters appear only on improving
incumbent updates; the outer-bound marker remains unchanged.

Initialization always reports compact ``global_toc`` milestones for model
construction, wait-and-see LP setup and solves, initial recourse evaluation,
and initial cut collection. Solution grouping and the QP reference search
also report when they start, when enabled. These messages do not require
``--display-progress`` or ``--display-timing``.

``--display-progress`` adds master-solve and recourse-evaluation start messages,
candidate-submission messages indicating that evaluation is pending,
master solve outcomes, and a compact evaluation summary with phase, source,
scenario outcomes, and selected optimality/feasibility cut counts. A current
raw LP evaluation also reports its recourse underestimation and consecutive
acceptable rounds when the LP recourse stopping criterion is enabled.

``--display-timing`` reports startup/setup and cumulative elapsed time, master
solve durations, and minimum/mean/maximum recourse evaluation time across
evaluator ranks with scenarios. Each rank's evaluation time includes all of its
local scenario evaluations, including any feasibility solves and cut generation;
it is not an individual scenario's solver time. Empty ranks are excluded from
these statistics. Master and evaluator work can overlap, so these durations
should not be added to estimate elapsed time. Reporting uses scalar statistics
on the existing collectives and does not add synchronization.

``--max-stalled-iters`` counts normal master rounds. Warm-up is excluded because
its restricted objectives do not provide global bounds.
Relative-gap termination uses mpi-sppy's standard denominator,
``max(1e-10, abs(inner_bound), abs(outer_bound))``. The global time limit
includes startup and finishes the current blocking solve before stopping.
``--slurm-buffer-seconds`` shares
the Slurm-aware deadline with both masters; see :doc:`hubs`. A subproblem solver
limit that prevents completing startup or required recourse separation returns
``recourse_limit``; an incumbent may be unavailable. Optional candidate
evaluations do not stop the solve when they hit such a limit. Time limits are
not hard process-kill deadlines: a short global time limit does not interrupt
a long native MIP solve.

To use the legacy L-shaped implementation and its optional incumbent
spoke, use ``--lshaped-hub --lshaped-legacy --xhatlshaped``. Its generator is
``standard_l1``. The separate
cross-scenario cut spoke retains its Pyomo Benders formulation.


.. _lshaped-extensions:

Subproblem extensions
----------------------

Every scenario solve passes through ``SPOpt.solve_one``: startup, ordinary or
stabilized recourse, incumbent checks, and feasibility separation. Supply
``extensions`` / ``extension_kwargs`` to the Python entry points, or use
``--user-defined-extensions`` with generic cylinders. Standard
``MultiExtension`` is supported. Implement repeated solve/separate/add-row work
in ``Extension.solve_subproblem(subproblem, subproblem_solve, *,
outer_bound_only)``. Call the supplied zero-argument solver callable and return
its final outcome after enforcing the application's feasibility conditions.
The final optimal primal and duals must belong to that final solve; replacing
its result with an earlier solve's outcome or a loaded primal is insufficient
for a valid cut. ``pre_solve`` and ``post_solve`` bracket the logical solve.

L-shaped expects imported fixing-row duals to follow Pyomo's usual convention.
For the internally minimized recourse objective, duals ``d`` on ``x_s = xbar``
must give the supporting cut ``Q(xbar) + d^T (x - xbar) <= eta``. Elastic
feasibility solves use the same convention, with the elastic objective in
place of ``Q`` and zero on the right-hand side. Custom solver interfaces must
normalize their imported duals to this convention. No solver-name registration
or sign option is required. Missing or nonfinite required duals remain errors.

Extensions must keep Pyomo and persistent solver models synchronized. They
must preserve the first-stage schema, the objective split, and continuous
linear recourse, and generated rows must be valid for all evaluated policies.
Per-scenario hooks must not perform cylinder-wide collectives: scenario and
inner solve counts can differ across ranks. ``pre_iter0`` runs before wheel
communication windows exist; ``setup_hub`` runs after they are available.
PH weight, proximal and PH-iteration hooks are not simulated.

Known PH-only built-in options (fixers, rho updaters, W/xbar readers/writers,
W tracking/slamming, PH convergers, xhat feasibility cuts, and adaptive
``--starting-mipgap``) are rejected early. The new L-shaped driver also rejects
``--mipgaps-json``: scenario evaluators solve LPs, and the masters have their own
gap controls. Use ``--lshaped-master-mipgap-ratio`` and
``--lshaped-heuristic-mipgap-ratio`` / ``--lshaped-neighborhood-mipgap`` to control
MIP solve effort. Application per-solve extensions and solver-option layers
remain supported. Extensions
with embedded scenarios are currently rejected.

An extension can inspect ``subproblem._mpisppy_data.lshaped_phase``
(``wait_and_see``, ``recourse`` or ``feasibility``). For evaluation identity and
the source of the point, use the immutable context installed before
``pre_solve`` and ``solve_subproblem``::

    context = subproblem._mpisppy_data.lshaped_evaluation_context
    context.evaluation_id
    context.candidate_id
    context.source
    context.phase

``LShapedEvaluationContext`` is defined in
``mpisppy.utils.lshaped.evaluation``. Its fields have these meanings:

* ``evaluation_id`` is an opaque, hashable, run-local identifier shared across
  scenarios and evaluator ranks for one logical evaluation batch. Runtime and
  reference batches evaluate a common point; wait-and-see bootstrap batches
  use each scenario's own point. Re-evaluating the same candidate creates a new
  ID. Do not interpret its tuple structure or
  equate it with the candidate number printed in evaluation logs.
* ``candidate_id`` correlates runtime work, including reference warm-up, with
  the candidate number in the logs. Startup recourse uses ``0``; wait-and-see
  has no shared candidate and uses ``None``.
* ``source`` identifies the evaluated point: ``stabilized_master``, ``master``
  (including raw-master checks and fallbacks), ``rens``, ``rins``,
  ``local_search``, or ``external`` for other policy-source labels. Startup uses
  ``wait_and_see``, ``startup_wait_and_see``, ``startup_centered_xbar``, and
  ``startup_reference``.
  Later common-reference repairs use ``reference_refresh``.
  The first two identify batches at scenario-specific wait-and-see policies;
  ``startup_centered_xbar`` identifies the common centered policy, the default
  initial reference. ``startup_reference`` identifies the optional economic
  policy or an explicit uncentered xbar evaluation. Each reference
  search round has a distinct evaluation ID.
* ``phase`` is ``wait_and_see``, ``recourse``, or ``feasibility``. Ordinary and
  elastic solves retain the same evaluation ID, candidate ID, and source; only
  the phase changes. Extension refinement calls to ``subproblem_solve`` retain
  the same context object.

The context is installed on the actual model passed to the extension, including
elastic models, and remains available through ``post_solve``. On exit, including
exceptions, mpi-sppy restores any previous context or removes the attribute.
Nested evaluation scopes restore the outer context. Extensions may retain the
immutable object for their records, but should read the current model attribute
at each new ``solve_subproblem`` call. mpi-sppy supplies metadata only; row
caching and restoration remain the extension's responsibility.

Direct, standalone oracle ``evaluate_scenario`` calls also receive context,
using source ``external`` and a rank-local ID. Low-level individual solver calls
outside an evaluation batch receive a separate rank-local ID and no candidate
ID. Nested evaluations initiated inside an extension are also rank-local;
per-scenario extensions must not initiate collective evaluations. Distributed
identity is supplied by the L-shaped driver's batch boundaries;
context allocation introduces no additional MPI communication.

Startup solves the full
relaxed objective; recourse uses probability-weighted costs in internal
minimization sense. On the first infeasible recourse evaluation, the same
model may be converted in place to elastic feasibility separation and marked
``subproblem._lshaped_elasticized=True``. Original rows gain correction columns
and linking rows; recourse mode holds corrections at zero through bounds.
Extensions that subsequently replace rows or change bounds must preserve this
representation and synchronize the solver. When adding/removing recourse
variables, also call ``self.opt.notify_model_changed(subproblem)`` to refresh
solution-cache handles.

Extensions that modify elasticized rows must preserve these components:

* ``_lshaped_row_corrections[row]`` identifies the correction variable in an
  original row. Preserve that term when replacing the row expression.
  ``_mpisppy_l1_corrections`` indexes corrections by constraint name;
  ``_mpisppy_l1_cons`` holds their upper/lower links to ``_mpisppy_l1_z``.
* ``_mpisppy_l1_z`` stays unfixed with bounds ``(0, None)`` in both phases.
  Feasibility minimizes it; recourse restores the objective and bounds every
  correction to zero. Corrections remain unfixed in Pyomo, and linking rows
  stay active. Fixing or bounding ``_mpisppy_l1_z`` to zero changes the dual
  formulation and must be avoided.
* ``_lshaped_correction_bounds`` stores pairs of correction variables and
  their feasibility lower bounds: zero for one-sided rows, ``None`` for
  equality/ranged rows. Feasibility upper bounds are ``None``. New rows are
  hard constraints unless the extension supplies corrections and links and
  registers the correction bounds here.

Native recourse bounds, domains and intentionally fixed variables are retained
in both phases. Use ordinary Pyomo bound setters and persistent solver updates
for bound changes. There is no automatic per-solve scan to repair changes to
the elastic representation.

This algorithm supports continuous linear recourse, not general integer or
nonlinear recourse. Application extensions are responsible for maintaining
that contract. Optional OBBT uses Pyomo's separate bound-analysis solver helper;
it does not run through the recourse solve hook. Additional PH spokes,
embedded-master application separation and checkpoint/restart integration are
not implied by the common wheel API.

Uncaught exceptions
-------------------

Launch distributed L-shaped runs with ``python -m mpi4py``, as in the examples
above. An uncaught exception on any rank terminates the MPI job and reports its
traceback. L-shaped does not broadcast exceptions or attempt to recover the
other ranks. Do not catch a rank-local fatal exception and continue the solve:
other ranks may already be waiting in communication.
