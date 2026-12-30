###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Distributed preparation for the synchronous, continuous-recourse L-shaped driver."""

import math
import time
from dataclasses import replace

import numpy as np
import pyomo.environ as pyo
from pyomo.common.errors import InfeasibleConstraintException
from pyomo.core.expr.numvalue import NumericValue
from pyomo.core.expr.visitor import StreamBasedExpressionVisitor
from pyomo.repn.standard_repn import generate_standard_repn

from mpisppy import MPI, global_toc
from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
from mpisppy.cylinders.lshaped_master import (
    LShapedExtraNeighborhoodSpoke,
    LShapedMasterSpoke,
    LShapedNeighborhoodSpoke,
)
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel, LShapedMasterModel
from mpisppy.utils.lshaped.defaults import (
    DEFAULTS,
    neighborhood_master_count,
    rens_feedback_enabled,
    resolve_heuristic_mipgap_ratio,
    resolve_lp_recourse_rel_tol,
    validate_rens_widening_options,
)
from mpisppy.utils.lshaped.master import MasterBuildContext, objective_repn
from mpisppy.utils.sputils import find_active_objective, slurm_deadline


class _PresolveOwnership:
    """A full-world view of existing full scenarios, including embedded owners.

    SPOpt and application extensions retain their cylinder communicators. Only
    bound reconciliation uses this temporary view; no models or solver owners
    are duplicated. SPPresolve's temporary C++ representations die with it.
    """
    def __init__(self, owner, comm, nonant_length):
        self.local_scenarios = owner.local_scenarios
        self.options = owner.options
        self.mpicomm = comm
        self.comms = {'ROOT': comm}
        self._presolve_nlens = {'ROOT': nonant_length}

    def allreduce_or(self, value):
        return self.mpicomm.allreduce(bool(value), op=MPI.LOR)


def presolve_scenarios(owner, comm):
    """Run normal distributed presolve before installing persistent LPs."""
    from mpisppy.opt.presolve import SPPresolve
    view = _PresolveOwnership(owner, comm, owner.nonant_length)
    presolver = SPPresolve(view, owner.options.get('presolve_options'),
                          verbose=owner.options.get('verbose', False))
    return presolver.presolve()


def _options_manifest(options):
    """Agree configuration without allgathering long coordinate-scale lists."""
    manifest = {key: value for key, value in options.items() if key != 'cfg'}
    if manifest.get('cut_group_scales') is not None:
        from mpisppy.utils.lshaped.grouping import scale_manifest
        manifest['cut_group_scales'] = scale_manifest(manifest['cut_group_scales'])
    return manifest


def _first_stage_row_snapshot(row, nonant_ids):
    """Inspect a candidate root row using the public Pyomo visitor interface.

    Include fixed variables and nested named expressions. Do not depend on
    identify_variables' internal cache format, which differs across supported
    Pyomo versions. This visits only potential root rows in the metadata pass.
    """
    variables, parameters, named = set(), {}, {}

    def visit(node, data):
        if not isinstance(node, NumericValue):
            return
        if node.is_variable_type():
            variables.add(id(node))
        elif node.is_parameter_type() and node.parent_component().mutable:
            parameters[id(node)] = (node, pyo.value(node))
        elif node.is_named_expression_type():
            named[id(node)] = (node, node.expr)

    StreamBasedExpressionVisitor(exitNode=visit).walk_expression(row.expr)
    if variables and variables <= nonant_ids:
        return row, row.expr, tuple(parameters.values()), tuple(named.values())
    return None


def scenario_metadata(model, count, *, master_owns_first_stage_constraints=False):
    from mpisppy.utils.lshaped.solution import remember_application_model
    remember_application_model(model)
    nodes = model._mpisppy_node_list
    if len(nodes) != 1 or nodes[0].name != "ROOT":
        raise ValueError("The synchronous L-shaped driver requires two-stage scenarios")
    variables = tuple(nodes[0].nonant_vardata_list)
    indices = {id(v): i for i, v in enumerate(variables)}
    if len(indices) != len(variables):
        raise ValueError("Duplicate first-stage variable")
    if any(True for _ in model.component_data_objects(pyo.SOSConstraint, active=True)):
        raise ValueError("SOS constraints are not supported by the linear L-shaped driver")
    rows = tuple(model.component_data_objects(pyo.Constraint, active=True))
    all_variables = tuple(model.component_data_objects(pyo.Var))
    model._lshaped_application_variables = all_variables
    used = set()
    owned_rows = []
    for row in rows:
        row_repn = generate_standard_repn(row.body)
        used.update(id(v) for v, c in zip(row_repn.linear_vars, row_repn.linear_coefs) if c != 0)
        if not row_repn.is_linear():
            raise ValueError("The synchronous L-shaped driver requires linear constraints")
        if (master_owns_first_stage_constraints
                and all(id(v) in indices for v in row_repn.linear_vars)):
            # Reuse the required linearity pass. Inspect only candidate root
            # rows structurally: repn folds fixed recourse variables into its
            # constant, but they must not make a mixed row look master-owned.
            snapshot = _first_stage_row_snapshot(row, indices.keys())
            if snapshot is not None:
                owned_rows.append(snapshot)
    if master_owns_first_stage_constraints:
        model._lshaped_first_stage_constraint_snapshot = tuple(owned_rows)
    for variable in all_variables:
        if id(variable) not in indices and not variable.is_continuous():
            raise ValueError("The synchronous L-shaped driver requires continuous recourse")
    repn = objective_repn(model, variables)
    if not repn.is_linear():
        raise ValueError("The synchronous L-shaped driver requires a linear objective")
    used.update(id(v) for v, c in zip(repn.linear_vars, repn.linear_coefs) if c != 0)
    model._lshaped_prepared_objective_repn = repn
    model._lshaped_startup_structure = (all_variables, rows, used)
    coefficients = [0.] * len(variables)
    for coef, variable in zip(repn.linear_coefs, repn.linear_vars):
        if id(variable) in indices:
            coefficients[indices[id(variable)]] += float(coef)
    probability = getattr(model, "_mpisppy_probability", "uniform")
    if probability == "uniform":
        probability = 1. / count
    probability = float(probability)
    if not math.isfinite(probability) or probability < 0:
        raise ValueError("Scenario probabilities must be finite and nonnegative")
    model._mpisppy_probability = probability
    return dict(names=tuple(v.name for v in variables),
                integer=tuple(v.is_integer() for v in variables),
                coefficients=tuple(coefficients), constant=float(repn.constant),
                probability=probability,
                minimizing=find_active_objective(model).sense == pyo.minimize,
                cvar=hasattr(model, "_mpisppy_cvar_eta"))


def intersect_first_stage_bounds(comm, cache, size):
    """Reduce scenario bounds/fixes once using O(nonants) numeric storage.

    Include domain-implied bounds and embedded scenarios. Empty ranks contribute
    unbounded intervals. No scenario-by-coordinate bound table is communicated.
    """
    def local_bounds():
        bounds = np.full((size, 2), -np.inf, dtype='d')
        for model in cache.values():
            for i, variable in enumerate(model._mpisppy_node_list[0].nonant_vardata_list):
                lower, upper = variable.bounds
                if any(value is not None and not math.isfinite(value) for value in (lower, upper)):
                    raise ValueError("First-stage bounds must be finite or None")
                lower = -math.inf if lower is None else lower
                upper = math.inf if upper is None else upper
                if variable.fixed:
                    value = pyo.value(variable)
                    if not math.isfinite(value):
                        raise ValueError("First-stage fixed values must be finite")
                    lower, upper = max(lower, value), min(upper, value)
                bounds[i, 0] = max(bounds[i, 0], lower)
                bounds[i, 1] = max(bounds[i, 1], -upper)
        return bounds
    local = local_bounds()
    combined = np.empty_like(local)
    comm.Allreduce(local, combined, op=MPI.MAX)
    return tuple((None if lower == -math.inf else float(lower),
                  None if negative_upper == -math.inf else float(-negative_upper))
                 for lower, negative_upper in combined)


def split_recourse(model, coordinate_variables, *, master_owns_bounds=False, master_bounds=None,
                   master_owns_first_stage_constraints=False):
    """Omit only first-stage restrictions covered by the master ownership contract.

    Preserving scenario-specific first-stage constraints avoids treating a
    representative scenario's root constraints as a complete feasibility test.
    Objective constants stay with each scenario's weighted recourse costs;
    only first-stage variable terms belong to the master. This avoids large
    constant/eta cancellation in the master when recourse contains offsets.
    Standalone callers default to retaining bounds as relaxable rows. The public
    driver transfers their scenario intersection to the master during preparation.
    Row ownership is a separate opt-in assertion. Prepare the row snapshot with
    the same flag in scenario_metadata before extensions/startup mutate models.
    Newly added rows and rows with changed expressions/parameters remain in recourse.
    """
    from mpisppy.utils.lshaped.solution import remember_application_model
    remember_application_model(model)
    if master_owns_first_stage_constraints:
        snapshot = getattr(model, '_lshaped_first_stage_constraint_snapshot', None)
        if snapshot is None:
            raise ValueError('First-stage constraint ownership requires a scenario_metadata '
                             'snapshot with master_owns_first_stage_constraints=True')
        removed = []
        for row, expression, parameters, named in snapshot:
            # Conservatively retain extension changes; the snapshot also
            # excludes all newly added rows. No fresh full-model traversal.
            if (row.active and row.expr is expression
                    and all(pyo.value(param) == value for param, value in parameters)
                    and all(component.expr is expr for component, expr in named)):
                row.deactivate()
                removed.append(row)
        model._lshaped_master_owned_constraints = tuple(removed)
    variables = tuple(model._mpisppy_node_list[0].nonant_vardata_list)
    ids = {id(v) for v in variables}
    objective = find_active_objective(model)
    repn = model._lshaped_prepared_objective_repn
    sign = 1 if objective.sense == pyo.minimize else -1
    expr = sign * model._mpisppy_probability * float(repn.constant) + sum(
               sign * model._mpisppy_probability * float(coef) * variable
               for coef, variable in zip(repn.linear_coefs, repn.linear_vars)
               if id(variable) not in ids)
    objective.set_value(expr)
    objective.sense = pyo.minimize
    specs = [(v, v.lb, v.ub, v.value if v.fixed else None) for v in variables]
    model._lshaped_original_first_stage_bounds = pyo.ConstraintList()
    rows = model._lshaped_original_first_stage_bounds
    for i, (v, lower, upper, fixed) in enumerate(specs):
        v.unfix()
        # setlb/setub(None) alone would leave implicit domain bounds behind.
        # Recourse variables were validated continuous; only nonants need this.
        v.domain = pyo.Reals
        v.setlb(None)
        v.setub(None)
        owned_lower, owned_upper = (master_bounds[i] if master_bounds is not None
                                    else (lower, upper))
        # Extensions may tighten a first-stage bound after the master-bound
        # intersection was computed. Such bounds are not redundant in recourse.
        if lower is not None and (not master_owns_bounds or owned_lower is None or lower > owned_lower):
            rows.add(v >= lower)
        if upper is not None and (not master_owns_bounds or owned_upper is None or upper < owned_upper):
            rows.add(v <= upper)
        if fixed is not None and (not master_owns_bounds or (owned_lower, owned_upper) != (fixed, fixed)):
            rows.add(v == fixed)
    return model, pyo.ComponentMap(zip(coordinate_variables.values(), variables))


def lshaped_cylinders(all_scenario_names, scenario_creator, options,
                     scenario_creator_kwargs=None, root_scenarios=(),
                     master_creator=None, master_creator_kwargs=None,
                     comm=None, run_id="synchronous-lshaped", incumbent_source=None,
                     extensions=None, extension_kwargs=None, scenario_denouement=None):
    """Declare the L-shaped hub and its required single-rank master spoke.

    This factory creates no scenarios, communicators, or solver instances.
    Options and extensions may be edited using the usual cylinder dictionary
    API before ``WheelSpinner.spin``. Master ``opt_kwargs['options']`` are
    explicit overrides of the hub's options. ``comm`` is accepted for source
    compatibility; pass it to ``spin(comm)`` to choose the execution world.
    """
    options = dict(DEFAULTS, **options)
    master = dict(spoke_class=LShapedMasterSpoke, opt_class=LShapedMasterModel,
                  opt_kwargs=dict(options={}, master_creator=master_creator,
                                  master_creator_kwargs=master_creator_kwargs,
                                  incumbent_source=incumbent_source),
                  spoke_kwargs={"options": {}}, rank_count=1)
    hub = dict(hub_class=LShapedCutHub, opt_class=LShapedEvaluatorModel,
               opt_kwargs=dict(all_scenario_names=tuple(all_scenario_names),
                               scenario_creator=scenario_creator,
                               scenario_creator_kwargs=scenario_creator_kwargs,
                               scenario_denouement=scenario_denouement,
                               root_scenarios=tuple(root_scenarios or ()),
                               run_id=run_id, options=dict(options),
                               extensions=extensions, extension_kwargs=extension_kwargs),
               hub_kwargs={"options": {}}, required_spokes=[master],
               prepare_cylinders=_prepare_lshaped_cylinders)
    if options.get('neighborhood_master', False):
        from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel
        for cls in (LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke)[:neighborhood_master_count(options)]:
            heuristic = dict(spoke_class=cls, opt_class=LShapedNeighborhoodModel,
                             opt_kwargs={'options': {}}, spoke_kwargs={'options': {}}, rank_count=1)
            hub['required_spokes'].append(heuristic)
    if options.get('incumbent_evaluator', False):
        from mpisppy.cylinders.lshaped_incumbent import LShapedIncumbentSpoke
        hub['required_spokes'].append(dict(spoke_class=LShapedIncumbentSpoke,
            opt_class=LShapedEvaluatorModel, opt_kwargs={'options': {}}, spoke_kwargs={'options': {}}))
    return hub, list(hub['required_spokes'])


def _prepare_lshaped_cylinders(hub, spokes, comm):
    """Materialize the final application-configured declarations collectively."""
    def configuration():
        from mpisppy.cylinders.lshaped_incumbent import LShapedIncumbentSpoke
        enabled = hub['opt_kwargs']['options'].get('neighborhood_master', False)
        if not isinstance(enabled, bool):
            raise ValueError('neighborhood_master must be boolean')
        count = neighborhood_master_count(hub['opt_kwargs']['options'])
        replica = hub['opt_kwargs']['options'].get('incumbent_evaluator', False)
        if not isinstance(replica, bool):
            raise ValueError('incumbent_evaluator must be boolean')
        classes = (LShapedMasterSpoke, LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke)[:1+count]
        if replica:
            classes += (LShapedIncumbentSpoke,)
        if (tuple(s.get('spoke_class') for s in spokes) != classes
                or hub.get("hub_class") is not LShapedCutHub):
            raise ValueError("L-shaped requires its cut hub, main master, and configured neighborhood spokes; "
                             "other additional spokes are not yet supported")
        if hub.get("opt_class") is not LShapedEvaluatorModel or spokes[0].get("opt_class") is not LShapedMasterModel:
            raise ValueError("L-shaped preparation requires its evaluator and master owner classes")
        if replica and (spokes[-1].get('opt_class') is not LShapedEvaluatorModel
                        or spokes[-1].get('opt_kwargs', {}).get('options')):
            raise ValueError('Configure the incumbent evaluator through the hub options')
        evaluator_ranks = comm.Get_size()-1-count
        if replica and (evaluator_ranks < 2 or evaluator_ranks % 2):
            raise ValueError('incumbent_evaluator requires two equally sized evaluator cylinders '
                             'plus one rank per master')
        hub_ranks = evaluator_ranks//2 if replica else evaluator_ranks
        assignments = [(hub, hub_ranks), *((spoke, 1) for spoke in spokes[:1+count])]
        if replica:
            assignments.append((spokes[-1], hub_ranks))
        for declaration, ranks in assignments:
            if declaration.get("rank_count", ranks) != ranks or declaration.get("rank_ratio", 1) != 1:
                raise ValueError('L-shaped requires its evaluator rank allocation and exactly one rank per master')
            if "opt_object" in declaration:
                raise ValueError("Deferred L-shaped preparation cannot adopt an existing opt_object")
        hub_args = dict(hub["opt_kwargs"])
        master_args = dict(spokes[0]["opt_kwargs"])
        options = dict(hub_args.pop("options"))
        options.update(master_args.pop("options", {}))
        if options.get('neighborhood_master', False) != enabled:
            raise ValueError('Set neighborhood_master on the hub factory, not as a master override')
        if options.get('incumbent_evaluator', False) != replica:
            raise ValueError('Set incumbent_evaluator on the hub factory, not as a master override')
        if neighborhood_master_count(options) != count:
            raise ValueError('Set neighborhood_master_count on the hub factory')
        validate_rens_widening_options(options)
        options['heuristic_mipgap_ratio'] = resolve_heuristic_mipgap_ratio(options)
        if options.get('neighborhood_rens_widening', False) and not enabled:
            raise ValueError('RENS widening requires neighborhood_master=True')
        feedback_enabled = False
        for declaration in spokes[1:1+count]:
            auxiliary = declaration.get('opt_kwargs', {}).get('options', {})
            if auxiliary.get('neighborhood_master', True) is not True:
                raise ValueError('The neighborhood master cannot disable its own role')
            if neighborhood_master_count(dict(options, **auxiliary)) != count:
                raise ValueError('The neighborhood master cannot change the master count')
            combined = dict(options, **auxiliary)
            validate_rens_widening_options(combined)
            resolve_heuristic_mipgap_ratio(combined)
            feedback_enabled |= rens_feedback_enabled(combined)
        # Per-spoke options may enable feedback on only one auxiliary. Resolve
        # collectively before scenario construction; no model validation scan.
        options['_lshaped_rens_feedback'] = feedback_enabled
        # Standard application callbacks commonly set termination controls on
        # hub_kwargs, as for PH. Use the same values in its L-shaped coordinator.
        for key in ('abs_gap', 'rel_gap', 'max_stalled_iters', 'initial_outer_bound'):
            if key in hub.get('hub_kwargs', {}).get('options', {}):
                options[key] = hub['hub_kwargs']['options'][key]
        duplicate = hub_args.keys() & master_args.keys()
        if duplicate:
            raise ValueError("L-shaped master configuration duplicates hub arguments: " + ", ".join(sorted(duplicate)))
        return dict(hub_args, **master_args, options=options)

    args = configuration()
    manifests = comm.allgather((tuple(args['all_scenario_names']), tuple(args.get('root_scenarios') or ()),
                               args.get('run_id'), _options_manifest(args['options'])))
    if any(manifest != manifests[0] for manifest in manifests[1:]):
        raise ValueError('L-shaped scenario lists and solve options must agree across ranks')
    materialize = (_materialize_incumbent_cylinders if args['options'].get('incumbent_evaluator')
                   else _materialize_lshaped_cylinders)
    prepared_hub, prepared_spokes = materialize(comm=comm, **args)
    for declaration, prepared, kwargs_key in ((hub, prepared_hub, "hub_kwargs"),
            *((declaration, prepared, "spoke_kwargs") for declaration, prepared in zip(spokes, prepared_spokes))):
        # Preserve application edits to communicator options as well as owner
        # options; owner construction/startup used the final opt_kwargs above.
        communication = dict(prepared[kwargs_key])
        communication.update({key: value for key, value in declaration.get(kwargs_key, {}).items()
                              if key != "options"})
        communication["options"] = dict(prepared[kwargs_key].get("options", {}),
                                        **declaration.get(kwargs_key, {}).get("options", {}))
        prepared[kwargs_key] = communication
        if declaration.get('spoke_class') in (LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke):
            prepared['opt_kwargs']['options'].update(declaration.get('opt_kwargs', {}).get('options', {}))
        declaration.update(prepared)
    hub.pop("prepare_cylinders", None)
    hub.pop("required_spokes", None)


def _materialize_incumbent_cylinders(comm, **args):
    """Construct scenario replicas concurrently; warm their solvers in the wheel.

    Matching ownership avoids gathering recourse cuts or primal snapshots on
    a leader. The second cylinder has no startup barrier for solver warm-up.
    """
    from mpisppy.cylinders.lshaped_incumbent import IncumbentEvaluationLink, LShapedIncumbentSpoke
    from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel

    options = args['options']
    masters = 1 + neighborhood_master_count(options)
    workers = (comm.size-masters)//2
    base = workers+masters
    active = comm.rank < base
    active_comm = comm.Split(0 if active else MPI.UNDEFINED, comm.rank)
    replica_comm = comm.Split(0 if not active else MPI.UNDEFINED, comm.rank)
    link = IncumbentEvaluationLink(comm.Dup(), workers, masters)
    names = tuple(args['all_scenario_names'])
    embedded = set(args.get('root_scenarios') or ())
    decomposed = tuple(name for name in names if name not in embedded)
    cache, replica_metadata = {}, {}
    if active:
        hub, spokes = _materialize_lshaped_cylinders(comm=active_comm, **args)
        data = None
        if comm.rank == 0:
            common = hub['opt_kwargs']
            opts = dict(common['options'])
            for key in ('_solve_deadline', '_lp_deadline'):
                opts.pop(key, None)
            opts.pop('cfg', None)
            data = (common['context'], common['run_id'], opts,
                    hub['hub_kwargs'], spokes[0]['spoke_kwargs'])
    else:
        # No dependency on grouping or wait-and-see solutions for construction.
        for i, name in enumerate(decomposed):
            if i % workers == comm.rank-base:
                model = args['scenario_creator'](name, **(args.get('scenario_creator_kwargs') or {}))
                replica_metadata[name] = scenario_metadata(model, len(names),
                    master_owns_first_stage_constraints=options.get('master_owns_first_stage_constraints', False))
                cache[name] = model
        data = None
    context, run_id, resolved, hub_kwargs, spoke_kwargs = comm.bcast(data, root=0)
    # Sampling after construction prevents the replica's slower construction
    # from restarting an already-consumed part of the overall budget.
    remaining = comm.bcast({k: max(0., hub['opt_object'].options[k]-time.monotonic())
        for k in ('_solve_deadline', '_lp_deadline') if k in hub['opt_object'].options}
        if comm.rank == 0 else None, root=0)
    if 'cfg' in options:
        resolved['cfg'] = options['cfg']
    resolved.update({k: time.monotonic()+v for k, v in remaining.items()})
    resolved['_incumbent_evaluation_link'] = link
    # The startup point transfer is per owner, not an all-scenario gather.
    pairs = comm.Split(comm.rank if comm.rank < workers else comm.rank-base
                       if not active else MPI.UNDEFINED, comm.rank)
    points = None
    if comm.rank < workers:
        startup = hub['opt_kwargs'].get('startup')
        points = (getattr(startup[0], 'startup_scenario_values', {}) if startup is not None else {},
                  {name: hub['opt_object']._scenario_metadata[name]
                   for name in hub['opt_object'].local_scenario_names})
    if pairs != MPI.COMM_NULL:
        points, metadata = pairs.bcast(points, root=0)
        pairs.Free()
        if not active and metadata != replica_metadata:
            raise ValueError('Incumbent evaluator scenario metadata differs from the hub')
        if active:
            del hub['opt_object']._scenario_metadata
            if startup is not None:
                del startup[0].startup_scenario_values
    common = dict(all_scenario_names=names, context=context, run_id=run_id, options=resolved)
    if active:
        for declaration in (hub, *spokes):
            declaration['opt_kwargs']['options']['_incumbent_evaluation_link'] = link
            if 'opt_object' in declaration:
                declaration['opt_object'].options['_incumbent_evaluation_link'] = link
        active_comm.Free()
    else:
        hub = dict(hub_class=LShapedCutHub, opt_class=LShapedEvaluatorModel,
            opt_kwargs=dict(common, subproblem_creator=None), hub_kwargs=hub_kwargs, rank_count=workers)
        spokes = [dict(spoke_class=LShapedMasterSpoke, opt_class=LShapedMasterModel,
            opt_kwargs=dict(common), spoke_kwargs=spoke_kwargs, rank_count=1)]
        for cls in (LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke)[:masters-1]:
            spokes.append(dict(spoke_class=cls, opt_class=LShapedNeighborhoodModel,
                opt_kwargs=dict(common), spoke_kwargs=spoke_kwargs, rank_count=1))
    replica_options = dict(resolved, _incumbent_evaluation_replica=True,
                           _lshaped_defer_presolve=True, _owned_scenario_names=decomposed)
    if replica_options.get('solver_log_dir') is not None:
        import os
        replica_options['solver_log_dir'] = os.path.join(replica_options['solver_log_dir'], 'incumbent_evaluator')

    def create_recourse(name, coordinates):
        return split_recourse(cache[name], coordinates, master_owns_bounds=True,
            master_bounds=context.first_stage_bounds,
            master_owns_first_stage_constraints=replica_options['master_owns_first_stage_constraints'])

    replica = dict(spoke_class=LShapedIncumbentSpoke, opt_class=LShapedEvaluatorModel,
        opt_kwargs=dict(common, options=replica_options, subproblem_creator=create_recourse),
        spoke_kwargs={'options': {}}, rank_count=workers)
    if not active:
        owner = LShapedEvaluatorModel(names, context, run_id, create_recourse,
            options=replica_options, mpicomm=replica_comm, local_scenarios=cache,
            extensions=args.get('extensions'), extension_kwargs=args.get('extension_kwargs'))
        owner.scenario_denouement = args.get('scenario_denouement')
        owner._replica_startup_values = points
        owner._evaluation_context.local_namespace = f'incumbent:local:{replica_comm.rank}'
        link.replica_comm = replica_comm
        if owner.extensions is not None:
            owner.extobject.pre_iter0()
        replica['opt_object'] = owner
    spokes.append(replica)
    return hub, spokes


def _materialize_lshaped_cylinders(all_scenario_names, scenario_creator, options,
                                  scenario_creator_kwargs=None, root_scenarios=(),
                                  master_creator=None, master_creator_kwargs=None,
                                  comm=None, run_id="synchronous-lshaped", incumbent_source=None,
                                  extensions=None, extension_kwargs=None, scenario_denouement=None,
                                  _master_context_ready=None):
    """Collectively construct a two-cylinder synchronous L-shaped configuration.

    Every world rank calls this helper. The last rank owns the master; all
    earlier ranks own decomposed scenarios. Embedded models are built only on
    the master. The inferred master may build one representative scenario in
    addition. Relaxed full-scenario bounds and average-point cuts initialize
    the master; valid weighted eta bounds are optional when startup is bounded.
    """
    if options.get('neighborhood_master', False):
        return _materialize_neighborhood_cylinders(all_scenario_names, scenario_creator, options,
            scenario_creator_kwargs, root_scenarios, master_creator, master_creator_kwargs,
            MPI.COMM_WORLD if comm is None else comm, run_id, incumbent_source,
            extensions, extension_kwargs, scenario_denouement)
    from mpisppy.utils.lshaped.aggregation import normalize_groups
    started = time.perf_counter()
    comm = MPI.COMM_WORLD if comm is None else comm
    names = tuple(all_scenario_names)
    embedded = tuple(root_scenarios)
    kwargs = dict(scenario_creator_kwargs or {})
    options = dict(DEFAULTS, **options)
    count, rank = comm.Get_size(), comm.Get_rank()

    def validate():
        for key in ('complete_recourse', 'master_owns_first_stage_constraints'):
            if not isinstance(options[key], bool):
                raise ValueError(f'{key} must be boolean')
        batch_size = options['aggregation_batch_size']
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('aggregation_batch_size must be a positive integer')
        if count < 2:
            raise ValueError("The new L-shaped wheel requires at least two MPI ranks")
        if not names or len(set(names)) != len(names):
            raise ValueError("Scenario names must be nonempty and unique")
        if len(set(embedded)) != len(embedded) or not set(embedded) <= set(names):
            raise ValueError("Invalid embedded scenario names")
        if extensions is not None and embedded:
            raise ValueError('Subproblem extensions with embedded scenarios require master-side '
                             'separation, which is not yet supported')
        for key, default in (("lp_max_iter", DEFAULTS["lp_max_iter"]), ("lp_stall_window", DEFAULTS["lp_stall_window"]), ('cut_age_limit', 10)):
            value = options.get(key, default)
            if key == "lp_max_iter" and value is None:
                options[key] = None
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key} must be a nonnegative integer (or None for lp_max_iter)")
            options[key] = value
        stalled = options.get('max_stalled_iters')
        window = options.get('lp_recourse_window', 3)
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError('lp_recourse_window must be a positive integer')
        options['lp_recourse_window'] = window
        if stalled is not None and (isinstance(stalled, bool) or not isinstance(stalled, int) or stalled < 0):
            raise ValueError('max_stalled_iters must be a nonnegative integer')
        if (options.get('initial_outer_bound') is not None
                and not math.isfinite(float(options['initial_outer_bound']))):
            raise ValueError('initial_outer_bound must be finite')
        limit = options.get('max_cuts_per_scenario', 1)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError('max_cuts_per_scenario must be a positive integer')
        options['max_cuts_per_scenario'] = limit
        for key in ('cut_pool_age_limit', 'cut_pool_hash_digits'):
            value = options.get(key, DEFAULTS[key])
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'{key} must be a nonnegative integer')
            if key == 'cut_pool_hash_digits' and value > 15:
                raise ValueError('cut_pool_hash_digits must be between 0 and 15')
            options[key] = value
        normalize_groups(names, embedded, options)
        removed = {'asynchronous_cut_delivery', 'alpha_sweep', 'alpha_sweep_values',
                   'alpha_sweep_order', 'pool_shortcut_limit', 'pool_abs_tolerance',
                   'pool_rel_tolerance'} & options.keys()
        if removed:
            raise ValueError('Removed L-shaped async options: ' + ', '.join(sorted(removed)))
        from mpisppy.utils.lshaped.stabilization import validate_stabilization_options
        validate_stabilization_options(options, embedded)
        for key in ("incumbent_mip_start", 'evaluate_master_point'):
            if key in options and not isinstance(options[key], bool):
                raise ValueError(f"{key} must be boolean")
        if incumbent_source is not None and not callable(incumbent_source):
            raise ValueError("incumbent_source must be callable")
        for key in ("root_solver", "sp_solver"):
            if not options.get(key):
                raise ValueError(f"Missing required {key}")
        maximum = options.get('max_iter', DEFAULTS['max_iter'])
        if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 0):
            raise ValueError("max_iter must be a nonnegative integer or None")
        for key, default in (("abs_gap", 1e-6), ("rel_gap", 1e-4)):
            value = float(options.get(key, default))
            if not math.isfinite(value):
                raise ValueError(f"{key} must be finite")
            options[key] = value  # Signed gap thresholds support debugging runs.
        ratio = float(options.get('master_mipgap_ratio', .5))
        if not math.isfinite(ratio) or not 0 <= ratio < 1:
            raise ValueError('master_mipgap_ratio must be finite and in [0, 1)')
        options['master_mipgap_ratio'] = ratio
        for key, default in (("feasibility_tolerance", 1e-6), ("cut_tolerance", 1e-7),
                             ("cut_anchor_rel_tol", DEFAULTS['cut_anchor_rel_tol']),
                             ("cut_cleanup_abs_tol", DEFAULTS['cut_cleanup_abs_tol']),
                             ("cut_cleanup_max_loss", DEFAULTS['cut_cleanup_max_loss']),
                             ("integrality_tolerance", 1e-5),
                             ("lp_stall_abs_tol", 1e-6), ("lp_stall_rel_tol", 1e-4),
                             ("lp_recourse_abs_tol", 0.)):
            value = float(options.get(key, default))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
            options[key] = value
        options['lp_recourse_rel_tol'] = resolve_lp_recourse_rel_tol(options)
        for key in ("time_limit", "lp_time_limit"):
            if options.get(key) is not None:
                limit = float(options[key])
                if not math.isfinite(limit) or limit < 0:
                    raise ValueError(f"{key} must be finite and nonnegative")
                options[key] = limit
    validate()
    # Generic drivers attach their process-local Config for extensions. It is
    # not a wire option and may contain application callbacks or local state.
    option_manifest = _options_manifest(options)
    manifests = comm.allgather((names, embedded, option_manifest, run_id))
    if any(m != manifests[0] for m in manifests[1:]):
        raise ValueError("L-shaped scenario lists and solve options must agree across ranks")
    deadline, _, buffer = slurm_deadline(options)
    if deadline is not None:
        # Express Slurm's absolute deadline as a budget from this preparation's
        # run origin. The existing startup and cylinder paths consume that
        # budget, including scenario construction, without sharing clock values.
        budget = max(0., comm.allreduce(deadline-started, op=MPI.MIN))
        configured_limit = options.get('time_limit')
        options['time_limit'] = budget if configured_limit is None else min(configured_limit, budget)
        if rank == 0:
            global_toc(f"L-shaped Slurm shutdown buffer: {buffer:g}s; "
                       f"effective run time limit: {options['time_limit']:.1f}s")
    decomposed = tuple(s for s in names if s not in embedded)
    local_names = embedded if rank == count-1 else tuple(
        s for i, s in enumerate(decomposed) if i % (count-1) == rank)
    cache = {}

    global_toc('L-shaped initialization: constructing scenario and master models', rank == 0)
    def create_local():
        metadata = {}
        for name in local_names:
            model = scenario_creator(name, **kwargs)
            cache[name] = model
            metadata[name] = scenario_metadata(model, len(names),
                master_owns_first_stage_constraints=options['master_owns_first_stage_constraints'])
        return metadata
    local_metadata = create_local()
    # Construct each master's application models alongside the evaluators.
    # Keep inference copies separate from owned scenarios used by startup LPs.
    master_input = {}
    master_model = None
    if rank == count-1:
        if master_creator is not None:
            master_model = master_creator(**(master_creator_kwargs or {}))
        else:
            for name in embedded or names[:1]:
                model = scenario_creator(name, **kwargs)
                scenario_metadata(model, len(names))
                master_input[name] = model
    # Share one coordinate schema, not an O(scenarios * coordinates) manifest
    # on every rank. Validate each scenario on its owner before compact gather.
    reference_rank = comm.allreduce(rank if names[0] in local_metadata else -1, op=MPI.MAX)
    reference = comm.bcast(local_metadata.get(names[0]), root=reference_rank)
    compact = {s: {k: m[k] for k in ("probability", "constant")}
               for s, m in local_metadata.items()}
    metadata = {s: m for group in comm.allgather(compact) for s, m in group.items()}
    metadata.update(local_metadata)
    global_toc('L-shaped initialization: scenario models constructed; preparing scenario metadata', rank == 0)

    def validate_metadata():
        if not math.isclose(sum(m["probability"] for m in metadata.values()), 1., rel_tol=0, abs_tol=1e-10):
            raise ValueError("Scenario probabilities must sum to one")
        for name, info in local_metadata.items():
            if any(info[key] != reference[key] for key in ("names", "integer", "minimizing", "cvar")):
                raise ValueError(f"Scenario {name} has inconsistent first-stage coordinates/domain/sense")
            if any(not math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                   for a, b in zip(info["coefficients"], reference["coefficients"])):
                raise ValueError("Inferred first-stage objective coefficients must be scenario independent")
        bounds = dict(options.get("valid_eta_lb", {}))
        if any(s in bounds and not math.isfinite(float(bounds[s])) for s in decomposed):
            raise ValueError("Supplied valid_eta_lb must be finite weighted internal recourse bounds")
        return {s: float(bounds[s]) if s in bounds else None for s in decomposed}
    bounds = validate_metadata()
    if reference['cvar']:
        from mpisppy.utils.cvar import set_cvar_eta_bounds
        # VaR is shared by every scenario, including those embedded in the
        # master. The helper requires nonempty owners spanning the full set.
        cvar_comm = comm.Split(0 if cache else MPI.UNDEFINED)
        if cvar_comm != MPI.COMM_NULL:
            try:
                set_cvar_eta_bounds(cache, cvar_comm)
            finally:
                cvar_comm.Free()
    first_stage_bounds = intersect_first_stage_bounds(comm, cache, len(reference["names"]))
    context = MasterBuildContext(names, tuple(f"ROOT:{i}" for i in range(len(reference["names"]))),
                                 bounds, embedded, reference["minimizing"],
                                 sum(metadata[s]["probability"] * metadata[s]["constant"] for s in embedded),
                                 normalize_groups(names, embedded, options), first_stage_bounds,
                                 first_stage_coefficients=reference['coefficients'])
    if any(lower is not None and upper is not None and lower > upper
           for lower, upper in first_stage_bounds):
        options['startup_termination'] = 'infeasible'
    options["original_integer_indices"] = [i for i, integer in enumerate(reference["integer"]) if integer]
    options["first_stage_names"] = reference["names"]

    def load_import():
        filename = options.get("initial_solution_file")
        if rank == count-1 and filename is not None:
            from mpisppy.utils.lshaped.incumbent import read_incumbent_file
            return read_incumbent_file(filename, reference["names"])
    initial_incumbent = load_import()

    def master_scenario(name):
        if name in master_input:
            return master_input.pop(name)
        if name not in cache:
            cache[name] = scenario_creator(name, **kwargs)
            scenario_metadata(cache[name], len(names))
        return cache[name]

    def split_scenario(model, coordinates):
        return split_recourse(model, coordinates, master_owns_bounds=True,
                              master_bounds=context.first_stage_bounds,
                              master_owns_first_stage_constraints=options['master_owns_first_stage_constraints'])

    def recourse_scenario(name, coordinates):
        return split_scenario(cache[name], coordinates)

    from mpisppy.utils.lshaped.startup import initialize
    owner_comm = comm.Split(color=int(rank == count-1), key=rank)
    owner_options = dict(options, _owned_scenario_names=embedded if rank == count-1 else decomposed,
                         _lshaped_defer_presolve=True,
                         _lshaped_cvar_bounds_prepared=reference['cvar'])
    if rank == count-1 and options.get('hub_only_solver_logs'):
        owner_options.pop('solver_log_dir', None)
    owner = LShapedEvaluatorModel(
        names, context, run_id, recourse_scenario,
        options=owner_options, mpicomm=owner_comm, local_scenarios=cache,
        extensions=extensions if rank < count-1 else None,
        extension_kwargs=extension_kwargs if rank < count-1 else None)
    # SPBase's run clock includes the scenario construction that preparation
    # performs before constructing the owner. Both time budgets use this origin.
    owner.start_time = started
    if options.get('incumbent_evaluator', False):
        owner._scenario_metadata = local_metadata
    owner.scenario_denouement = scenario_denouement
    if owner.extensions is not None:
        owner.extobject.pre_iter0()
    if options.get('presolve', False) and options.get('startup_termination') != 'infeasible':
        global_toc('L-shaped initialization: starting presolve', rank == 0)
        # Full original scenarios are still present, and pre_iter0 application
        # rows can participate. Presolve communicates detected infeasibility
        # as an algorithm result; other exceptions propagate to the MPI runner.
        try:
            presolve_scenarios(owner, comm)
        except InfeasibleConstraintException:
            options['startup_termination'] = 'infeasible'
        global_toc('L-shaped initialization: presolve finished', rank == 0)
        if options.get('startup_termination') != 'infeasible':
            first_stage_bounds = intersect_first_stage_bounds(comm, cache, len(reference['names']))
            context = replace(context, first_stage_bounds=first_stage_bounds)
            owner.context = context
            from mpisppy.utils.lshaped.protocol import fingerprint
            owner.identity = fingerprint(context, run_id)
    original_time_limit = options.get("time_limit")
    master_data = None
    def build_startup_master(current_context):
        nonlocal master_data
        if master_data is not None:
            return master_data
        if _master_context_ready is not None:
            _master_context_ready(current_context)
        from mpisppy.opt.lshaped_driver import MasterValidationCache
        temporary = LShapedMasterModel(names, current_context, run_id,
            scenario_creator=master_scenario, master_model=master_model,
            master_creator=master_creator, master_creator_kwargs=master_creator_kwargs,
            options=options, mpicomm=MPI.COMM_SELF)
        descriptor = temporary.prepare()
        master_data = dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))
        return master_data
    if original_time_limit is not None:
        options["time_limit"] = max(0., original_time_limit - comm.allreduce(time.perf_counter() - owner.start_time, op=MPI.MAX))
    if options.get('startup_termination') == 'infeasible':
        startup, initial_cuts = None, ()
    else:
        startup, initial_cuts = initialize(comm, cache, metadata, context, options,
                                           split_scenario, solve_owner=owner,
                                           master_builder=build_startup_master)
        # Solution-based grouping resolves during startup, before pools,
        # aggregate rows, anchor costs, or either master are constructed.
        context = owner.context
    # Early termination can bypass grouping and the normal context handoff.
    if rank == count-1:
        build_startup_master(context)
    owner.startup = startup
    owner.options.update(options)
    if owner.extensions is not None:
        owner.extobject.post_iter0()
    if original_time_limit is not None or options.get('lp_time_limit') is not None:
        elapsed = comm.allreduce(time.perf_counter() - owner.start_time, op=MPI.MAX)
        # Process-local deadlines survive wheel/master construction. Never
        # exchange clock readings between processes, only remaining durations.
        now = time.monotonic()
        for limit, deadline in ((original_time_limit, '_solve_deadline'),
                                (options.get('lp_time_limit'), '_lp_deadline')):
            if limit is not None:
                remaining = max(0., limit - elapsed)
                options[deadline] = owner.options[deadline] = now + remaining
                if deadline == '_solve_deadline':
                    options['time_limit'] = owner.options['time_limit'] = remaining

    transport = {key: options[key] for key in ("payload_words", "max_message_bytes",
                                                   "cuts_per_chunk", "max_cuts_per_message",
                                                   "control_payload_words", "max_cuts_per_scenario",
                                                   "abs_gap", "rel_gap", "max_stalled_iters",
                                                   "initial_outer_bound")
                 if key in options and options[key] is not None}
    common = dict(all_scenario_names=names, context=context, run_id=run_id, options=options)
    if startup is not None:
        owner.local_subproblems = startup[2]
    else:
        owner.local_subproblems = {name: model for name, model in cache.items() if name not in embedded}
    hub = dict(hub_class=LShapedCutHub, opt_class=LShapedEvaluatorModel, opt_object=owner,
               opt_kwargs=dict(common, subproblem_creator=recourse_scenario, startup=startup),
               hub_kwargs={"options": transport}, rank_count=count-1)
    master = dict(spoke_class=LShapedMasterSpoke, opt_class=LShapedMasterModel,
                  opt_kwargs=dict(common, scenario_creator=master_scenario, initial_cuts=initial_cuts,
                                  master_model=master_model,
                                  master_creator=master_creator,
                                  master_creator_kwargs=master_creator_kwargs,
                                  scenario_denouement=scenario_denouement,
                                  initial_incumbent=initial_incumbent, incumbent_source=incumbent_source,
                                  startup_anchor=(getattr(startup[0], 'startup_lp_anchor', None)
                                                  if startup is not None else None),
                                  startup_reference_data=master_data),
                  spoke_kwargs={"options": transport}, rank_count=1)
    return hub, [master]


def _materialize_neighborhood_cylinders(names, scenario_creator, options, scenario_kwargs,
        embedded, master_creator, master_kwargs, comm, run_id, incumbent_source,
        extensions, extension_kwargs, scenario_denouement):
    """Prepare recourse once, excluding all auxiliary ranks from scenario ownership."""
    from types import SimpleNamespace

    from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel
    from mpisppy.utils.lshaped.numeric import NumericCodec
    rank, count = comm.Get_rank(), comm.Get_size()
    def validate():
        if count < 2 + neighborhood_master_count(options):
            raise ValueError('Neighborhood masters require one hub rank and one rank per master')
        validate_rens_widening_options(options)
        if embedded:
            raise ValueError('The initial neighborhood master supports masters without embedded scenarios')
        if options.get('neighborhood_strategy', DEFAULTS['neighborhood_strategy']) not in ('rotation', 'rens', 'rens_rins', 'rens_then_rins'):
            raise ValueError('neighborhood_strategy must be rotation, rens, rens_rins, or rens_then_rins')
        options.setdefault('neighborhood_lp_restart', DEFAULTS['neighborhood_lp_restart'])
        if options['neighborhood_lp_restart'] not in ('new_reference', 'changed_neighborhood'):
            raise ValueError('neighborhood_lp_restart must be new_reference or changed_neighborhood')
        interval = options.get('neighborhood_lp_refresh_interval', 5)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError('neighborhood_lp_refresh_interval must be a positive integer')
        for key, default in (('neighborhood_time_limit', None), ('neighborhood_free_fraction', .2)):
            value = options.get(key, default)
            if key == 'neighborhood_time_limit' and value is None:
                continue
            if isinstance(value, bool) or not math.isfinite(float(value)) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        gap = options.get('neighborhood_mipgap', .05)
        if isinstance(gap, bool) or not math.isfinite(float(gap)) or gap < 0:
            raise ValueError('neighborhood_mipgap must be finite and nonnegative')
        if options.get('neighborhood_free_fraction', .2) > 1:
            raise ValueError('neighborhood_free_fraction must be at most one')
        value = options.get('neighborhood_max_evaluations')
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError('neighborhood_max_evaluations must be a positive integer')
    validate()
    heuristics = neighborhood_master_count(options)
    main_rank = count-heuristics-1
    option_manifest = _options_manifest(options)
    manifests = comm.allgather((tuple(names), tuple(embedded), run_id, option_manifest))
    if any(item != manifests[0] for item in manifests[1:]):
        raise ValueError('L-shaped neighborhood configuration must agree across ranks')
    active = rank <= main_rank
    preparation_comm = comm.Split(0 if active else MPI.UNDEFINED, rank)
    masters_comm = comm.Split(0 if rank >= main_rank else MPI.UNDEFINED, rank)
    representative_cache = {}
    master_model = None
    if not active:
        # Auxiliary construction overlaps preparation and startup LPs.
        if master_creator is not None:
            master_model = master_creator(**(master_kwargs or {}))
        else:
            model = scenario_creator(names[0], **(scenario_kwargs or {}))
            scenario_metadata(model, len(names))
            representative_cache[names[0]] = model
    def representative(name):
        if name in representative_cache:
            return representative_cache.pop(name)
        model = scenario_creator(name, **(scenario_kwargs or {}))
        scenario_metadata(model, len(names))
        return model

    def publish_context(context):
        masters_comm.bcast(context, root=0)

    prepared = (_materialize_lshaped_cylinders(
        names, scenario_creator, dict(options, neighborhood_master=False,
            max_cuts_per_scenario=options.get('max_cuts_per_scenario', 2)), scenario_kwargs,
        embedded, master_creator, master_kwargs, preparation_comm, run_id,
        incumbent_source, extensions, extension_kwargs, scenario_denouement,
        _master_context_ready=publish_context) if active else None)
    master_data = None
    if not active:
        context = masters_comm.bcast(None, root=0)
        from mpisppy.opt.lshaped_driver import MasterValidationCache
        temporary = LShapedNeighborhoodModel(names, context, run_id,
            scenario_creator=representative, master_creator=master_creator,
            master_creator_kwargs=master_kwargs, master_model=master_model,
            options=options, mpicomm=MPI.COMM_SELF)
        descriptor = temporary.prepare()
        master_data = dict(descriptor=descriptor, cache=MasterValidationCache(descriptor))
    # Account for the slowest construction/finalization before sampling budgets.
    comm.Barrier()
    metadata = None
    if rank == main_rank:
        args = prepared[1][0]['opt_kwargs']
        metadata = {key: args[key] for key in ('all_scenario_names', 'context', 'run_id')}
        metadata['options'] = {k: v for k, v in args['options'].items()
                               if k not in ('cfg', '_solve_deadline', '_lp_deadline')}
        now = time.monotonic()
        metadata['remaining_times'] = {key: max(0., args['options'][key]-now)
            for key in ('_solve_deadline', '_lp_deadline') if key in args['options']}
    common = comm.bcast(metadata, root=main_rank)
    remaining_times = common.pop('remaining_times')
    common['options']['neighborhood_master'] = True
    if 'cfg' in options:
        common['options']['cfg'] = options['cfg']
    now = time.monotonic()
    for key, remaining in remaining_times.items():
        common['options'][key] = now+remaining
    def transfer_bootstrap():
        if rank < main_rank:
            return ()
        codec = NumericCodec(common['context'])
        point = SimpleNamespace(
            candidate_id=0, values=(0.,)*len(common['context'].variable_ids))
        packet = (codec.pack_cuts(
            prepared[1][0]['opt_kwargs']['initial_cuts'], point) if rank == main_rank else None)
        size = masters_comm.bcast(len(packet) if packet is not None else None, root=0)
        if packet is None:
            packet = np.empty(size, dtype='d')
        masters_comm.Bcast(packet, root=0)
        return codec.unpack_cuts(packet, point) if rank > main_rank else ()
    initial_cuts = transfer_bootstrap()
    if rank >= main_rank:
        masters_comm.Free()
    if active:
        hub, spokes = prepared
        hub['opt_kwargs']['options'].update(common['options'])
        hub['opt_object'].options.update(common['options'])
        spokes[0]['opt_kwargs']['options'].update(common['options'])
        preparation_comm.Free()
    else:
        transport = {k: common['options'][k] for k in (
            'payload_words', 'max_message_bytes', 'cuts_per_chunk', 'max_cuts_per_message',
            'control_payload_words', 'max_cuts_per_scenario', 'abs_gap', 'rel_gap',
            'max_stalled_iters', 'initial_outer_bound') if common['options'].get(k) is not None}
        hub = dict(hub_class=LShapedCutHub, opt_class=LShapedEvaluatorModel,
            opt_kwargs=dict(common, subproblem_creator=None),
            hub_kwargs={'options': transport}, rank_count=main_rank)
        spokes = [dict(spoke_class=LShapedMasterSpoke, opt_class=LShapedMasterModel,
            opt_kwargs=dict(common), spoke_kwargs={'options': transport}, rank_count=1)]
    heuristic_options = dict(common['options'])
    heuristic_options['root_solver'] = options.get('neighborhood_solver', options['root_solver'])
    heuristic_options['root_solver_options'] = dict(
        options.get('root_solver_options') or {},
        **(options.get('neighborhood_solver_options') or {}))
    if 'neighborhood_solver_options_layers' in options:
        heuristic_options['root_solver_options_layers'] = [
            *options.get('root_solver_options_layers', ()),
            *options['neighborhood_solver_options_layers']]
    if heuristic_options['root_solver'].startswith('xpress'):
        # Reuse the solver/model but let Xpress choose a fresh basis for each
        # changing neighborhood, matching the UC configuration. Explicit flat
        # options or configured layers can restore basis retention.
        heuristic_options['root_solver_options'].setdefault('keepbasis', 0)
    # Keep per-role logs from overwriting the main master's files.
    log_dir = heuristic_options.get('root_solver_log_dir',
        None if heuristic_options.get('hub_only_solver_logs') else heuristic_options.get('solver_log_dir'))
    for index, cls in enumerate((LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke)[:heuristics], 1):
        role_options = dict(heuristic_options)
        if log_dir is not None:
            import os
            role_options['root_solver_log_dir'] = os.path.join(log_dir,
                'neighborhood' if index == 1 else 'neighborhood_2')
        spokes.append(dict(spoke_class=cls, opt_class=LShapedNeighborhoodModel,
            opt_kwargs=dict(common, options=role_options, scenario_creator=representative,
                master_model=master_model if rank == main_rank+index else None,
                startup_reference_data=master_data if rank == main_rank+index else None,
                master_creator=master_creator, master_creator_kwargs=master_kwargs, initial_cuts=initial_cuts),
            spoke_kwargs={'options': dict(spokes[0]['spoke_kwargs']['options'])}, rank_count=1))
    return hub, spokes
