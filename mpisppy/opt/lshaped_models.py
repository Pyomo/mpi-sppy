###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Model owners for the new L-shaped cylinders.

These owners consume a shared MasterBuildContext and pre-split recourse
creator; lshaped_prepare constructs them from ordinary scenario creators.
The evaluator uses SPOpt with adopted local models. The master rank constructs
only embedded models and an inferred representative.
"""

import math
import os

import pyomo.environ as pyo
from pyomo.core.base.componentuid import ComponentUID

from mpisppy import MPI
from mpisppy.spbase import SPBase
from mpisppy.spopt import SPOpt
from mpisppy.utils import sputils
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator, recourse_primal_variables
from mpisppy.utils.lshaped.defaults import DEFAULTS
from mpisppy.utils.lshaped.evaluation import EvaluationContextState, evaluation_source
from mpisppy.utils.lshaped.master import (
    InferredMasterBuilder,
    MasterSolverState,
    finalize_master,
)
from mpisppy.utils.lshaped.protocol import fingerprint


class _ModelOwner:
    def __init__(self, all_scenario_names, context, run_id, options=None, mpicomm=None):
        self.context = context
        self.all_scenario_names = tuple(all_scenario_names)
        if not all(isinstance(name, str) and name
                   for name in (*context.scenario_names, *context.variable_ids)):
            raise ValueError("L-shaped scenario and variable IDs must be nonempty strings")
        if (self.all_scenario_names != context.scenario_names
                or len(set(context.scenario_names)) != len(context.scenario_names)
                or len(set(context.variable_ids)) != len(context.variable_ids)
                or len(set(context.embedded_scenarios)) != len(context.embedded_scenarios)
                or not set(context.embedded_scenarios) <= set(context.scenario_names)):
            raise ValueError("Inconsistent L-shaped context coordinates/scenario ownership")
        decomposed = set(context.scenario_names) - set(context.embedded_scenarios)
        if not decomposed <= set(context.eta_lower_bounds):
            raise ValueError("The supplied context needs bounds for every decomposed eta")
        if not all(context.eta_lower_bounds[s] is None or math.isfinite(context.eta_lower_bounds[s]) for s in decomposed):
            raise ValueError("L-shaped requires finite supplied eta bounds")
        self.run_id = run_id
        self.identity = fingerprint(context, run_id)
        self.options = dict(options or {})
        self.mpicomm = mpicomm if mpicomm is not None else MPI.COMM_WORLD
        self.cylinder_rank = self.mpicomm.Get_rank()
        self.is_minimizing = context.is_minimizing
        self.nonant_length = len(context.variable_ids)
        self.decomposed_scenarios = tuple(s for s in context.scenario_names if s in decomposed)
        # These cylinders publish global protocol fields, not PH's per-scenario
        # fields. Keep their FieldLengths adapter free of scenario construction.
        self.local_scenarios = {}
        self._rank_slices = [[] for _ in range(self.mpicomm.Get_size())]
        self._spcomm = None

    def allreduce_or(self, value):
        return self.mpicomm.allreduce(bool(value), op=MPI.LOR)


class LShapedMasterBase(_ModelOwner):
    """Own only the inferred/explicit master and its persistent solver state."""

    def __init__(self, all_scenario_names, context, run_id, scenario_creator=None,
                 scenario_creator_kwargs=None, master_creator=None,
                 master_creator_kwargs=None, options=None, mpicomm=None, initial_cuts=(),
                 initial_incumbent=None, incumbent_source=None, scenario_denouement=None,
                 startup_anchor=None, startup_reference_data=None, master_model=None):
        super().__init__(all_scenario_names, context, run_id, options, mpicomm)
        self.spcomm = None
        if self.mpicomm.Get_size() != 1:
            raise ValueError("LShapedMasterModel requires exactly one MPI rank")
        self.scenario_creator = scenario_creator
        self.scenario_creator_kwargs = dict(scenario_creator_kwargs or {})
        self.master_creator = master_creator
        self.master_creator_kwargs = dict(master_creator_kwargs or {})
        self.master_model = master_model
        self.initial_cuts = initial_cuts
        self.initial_incumbent = initial_incumbent
        self.startup_anchor = startup_anchor
        self.startup_reference_data = startup_reference_data
        self.incumbent_source = incumbent_source
        self._source_due = True
        self._seen_proposals = set()
        self.incumbent_evaluations = []
        self.descriptor = (startup_reference_data['descriptor'] if startup_reference_data else None)
        self.solver_state = None
        self.scenario_denouement = scenario_denouement
        self.first_stage_solution_available = False
        self.tree_solution_available = False
        self.bundling = False
        self._output_mappings = None

    def prepare(self):
        if self.descriptor is None:
            if self.master_creator is not None:
                if self.master_model is None:
                    self.master_model = self.master_creator(**self.master_creator_kwargs)
                descriptor = finalize_master(self.master_model, self.context)
            else:
                if self.scenario_creator is None:
                    raise ValueError("An inferred master requires a scenario_creator")
                descriptor = InferredMasterBuilder(
                    self.scenario_creator, self.scenario_creator_kwargs, self.context,
                    relax_root=False).build()
            self.descriptor = descriptor
        return self.descriptor

    def prepare_solver(self):
        if self.solver_state is None:
            self.solver_state = MasterSolverState(
                self.prepare(), self.options["root_solver"],
                self.options.get("root_solver_options"),
                solver_options_layers=self.options.get('root_solver_options_layers'),
                solver_log_dir=self.options.get('root_solver_log_dir',
                    None if self.options.get('hub_only_solver_logs') else self.options.get('solver_log_dir')),
                tee=self.options.get('tee-rank0-solves', False))
            for cut in self.initial_cuts:
                self.solver_state.install_cut(cut)
        return self.solver_state

    def initialize_master(self):
        from mpisppy.opt.lshaped_driver import MasterValidationCache
        descriptor = self.prepare()
        startup_data = getattr(self, 'startup_reference_data', None)
        self.validation_cache = (startup_data['cache'] if startup_data
                                 else MasterValidationCache(descriptor))
        variables = tuple(descriptor.first_stage_variables.values())
        for i in self.options.get('original_integer_indices', ()):
            if not variables[i].is_integer():
                raise ValueError('The master must preserve original first-stage integrality')
        self.prepare_solver()
        for cut in self.initial_cuts:
            self.validation_cache.add_cut(cut)
        self.best_master_solution = None
        self.best_candidate_id = None
        self.lshaped_diagnostics = {}
        if '_solution_grouping' in self.options:
            self.lshaped_diagnostics['solution_grouping'] = self.options['_solution_grouping']
        if '_interior_reference' in self.options:
            self.lshaped_diagnostics['interior_reference'] = self.options['_interior_reference']
        return descriptor

    def apply_cut_update(self, cuts, retired=()):
        state = self.prepare_solver()
        for cut in cuts:
            state.install_cut(cut)
            self.validation_cache.add_cut(cut)
        for key in retired:
            state.retire_cut(key)
            self.validation_cache.remove_cut(key)

    def accept_incumbent_reference(self, incumbent):
        """A hub-certified policy can supply an optional partial solver start."""
        if incumbent is None or incumbent.candidate_id == getattr(self, '_reference_incumbent_id', None):
            return
        self._reference_incumbent_id = incumbent.candidate_id
        values = (*zip(self.descriptor.first_stage_variables.values(), incumbent.values),
                  *zip(self.descriptor.eta_variables.values(), incumbent.eta_values))
        self.prepare_solver().set_incumbent(values,
            use_start=self.options.get('incumbent_mip_start', DEFAULTS['incumbent_mip_start']))

    def retain_incumbent(self, candidate, statuses, result):
        if self.options.get('_incumbent_evaluation_link') is not None and candidate.phase == 'incumbent':
            return  # The evaluator's receipt owns this snapshot, independently of hub feedback.
        if result['incumbent_id'] != candidate.candidate_id:
            return
        costs = {status['scenario_id']: status['objective'] for status in statuses}
        for variable, value in zip(self.descriptor.eta_variables.values(),
                                   self.context.aggregate_recourse_costs(costs)):
            variable.set_value(value)
        self.best_master_solution = self.validation_cache.snapshot()
        self.best_candidate_id = candidate.candidate_id
        self.prepare_solver().set_incumbent(
            ((self.validation_cache.by_cuid[name], value) for name, value in self.best_master_solution),
            use_start=self.options.get('incumbent_mip_start', DEFAULTS['incumbent_mip_start']))

    def retain_replica_incumbent(self, certificate, snapshot):
        """Save the producing master's values without restoring its live model."""
        if snapshot is None:
            raise RuntimeError('Certified incumbent has no producing-master snapshot')
        costs = {r.scenario_id: r.objective for r in certificate.scenarios}
        etas = self.context.aggregate_recourse_costs(costs)
        eta_values = {str(ComponentUID(variable)): value
                      for variable, value in zip(self.descriptor.eta_variables.values(), etas)}
        snapshot = tuple((name, eta_values.get(name, value)) for name, value in snapshot)
        self._replica_master_solution = certificate.candidate.candidate_id, snapshot

    def solution_writer_for(self, winner_index):
        owns = getattr(self, '_owns_final_solution', winner_index == 0)
        return self if owns and self.context.embedded_scenarios else None

    def load_best_solution(self):
        if getattr(self, 'best_master_solution', None) is None:
            return False
        self.validation_cache.restore(self.best_master_solution)
        return True

    def _restore_output_scenarios(self):
        """Use the original embedded models; resolve explicit mappings once."""
        if not self.load_best_solution():
            raise RuntimeError('No certified L-shaped incumbent is available')
        if self._output_mappings is None:
            if self.scenario_creator is None:
                raise ValueError('Embedded application output requires a scenario_creator')
            mappings = {}
            scenarios = {}
            for name in self.context.embedded_scenarios:
                scenario = self.scenario_creator(name, **self.scenario_creator_kwargs)
                pairs = []
                for cuid, source in self.descriptor.scenario_solution_variables[name].items():
                    target = ComponentUID(cuid).find_component_on(scenario)
                    if target is None or not target.is_variable_type():
                        raise ValueError(f'Embedded solution mapping {name}:{cuid} does not '
                                         'identify an original scenario variable')
                    pairs.append((target, source))
                mapped = {id(target) for target, _ in pairs}
                original = getattr(scenario, '_lshaped_application_variables', ())
                if any(id(v) not in mapped for v in original):
                    raise ValueError(f'Embedded solution mapping for {name} must cover all '
                                     'original variables for application output')
                scenarios[name] = scenario
                mappings[name] = tuple(pairs)
            self.local_scenarios = scenarios
            self.local_scenario_names = tuple(scenarios)
            # Output uses the original standalone scenarios, not the separate
            # scenario copies assembled into an inferred master EF.
            self.bundling = False
            self._output_mappings = mappings
        from mpisppy.utils.lshaped.solution import restore_application_model
        for name, pairs in self._output_mappings.items():
            for target, source in pairs:
                target.set_value(source.value, skip_validation=True)
            restore_application_model(self.local_scenarios[name])
        self.first_stage_solution_available = self.tree_solution_available = True

    def finalize_solution(self):
        link = self.options.get('_incumbent_evaluation_link')
        if link is not None:
            link.finalize_owner(self)
        self.load_best_solution()
        if (self.scenario_denouement is not None
                and getattr(self, 'best_master_solution', None) is not None):
            self._restore_output_scenarios()
            for name, scenario in self.local_scenarios.items():
                self.scenario_denouement(self.cylinder_rank, name, scenario)

    def write_tree_solution(self, directory_name,
                            scenario_tree_solution_writer=sputils.scenario_tree_solution_writer):
        if not self.tree_solution_available:
            self._restore_output_scenarios()
        SPBase.write_tree_solution(self, directory_name, scenario_tree_solution_writer)

    def write_first_stage_solution(self, file_name,
                                  first_stage_solution_writer=sputils.first_stage_nonant_writer):
        if not self.decomposed_scenarios:
            if not self.first_stage_solution_available:
                self._restore_output_scenarios()
            SPBase.write_first_stage_solution(self, file_name, first_stage_solution_writer)

    def write_tree_nonants(self, file_name):
        if not self.decomposed_scenarios:
            if not self.tree_solution_available:
                self._restore_output_scenarios()
            scenario = next(iter(self.local_scenarios.values()))
            os.makedirs(os.path.dirname(file_name) or '.', exist_ok=True)
            rows = [(str(ComponentUID(variable, context=scenario)), variable.value)
                    for variable in scenario._mpisppy_node_list[0].nonant_vardata_list]
            sputils.write_nonant_tree_csv(file_name, {'ROOT': rows})

    def prepare_solution_write(self, method):
        if method == 'write_tree_solution' or not self.decomposed_scenarios:
            self._restore_output_scenarios()


class LShapedMasterModel(LShapedMasterBase):
    """Unrestricted master: the only owner allowed to publish a global bound."""

    def published_bound(self, outcome, previous):
        if outcome.outer_bound is None:
            return previous
        bound = outcome.outer_bound if self.is_minimizing else -outcome.outer_bound
        if previous is None:
            return bound
        return max(previous, bound) if self.is_minimizing else min(previous, bound)


class LShapedEvaluatorModel(SPOpt, _ModelOwner):
    """Own only local decomposed recourse models and coordinate handles.

    subproblem_creator(scenario_name, first_stage_variables, **kwargs) returns
    (continuous recourse model, ComponentMap(handle -> scenario variable)).
    Its objective must already be probability weighted, in internal minimizing
    sense, and exclude master-owned terms. Embedded scenarios are never called.
    """

    def __init__(self, all_scenario_names, context, run_id, subproblem_creator,
                 subproblem_creator_kwargs=None, options=None, mpicomm=None, startup=None,
                 local_scenarios=None, extensions=None, extension_kwargs=None):
        _ModelOwner.__init__(self, all_scenario_names, context, run_id, options, mpicomm)
        size = self.mpicomm.Get_size()
        self.local_scenario_names = tuple(
            s for i, s in enumerate(self.decomposed_scenarios) if i % size == self.cylinder_rank)
        self.subproblem_creator = subproblem_creator
        self.subproblem_creator_kwargs = dict(subproblem_creator_kwargs or {})
        self.oracle = None
        self.local_subproblems = {}
        self.startup = startup
        self.cut_pools = None
        self.aggregation = None
        self.extensions = extensions
        self.extension_kwargs = extension_kwargs
        self._spopt_initialized = False
        self._structure_dirty = set()
        self._lshaped_iteration = 0
        self._evaluation_context = EvaluationContextState(self.cylinder_rank)
        if local_scenarios is not None:
            names = self.options.get('_owned_scenario_names', self.all_scenario_names)
            self._initialize_spopt(local_scenarios, names)

    def _initialize_spopt(self, models, names):
        options = self.options
        options['solver_name'] = options['sp_solver']
        # Extension constructors must see the structural state from the start.
        for model in models.values():
            if not hasattr(model, '_lshaped_elasticized'):
                model._lshaped_elasticized = False
        # Reuse the standard initialization, including model metadata, fixed
        # nonant caches, solver option layers, logging and extension construction.
        SPOpt.__init__(self, options, names, None, mpicomm=self.mpicomm,
                       local_scenarios=models, extensions=self.extensions,
                       extension_kwargs=self.extension_kwargs,
                       defer_presolve=options.get('_lshaped_defer_presolve', False))
        self.local_subproblems = self.local_scenarios
        self.is_minimizing = self.context.is_minimizing
        for name, model in self.local_scenarios.items():
            model._lshaped_scenario_name = name
        self.nonant_length = len(self.context.variable_ids)
        self._spopt_initialized = True

    def _set_cvar_eta_bounds(self):
        # Preparation already used all scenarios. Repeating on an ownership
        # subset could incorrectly bound a globally unbounded side of VaR.
        if not self.options.get('_lshaped_cvar_bounds_prepared', False):
            super()._set_cvar_eta_bounds()

    def notify_model_changed(self, model):
        """Extensions adding/removing variables invalidate export caches explicitly.

        Constraint-only generation needs no notification or model scan.
        """
        self._structure_dirty.add(id(model))

    def solve_scenario_model(self, model, solver, phase='recourse'):
        """One logical solve, including the standard extension-managed loop."""
        model._solver_plugin = solver
        original_solver = getattr(self, '_active_scenario_solver', None)
        self._active_scenario_solver = solver
        original_sense = self.is_minimizing
        self.is_minimizing = True  # L-shaped solver models use internal min sense.
        try:
            solver_options = dict(self.options.get('sp_solver_options') or {})
            solver_options.update(self._effective_solver_options(self._lshaped_iteration))
            solver_options.update(
                getattr(model, '_lshaped_feasibility_solver_options', None) or {})
            with self._evaluation_context.solve(model, phase):
                outcome = self.solve_one(solver_options,
                               getattr(model, '_lshaped_scenario_name', model.name), model,
                               update_objective=False, need_solution=False, return_outcome=True,
                               tee=self.options.get('tee-rank0-solves', False))
        finally:
            self.is_minimizing = original_sense
            self._active_scenario_solver = original_solver
        if (outcome.results is None or
                (pyo.check_optimal_termination(outcome.results)
                 and not outcome.solution_available)):
            raise RuntimeError('L-shaped solve did not supply a fresh primal solution')
        return outcome.results

    def _check_staleness(self, model):
        # Startup may have unused original nonants; its structural check supplies
        # bounded values for those. Recourse nonants appear in fixing rows.
        if model._mpisppy_data.lshaped_phase != 'wait_and_see':
            super()._check_staleness(model)

    def _run_subproblem_solve(self, model, *args, **kwargs):
        execution = super()._run_subproblem_solve(model, *args, **kwargs)
        if (execution.results is not None and
                pyo.check_optimal_termination(execution.results)):
            attempts = execution.subproblem_solve.attempts
            if (not attempts or execution.results is not attempts[-1].results
                    or model._solver_plugin is not self._active_scenario_solver):
                raise RuntimeError('L-shaped certification requires the final outcome from '
                                   'subproblem_solve on the registered solver')
        return execution

    def prepare(self):
        if self.oracle is not None:
            return self.oracle
        if self.startup is not None:
            self.oracle, self.coordinate_model, self.local_subproblems, self.cut_pools = self.startup
            self.oracle.comm = self.mpicomm
            self.oracle.solve_owner = self
            self.local_scenarios = self.local_subproblems
            if self.context.aggregation_groups:
                from mpisppy.utils.lshaped.aggregation import FixedAggregation
                self.aggregation = FixedAggregation(self.context, self.cut_pools,
                    batch_size=self.options.get('aggregation_batch_size', DEFAULTS['aggregation_batch_size']))
            self._cache_snapshot_variables()
            return self.oracle
        handles = pyo.ConcreteModel()
        handles.x = pyo.Var(self.context.variable_ids)
        variables = dict(handles.x.items())
        oracle = StandardL1CutGenerator(complete_recourse=self.options.get('complete_recourse', False))
        oracle.set_input(list(variables.values()), comm=self.mpicomm,
                         variable_ids=self.context.variable_ids)
        oracle.set_scenarios(self.decomposed_scenarios)

        def create(scenario_name):
            model, mapping = self.subproblem_creator(
                scenario_name, variables, **self.subproblem_creator_kwargs)
            self.local_subproblems[scenario_name] = model
            return model, mapping

        for name in (() if self.options.get("startup_termination") else self.local_scenario_names):
            oracle.add_subproblem(create, {"scenario_name": name}, None,
                                  subproblem_solver=self.options["sp_solver"],
                                  subproblem_solver_options=self.options.get("sp_solver_options"))
        self.coordinate_model = handles
        self.oracle = oracle
        if not self._spopt_initialized:
            # Low-level model-owner API: adapt bare continuous recourse creators
            # to the same standard scenario metadata as the public driver.
            from mpisppy.utils.sputils import attach_root_node
            for model, data in zip(self.local_subproblems.values(), oracle.subproblem_data):
                if not hasattr(model, '_mpisppy_node_list'):
                    attach_root_node(model, 0., list(data.complicating_vars_map.values()))
            self._initialize_spopt(self.local_subproblems, self.decomposed_scenarios)
        oracle.solve_owner = self
        self.cut_pools = make_cut_pools(self.context, self.local_scenario_names, self.options)
        if self.context.aggregation_groups:
            from mpisppy.utils.lshaped.aggregation import FixedAggregation
            self.aggregation = FixedAggregation(self.context, self.cut_pools,
                batch_size=self.options.get('aggregation_batch_size', DEFAULTS['aggregation_batch_size']))
        self._cache_snapshot_variables()
        return oracle

    def _cache_snapshot_variables(self):
        if not hasattr(self, 'lshaped_diagnostics'):
            self.lshaped_diagnostics = {}
        self.lshaped_diagnostics['cut_cleanup'] = next(
            (pool.coordinates.cleanup_stats for pool in self.cut_pools.values()), {})
        self.lshaped_diagnostics['cut_pool_eviction'] = next(
            (pool.coordinates.eviction_stats for pool in self.cut_pools.values()), {})
        self._snapshot_variables = {
            name: tuple(recourse_primal_variables(model))
            for name, model in self.local_subproblems.items()
        }
        self._snapshot_names = None

    def evaluate_local(self, candidate, save_solution=False, *, store_cuts=True):
        self.first_stage_solution_available = self.tree_solution_available = False
        candidate.validate(self.context)
        oracle = self.prepare()
        namespace = 'incumbent_runtime' if self.options.get('_incumbent_evaluation_replica') else 'runtime'
        with self._evaluation_context.scope(evaluation_source(candidate.source), candidate.candidate_id,
                                            namespace=namespace):
            evaluations = tuple(
                oracle.evaluate_scenario(i, candidate.candidate_id, candidate.values,
                                         save_solution=save_solution, generate_cut=candidate.generate_cuts,
                                         generate_feasibility_cut=candidate.deliver_cuts)
                for i in range(len(self.local_scenario_names)))
        if self._structure_dirty:
            self._cache_snapshot_variables()
            self._structure_dirty.clear()
        if store_cuts:
            self.record_evaluations(candidate, evaluations)
        return evaluations

    def record_evaluations(self, candidate, evaluations):
        """Admit local or replica-generated rows to the authoritative cut pools."""
        if {r.scenario_id for r in evaluations} != set(self.local_scenario_names) or len(
                evaluations) != len(self.local_scenario_names):
            raise ValueError('Evaluation results do not match local scenario ownership')
        for result in evaluations:
            if result.candidate_id != candidate.candidate_id or (result.cut is not None and (
                    result.cut.scenario_id != result.scenario_id
                    or result.cut.candidate_id != candidate.candidate_id)):
                raise ValueError('Evaluation result does not match its candidate')
        if not hasattr(self, '_evaluation_ids'):
            self._evaluation_ids = []
        self._evaluation_ids.append(candidate.candidate_id)
        self._fresh_cut_ids = []
        for result in evaluations:
            if result.cut is not None:
                key = self.cut_pools[result.scenario_id].add(result.cut)
                self._fresh_cut_ids.append((result.scenario_id, key))
                if result.cut.eta_coefficients:
                    self.cut_pools[result.scenario_id].evaluation_rows[candidate.candidate_id] = key

    def select_recipient(self, recipient):
        """Switch only delivery metadata; scenario rows and solver models stay shared."""
        if not hasattr(self, '_recipient_aggregations'):
            from mpisppy.utils.lshaped.aggregation import FixedAggregation
            self._recipient_aggregations = {0: self.aggregation}
            for index in range(1, 1+self.options.get('neighborhood_master_count', 1)):
                for pool in self.cut_pools.values():
                    # All masters install the same bootstrap rows. Initialize
                    # every recipient before the first runtime delivery changes
                    # the main master's history; numeric rows remain shared.
                    pool._aggregation_histories[index] = dict(pool.aggregation_history)
                    for row in pool._rows:
                        row.deliveries[index] = row.delivery
                self._recipient_aggregations[index] = (
                    FixedAggregation(self.context, self.cut_pools,
                        batch_size=self.options.get('aggregation_batch_size', DEFAULTS['aggregation_batch_size']))
                    if self.aggregation is not None else None)
        for pool in self.cut_pools.values():
            pool.coordinates.recipient = recipient
        self.aggregation = self._recipient_aggregations[recipient]

    def select_cuts(self, candidate):
        """Reserve owner-selected cuts independently of evaluation certificates."""
        if candidate.phase == 'warmup':
            from mpisppy.utils.lshaped.aggregation import AggregationSelection
            rows, optimality = [], {name: (pool.baseline_source_id,)
                                    for name, pool in self.cut_pools.items()}
            for name, key in self._fresh_cut_ids:
                pool = self.cut_pools[name]
                cut = pool.record(key)
                if self.aggregation is not None and cut.eta_coefficients:
                    optimality[name] = (key,)
                else:
                    selected = pool.select_bootstrap(key)
                    pool.mark_pending(c.cut_id for c in selected)
                    rows.extend(selected)
            return (AggregationSelection(tuple(rows), optimality)
                    if self.aggregation is not None else tuple(rows))
        from mpisppy.utils.lshaped.admission import select_local, select_refresh_local
        return (select_refresh_local(self, candidate) if candidate.phase == 'cut_refresh'
                else select_local(self, candidate))

    def aggregate_selected(self, candidate, selection):
        """Collective stage after local selection has successfully completed."""
        if self.aggregation is None or not candidate.generate_cuts or not candidate.deliver_cuts:
            return tuple(selection)
        if candidate.phase == 'warmup':
            return self.aggregation.combine(candidate, selection, self.mpicomm,
                force=True, limit=1)
        from mpisppy.utils.lshaped.admission import GroupAdmission, select_grouped
        if isinstance(selection, GroupAdmission):
            return select_grouped(self, candidate, selection)
        return self.aggregation.combine(candidate, selection, self.mpicomm,
            limit=self.options.get('max_cuts_per_scenario', 1),
            tolerance=self.options.get('cut_tolerance', 1e-7))

    def mark_cuts_delivered(self, cuts):
        """Synchronous delivery: the next candidate implies master installation.

        Failure after submission aborts the run. This is not an installation
        acknowledgment for future cut retirement.
        """
        for cut in cuts:
            if cut.aggregation_group is None:
                self.cut_pools[cut.scenario_id].mark_delivered((cut.cut_id,))
        if self.aggregation is not None:
            self.aggregation.mark_delivered()

    def _cache_best_solution(self):
        """Use the standard cache with precomputed handles, without a model walk."""
        for name, scenario in self.local_scenarios.items():
            scenario._mpisppy_data.best_solution_cache = pyo.ComponentMap(
                (variable, variable.value) for variable in self._snapshot_variables[name])
            # The live inner_bound describes weighted recourse only. It cannot
            # stand in for the original scenario's objective (or global cost).
            scenario._mpisppy_data.best_solution_inner_bound = None

    @property
    def best_scenario_solutions(self):
        """Named convenience exports are materialized only when requested."""
        if (getattr(self, 'best_solution_obj_val', None) is None
                or not getattr(self, '_owns_final_solution', True)):
            return {}
        if self._snapshot_names is None:
            self._snapshot_names = {name: tuple(str(ComponentUID(v)) for v in variables)
                                    for name, variables in self._snapshot_variables.items()}
        return {name: {cuid: cache[variable]
                       for cuid, variable in zip(self._snapshot_names[name], variables)
                       if variable in cache and cache[variable] is not None}
                for name, variables in self._snapshot_variables.items()
                for cache in (self.local_scenarios[name]._mpisppy_data.best_solution_cache,)}

    def load_best_solution(self):
        # SPBase's empty local loop alone cannot establish global certification.
        if (getattr(self, 'best_solution_obj_val', None) is None
                or not getattr(self, '_owns_final_solution', True)):
            return False
        loaded = super().load_best_solution()
        if loaded:
            for scenario in self.local_scenarios.values():
                rhs = getattr(scenario, '_mpisppy_lshaped_fix_rhs', ())
                nonants = scenario._mpisppy_node_list[0].nonant_vardata_list
                for index in rhs:
                    rhs[index].set_value(nonants[index].value, skip_validation=True)
                if getattr(scenario, '_lshaped_elasticized', False):
                    # A certified ordinary-recourse solution has no violation.
                    # The last solve may instead have loaded an elastic primal.
                    scenario._mpisppy_l1_z.set_value(0, skip_validation=True)
                    for variable in scenario._mpisppy_l1_corrections.values():
                        variable.set_value(0, skip_validation=True)
        return loaded

    def solution_writer_for(self, winner_index):
        index = self.spcomm.strata_rank if self.options.get('_incumbent_evaluation_link') is not None else 0
        return self if winner_index == index else None

    def prepare_solution_write(self, method):
        if not self.load_best_solution():
            raise RuntimeError('No certified L-shaped incumbent is available')

    def finalize_solution(self):
        link = self.options.get('_incumbent_evaluation_link')
        if link is not None:
            link.finalize_owner(self)
        if not self.load_best_solution():
            return
        from mpisppy.utils.lshaped.solution import restore_application_model
        for name, scenario in self.local_scenarios.items():
            restore_application_model(scenario)
            original = getattr(scenario, '_lshaped_application_objective', None)
            if original is not None:
                scenario._mpisppy_data.best_solution_inner_bound = pyo.value(original[1])
            if self.scenario_denouement is not None:
                self.scenario_denouement(self.cylinder_rank, name, scenario)

    def write_first_stage_solution(self, file_name,
                                  first_stage_solution_writer=sputils.first_stage_nonant_writer):
        if self.decomposed_scenarios:
            return super().write_first_stage_solution(file_name, first_stage_solution_writer)

    def write_tree_solution(self, directory_name,
                            scenario_tree_solution_writer=sputils.scenario_tree_solution_writer):
        if scenario_tree_solution_writer is sputils.scenario_tree_solution_writer:
            from mpisppy.utils.lshaped.solution import scenario_tree_solution_writer
        return super().write_tree_solution(directory_name, scenario_tree_solution_writer)

    def write_tree_nonants(self, file_name):
        if self.decomposed_scenarios:
            return super().write_tree_nonants(file_name)
