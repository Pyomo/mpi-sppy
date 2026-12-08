###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Master model construction and solver state shared by L-shaped drivers.

The shared builder uses the master-owned constant supplied by its context.
The new driver keeps decomposed scenario constants in probability-weighted
recourse; only embedded constants belong to its master. The retained legacy
driver supplies all expected constants to the master instead. First-stage
variable coefficients must be scenario-independent. Explicit masters must
honor the objective split of the driver they use.
"""

import itertools
import math
import os
from dataclasses import dataclass
from functools import cached_property

import pyomo.environ as pyo
from pyomo.common.modeling import unique_component_name
from pyomo.core import Constraint, SOSConstraint, Var
from pyomo.core.base.componentuid import ComponentUID
from pyomo.core.expr.numeric_expr import LinearExpression
from pyomo.core.expr.visitor import identify_variables
from pyomo.core.plugins.transform.discrete_vars import RelaxIntegerVars
from pyomo.repn.standard_repn import generate_standard_repn

from mpisppy.spopt import set_instance_retry
from mpisppy.utils import sputils
from mpisppy.utils.sputils import find_active_objective


def cut_expression(descriptor, cut):
    """Build one sparse affine row for a master or startup reference search."""
    terms = [(c, descriptor.first_stage_variables[i])
             for i, c in zip(cut.variable_ids, cut.coefficients) if c != 0]
    terms.extend((c, descriptor.eta_variables[i]) for i, c in cut.eta_coefficients if c != 0)
    return LinearExpression(constant=cut.constant,
                            linear_coefs=[c for c, _ in terms],
                            linear_vars=[v for _, v in terms])


def objective_repn(model, nonants):
    """Do not fold fixed first-stage variables into the objective constant."""
    fixed = [v for v in nonants if v.fixed]
    try:
        for variable in fixed:
            variable.unfix()
        return generate_standard_repn(find_active_objective(model).expr, quadratic=True)
    finally:
        for variable in fixed:
            variable.fix()


@dataclass(frozen=True)
class MasterBuildContext:
    scenario_names: tuple
    variable_ids: tuple
    eta_lower_bounds: dict
    embedded_scenarios: tuple
    is_minimizing: bool
    # Expected master-owned constant in original objective sense. The new
    # driver includes only embedded scenarios (zero without embedding).
    # The retained legacy driver includes every scenario's constant.
    objective_constant: float
    aggregation_groups: tuple = ()
    # Scenario bound/fix intersection, in variable_ids order; None is unbounded.
    # Empty preserves the contract of callers supplying pre-split recourse.
    first_stage_bounds: tuple = ()
    # Unweighted coefficients in original objective sense, aligned with IDs.
    # None preserves compatibility with callers providing pre-split recourse.
    first_stage_coefficients: tuple | None = None

    @cached_property
    def eta_groups(self):
        """Canonical master eta IDs and their decomposed scenario members."""
        if self.aggregation_groups:
            return self.aggregation_groups
        embedded = set(self.embedded_scenarios)
        return tuple((s, (s,)) for s in self.scenario_names if s not in embedded)

    @cached_property
    def eta_ids(self):
        return tuple(key for key, _ in self.eta_groups)

    @cached_property
    def master_eta_lower_bounds(self):
        """Sum already weighted scenario bounds; any missing member means no bound."""
        return {key: (sum(self.eta_lower_bounds[s] for s in members)
                      if all(self.eta_lower_bounds.get(s) is not None for s in members) else None)
                for key, members in self.eta_groups}

    def aggregate_recourse_costs(self, scenario_costs):
        """Map already weighted scenario costs into the master's eta order."""
        return tuple(sum(scenario_costs[s] for s in members) for _, members in self.eta_groups)

    def first_stage_cost_expression(self, variables):
        """Build c*x in internal minimization sense on an ID-to-Var mapping.

        Constants are deliberately excluded. Add the signed
        ``objective_constant`` separately, plus embedded recourse if present.
        Decomposed scenario constants are already owned by their recourse.
        """
        if self.first_stage_coefficients is None:
            raise ValueError('First-stage objective coefficients are unavailable in this context')
        if len(self.first_stage_coefficients) != len(self.variable_ids):
            raise ValueError('First-stage objective coefficients must match variable_ids')
        if set(variables) != set(self.variable_ids):
            raise ValueError('First-stage cost variables must match context variable_ids')
        if not all(math.isfinite(c) for c in self.first_stage_coefficients):
            raise ValueError('First-stage objective coefficients must be finite')
        sign = 1 if self.is_minimizing else -1
        terms = [(sign*c, variables[key]) for key, c in
                 zip(self.variable_ids, self.first_stage_coefficients) if c != 0]
        return LinearExpression(
            linear_coefs=[c for c, _ in terms], linear_vars=[v for _, v in terms])


@dataclass
class MasterModel:
    """Application master before mpi-sppy adds recourse approximations.

    Supply one active objective containing master-owned costs in the original
    sense, and first-stage variables in scenario nonant order. Embedded recourse
    costs must be probability weighted; decomposed recourse and its constants
    do not belong in this objective. Construction requires no startup context.
    """
    model: object
    first_stage_variables: dict
    embedded_scenarios: tuple = ()
    validate_candidate: object = None
    scenario_solution_variables: dict | None = None


def finalize_master(master, context):
    """Add grouped recourse approximations and normalize the objective once."""
    if not isinstance(master, MasterModel):
        raise TypeError('master_creator must return a MasterModel')
    model = master.model
    objective = find_active_objective(model)
    is_minimizing = objective.sense == pyo.minimize
    cost = objective.expr if is_minimizing else -objective.expr
    etas = pyo.Var(context.eta_ids, domain=pyo.Reals,
                   bounds=lambda m, key: (context.master_eta_lower_bounds[key], None))
    model.add_component(unique_component_name(model, 'eta'), etas)
    objective.set_value(cost + pyo.quicksum(etas.values()))
    objective.sense = pyo.minimize
    descriptor = MasterDescriptor(
        model, master.first_stage_variables, dict(etas.items()),
        master.embedded_scenarios, is_minimizing,
        actual_cost=lambda: pyo.value(cost),
        validate_candidate=master.validate_candidate,
        scenario_solution_variables=master.scenario_solution_variables,
    ).validate(context)
    descriptor.apply_first_stage_bounds(context)
    return descriptor


@dataclass
class MasterDescriptor:
    """Local master model plus stable decomposition metadata.

    The model has one minimization objective, weighted eta variables, and a
    mapping for every original first-stage coordinate. ``actual_cost`` is a
    callable evaluating only the master-owned costs at the current complete
    model state (including embedded recourse), never eta approximations.
    ``validate_candidate`` may complete/check master-only decisions. Embedded
    scenarios require ``scenario_solution_variables`` mapping scenario names
    to dictionaries of original variable names and master VarData handles.
    The public driver tightens mapped first-stage variable bounds with the
    scenario intersection in ``context.first_stage_bounds`` before solver setup.
    ``eta_variables`` follows ``context.eta_ids``: one distinct variable per
    recourse group, including singleton scenario groups in multicut mode.
    """
    model: object
    first_stage_variables: dict
    eta_variables: dict
    embedded_scenarios: tuple = ()
    is_minimizing: bool = True
    actual_cost: object = None
    validate_candidate: object = None
    scenario_solution_variables: dict | None = None

    def apply_first_stage_bounds(self, context):
        """Enforce scenario bounds before solver creation, including explicit masters.

        Tighten existing bounds without changing domains or original fixes.
        Represent contradictions by an infeasible row, not invalid solver bounds.
        """
        if not context.first_stage_bounds:
            return
        if len(context.first_stage_bounds) != len(self.first_stage_variables):
            raise ValueError("First-stage bounds must match master coordinates")
        infeasible = False
        for variable, (lower, upper) in zip(self.first_stage_variables.values(), context.first_stage_bounds):
            old_lower, old_upper = variable.bounds
            lower = old_lower if lower is None else lower if old_lower is None else max(lower, old_lower)
            upper = old_upper if upper is None else upper if old_upper is None else min(upper, old_upper)
            if ((lower is not None and upper is not None and lower > upper)
                    or (variable.fixed and ((lower is not None and variable.value < lower)
                                           or (upper is not None and variable.value > upper)))):
                infeasible = True
                continue
            variable.setlb(lower)
            variable.setub(upper)
        if infeasible:
            self.model._lshaped_infeasible_bounds = pyo.Constraint(expr=pyo.Constraint.Infeasible)

    def validate(self, context):
        if tuple(self.first_stage_variables) != context.variable_ids:
            raise ValueError("Master first-stage IDs/order do not match scenario coordinates")
        expected = context.eta_ids
        if tuple(self.eta_variables) != expected:
            raise ValueError("Master eta IDs must match context.eta_ids (one per recourse group)")
        if set(self.embedded_scenarios) != set(context.embedded_scenarios):
            raise ValueError("Master embedded-scenario ownership does not match configuration")
        if self.is_minimizing != context.is_minimizing:
            raise ValueError("Master original objective sense does not match scenarios")
        variables = list(self.first_stage_variables.values()) + list(self.eta_variables.values())
        if len({id(v) for v in variables}) != len(variables):
            raise ValueError("Master coordinates must refer to distinct variables")
        for variable in variables:
            if not variable.is_variable_type() or variable.model() is not self.model:
                raise ValueError("Master variable mappings must belong to the returned model")
        solutions = self.scenario_solution_variables or {}
        if set(solutions) != set(context.embedded_scenarios):
            raise ValueError("Provide scenario_solution_variables for every embedded scenario")
        for mapping in solutions.values():
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("Embedded scenario solution mappings must be nonempty dictionaries")
            for name, variable in mapping.items():
                if not isinstance(name, str) or not name:
                    raise ValueError("Embedded solution variable names must be nonempty strings")
                if not variable.is_variable_type() or variable.model() is not self.model:
                    raise ValueError("Embedded solution variables must belong to the returned master")
        objectives = list(self.model.component_data_objects(pyo.Objective, active=True))
        if len(objectives) != 1 or objectives[0].sense != pyo.minimize:
            raise ValueError("Master must have exactly one active internal minimization objective")
        if not callable(self.actual_cost):
            raise ValueError("Master descriptor requires an actual_cost callback excluding etas")
        if self.validate_candidate is not None and not callable(self.validate_candidate):
            raise ValueError("validate_candidate must be callable")
        return self

    def validate_cost(self, context, *, rel_tol=1e-10, abs_tol=1e-10):
        """Opt-in, one-time objective check for a directly expressed affine master.

        Checks signed first-stage coefficients, the master-owned constant and
        unit coefficients on already weighted etas. Embedded recourse and
        auxiliary-variable cost reformulations are outside this contract.
        This cannot verify an arbitrary ``actual_cost`` callback: construct that
        callback and the objective from the same master-owned expression.
        No constraints or scenario models are traversed. Call before solving.
        """
        self.validate(context)
        if context.embedded_scenarios:
            raise ValueError('Cost validation does not support embedded recourse')
        if context.first_stage_coefficients is None:
            raise ValueError('First-stage objective coefficients are unavailable in this context')
        if len(context.first_stage_coefficients) != len(context.variable_ids):
            raise ValueError('First-stage objective coefficients must match variable_ids')
        if any(not math.isfinite(tol) or tol < 0 for tol in (rel_tol, abs_tol)):
            raise ValueError('Cost validation tolerances must be finite and nonnegative')
        sign = 1 if context.is_minimizing else -1
        expected = {id(self.first_stage_variables[key]): (key, sign*coef)
                    for key, coef in zip(context.variable_ids, context.first_stage_coefficients)}
        expected.update((id(var), (f'eta[{key}]', 1.)) for key, var in self.eta_variables.items())
        # Keep fixed coordinates symbolic, as in scenario objective extraction.
        repn = objective_repn(self.model, [*self.first_stage_variables.values(),
                                          *self.eta_variables.values()])
        if not repn.is_linear():
            raise ValueError('Cost validation requires a directly expressed affine objective')
        coefficients = {}
        for var, coef in zip(repn.linear_vars, repn.linear_coefs):
            if id(var) not in expected and coef != 0:
                raise ValueError(f'Unexpected master objective variable {var.name}; '
                                 'auxiliary cost reformulations require application validation')
            coefficients[id(var)] = float(coef)
        for key, (name, wanted) in expected.items():
            actual = coefficients.get(key, 0.)
            if not math.isfinite(wanted) or not math.isclose(actual, wanted, rel_tol=rel_tol, abs_tol=abs_tol):
                raise ValueError(f'Master objective coefficient mismatch for {name}: '
                                 f'expected {wanted}, found {actual}')
        wanted = sign*context.objective_constant
        if not math.isfinite(wanted) or not math.isclose(float(repn.constant), wanted,
                                                       rel_tol=rel_tol, abs_tol=abs_tol):
            raise ValueError(f'Master objective constant mismatch: expected {wanted}, '
                             f'found {repn.constant}; decomposed constants belong to recourse')
        return self


class InferredMasterBuilder:
    """Construct a master without creating an SPBase or MPI communicator."""

    def __init__(self, scenario_creator, scenario_creator_kwargs, context, relax_root=False):
        self.scenario_creator = scenario_creator
        self.scenario_creator_kwargs = scenario_creator_kwargs
        self.all_scenario_names = context.scenario_names
        self.root_scenarios = context.embedded_scenarios
        self.is_minimizing = context.is_minimizing
        self.objective_constant = context.objective_constant
        self.relax_root = relax_root
        self.context = context

    def build(self):
        if self.root_scenarios:
            self._create_root_with_scenarios()
        else:
            self._create_root_no_scenarios()
        model = self.root
        solutions = {}
        for name in self.root_scenarios:
            scenario = model if len(self.root_scenarios) == 1 else model.component(name)
            solutions[name] = {str(ComponentUID(v, context=scenario)): v
                               for v in scenario.component_data_objects(Var)}
        return finalize_master(MasterModel(
            model, dict(zip(self.context.variable_ids, self.root_vars)),
            self.root_scenarios,
            scenario_solution_variables=solutions,
        ), self.context)

    def _create_root_no_scenarios(self):

        # using the first scenario as a basis
        root = self.scenario_creator(
            self.all_scenario_names[0], **self.scenario_creator_kwargs
        )

        if self.relax_root:
            RelaxIntegerVars().apply_to(root)

        nonant_list, nonant_ids = _get_nonant_ids(root)

        self.root_vars = nonant_list

        for constr_data in list(itertools.chain(
                root.component_data_objects(SOSConstraint, active=True, descend_into=True)
                , root.component_data_objects(Constraint, active=True, descend_into=True))):
            if not _first_stage_only(constr_data, nonant_ids):
                _del_con(constr_data)

        # delete the second stage variables
        for var in list(root.component_data_objects(Var, active=True, descend_into=True)):
            if id(var) not in nonant_ids:
                _del_var(var)

        # Retain only master-owned terms; finalization adds recourse variables.
        obj = find_active_objective(root)

        repn = objective_repn(root, self.root_vars)
        if len(repn.nonlinear_vars) > 0:
            raise ValueError("LShaped does not support models with nonlinear objective functions")

        linear_vars = list()
        linear_coefs = list()
        quadratic_vars = list()
        quadratic_coefs = list()
        # Constant ownership is decided by the driver's recourse split.
        constant = self.objective_constant

        ## only keep the first stage variables in the objective
        for coef, var in zip(repn.linear_coefs, repn.linear_vars):
            id_var = id(var)
            if id_var in nonant_ids:
                linear_vars.append(var)
                linear_coefs.append(coef)
        for coef, (x,y) in zip(repn.quadratic_coefs, repn.quadratic_vars):
            id_x = id(x)
            id_y = id(y)
            if id_x in nonant_ids and id_y in nonant_ids:
                quadratic_coefs.append(coef)
                quadratic_vars.append((x,y))

        expr = LinearExpression(constant=constant, linear_coefs=linear_coefs,
                                linear_vars=linear_vars)
        if quadratic_coefs:
            expr += pyo.quicksum(
                        (coef*x*y for coef,(x,y) in zip(quadratic_coefs, quadratic_vars))
                    )

        root.del_component(obj)

        # set root objective function
        root.obj = pyo.Objective(expr=expr, sense=pyo.minimize if self.is_minimizing else pyo.maximize)

        # These preparation caches retain detached recourse variables/rows.
        # They have no consumer after the inferred root is built.
        for name in ("_lshaped_startup_structure", "_lshaped_prepared_objective_repn",
                     "_lshaped_application_objective", "_lshaped_application_variables",
                     "_lshaped_application_nonants", "_lshaped_first_stage_constraint_snapshot"):
            if hasattr(root, name):
                delattr(root, name)
        self.root = root

    def _create_root_with_scenarios(self):

        ef_scenarios = self.root_scenarios

        if len(ef_scenarios) > 1:
            scenarios = {name: self.scenario_creator(name, **(self.scenario_creator_kwargs or {}))
                         for name in ef_scenarios}
            for scenario in scenarios.values():
                if not hasattr(scenario, '_mpisppy_probability') or scenario._mpisppy_probability == "uniform":
                    scenario._mpisppy_probability = 1./len(self.all_scenario_names)
            probability = sum(s._mpisppy_probability for s in scenarios.values())
            # A zero-weight subset still contributes feasibility constraints.
            # Equal assembly weights let create_EF retain the common first-stage
            # cost without dividing by zero. Restore the true probabilities;
            # the objective construction below then gives recourse zero weight.
            if probability == 0:
                for scenario in scenarios.values():
                    scenario._mpisppy_probability = 1./len(scenarios)
            try:
                root = sputils.create_EF(ef_scenarios, scenarios.__getitem__)
            finally:
                if probability == 0:
                    for scenario in scenarios.values():
                        scenario._mpisppy_probability = 0.
            root._mpisppy_probability = probability

            nonant_list, nonant_ids = _get_nonant_ids_EF(root)
        else:
            root = self.scenario_creator(
                ef_scenarios[0],
                **self.scenario_creator_kwargs,
            )
            if not hasattr(root, '_mpisppy_probability')\
               or root._mpisppy_probability == "uniform":
                root._mpisppy_probability = 1./len(self.all_scenario_names)

            nonant_list, nonant_ids = _get_nonant_ids(root)

        self.root_vars = nonant_list
        if self.relax_root:
            RelaxIntegerVars().apply_to(root)

        obj = find_active_objective(root)

        repn = objective_repn(root, [v for v in root.component_data_objects(Var)
                                     if id(v) in nonant_ids])
        if len(repn.nonlinear_vars) > 0:
            raise ValueError("LShaped does not support models with nonlinear objective functions")
        linear_vars = list(repn.linear_vars)
        linear_coefs = list(repn.linear_coefs)
        quadratic_coefs = list(repn.quadratic_coefs)

        # adjust coefficients by scenario/bundle probability
        scen_prob = root._mpisppy_probability
        for i,var in enumerate(repn.linear_vars):
            if id(var) not in nonant_ids:
                linear_coefs[i] *= scen_prob

        for i,(x,y) in enumerate(repn.quadratic_vars):
            # only multiply through once
            if id(x) not in nonant_ids:
                quadratic_coefs[i] *= scen_prob
            elif id(y) not in nonant_ids:
                quadratic_coefs[i] *= scen_prob

        expr = LinearExpression(constant=self.objective_constant, linear_coefs=linear_coefs,
                                linear_vars=linear_vars)
        if repn.quadratic_vars:
            expr += pyo.quicksum(
                (coef*x*y for coef,(x,y) in zip(quadratic_coefs, repn.quadratic_vars))
            )

        root.del_component(obj)

        # set root objective function
        root.obj = pyo.Objective(expr=expr, sense=pyo.minimize if self.is_minimizing else pyo.maximize)

        self.root = root

class MasterSolverState:
    """Own one master solver and incrementally install rows when supported."""

    def __init__(self, descriptor, solver_name, solver_options=None, *,
                 solver_options_layers=None, solver_log_dir=None, tee=False):
        self.descriptor = descriptor
        self.model = descriptor.model
        self.solver_name = solver_name
        self.solver_options = dict(solver_options or {})
        self.solver_options_layers = list(solver_options_layers or ())
        self.current_solver_options = {}
        self.iteration = 0
        self.solver_log_dir = solver_log_dir
        self.tee = tee
        self._solve_index = 0
        self.solver = pyo.SolverFactory(solver_name)
        self.solver.options.update(sputils.translate_solver_options(
            self.effective_solver_options(), solver_name))
        if solver_log_dir is not None:
            # Normally SPOpt created the shared directory during preparation.
            # A direct master user may request a separate master-only directory.
            os.makedirs(solver_log_dir, exist_ok=True)
        self.persistent = sputils.is_persistent(self.solver)
        self.installed_cut_ids = set()
        self._installed_cut_rows = {}
        self.last_result = None
        self.incumbent_values = ()
        self.evaluating_policy = False
        self._objective_cutoff = None
        # Classify once, before temporary policy fixing or LP relaxation.
        # Constants need no cutoff; copying a non-affine objective into a row
        # can require solver capabilities beyond those of the original master.
        objective_expr = sputils.find_active_objective(self.model).expr
        self._cutoff_objective_expr = (
            objective_expr if pyo.polynomial_degree(objective_expr) == 1 else None)
        self.has_integers = any(v.is_integer() for v in self.model.component_data_objects(pyo.Var))
        self.model._lshaped_received_cuts = pyo.ConstraintList()
        if self.persistent:
            set_instance_retry(self.model, self.solver, "root")

    def start_lp_phase(self):
        """Relax every master integer, retaining domains for eligibility/restoration."""
        if not hasattr(self, "original_integers"):
            self.original_integers = tuple(
                (v, v.domain, v.lb, v.ub) for v in self.model.component_data_objects(pyo.Var)
                if v.is_integer())
        for variable, _, lower, upper in self.original_integers:
            variable.domain = pyo.Reals
            variable.setlb(lower)
            variable.setub(upper)
            if self.persistent:
                self.solver.update_var(variable)
        self.lp_phase = bool(self.original_integers)
        return self.lp_phase

    def finish_lp_phase(self):
        """Keep the same solver instance and installed cuts at the MIP transition."""
        if not getattr(self, "lp_phase", False):
            return
        for variable, domain, lower, upper in self.original_integers:
            variable.domain = domain
            variable.setlb(lower)
            variable.setub(upper)
            if self.persistent:
                self.solver.update_var(variable)
        self.lp_phase = False

    def set_incumbent(self, values, objective, tolerance, use_start=False, use_cutoff=True):
        """Retain a verified incumbent; add optional cutoff rows only if affine."""
        self.incumbent_values = tuple(values) if use_start else ()
        if use_cutoff and self._cutoff_objective_expr is not None:
            expr = self._cutoff_objective_expr
            cutoff = objective + tolerance * max(1., abs(objective))
            if self._objective_cutoff is None:
                self.model._lshaped_incumbent_cutoff = pyo.Constraint(expr=expr <= cutoff)
                self._objective_cutoff = self.model._lshaped_incumbent_cutoff
            else:
                if self.persistent:
                    self.solver.remove_constraint(self._objective_cutoff)
                self._objective_cutoff.set_value(expr <= cutoff)
            if self.persistent:
                self.solver.add_constraint(self._objective_cutoff)

    def effective_solver_options(self):
        options = dict(self.solver_options)
        options.update(sputils.fold_solver_options_layers(self.solver_options_layers,
                                                         self.iteration))
        options.update(self.current_solver_options)
        return options

    def solve(self, *, solver_options=None, **kwargs):
        """Solve with common option/log services; explicit overrides last.

        ``solver_options`` permits auxiliary solves (the stabilization reference)
        to override configured controls without changing the ordinary layers.
        """
        log_path = stream_path = None
        if self.solver_log_dir is not None:
            log_path = os.path.join(self.solver_log_dir,
                                   f'lshaped_master_{self._solve_index}.log')
            stream_path = sputils.set_solver_log_file(self.solver, self.solver_name,
                                                     log_path, kwargs)
        self._solve_index += 1
        options = self.effective_solver_options()
        options.update(solver_options or {})
        self.solver.options.update(sputils.translate_solver_options(options, self.solver_name))
        if self.tee:
            kwargs.setdefault('tee', True)
        capable = getattr(self.solver, "warm_start_capable", lambda: False)
        if (self.incumbent_values and self.has_integers and not self.evaluating_policy
                and not getattr(self, "lp_phase", False) and capable()):
            for variable, value in self.incumbent_values:
                variable.set_value(value, skip_validation=True)
            kwargs["warmstart"] = True
        with sputils.solver_log_python_logging(log_path), sputils.solver_log_stream(stream_path, kwargs):
            if self.persistent:
                result = self.solver.solve(**kwargs)
            else:
                result = self.solver.solve(self.model, **kwargs)
        self.last_result = result
        return result

    def outer_bound(self, result=None):
        """Read the solver's internal minimization bound, never its incumbent.

        This does not certify candidate feasibility or completion of Benders
        separation. The driver still owns termination and candidate acceptance.
        Missing or unusable bounds return None; NaN is an invalid certificate.
        """
        result = self.last_result if result is None else result
        if sputils.no_outer_bound_results(result) or len(result.problem) == 0:
            return None
        try:
            bound = float(result.problem.lower_bound)
        except (AttributeError, TypeError, ValueError):
            return None
        if math.isnan(bound):
            raise RuntimeError("Master solver returned a NaN outer bound")
        return bound

    def register_constraints(self, constraints):
        if self.persistent:
            for constraint in constraints:
                self.solver.add_constraint(constraint)

    def install_cut(self, cut):
        """Install a globally valid numeric row, suppressing duplicate delivery."""
        if cut.cut_id in self.installed_cut_ids:
            return None
        expr = cut_expression(self.descriptor, cut)
        row = self.model._lshaped_received_cuts.add(expr <= 0)
        self.register_constraints([row])
        self.installed_cut_ids.add(cut.cut_id)
        self._installed_cut_rows[cut.cut_id] = row
        return row

    def retire_cut(self, cut_id):
        """Remove the native row and release its Pyomo expression completely."""
        row = self._installed_cut_rows[cut_id]
        if self.persistent:
            self.solver.remove_constraint(row)
        del self.model._lshaped_received_cuts[row.index()]
        del self._installed_cut_rows[cut_id]
        self.installed_cut_ids.remove(cut_id)


def _del_con(c):
    parent = c.parent_component()
    if parent.is_indexed():
        parent.__delitem__(c.index())
    else:
        assert parent is c
        c.parent_block().del_component(c)

def _del_var(v):
    parent = v.parent_component()
    if parent.is_indexed():
        parent.__delitem__(v.index())
    else:
        assert parent is v
        block = v.parent_block()
        block.del_component(v)

def _get_nonant_ids(instance):
    assert len(instance._mpisppy_node_list) == 1
    # set comprehension
    nonant_list = instance._mpisppy_node_list[0].nonant_vardata_list
    return nonant_list, { id(var) for var in nonant_list }

def _get_nonant_ids_EF(instance):
    assert len(instance._nlens) == 1

    ndn, nlen = list(instance._nlens.items())[0]

    ## this is for the cut variables, so we just need (and want)
    ## exactly one set of them
    nonant_list = [instance.ref_vars[ndn,i] for i in range(nlen)]

    ## this is for adjusting the objective, so needs all the nonants
    ## in the EF
    snames = instance._ef_scenario_names

    nonant_ids = set()
    for s in snames:
        nonant_ids.update( id(v) for v in \
                getattr(instance, s)._mpisppy_node_list[0].nonant_vardata_list
                )
    return nonant_list, nonant_ids

def _first_stage_only(constr_data, nonant_ids):
    """ iterates through the constraint in a scenario and returns if it only
        has first stage variables
    """
    for var in identify_variables(constr_data.body):
        if id(var) not in nonant_ids:
            return False
    return True
