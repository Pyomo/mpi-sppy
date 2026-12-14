###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Cut generators used by the mpi-sppy L-shaped method."""

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pyomo.environ as pe
from pyomo.common.numeric_types import native_numeric_types
from pyomo.core import Constraint, Var
from pyomo.core.base.componentuid import ComponentUID
from pyomo.core.expr.numeric_expr import LinearExpression, MonomialTermExpression
from pyomo.solvers.plugins.solvers.persistent_solver import PersistentSolver

from mpisppy import MPI
from mpisppy.spopt import set_instance_retry
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus, ScenarioEvaluation
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.sputils import (
    find_active_objective,
    no_outer_bound_results,
    not_good_enough_results,
    translate_solver_options,
)

logger = logging.getLogger(__name__)


@dataclass
class _StandardL1SubproblemData:
    subproblem: object
    complicating_vars_map: object
    solver: object
    solver_name: str
    solver_options: dict
    global_index: int
    scenario_name: str = ""
    cut_sequence: int = 0
    l1_subproblem: object = None
    l1_complicating_vars_map: object = None
    l1_solver: object = None
    recourse_objective: object = None
    l1_first_solve: bool = True


def lshaped_auxiliary_components(model):
    """Internal variable components to exclude from application solutions."""
    return tuple(component for name in (
        "_mpisppy_lshaped_fix_rhs", "_mpisppy_l1_z", "_mpisppy_l1_corrections")
        if (component := getattr(model, name, None)) is not None)


def recourse_primal_variables(model):
    """Scenario variables, excluding internal fixing and elastic columns."""
    internal = {id(component) for component in lshaped_auxiliary_components(model)}
    return (v for v in model.component_data_objects(Var, descend_into=True)
            if id(v.parent_component()) not in internal)


solver_dual_sign_convention = dict()
solver_dual_sign_convention['ipopt'] = -1
solver_dual_sign_convention['gurobi'] = -1
solver_dual_sign_convention['gurobi_direct'] = -1
solver_dual_sign_convention['gurobi_persistent'] = -1
solver_dual_sign_convention['cplex'] = -1
solver_dual_sign_convention['cplex_direct'] = -1
solver_dual_sign_convention['cplexdirect'] = -1
solver_dual_sign_convention['cplex_persistent'] = -1
solver_dual_sign_convention['glpk'] = -1
solver_dual_sign_convention['cbc'] = -1
solver_dual_sign_convention['highs'] = -1
solver_dual_sign_convention['appsi_highs'] = -1
solver_dual_sign_convention['xpress_direct'] = -1
solver_dual_sign_convention['xpress_persistent'] = -1

class StandardL1CutGenerator:
    """Dual-based Benders cuts with L1-normalized feasibility cuts.

    This is the default cut generator for the L-shaped method. It assumes that
    each subproblem is continuous and that the user has ensured the
    mathematical assumptions needed for valid dual-based cuts. For a fixed
    incumbent first-stage solution ``xbar``, it first solves the ordinary
    scenario recourse problem. In compact linear notation this is

    ``Q_s(xbar) = min_y { q_s^T y : W_s y >= h_s - T_s xbar }``.

    The implementation obtains the same dual information by keeping scenario
    copies of the complicating variables and using persistent fixing rows
    with fixed RHS variables:

    ``min_{x_s,y} q_s^T y``
    ``s.t. W_s y + T_s x_s >= h_s``
    ``     x_s = xbar``.

    When this problem is solved to optimality, the dual multipliers on the
    fixing constraints define an optimality cut. After applying the
    dual sign multiplier used by this implementation, the generated cut has
    the form

    ``Q_s(xbar) - pi_s^T (x - xbar) <= eta_s``.

    If the ordinary recourse problem is infeasible, the generator lazily elasticizes the
    same subproblem and solves an L1 feasibility problem. The original objective is
    deactivated, a nonnegative scalar ``z`` is minimized, and every active
    original row is relaxed so that its violation is bounded by ``z``:

    ``min_{x_s,y,z} z``

    ``s.t. body_i(x_s, y) - ub_i <= z`` for upper-bounded rows,

    ``     lb_i - body_i(x_s, y) <= z`` for lower-bounded rows,

    ``     body_i(x_s, y) - rhs_i <= z`` for equality rows,

    ``     rhs_i - body_i(x_s, y) <= z`` for equality rows,

    ``     z >= 0``,

    ``     x_s = xbar``.

    The dual multipliers on the fixing constraints of this L1 problem define
    the feasibility cut

    ``z_s(xbar) - rho_s^T (x - xbar) <= 0``.

    This class does not add an objective-vs-eta row to the L1 feasibility model.
    With ``complete_recourse=True``, infeasible or infeasible/unbounded recourse
    instead raises before lazy feasibility setup. This assertion applies to
    every evaluation, including points used only for incumbent generation.

    Original recourse variable bounds remain native and hard in both modes;
    their domain must be nonempty. Only original rows are elasticized. Native
    bound multipliers participate in the certificate, but not its L1 budget.
    After lazy setup, z stays nonnegative and upper-unbounded in BOTH modes.
    Optimality bounds every correction to zero; feasibility releases their
    bounds. See _build_l1_model for the dual reason this representation matters.
    """

    _infeasible_tc = {
        pe.TerminationCondition.infeasible,
        pe.TerminationCondition.infeasibleOrUnbounded,
    }

    def __init__(self, complete_recourse=False):
        if not isinstance(complete_recourse, bool):
            raise ValueError('complete_recourse must be boolean')
        self.complete_recourse = complete_recourse
        self.root_vars = None
        self.root_etas = None
        self._root_eta_index = None
        self.tol = None
        self.comm = None
        self.ls = None
        self.cuts = pe.ConstraintList()
        self.subproblem_data = []
        self.solve_owner = None

    def set_input(self, root_vars, tol=1e-6, comm=None, variable_ids=None):
        """Store root variables, cut tolerance, and MPI communicator.

        Args:
            root_vars (iterable): Root/master variables used in Benders cuts.
            tol (float): Violation tolerance for deciding whether to add a cut.
            comm (MPI communicator, optional): Communicator used to reduce cuts
                across ranks. Defaults to ``MPI.COMM_WORLD``.
        """
        self.root_vars = list(root_vars)
        self.variable_ids = tuple(variable_ids if variable_ids is not None
                                  else (f"ROOT:{i}" for i in range(len(self.root_vars))))
        if (len(self.variable_ids) != len(self.root_vars)
                or len(set(self.variable_ids)) != len(self.variable_ids)):
            raise ValueError("Expected one unique stable ID per first-stage variable")
        self._variable_index = {name: i for i, name in enumerate(self.variable_ids)}
        self.tol = tol
        self.comm = comm if comm is not None else MPI.COMM_WORLD

    def set_ls(self, ls):
        """Attach the owning L-shaped object and install the cut container.

        Args:
            ls (LShapedMethod): Owning L-shaped method instance. The root model
                on this object receives the generated cut ``ConstraintList``.
        """
        self.ls = ls
        if not hasattr(ls.root, "_standard_l1_cuts"):
            ls.root.add_component("_standard_l1_cuts", self.cuts)
        self.set_scenarios(ls.root.eta.keys())
        self.root_etas = list(ls.root.eta.values())

    def set_scenarios(self, scenario_names):
        """Register scenario IDs for numeric-only use without a master model.

        Call after ``set_input`` and before ``add_subproblem``. The local
        variable handles in ``root_vars`` identify coordinates only; numeric
        evaluation does not read or change their values.
        """
        names = tuple(scenario_names)
        if len(set(names)) != len(names):
            raise ValueError("Scenario IDs must be unique")
        self._root_eta_index = {s: i for i, s in enumerate(names)}
        self.root_etas = [None] * len(names)

    def global_num_subproblems(self):
        """Return the global number of scenario subproblems.

        Returns:
            int: Number of scenario eta variables, equivalently the number of
            global scenario subproblems represented by the root problem.
        """
        return len(self.root_etas)

    def add_subproblem(self, subproblem_fn, subproblem_fn_kwargs, root_eta,
                       subproblem_solver="xpress_persistent",
                       relax_subproblem_cons=False,
                       subproblem_solver_options=None, initialized_constraints=None):
        """Create and register the local scenario subproblem handled here.

        Args:
            subproblem_fn (callable): Function that returns a scenario model and
                a map from root variables to scenario copies.
            subproblem_fn_kwargs (dict): Keyword arguments for
                ``subproblem_fn``. Must include ``scenario_name``.
            root_eta (VarData): Root eta variable for this scenario. This
                argument is accepted for API compatibility; eta lookup is based
                on the scenario name.
            subproblem_solver (str or Solver): Solver name or solver object used
                for the recourse problem.
            relax_subproblem_cons (bool): Accepted for API compatibility with
                the default cut generator. It is not used by this generator.
            subproblem_solver_options (dict, optional): Solver options applied
                to the recourse and L1 feasibility solvers.

        Raises:
            ValueError: If the scenario subproblem is not continuous.
            RuntimeError: If a solver object name cannot be determined.
        """
        scenario_name = subproblem_fn_kwargs["scenario_name"]
        if scenario_name not in self._root_eta_index:
            return

        subproblem, complicating_vars_map = subproblem_fn(**subproblem_fn_kwargs)
        self._validate_continuous_subproblem(subproblem)
        subproblem._lshaped_elasticized = False
        if not hasattr(subproblem, "dual"):
            subproblem.dual = pe.Suffix(direction=pe.Suffix.IMPORT)

        self._initialize_fixing_constraints(subproblem, complicating_vars_map)
        solver, solver_name = self._make_solver(subproblem_solver, subproblem_solver_options)
        if isinstance(solver, PersistentSolver):
            if (initialized_constraints is None
                    or getattr(subproblem, '_lshaped_master_owned_constraints', ())):
                # Rebuild once when the split removes master-owned rows. Native
                # row deletion can be expensive and disturb solver state; load
                # the final recourse model, including its fixing rows, instead.
                set_instance_retry(subproblem, solver, scenario_name)
            else:
                # The full-scenario startup LP already owns this solver instance.
                # Splitting changes objective, variable bounds/domains, and
                # fixing/bound rows. With no rows removed, update in place.
                previous = {id(row) for row in initialized_constraints}
                for variable in subproblem.component_data_objects(Var):
                    if variable.parent_component() is subproblem._mpisppy_lshaped_fix_rhs:
                        solver.add_var(variable)
                    else:
                        solver.update_var(variable)
                for row in subproblem.component_data_objects(pe.Constraint, active=True):
                    if id(row) not in previous:
                        solver.add_constraint(row)
                solver.set_objective(find_active_objective(subproblem))

        self.subproblem_data.append(
            _StandardL1SubproblemData(
                subproblem=subproblem,
                complicating_vars_map=complicating_vars_map,
                solver=solver,
                solver_name=solver_name,
                solver_options=dict(subproblem_solver_options or {}),
                global_index=self._root_eta_index[scenario_name],
                scenario_name=scenario_name,
            )
        )

    def generate_cut(self):
        """Solve local subproblems, reduce coefficients, and add violated cuts.

        Returns:
            list: Pyomo cut constraints added on this call.
        """
        nsubs = self.global_num_subproblems()
        nroot = len(self.root_vars)
        constants = np.zeros(nsubs, dtype="d")
        coefficients = np.zeros(nsubs * nroot, dtype="d")
        needs_cut = np.zeros(nsubs, dtype="d")
        infeasible = np.zeros(nsubs, dtype="d")

        for local_ndx, subproblem_data in enumerate(self.subproblem_data):
            global_ndx = subproblem_data.global_index
            root_eta = self.root_etas[global_ndx]
            result = self.evaluate_scenario(
                local_ndx, getattr(self.ls, "iter", 0), [v.value for v in self.root_vars])
            if result.cut is None:
                raise RuntimeError(f"Cannot generate a cut: {result.termination_condition}")
            cut = result.cut
            constants[global_ndx] = cut.constant
            point = dict(zip(self.variable_ids, (v.value for v in self.root_vars)))
            needs_cut[global_ndx] = float(cut.violation(
                point, {subproblem_data.scenario_name: pe.value(root_eta)}) > self.tol)
            infeasible[global_ndx] = float(result.status == EvaluationStatus.INFEASIBLE)
            offset = global_ndx * nroot
            for variable_id, coeff in zip(cut.variable_ids, cut.coefficients):
                coefficients[offset + self._variable_index[variable_id]] = coeff

        global_constants = np.zeros(nsubs, dtype="d")
        global_coefficients = np.zeros(nsubs * nroot, dtype="d")
        global_needs_cut = np.zeros(nsubs, dtype="d")
        global_infeasible = np.zeros(nsubs, dtype="d")
        self.comm.Allreduce([constants, MPI.DOUBLE], [global_constants, MPI.DOUBLE])
        self.comm.Allreduce([coefficients, MPI.DOUBLE], [global_coefficients, MPI.DOUBLE])
        self.comm.Allreduce([needs_cut, MPI.DOUBLE], [global_needs_cut, MPI.DOUBLE])
        self.comm.Allreduce([infeasible, MPI.DOUBLE], [global_infeasible, MPI.DOUBLE])

        cuts_added = []
        for global_ndx in range(nsubs):
            if global_needs_cut[global_ndx] <= 0.5:
                continue
            offset = global_ndx * nroot
            cut_lhs = global_constants[global_ndx]
            for i, root_var in enumerate(self.root_vars):
                coef = global_coefficients[offset + i]
                if coef != 0:
                    cut_lhs += coef * root_var
            if global_infeasible[global_ndx] > 0.5:
                new_cut = self.cuts.add(cut_lhs <= 0)
            else:
                new_cut = self.cuts.add(cut_lhs <= self.root_etas[global_ndx])
            cuts_added.append(new_cut)
        return cuts_added

    def _check_feasibility_allowed(self, local_ndx, termination, candidate_id=None):
        if self.complete_recourse:
            scenario = self.subproblem_data[local_ndx].scenario_name
            candidate = '' if candidate_id is None else f' at candidate {candidate_id}'
            raise RuntimeError(
                f'complete_recourse=True: recourse for scenario {scenario!r}{candidate} '
                f'returned {termination}; feasibility cut generation is disabled')

    def _solve_recourse(self, local_ndx, values=None, generate_cut=True, candidate_id=None):
        """One recourse solver call; deliberately do not start feasibility work."""
        data = self.subproblem_data[local_ndx]
        if data.solver_name not in solver_dual_sign_convention:
            raise NotImplementedError(f"No dual sign convention is registered for solver {data.solver_name}")
        fix_cons = self._set_fixing_values(data.subproblem, data.complicating_vars_map, values)
        res = self._solve_model(data.subproblem, data.solver, data.solver_name,
                                fix_cons.values() if generate_cut else ())
        tc = res.solver.termination_condition if res is not None else None
        if res is not None and pe.check_optimal_termination(res):
            obj = pe.value(find_active_objective(data.subproblem).expr)
            if not math.isfinite(obj):
                raise RuntimeError("Nonfinite recourse objective")
            return {
                "status": "optimal", "termination_condition": str(tc),
                "constant": obj,
                "coefficients": self._fixing_dual_coefficients(
                    data.subproblem, fix_cons, solver_dual_sign_convention[data.solver_name]) if generate_cut else (),
                "infeasible": False,
            }
        if tc in self._infeasible_tc:
            # Also fail on ambiguous infeasible/unbounded status: the user's
            # assertion forbids starting an elastic solve to disambiguate it.
            self._check_feasibility_allowed(local_ndx, str(tc), candidate_id)
            return {"status": "needs_feasibility", "termination_condition": str(tc)}
        if tc == pe.TerminationCondition.unbounded:
            return {"status": "unbounded", "termination_condition": str(tc)}
        # A nonoptimal solve cannot certify an optimality cut, even if the
        # shared validator permits loading its feasible primal.
        return {"status": "interrupted", "termination_condition": str(tc)}

    def _numeric_evaluation(self, local_ndx, candidate_id, values, result,
                            save_solution=False, anchor_version=None, generate_cut=True):
        data = self.subproblem_data[local_ndx]
        scenario = data.scenario_name
        status = EvaluationStatus(result["status"])
        cut = None
        solution = ()
        if status in (EvaluationStatus.OPTIMAL, EvaluationStatus.INFEASIBLE) and generate_cut:
            data.cut_sequence += 1
            pi = tuple(float(c) for c in result["coefficients"])
            support = tuple(i for i, c in enumerate(pi) if c != 0)
            cut = CutRecord(
                cut_id=f"{scenario}:{data.cut_sequence}", scenario_id=scenario,
                candidate_id=candidate_id,
                constant=float(result["constant"] + sum(c*x for c, x in zip(pi, values))),
                variable_ids=tuple(self.variable_ids[i] for i in support),
                coefficients=tuple(-pi[i] for i in support),
                eta_coefficients=((scenario, -1.0),) if status == EvaluationStatus.OPTIMAL else (),
                generating_point=tuple(values[i] for i in support), anchor_version=anchor_version,
            )
        if save_solution and status == EvaluationStatus.OPTIMAL:
            solution = tuple((str(ComponentUID(v)), float(v.value))
                for v in recourse_primal_variables(data.subproblem)
                if v.value is not None)
        return ScenarioEvaluation(
            scenario, candidate_id, status, result["termination_condition"], cut,
            float(result["constant"]) if status == EvaluationStatus.OPTIMAL else None,
            solution,
        )

    def evaluate_recourse(self, local_ndx, candidate_id, values, *, save_solution=False,
                          anchor_version=None, generate_cut=True):
        """Evaluate one numeric point, without MPI or master modification.

        ``values`` follows ``variable_ids``. A NEEDS_FEASIBILITY result is a
        scheduling boundary: callers can service a newer candidate before
        explicitly calling :meth:`evaluate_feasibility`.
        """
        values = self._validate_point(values)
        result = self._solve_recourse(local_ndx, values, generate_cut=generate_cut,
                                      candidate_id=candidate_id)
        return self._numeric_evaluation(local_ndx, candidate_id, values, result,
                                        save_solution, anchor_version, generate_cut=generate_cut)

    def evaluate_feasibility(self, local_ndx, candidate_id, values, *,
                             recourse_termination="infeasible", anchor_version=None):
        """Temporarily switch the shared model to feasibility and solve it."""
        self._check_feasibility_allowed(local_ndx, recourse_termination, candidate_id)
        values = self._validate_point(values)
        result = self._solve_l1_feasibility(
            local_ndx, self.subproblem_data[local_ndx].solver_name, values)
        if result.get("status") == "interrupted":
            return self._numeric_evaluation(local_ndx, candidate_id, values, result,
                                            anchor_version=anchor_version)
        # Any positive elastic optimum certifies infeasibility. Cut delivery
        # applies its own tolerance; it must not determine certificate validity.
        if result["constant"] <= 0:
            raise RuntimeError(
                f"Recourse returned {recourse_termination}, but feasibility solve found no "
                "violation; recourse may be unbounded or numerically inconsistent")
        result.update(status="infeasible", termination_condition=recourse_termination)
        return self._numeric_evaluation(local_ndx, candidate_id, values, result,
                                        anchor_version=anchor_version)

    def evaluate_scenario(self, local_ndx, candidate_id, values, *,
                          generate_feasibility_cut=True, **kwargs):
        """Evaluate recourse, optionally separating infeasibility.

        Retain-only incumbent work extracts optimality duals but need not solve
        an L1 model for definitive infeasibility. Ambiguous infeasible/unbounded
        statuses still require the existing disambiguation solve.
        """
        namespace = (self.solve_owner._evaluation_context.local_namespace
                     if self.solve_owner is not None else 'local')
        with evaluation_scope(self.solve_owner, 'external', candidate_id,
                              namespace=namespace, reuse=True):
            return self._evaluate_scenario(local_ndx, candidate_id, values,
                generate_feasibility_cut=generate_feasibility_cut, **kwargs)

    def _evaluate_scenario(self, local_ndx, candidate_id, values, *,
                           generate_feasibility_cut=True, **kwargs):
        result = self.evaluate_recourse(local_ndx, candidate_id, values, **kwargs)
        if result.status == EvaluationStatus.NEEDS_FEASIBILITY:
            feasibility_cut = kwargs.get("generate_cut", True) and generate_feasibility_cut
            if not feasibility_cut and result.termination_condition == "infeasible":
                return ScenarioEvaluation(result.scenario_id, candidate_id, EvaluationStatus.INFEASIBLE,
                                          result.termination_condition)
            result = self.evaluate_feasibility(
                local_ndx, candidate_id, values,
                recourse_termination=result.termination_condition,
                anchor_version=kwargs.get("anchor_version"))
            if not feasibility_cut:
                return ScenarioEvaluation(result.scenario_id, candidate_id, result.status,
                                          result.termination_condition, objective=result.objective)
        return result

    def _validate_point(self, values):
        values = tuple(float(v) for v in values)
        if len(values) != len(self.root_vars) or not all(math.isfinite(v) for v in values):
            raise ValueError("Expected one finite value per first-stage variable")
        return values

    def _solve_l1_feasibility(self, local_ndx, solver_name, values=None):
        """Solve one scenario in feasibility mode, then restore ordinary recourse.

        Args:
            local_ndx (int): Local subproblem index in this rank's registered
                subproblem lists.
            solver_name (str): Solver interface name used for the L1 model.

        Returns:
            dict: Feasibility cut data with ``constant``, ``coefficients``,
            and ``infeasible`` entries, or an interrupted status
            with no cut data when a resource/iteration limit stops the solve.

        Raises:
            RuntimeError: If the L1 feasibility problem fails unexpectedly.
            NotImplementedError: If the solver dual sign convention is unknown.
        """
        subproblem, cmap, solver = self._get_l1_feasibility_problem(
            local_ndx, solver_name)
        data = self.subproblem_data[local_ndx]
        objective = data.recourse_objective
        z = subproblem._mpisppy_l1_z
        metadata = getattr(subproblem, '_mpisppy_data', None)
        try:
            self._set_l1_correction_bounds(subproblem, solver, feasibility=True)
            objective.deactivate()
            subproblem._mpisppy_l1_obj.activate()
            subproblem._lshaped_feasibility_model = True
            if isinstance(solver, PersistentSolver):
                solver.set_objective(subproblem._mpisppy_l1_obj)
            fix_cons = self._set_fixing_values(subproblem, cmap, values)
            with self._first_feasibility_basis(data, solver_name):
                res = self._solve_model(subproblem, solver, solver_name, fix_cons.values())
            tc = res.solver.termination_condition if res is not None else None
            if res is None or not pe.check_optimal_termination(res):
                if no_outer_bound_results(res):
                    raise RuntimeError(f"L1 feasibility subproblem did not solve to optimality: {tc}")
                return {"status": "interrupted", "termination_condition": str(tc)}
            zval = pe.value(z)
            if not math.isfinite(zval):
                raise RuntimeError("Nonfinite feasibility objective")
            coeffs = self._fixing_dual_coefficients(
                subproblem, fix_cons, solver_dual_sign_convention[solver_name])
            return {"constant": zval, "coefficients": coeffs, "infeasible": True}
        finally:
            subproblem._mpisppy_l1_obj.deactivate()
            objective.activate()
            subproblem._lshaped_feasibility_model = False
            self._set_l1_correction_bounds(subproblem, solver, feasibility=False)
            # The loaded elastic primal and objective bounds are not recourse
            # certificates. Numeric cuts have already copied the needed duals.
            subproblem.dual.clear()
            if metadata is not None:
                metadata.lshaped_phase = 'recourse'
                metadata.solution_available = False
                metadata.inner_bound = metadata.outer_bound = None
            if isinstance(solver, PersistentSolver):
                solver.set_objective(objective)

    @contextmanager
    def _first_feasibility_basis(self, data, solver_name):
        """Discard the pre-elasticization basis once, without rebuilding models.

        Xpress UC comparisons showed much weaker bound progress when retaining
        this basis, even with zero artificial linking duals. The original dual
        problem still has multiple optima. This is an empirical convergence
        safeguard, not a dual-validity requirement or a numerical-error retry.
        Gurobi resets solution state directly; CPLEX/Xpress suppress advanced
        starts for this logical solve only when no explicit basis option is set.
        """
        first_solve = data.l1_first_solve
        data.l1_first_solve = False
        solver = data.solver
        if not first_solve or not isinstance(solver, PersistentSolver):
            yield
            return
        if solver_name == 'gurobi_persistent':
            # Default reset() preserves hints, priorities, etc.; no clearall.
            solver.reset()
            yield
            return
        if solver_name == 'xpress_persistent':
            key = 'keepbasis'
            old_native = solver._solver_model.controls.keepbasis
            def restore_native():
                solver._solver_model.controls.keepbasis = old_native
        elif solver_name == 'cplex_persistent':
            key = 'advance'
            parameter = solver._solver_model.parameters.advance
            old_native = parameter.get()
            def restore_native():
                parameter.set(old_native)
        else:
            yield
            return
        configured = dict(solver.options)
        if self.solve_owner is not None:
            configured.update(self.solve_owner.options.get('sp_solver_options') or {})
            configured.update(self.solve_owner._effective_solver_options(
                self.solve_owner._lshaped_iteration))
        if any(option.lower() == key for option in configured):
            yield
            return
        model = data.subproblem
        old_override = getattr(model, '_lshaped_feasibility_solver_options', None)
        try:
            solver.options[key] = 0
            # SPOpt merges configured options again; apply the override last.
            model._lshaped_feasibility_solver_options = {key: 0}
            yield
        finally:
            model._lshaped_feasibility_solver_options = old_override
            solver.options.pop(key, None)
            restore_native()

    def _get_l1_feasibility_problem(self, local_ndx, solver_name):
        """Lazily convert the existing model/solver; never clone or re-register."""
        data = self.subproblem_data[local_ndx]
        if data.l1_subproblem is None:
            model = data.subproblem
            data.recourse_objective = find_active_objective(model)
            self._build_l1_model(model, data.solver)
            model._lshaped_elasticized = True
            # Retain these private aliases for callers inspecting lazy setup.
            data.l1_subproblem = model
            data.l1_complicating_vars_map = data.complicating_vars_map
            data.l1_solver = data.solver
        return data.l1_subproblem, data.l1_complicating_vars_map, data.l1_solver

    def _build_l1_model(self, subproblem, solver=None):
        """Install sparse row corrections, initially forced to zero.

        Preserve original rows and native recourse bounds. The cuts support
        the ORIGINAL recourse epigraph projected onto first-stage x; artificial
        linking rows must carry no independent dual weight in optimality mode.

        Every link is +/- e_i - z <= 0, with multiplier lambda_j >= 0.
        With z >= 0, NO upper bound, and zero objective coefficient, dual
        feasibility requires -sum(lambda_j) >= 0: every lambda_j is zero.
        Native bounds e_i in [0, 0] then recover ordinary primal recourse;
        their bound multipliers absorb correction-column stationarity, leaving
        the original recourse dual problem. A degenerate LP may still select
        a different optimal dual, but not nonzero artificial linking duals.

        Do NOT instead set z's upper bound to zero: its upper-bound multiplier
        can offset nonzero linking multipliers, introducing redundant dual
        freedom despite equivalent primal recourse. Nor move native recourse
        bounds into rows: that representation also changed supporting cuts
        and severely hurt convergence in UC experiments. Primal equivalence
        alone is insufficient for maintaining optimality-cut performance.

        Feasibility releases the e_i bounds and minimizes z. Its unit objective
        coefficient gives sum(lambda_j) <= 1, the row-only L1 normalization.
        Both modes retain all links and the same unbounded-above z. Only the
        correction bounds and objective switch; fixed-RHS rows stay hard.
        """
        fixing = getattr(subproblem, '_mpisppy_lshaped_fix_cons', None)
        original_cons = [c for c in subproblem.component_data_objects(
            Constraint, active=True, descend_into=True)
            if c.parent_component() is not fixing]
        subproblem._mpisppy_l1_z = pe.Var(bounds=(0, None), initialize=0)
        subproblem._mpisppy_l1_obj = pe.Objective(expr=subproblem._mpisppy_l1_z)
        subproblem._mpisppy_l1_obj.deactivate()
        subproblem._mpisppy_l1_corrections = pe.Var(pe.Any, domain=pe.Reals, dense=False)
        subproblem._mpisppy_l1_cons = pe.Constraint(pe.Any)
        subproblem._lshaped_row_corrections = pe.ComponentMap()
        correction_bounds = []
        z = subproblem._mpisppy_l1_z
        persistent = isinstance(solver, PersistentSolver)
        if persistent:
            solver.add_var(z)
        column_api = (persistent and
                      type(solver)._add_column is not PersistentSolver._add_column)
        replacement_rows = []
        for c in original_cons:
            lb, body, ub = c.to_bounded_expression()
            if lb is None and ub is None:
                continue
            e = subproblem._mpisppy_l1_corrections[c.name]
            e.set_value(0)
            subproblem._lshaped_row_corrections[c] = e
            coefficient = -1 if lb is None else 1
            feasibility_lower = 0 if lb is None or ub is None else None
            correction_bounds.append((e, feasibility_lower))
            # Equal native bounds, not Pyomo fix(): automatic persistent
            # solvers must retain columns instead of substituting them into
            # every affected expression whenever modes change.
            e.setlb(0)
            e.setub(0)
            # Native column insertion supports linear rows. Common linear
            # expression types avoid traversing large row expressions here;
            # unusual/nonlinear expressions use the row-replacement fallback.
            registered = persistent and c in solver._pyomo_con_to_solver_con_map
            linear = column_api and registered and (
                body.__class__ in native_numeric_types
                or isinstance(body, (LinearExpression, MonomialTermExpression))
                or not body.is_expression_type()
                or body.polynomial_degree() in (0, 1))
            if linear:
                solver.add_column(subproblem, e, 0, [c], [coefficient])
            else:
                if persistent:
                    solver.add_var(e)
                    if registered:
                        solver.remove_constraint(c)
                c.set_value((lb, body + coefficient*e, ub))
                if persistent:
                    replacement_rows.append(c)

        # Keep the native matrix in column-update mode until every correction
        # has been inserted. Alternating add_column/add_constraint is costly
        # for Xpress on large scenario matrices.
        links = subproblem._mpisppy_l1_cons
        for e, feasibility_lower in correction_bounds:
            name = e.index()
            links[name, 'upper'] = e <= z
            if feasibility_lower is None:
                links[name, 'lower'] = -e <= z
        if persistent:
            for row in replacement_rows:
                solver.add_constraint(row)
            for row in links.values():
                solver.add_constraint(row)
        # Cache once; mode switches touch only correction columns, without
        # traversing application variables or evaluating their expressions.
        subproblem._lshaped_correction_bounds = tuple(correction_bounds)

    @staticmethod
    def _set_l1_correction_bounds(subproblem, solver, *, feasibility):
        """Switch correction bounds while keeping rows and z bounds unchanged."""
        corrections = subproblem._lshaped_correction_bounds
        persistent = isinstance(solver, PersistentSolver)
        xpress = persistent and solver.name == 'xpress_persistent'
        native_vars, bound_types, native_bounds = [], [], []
        for var, feasibility_lower in corrections:
            var.setlb(feasibility_lower if feasibility else 0)
            var.setub(None if feasibility else 0)
            if xpress:
                native = solver._pyomo_var_to_solver_var_map[var]
                native_vars.extend((native, native))
                bound_types.extend(('L', 'U'))
                native_bounds.extend(solver._xpress_lb_ub_from_var(var))
            elif persistent:
                solver.update_var(var)
        if xpress and native_vars:
            # Use Pyomo's version-compatible Xpress adapter. Bounds only:
            # update_var would also change types and make O(n) native calls.
            solver._chgBounds(solver._solver_model, native_vars, bound_types, native_bounds)
        # Automatic-persistent/file interfaces synchronize the modified Pyomo
        # bounds on their next solve, as for objective/row changes.

    def _initialize_fixing_constraints(self, subproblem, complicating_vars_map):
        """Register unfixed RHS columns once, so legacy writers retain them.

        Subsequent evaluations change only these columns' fixed bounds. The
        equality matrix and its dual interpretation stay unchanged. In
        particular, do not fix RHS variables before set_instance/add_var.
        """
        indices = tuple(i for i, root in enumerate(self.root_vars)
                        if root in complicating_vars_map)
        subproblem._mpisppy_lshaped_fix_rhs = pe.Var(indices, domain=pe.Reals)
        rhs = subproblem._mpisppy_lshaped_fix_rhs
        subproblem._mpisppy_lshaped_fix_cons = pe.Constraint(
            indices, rule=lambda m, i: complicating_vars_map[self.root_vars[i]] == rhs[i])

    def _set_fixing_values(self, subproblem, complicating_vars_map, values=None):
        """Set values on reusable RHS variables; no rows are added per solve."""
        if not hasattr(subproblem, "_mpisppy_lshaped_fix_rhs"):
            # Support direct nonpersistent oracle users as well as registration.
            self._initialize_fixing_constraints(subproblem, complicating_vars_map)
        if values is None:
            values = [v.value for v in self.root_vars]
        fix_cons = pe.ComponentMap()
        for i, rhs in subproblem._mpisppy_lshaped_fix_rhs.items():
            root_var = self.root_vars[i]
            complicating_vars_map[root_var].set_value(values[i], skip_validation=True)
            rhs.fix(values[i])
            fix_cons[root_var] = subproblem._mpisppy_lshaped_fix_cons[i]
        return fix_cons

    def _fixing_dual_coefficients(self, subproblem, fix_cons, sign):
        """Read fixing-constraint duals as root-variable cut coefficients.

        Args:
            subproblem (ConcreteModel): Solved scenario or L1 feasibility model
                with imported duals.
            fix_cons (ComponentMap): Map from root variables to fixing
                constraints.
            sign (int): Solver-specific multiplier applied to Pyomo dual values.

        Returns:
            numpy.ndarray: Coefficients ordered to match ``self.root_vars``.
        """
        coeffs = np.zeros(len(self.root_vars), dtype="d")
        for i, root_var in enumerate(self.root_vars):
            if root_var in fix_cons:
                try:
                    coeffs[i] = sign * pe.value(subproblem.dual[fix_cons[root_var]])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(f"Missing or invalid fixing dual for {root_var.name}") from exc
                if not math.isfinite(coeffs[i]):
                    raise RuntimeError(f"Nonfinite fixing dual for {root_var.name}")
        return coeffs

    def _solve_model(self, model, solver, solver_name, fixing_constraints):
        """Load a usable primal and, for an optimal solve, the required duals.

        Args:
            model (ConcreteModel): Pyomo model to solve for non-persistent
                solvers.
            solver (Solver): Pyomo solver object.
            solver_name (str): Solver interface name, including the legacy
                CPLEX selective-dual compatibility path.
            fixing_constraints (iterable): Only these rows need imported duals.

        Returns:
            SolverResults: Pyomo solver results object.
        """
        # A solver that omits a dual must not silently reuse a previous solve's
        # value. Missing certificates are errors when coefficients are read.
        model.dual.clear()
        persistent = isinstance(solver, PersistentSolver)
        if persistent:
            for rhs in model._mpisppy_lshaped_fix_rhs.values():
                solver.update_var(rhs)
        if self.solve_owner is not None:
            phase = ('feasibility' if getattr(model, '_lshaped_feasibility_model', False)
                     else 'recourse')
            res = self.solve_owner.solve_scenario_model(model, solver, phase)
        else:
            if persistent:
                res = solver.solve(tee=False, load_solutions=False, save_results=False)
            else:
                res = solver.solve(model, tee=False, load_solutions=False)
            if not not_good_enough_results(res):
                if persistent:
                    solver.load_vars()
                else:
                    model.solutions.load_from(res)
        if res is not None and pe.check_optimal_termination(res):
            if not_good_enough_results(res):
                raise RuntimeError('Optimal recourse solve did not supply a fresh primal solution')
            if persistent:
                self._load_fixing_duals(model, solver, solver_name, fixing_constraints)
        return res

    @staticmethod
    def _load_fixing_duals(model, solver, solver_name, fixing_constraints):
        rows = list(fixing_constraints)
        if not rows:
            return
        if solver_name == 'cplex_persistent':
            names = [solver._pyomo_con_to_solver_con_map[c] for c in rows]
            model.dual.update(zip(rows, solver._solver_model.solution.get_dual_values(names)))
        else:
            solver.load_duals(cons_to_load=rows)

    def _make_solver(self, subproblem_solver, solver_options):
        """Create or normalize a solver object and apply solver options.

        Args:
            subproblem_solver (str or Solver): Solver interface name or existing
                Pyomo solver object.
            solver_options (dict, optional): Options assigned to the solver
                object's ``options`` mapping.

        Returns:
            tuple: ``(solver, solver_name)``.

        Raises:
            RuntimeError: If ``solver_name`` cannot be inferred.
        """
        if isinstance(subproblem_solver, str):
            solver_name = subproblem_solver
            solver = pe.SolverFactory(subproblem_solver)
        else:
            solver = subproblem_solver
            solver_name = getattr(solver, "name", None)
        if solver_name is None:
            raise RuntimeError("Could not determine subproblem solver name")
        if solver_options:
            for k, v in translate_solver_options(solver_options, solver_name).items():
                solver.options[k] = v
        return solver, solver_name

    def _validate_continuous_subproblem(self, subproblem):
        """Raise if the subproblem has discrete variables or SOS constraints.

        Args:
            subproblem (ConcreteModel): Scenario model to validate.

        Raises:
            ValueError: If the subproblem contains non-continuous variables or
            SOS constraints.
        """
        if any(
            not var.is_continuous()
            for var in subproblem.component_data_objects(
                Var, active=True, descend_into=True
            )
        ):
            raise ValueError("standard_l1 requires continuous subproblem variables")
        if next(
            subproblem.component_data_objects(
                pe.SOSConstraint, active=True, descend_into=True
            ),
            None,
        ) is not None:
            raise ValueError("standard_l1 does not support SOS constraints")
