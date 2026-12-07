###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Legacy L-shaped solver; the current public solve API lives in lshaped.py."""
import itertools
import sys
import time

import numpy as np
import pyomo.environ as pyo
from pyomo.core import Constraint, SOSConstraint
from pyomo.core.expr.numeric_expr import LinearExpression
from pyomo.core.plugins.transform.discrete_vars import RelaxIntegerVars
from pyomo.repn.standard_repn import generate_standard_repn

import mpisppy.spbase as spbase
import mpisppy.utils.sputils as sputils
from mpisppy import MPI
from mpisppy.spopt import set_instance_retry
from mpisppy.utils.lshaped.cuts import StandardL1CutGenerator
from mpisppy.utils.lshaped.master import (
    InferredMasterBuilder,
    MasterBuildContext,
    MasterDescriptor,
    MasterSolverState,
    _del_con,
    _first_stage_only,
    _get_nonant_ids,
    objective_repn,
)
from mpisppy.utils.sputils import find_active_objective


class LShapedMethod(spbase.SPBase):
    """ Base class for the L-shaped method for two-stage stochastic programs.

    Note:
        Maximization is supported. The objective is negated internally so the
        root (master) and subproblems are always solved as minimizations, and
        the reported bound is negated back to the model's natural sense.

    Args:
        options (dict):
            Dictionary of options. Possible (optional) options include

            - root_scenarios (list) - List of scenario names to include as
              part of the root problem (default [])
            - store_subproblems (boolean) - If True, the BendersDecomp object
              will maintain a dictionary containing the subproblems created by
              the BendersCutGenerator.
            - relax_root (boolean) - If True, the LP relaxation of the root
              problem is solved (i.e. integer variables in the root problem
              are relaxed).
            - scenario_creator_kwargs (dict) - Keyword args to pass to the scenario_creator.
            - valid_eta_lb (dict) - Dictionary mapping scenario names to valid
              lower bounds for the eta variables--i.e., a valid lower (outer)
              bound on the optimal objective value for each scenario. If none
              are provided, the lower bound is set to -sys.maxsize *
              scenario_prob, which may cause numerical errors.
            - lshaped_cut_generator (string) - "standard_l1" solves the
              ordinary recourse problem for optimality cuts and an
              L1-normalized feasibility problem if recourse is infeasible.
            - indx_to_stage (dict) - Dictionary mapping the index of every
              variable in the model to the stage they belong to.
        all_scenario_names (list):
            List of all scenarios names present in the model (strings).
        scenario_creator (callable):
            Function which take a scenario name (string) and returns a
            Pyomo Concrete model with some things attached.
        scenario_denouement (callable, optional):
            Function which does post-processing and reporting.
        all_nodenames (list, optional):
            List of all node name (strings). Can be `None` for two-stage
            problems.
        mpicomm (MPI comm, optional):
            MPI communicator to use between all scenarios. Default is
            `MPI.COMM_WORLD`.
        scenario_creator_kwargs (dict, optional):
            Keyword arguments to pass to `scenario_creator`.
    """
    def __init__(
        self,
        options,
        all_scenario_names,
        scenario_creator,
        scenario_denouement=None,
        all_nodenames=None,
        mpicomm=None,
        scenario_creator_kwargs=None,
        master_creator=None,
        master_creator_kwargs=None,
    ):
        super().__init__(
            options,
            all_scenario_names,
            scenario_creator,
            scenario_denouement=scenario_denouement,
            all_nodenames=all_nodenames,
            mpicomm=mpicomm,
            scenario_creator_kwargs=scenario_creator_kwargs,
        )
        if self.multistage:
            raise Exception("LShaped does not currently support multiple stages")
        self.options = options
        self.options_check()
        self.all_scenario_names = all_scenario_names
        self.root = None
        self.master_creator = master_creator
        self.master_creator_kwargs = dict(master_creator_kwargs or {})
        self.master_descriptor = None
        self.root_vars = None
        self.scenario_count = len(all_scenario_names)

        self.store_subproblems = False
        if "store_subproblems" in options:
            self.store_subproblems = options["store_subproblems"]

        self.root_scenarios = None
        if "root_scenarios" in options:
            self.root_scenarios = options["root_scenarios"]
        if self.root_scenarios and (len(set(self.root_scenarios)) != len(self.root_scenarios)
                or not set(self.root_scenarios).issubset(self.all_scenario_names)):
            raise ValueError("root_scenarios must be distinct known scenario names")

        self.relax_root = False
        if "relax_root" in options:
            self.relax_root = options["relax_root"]

        self.valid_eta_lb = None
        if "valid_eta_lb" in options:
            self.valid_eta_lb = options["valid_eta_lb"]
            self.compute_eta_bound = False
        else: # fit the user does not provide a bound, compute one
            self.valid_eta_lb = { scen :  (-sys.maxsize - 1) * 1. / len(self.all_scenario_names) \
                                    for scen in self.all_scenario_names }
            self.compute_eta_bound = True

        if scenario_creator_kwargs is None:
            self.scenario_creator_kwargs = dict()
        else:
            self.scenario_creator_kwargs = scenario_creator_kwargs
        self.indx_to_stage = None
        self.has_valid_eta_lb = self.valid_eta_lb is not None
        self.has_root_scens = bool(self.root_scenarios)

        if self.store_subproblems:
            self.subproblems = {}

    def options_check(self):
        """ Check to ensure that the user-specified options are valid. Requried
        options are:

        - root_solver (string) - Solver to use for the root problem.
        - sp_solver (string) - Solver to use for the subproblems.
        """
        required = ["root_solver", "sp_solver"]
        if "root_solver_options" not in self.options:
            self.options["root_solver_options"] = dict()
        if "sp_solver_options" not in self.options:
            self.options["sp_solver_options"] = dict()
        self._options_check(required, self.options)

    def _add_root_etas(self, root, index):
        root.eta = pyo.Var(index, within=pyo.Reals,
                           bounds=lambda m, name: (self.valid_eta_lb[name], None))

    def _create_shadow_root(self):

        root = pyo.ConcreteModel()

        arb_scen = next(iter(self.local_scenarios.values()), None)
        if arb_scen is None:
            arb_scen = self.scenario_creator(self.all_scenario_names[0], **self.scenario_creator_kwargs)
        nonants = arb_scen._mpisppy_node_list[0].nonant_vardata_list

        root_vars = list()
        for v in nonants:
            nonant_shadow = pyo.Var(name=v.name)
            root.add_component(v.name, nonant_shadow)
            root_vars.append(nonant_shadow)

        if self.has_root_scens:
            eta_indx = [scenario_name for scenario_name in self.all_scenario_names
                            if scenario_name not in self.root_scenarios]
        else:
            eta_indx = self.all_scenario_names
        self._add_root_etas(root, eta_indx)

        root.obj = None
        self.root = root
        self.root_vars = root_vars

    def set_eta_bounds(self):
        if self.compute_eta_bound:
            ## for scenarios not in self.local_scenarios, these will be a large negative number
            this_etas_lb = np.fromiter((self.valid_eta_lb[scen] for scen in self.all_scenario_names),
                                    float, count=len(self.all_scenario_names))

            all_etas_lb = np.empty_like(this_etas_lb)

            self.mpicomm.Allreduce(this_etas_lb, all_etas_lb, op=MPI.MAX)

            for idx, s in enumerate(self.all_scenario_names):
                self.valid_eta_lb[s] = all_etas_lb[idx]

            # root may not have etas for every scenarios
            for s, v in self.root.eta.items():
                v.setlb(self.valid_eta_lb[s])

    def create_root(self):
        """Build the inferred/explicit master or a lightweight shadow model."""
        if not hasattr(self, "_expected_objective_constant"):
            local_constant = 0.0
            for instance in self.local_scenarios.values():
                nonants, _ = _get_nonant_ids(instance)
                constant = objective_repn(instance, nonants).constant
                local_constant += instance._mpisppy_probability * pyo.value(constant)
            self._expected_objective_constant = self.mpicomm.allreduce(local_constant, op=MPI.SUM)
        # SPBase validates common nonant lengths. The first local model suffices;
        # empty ranks use a temporary scenario only for the legacy shadow path.
        example = next(iter(self.local_scenarios.values()), None)
        if example is None:
            example = self.scenario_creator(self.all_scenario_names[0], **self.scenario_creator_kwargs)
        variable_ids = tuple(f"ROOT:{i}" for i in range(len(_get_nonant_ids(example)[0])))
        context = MasterBuildContext(
            tuple(self.all_scenario_names), variable_ids, dict(self.valid_eta_lb),
            tuple(self.root_scenarios or ()), self.is_minimizing,
            self._expected_objective_constant)
        if self.cylinder_rank == 0:
            if self.master_creator is None:
                descriptor = InferredMasterBuilder(
                    self.scenario_creator, self.scenario_creator_kwargs, context, self.relax_root).build()
            else:
                descriptor = self.master_creator(context, **self.master_creator_kwargs)
                if not isinstance(descriptor, MasterDescriptor):
                    raise TypeError("master_creator must return a MasterDescriptor")
                descriptor.validate(context)
                if self.relax_root:
                    RelaxIntegerVars().apply_to(descriptor.model)
            self.master_descriptor = descriptor
            self.root = descriptor.model
            self.root_vars = list(descriptor.first_stage_variables.values())
            # The legacy generator expects a scenario-indexed eta attribute.
            # A reference preserves callback-chosen names.
            if not hasattr(self.root, "eta"):
                self.root.eta = pyo.Reference(descriptor.eta_variables)
            if (tuple(self.root.eta.keys()) != tuple(descriptor.eta_variables)
                    or any(self.root.eta[s] is not v for s, v in descriptor.eta_variables.items())):
                raise ValueError("Existing master eta component does not match the descriptor")
        else:
            self._create_shadow_root()

    def attach_nonant_var_map(self, scenario_name):
        instance = self.local_scenarios[scenario_name]

        subproblem_to_root_vars_map = pyo.ComponentMap()
        for var, rvar in zip(instance._mpisppy_data.nonant_indices.values(), self.root_vars):
            if self.master_creator is None and var.name not in rvar.name:
                raise Exception("Error: Complicating variable mismatch, sub-problem variables changed order")
            subproblem_to_root_vars_map[var] = rvar

        # this is for interefacing with PH code
        instance._mpisppy_model.subproblem_to_root_vars_map = subproblem_to_root_vars_map

    def create_subproblem(self, scenario_name):
        """ the subproblem creation function passed into the
            BendersCutsGenerator
        """
        instance = self.local_scenarios[scenario_name]

        nonant_list, nonant_ids = _get_nonant_ids(instance)

        # NOTE: since we use generate_standard_repn below, we need
        #       to unfix any nonants so they'll properly appear
        #       in the objective
        fixed_nonants = [ var for var in nonant_list if var.fixed ]
        for var in fixed_nonants:
            var.fixed = False

        # pulls the scenario objective expression, removes the first stage variables, and sets the new objective
        obj = find_active_objective(instance)

        if not hasattr(instance, "_mpisppy_probability"):
            instance._mpisppy_probability = 1. / self.scenario_count
        _mpisppy_probability = instance._mpisppy_probability

        repn = generate_standard_repn(obj.expr, quadratic=True)
        if len(repn.nonlinear_vars) > 0:
            raise ValueError("LShaped does not support models with nonlinear objective functions")

        linear_vars = list()
        linear_coefs = list()
        quadratic_vars = list()
        quadratic_coefs = list()
        ## we'll assume the constant is part of stage 1 (wlog it is), just
        ## like the first-stage bits of the objective
        constant = 0.0  # All expected objective constants are owned by the master.

        ## only keep the second stage variables in the objective
        for coef, var in zip(repn.linear_coefs, repn.linear_vars):
            id_var = id(var)
            if id_var not in nonant_ids:
                linear_vars.append(var)
                linear_coefs.append(_mpisppy_probability*coef)
        for coef, (x,y) in zip(repn.quadratic_coefs, repn.quadratic_vars):
            id_x = id(x)
            id_y = id(y)
            if id_x not in nonant_ids or id_y not in nonant_ids:
                quadratic_coefs.append(_mpisppy_probability*coef)
                quadratic_vars.append((x,y))

        # checks if model sense is max, if so negates the objective
        if not self.is_minimizing:
            for i,coef in enumerate(linear_coefs):
                linear_coefs[i] = -coef
            for i,coef in enumerate(quadratic_coefs):
                quadratic_coefs[i] = -coef

        expr = LinearExpression(constant=constant, linear_coefs=linear_coefs,
                                linear_vars=linear_vars)
        if quadratic_coefs:
            expr += pyo.quicksum(
                        (coef*x*y for coef,(x,y) in zip(quadratic_coefs, quadratic_vars))
                    )

        instance.del_component(obj)

        # set subproblem objective function
        instance.obj = pyo.Objective(expr=expr, sense=pyo.minimize)

        ## need to do this here for validity if computing the eta bound
        if self.relax_root:
            # relaxes any integrality constraints for the subproblem
            RelaxIntegerVars().apply_to(instance)

        if self.compute_eta_bound:
            for var in fixed_nonants:
                var.fixed = True
            opt = pyo.SolverFactory(self.options["sp_solver"])
            if self.options["sp_solver_options"]:
                for k,v in self.options["sp_solver_options"].items():
                    opt.options[k] = v

            if sputils.is_persistent(opt):
                set_instance_retry(instance, opt, scenario_name)
                res = opt.solve(tee=False)
            else:
                res = opt.solve(instance, tee=False)

            eta_lb = res.Problem[0].Lower_bound

            self.valid_eta_lb[scenario_name] = eta_lb

        # if not done above
        if not self.relax_root:
            # relaxes any integrality constraints for the subproblem
            RelaxIntegerVars().apply_to(instance)

        # iterates through constraints and removes first stage constraints from the model
        # the id dict is used to improve the speed of identifying the stage each variables belongs to
        for constr_data in list(itertools.chain(
                instance.component_data_objects(SOSConstraint, active=True, descend_into=True)
                , instance.component_data_objects(Constraint, active=True, descend_into=True))):
            if _first_stage_only(constr_data, nonant_ids):
                _del_con(constr_data)

        # creates the sub map to remove first stage variables from objective expression
        complicating_vars_map = pyo.ComponentMap()
        subproblem_to_root_vars_map = pyo.ComponentMap()

        # creates the complicating var map that connects the first stage variables in the sub problem to those in
        # the root problem -- also set the bounds on the subproblem root vars to be none for better cuts
        for var, rvar in zip(nonant_list, self.root_vars):
            if self.master_creator is None and var.name not in rvar.name: # rvar.name may be part of a bundle
                raise Exception("Error: Complicating variable mismatch, sub-problem variables changed order")
            complicating_vars_map[rvar] = var
            subproblem_to_root_vars_map[var] = rvar

            # these are already enforced in the root
            # don't need to be enfored in the subproblems
            var.setlb(None)
            var.setub(None)
            var.fixed = False

        # this is for interefacing with PH code
        instance._mpisppy_model.subproblem_to_root_vars_map = subproblem_to_root_vars_map

        if self.store_subproblems:
            self.subproblems[scenario_name] = instance

        return instance, complicating_vars_map

    def lshaped_algorithm(self, converger=None):
        """ function that runs the lshaped.py algorithm
        """
        cut_generator = self.options.get("lshaped_cut_generator", "standard_l1")
        if cut_generator == "pyomo_feasibility":
            raise ValueError(
                "The 'pyomo_feasibility' L-shaped generator has been removed; "
                "use 'standard_l1' or omit lshaped_cut_generator."
            )
        if cut_generator != "standard_l1":
            raise ValueError(
                "Unknown lshaped_cut_generator option "
                f"{cut_generator!r}; expected 'standard_l1'"
            )
        if converger:
            converger = converger(self, self.cylinder_rank, self.n_proc)
        max_iter = 30
        if "max_iter" in self.options:
            max_iter = self.options["max_iter"]
        tol = 1e-8
        if "tol" in self.options:
            tol = self.options["tol"]
        verbose = True
        if "verbose" in self.options:
            verbose = self.options["verbose"]
        root_solver = self.options["root_solver"]
        sp_solver = self.options["sp_solver"]

        # creates the root problem
        self.create_root()
        m = self.root
        master_objective = find_active_objective(m) if self.cylinder_rank == 0 else None

        # prevents problems from first stage variables becoming unconstrained
        # after processing
        _init_vars(self.root_vars)

        m.bender = StandardL1CutGenerator(complete_recourse=self.options.get('complete_recourse', False))

        m.bender.set_input(root_vars=self.root_vars, tol=tol, comm=self.mpicomm)

        # let the cut generator know who's using it, probably should check that this is called after set input
        m.bender.set_ls(self)

        # set the eta variables, removing this from the add_suproblem function so we can

        # Pass all the scenarios in the problem to bender.add_subproblem
        # and let it internally handle which ranks get which scenarios
        if self.has_root_scens:
            sub_scenarios = [
                scenario_name for scenario_name in self.local_scenario_names
                if scenario_name not in self.root_scenarios
            ]
        else:
            sub_scenarios = self.local_scenario_names
        for scenario_name in self.local_scenario_names:
            if scenario_name in sub_scenarios:
                subproblem_fn_kwargs = dict()
                subproblem_fn_kwargs['scenario_name'] = scenario_name
                m.bender.add_subproblem(
                    subproblem_fn=self.create_subproblem,
                    subproblem_fn_kwargs=subproblem_fn_kwargs,
                    root_eta=m.eta[scenario_name],
                    subproblem_solver=sp_solver,
                    subproblem_solver_options=self.options["sp_solver_options"]
                )
            else:
                self.attach_nonant_var_map(scenario_name)

        # set the eta bounds if computed
        # by self.create_subproblem
        self.set_eta_bounds()

        if self.cylinder_rank == 0:
            self.master_state = MasterSolverState(
                self.master_descriptor, root_solver, self.options["root_solver_options"])

        t = time.time()
        res, t1, t2 = None, None, None

        # benders solve loop, repeats the benders root - subproblem
        # loop until either a no more cuts can are generated
        # or the maximum iterations limit is reached
        for self.iter in range(max_iter):
            if verbose and self.cylinder_rank == 0:
                if self.iter > 0:
                    print("Current Iteration:", self.iter + 1, "Time Elapsed:", f"{time.time() - t:7.2f}", "Time Spent on Last Master:", f"{t1:7.2f}",
                          "Time Spent Generating Last Cut Set:", f"{t2:7.2f}", "Current Objective:", f"{master_objective.expr():7.2f}")
                else:
                    print("Current Iteration:", self.iter + 1, "Time Elapsed:", f"{time.time() - t:7.2f}", "Current Objective: -Inf")
            t1 = time.time()
            x_vals = np.zeros(len(self.root_vars))
            eta_vals = np.zeros(self.scenario_count)
            outer_bound = np.zeros(1)
            if self.cylinder_rank == 0:
                res = self.master_state.solve(tee=False)
                # LShaped is always minimizing
                bound = self.master_state.outer_bound(res)
                if bound is None:
                    raise RuntimeError("Master solver did not supply an outer bound")
                outer_bound[0] = bound
                for i, var in enumerate(self.root_vars):
                    x_vals[i] = var.value
                for i, eta in enumerate(m.eta.values()):
                    eta_vals[i] = eta.value

            self.mpicomm.Bcast(x_vals, root=0)
            self.mpicomm.Bcast(eta_vals, root=0)
            self.mpicomm.Bcast(outer_bound, root=0)

            if self.is_minimizing:
                self._LShaped_bound = outer_bound[0]
            else:
                # LShaped is always minimizing, so negate
                # the outer bound for sharing broadly
                self._LShaped_bound = -outer_bound[0]

            if self.cylinder_rank != 0:
                for i, var in enumerate(self.root_vars):
                    var._value = x_vals[i]
                for i, eta in enumerate(m.eta.values()):
                    eta._value = eta_vals[i]
            t1 = time.time() - t1

            # The hub object takes precedence over the converger
            # We'll send the nonants now, and check for a for
            # convergence
            if self.spcomm:
                self.spcomm.sync(send_nonants=True)
                if self.spcomm.is_converged():
                    break

            t2 = time.time()
            cuts_added = m.bender.generate_cut()
            t2 = time.time() - t2
            if self.cylinder_rank == 0:
                self.master_state.register_constraints(cuts_added)
                if len(cuts_added) == 0:
                    if verbose:
                        print(
                            f"Converged in {self.iter+1} iterations.\n"
                            f"Total Time Elapsed: {time.time()-t:7.2f} "
                            f"Time Spent on Last Master: {t1:7.2f} "
                            f"Time spent verifying second stage: {t2:7.2f} "
                            f"Final Objective: {master_objective.expr():7.2f}"
                        )
                    self.first_stage_solution_available = True
                    self.tree_solution_available = True
                    break
                if verbose and self.iter == max_iter - 1:
                    print("WARNING MAX ITERATION LIMIT REACHED !!! ")
            else:
                if len(cuts_added) == 0:
                    break
            # The hub object takes precedence over the converger
            if self.spcomm:
                self.spcomm.sync(send_nonants=False)
                if self.spcomm.is_converged():
                    break
            if converger:
                converger.convergence_value()
                if converger.is_converged():
                    if verbose and self.cylinder_rank == 0:
                        print(
                            f"Converged to user criteria in {self.iter+1} iterations.\n"
                            f"Total Time Elapsed: {time.time()-t:7.2f} "
                            f"Time Spent on Last Master: {t1:7.2f} "
                            f"Time spent verifying second stage: {t2:7.2f} "
                            f"Final Objective: {master_objective.expr():7.2f}"
                        )
                    break

        return res

def _init_vars(varlist):
    '''
    for every pyomo var in varlist without a value,
    sets it to the lower bound (if it exists), or
    the upper bound (if it exists, and the lower bound
    does note) or 0 (if neither bound exists).
    '''
    value = pyo.value
    for var in varlist:
        if var.value is not None:
            continue
        if var.lb is not None:
            var.set_value(value(var.lb))
        elif var.ub is not None:
            var.set_value(value(var.ub))
        else:
            var.set_value(0)



def main():
    import os

    import mpisppy.tests.examples.farmer as ref
    # Turn off output from all ranks except rank 1
    if MPI.COMM_WORLD.Get_rank() != 0:
        sys.stdout = open(os.devnull, 'w')
    scenario_names = ['scen' + str(i) for i in range(3)]
    bounds = dict.fromkeys(scenario_names, -432000)
    options = {
        "root_solver": "gurobi_persistent",
        "sp_solver": "gurobi_persistent",
        "sp_solver_options" : {"threads" : 1},
        "valid_eta_lb": bounds,
        "max_iter": 10,
   }

    ls = LShapedMethod(options, scenario_names, ref.scenario_creator)
    res = ls.lshaped_algorithm()
    if ls.cylinder_rank == 0:
        print(res)


if __name__ == '__main__':
    main()
