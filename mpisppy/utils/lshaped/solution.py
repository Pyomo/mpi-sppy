###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Application-facing restoration of certified L-shaped solutions.

The solver models are reused throughout optimization. Only after solver and
extension finalization do we restore application objective/domain semantics.
No model clones or inter-rank primal gathers are needed.
"""

import pyomo.environ as pyo

from mpisppy.utils.sputils import find_active_objective


def remember_application_model(model):
    """Retain expression/VarData references before decomposition modifies them."""
    objective = find_active_objective(model)
    model._lshaped_application_objective = (
        objective.local_name, objective.expr, objective.sense, objective.parent_block())
    model._lshaped_application_nonants = tuple(
        (v, v.domain, v.lb, v.ub, v.fixed)
        for v in model._mpisppy_node_list[0].nonant_vardata_list)


def restore_application_model(model):
    """Restore model semantics after the final solver/extension operation."""
    original = getattr(model, '_lshaped_application_objective', None)
    if original is not None:
        name, expression, sense, parent = original
        objective = parent.component(name)
        for other in parent.component_data_objects(pyo.Objective, active=True,
                                                   descend_into=False):
            if other is not objective:
                other.deactivate()
        if objective is None:
            parent.add_component(name, pyo.Objective(expr=expression, sense=sense))
        else:
            objective.set_value(expression)
            objective.sense = sense
            objective.activate()
    for row in getattr(model, '_lshaped_master_owned_constraints', ()):
        row.activate()
    for variable, domain, lower, upper, fixed in getattr(
            model, '_lshaped_application_nonants', ()):
        variable.domain = domain
        variable.setlb(lower)
        variable.setub(upper)
        variable.fixed = fixed


def scenario_tree_solution_writer(directory_name, scenario_name, scenario, bundling):
    """Use the standard CSV writer while omitting internal L-shaped columns."""
    from mpisppy.utils import sputils
    from mpisppy.utils.lshaped.cuts import lshaped_auxiliary_components
    sputils.scenario_tree_solution_writer(
        directory_name, scenario_name, scenario, bundling,
        exclude_components=lshaped_auxiliary_components(scenario))
