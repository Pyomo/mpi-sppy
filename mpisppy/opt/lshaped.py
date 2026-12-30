###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Collective public entry point for the L-shaped wheel."""

import json
from dataclasses import dataclass, field
from functools import cached_property

from mpisppy import MPI

# Preserve the established class import for applications using the legacy solver.
from mpisppy.opt.lshaped_legacy import LShapedMethod as LShapedMethod
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.utils.lshaped.prepare import (
    lshaped_cylinders,
)
from mpisppy.utils.sputils import first_stage_nonant_writer


@dataclass
class LShapedResult:
    """Solve summary with the completed wheel for standard mpi-sppy solution access.

    ``wheel`` retains the local models and incumbent caches. Use its standard
    solution writers (including custom callbacks) for output. Named scenario
    dictionaries are an optional convenience, built only on explicit access.
    """
    termination: str
    iterations: int
    outer_bound: float | None
    inner_bound: float | None
    incumbent_id: int | None
    first_stage: tuple | None
    variable_names: tuple
    comm: object
    wheel: WheelSpinner = field(repr=False, compare=False)
    anchor_version: int = 0
    incumbent_source: str | None = None
    incumbent_evaluations: tuple = ()
    local_diagnostics: dict = field(default_factory=dict)

    @cached_property
    def local_scenario_solutions(self):
        """Local named incumbent snapshot; lazy, cached, and noncollective.

        This explicitly requested export adds string-keyed dictionaries to the
        standard model-based solution cache. Ranks without scenarios return {}.
        """
        owner = self.wheel.spcomm.opt
        if not getattr(owner, '_owns_final_solution', True):
            return {}
        if self.wheel.strata_rank == 0 or owner.options.get('_incumbent_evaluation_replica', False):
            return owner.best_scenario_solutions
        local = {}
        if owner.best_master_solution is not None:
            for name, variables in (owner.descriptor.scenario_solution_variables or {}).items():
                local[name] = {key: float(variable.value) for key, variable in variables.items()}
        return local

    def write_first_stage_solution(self, filename,
                                   first_stage_solution_writer=first_stage_nonant_writer):
        """Collective call using the standard wheel writer and callback API."""
        self.wheel.write_first_stage_solution(filename, first_stage_solution_writer)

    def write_scenario_solutions(self, filename):
        """Collectively gather retained incumbent snapshots for explicit export."""
        local = self.local_scenario_solutions
        groups = self.comm.gather(local, root=0)
        if self.comm.Get_rank() == 0:
            if self.first_stage is None:
                raise ValueError("No verified incumbent is available")
            solutions = {name: values for group in groups for name, values in group.items()}
            with open(filename, "w") as stream:
                json.dump(dict(incumbent_id=self.incumbent_id,
                               objective=self.inner_bound, scenarios=solutions), stream,
                          sort_keys=True, indent=2, allow_nan=False)
        self.comm.Barrier()


def solve_lshaped(all_scenario_names, scenario_creator, options,
                   scenario_creator_kwargs=None, root_scenarios=(),
                   master_creator=None, master_creator_kwargs=None, comm=None,
                   run_id="synchronous-lshaped", incumbent_source=None,
                   extensions=None, extension_kwargs=None, scenario_denouement=None):
    """Solve a two-stage stochastic program with distributed L-shaped decomposition.

    Call on every rank in ``comm`` (default: ``MPI.COMM_WORLD``), with at
    least two ranks. ``options`` must specify ``root_solver`` and ``sp_solver``.

    Returns an :class:`LShapedResult` on every rank, including certified bounds,
    the incumbent first-stage solution, and the completed wheel for solution
    writers. See the :doc:`/lshaped` guide for options and callback contracts.
    """
    comm = MPI.COMM_WORLD if comm is None else comm
    hub, spokes = lshaped_cylinders(
        all_scenario_names, scenario_creator, options, scenario_creator_kwargs,
        root_scenarios, master_creator, master_creator_kwargs, comm, run_id, incumbent_source,
        extensions, extension_kwargs, scenario_denouement)
    wheel = WheelSpinner(hub, spokes)
    wheel.spin(comm)
    names = hub["opt_kwargs"]["options"]["first_stage_names"]
    result = comm.bcast(wheel.spcomm.result if comm.Get_rank() == 0 else None, root=0)
    owner = wheel.spcomm.opt
    if result["first_stage"] is not None:
        result["first_stage"] = tuple(result["first_stage"])
    attempts = [attempt for group in comm.allgather(getattr(owner, 'incumbent_evaluations', ()))
                for attempt in group]
    return LShapedResult(**result, incumbent_evaluations=tuple(attempts), variable_names=tuple(names),
                        local_diagnostics=getattr(owner, 'lshaped_diagnostics', {}),
                        wheel=wheel, comm=comm)
