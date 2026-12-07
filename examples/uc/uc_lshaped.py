###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Solve unit commitment with the distributed L-shaped hub and master.

Run from examples/uc, where the bundled scenario data directories live:
    mpiexec -np 4 python -m mpi4py uc_lshaped.py \
        --num-scens 3 --solver-name highs --display-progress

Requires Egret (pip install gridx-egret), HiGHS (pip install highspy), and the
Ipopt executable (conda install -c conda-forge ipopt). Other LP/MIP solvers can
be selected with --solver-name. The optional --lshaped-neighborhood-master
requires one additional MPI rank.
"""

import uc_funcs as uc

import mpisppy.utils.cfg_vanilla as vanilla
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.utils import config, sputils


def scenario_creator(scenario_name, **kwargs):
    """Expose all shared UC decisions as first-stage variables for LP recourse."""
    model = uc.scenario_creator(scenario_name, **kwargs)
    node = model._mpisppy_node_list[0]
    # These variables already have nonanticipativity constraints in the EF.
    # Promote starts, stops and startup indicators without relaxing integrality.
    first_stage = node.nonant_vardata_list + node.nonant_ef_suppl_vardata_list
    sputils.attach_root_node(model, node.cost_expression, first_stage)
    return model


def _parse_args():
    cfg = config.Config()
    cfg.popular_args()
    cfg.num_scens_required()
    cfg.two_sided_args()
    cfg.lshaped_args()
    cfg.parse_command_line("uc_lshaped")
    return cfg


def main():
    cfg = _parse_args()
    hub = vanilla.lshaped_hub(
        cfg, scenario_creator, uc.scenario_denouement,
        uc.scenario_names_creator(cfg.num_scens),
        scenario_creator_kwargs={
            "path": f"./{cfg.num_scens}scenarios_r1/",
            "num_scens": cfg.num_scens,
        },
    )
    # The wheel adds the required master and any requested neighborhood master.
    wheel = WheelSpinner(hub, [])
    wheel.spin()


if __name__ == "__main__":
    main()
