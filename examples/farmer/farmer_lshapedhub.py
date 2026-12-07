###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Solve farmer with the distributed L-shaped hub and its required master.

Run from examples/farmer:
    mpiexec -np 4 python -m mpi4py farmer_lshapedhub.py \
        --num-scens 3 --solver-name highs --display-progress

Install HiGHS with pip install highspy and the Ipopt executable with
conda install -c conda-forge ipopt. Add --lshaped-neighborhood-master and one
MPI rank to enable the optional incumbent-search master.
"""

import farmer

import mpisppy.utils.cfg_vanilla as vanilla
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.utils import config


def _parse_args():
    cfg = config.Config()
    cfg.num_scens_required()
    cfg.popular_args()
    cfg.two_sided_args()
    cfg.lshaped_args()
    cfg.add_to_config("crops_mult",
                      description="There will be 3x this many crops (default 1)",
                      domain=int, default=1)
    cfg.parse_command_line("farmer_lshapedhub")
    return cfg


def main():
    cfg = _parse_args()
    hub = vanilla.lshaped_hub(
        cfg, farmer.scenario_creator, farmer.scenario_denouement,
        farmer.scenario_names_creator(cfg.num_scens),
        scenario_creator_kwargs={
            "num_scens": cfg.num_scens,
            "crops_multiplier": cfg.crops_mult,
        },
    )
    # The wheel adds the required master and any requested neighborhood master.
    wheel = WheelSpinner(hub, [])
    wheel.spin()


if __name__ == "__main__":
    main()
