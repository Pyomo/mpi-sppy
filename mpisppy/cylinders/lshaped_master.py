###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Single-rank master endpoints for distributed L-shaped decomposition."""

from mpisppy.cylinders.lshaped_transport import (
    EXTRA_HEURISTIC_FIELDS,
    HEURISTIC_FIELDS,
    MasterSpokeProtocol,
)
from mpisppy.cylinders.spoke import Spoke
from mpisppy.cylinders.spwindow import Field


class LShapedMasterSpokeBase(MasterSpokeProtocol, Spoke):
    required_rank_count = 1
    send_fields = (*MasterSpokeProtocol.protocol_send_fields,
                   Field.LSHAPED_ACK, Field.LSHAPED_CONTROL, Field.LSHAPED_EVALUATION_ACK)
    receive_fields = (Field.SHUTDOWN, Field.BEST_OBJECTIVE_BOUNDS,
                      *MasterSpokeProtocol.protocol_receive_fields, Field.LSHAPED_EVALUATION,
                      Field.LSHAPED_ACK, Field.LSHAPED_CONTROL)

    def __init__(self, spbase_object, fullcomm, strata_comm, cylinder_comm,
                 communicators, options=None):
        if cylinder_comm.Get_size() != 1:
            raise ValueError("LShapedMasterSpoke requires exactly one MPI rank")
        super().__init__(spbase_object, fullcomm, strata_comm, cylinder_comm,
                         communicators, options=options)
        self._init_master_protocol()
        self.opt._lshaped_master_index = getattr(self, 'master_index', 0)

    def main(self):
        self.validate_cylinder_configuration()
        self.opt.prepare()
        self.run_driver()


class LShapedMasterSpoke(LShapedMasterSpokeBase):
    def run_driver(self):
        from mpisppy.opt.lshaped_driver import master_driver
        master_driver(self)


class LShapedNeighborhoodSpoke(LShapedMasterSpokeBase):
    master_index = 1
    field_map = HEURISTIC_FIELDS
    send_fields = tuple(HEURISTIC_FIELDS.get(f, f) for f in LShapedMasterSpokeBase.send_fields)
    receive_fields = tuple(HEURISTIC_FIELDS.get(f, f) for f in LShapedMasterSpokeBase.receive_fields)

    def run_driver(self):
        from mpisppy.opt.lshaped_neighborhood import neighborhood_driver
        neighborhood_driver(self)


class LShapedExtraNeighborhoodSpoke(LShapedNeighborhoodSpoke):
    """A second independent search using the same neighborhood implementation."""
    master_index = 2
    field_map = EXTRA_HEURISTIC_FIELDS
    send_fields = tuple(EXTRA_HEURISTIC_FIELDS.get(f, f) for f in LShapedMasterSpokeBase.send_fields)
    receive_fields = tuple(EXTRA_HEURISTIC_FIELDS.get(f, f) for f in LShapedMasterSpokeBase.receive_fields)
