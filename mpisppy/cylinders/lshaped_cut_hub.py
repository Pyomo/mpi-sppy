###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Distributed evaluation endpoint, separate from the legacy LShapedHub."""

import time

from mpisppy import global_toc
from mpisppy.cylinders.hub import Hub
from mpisppy.cylinders.lshaped_transport import (
    HEURISTIC_FIELD_MAPS,
    EvaluationHubProtocol,
)
from mpisppy.cylinders.spwindow import Field
from mpisppy.utils.lshaped.defaults import neighborhood_master_count


class LShapedCutHub(EvaluationHubProtocol, Hub):
    send_fields = (*Hub.send_fields, *EvaluationHubProtocol.protocol_send_fields,
                   Field.LSHAPED_EVALUATION, Field.LSHAPED_ACK, Field.LSHAPED_CONTROL)
    receive_fields = (*EvaluationHubProtocol.protocol_receive_fields,
                      Field.LSHAPED_ACK, Field.LSHAPED_CONTROL, Field.LSHAPED_EVALUATION_ACK)

    def __init__(self, spbase_object, fullcomm, strata_comm, cylinder_comm,
                 communicators, options=None):
        super().__init__(spbase_object, fullcomm, strata_comm, cylinder_comm,
                         communicators, options=options)
        for mapping in HEURISTIC_FIELD_MAPS[:neighborhood_master_count(self.opt.options)]:
            self.send_fields = (*self.send_fields, *(mapping[f] for f in (
                *EvaluationHubProtocol.protocol_send_fields,
                Field.LSHAPED_EVALUATION, Field.LSHAPED_ACK, Field.LSHAPED_CONTROL)))
            self.receive_fields = (*self.receive_fields, *(mapping[f] for f in (
                *EvaluationHubProtocol.protocol_receive_fields,
                Field.LSHAPED_ACK, Field.LSHAPED_CONTROL, Field.LSHAPED_EVALUATION_ACK)))
        self._init_hub_protocol()

    def setup_hub(self):
        self.validate_cylinder_configuration()
        self.opt.prepare()
        if self.opt.extensions is not None:
            self.opt.extobject.setup_hub()

    def main(self):
        from mpisppy.opt.lshaped_driver import hub_driver
        hub_driver(self)

    def sync(self):
        return self.receive_candidate()

    def is_converged(self):
        return getattr(self, "result", {}).get("termination") == "optimal"

    def current_iteration(self):
        return self.opt._lshaped_iteration

    def hub_finalize(self):
        if self.opt.extensions is not None:
            self.opt.extobject.post_everything()
        if self.global_rank == 0:
            self.print_init = True
            global_toc('Statistics at termination', True)
            self.screen_trace()
            if self.opt.options.get('display_timing', False):
                global_toc(f'L-shaped cumulative execution time: '
                           f'{time.perf_counter()-self.opt.start_time:.3f}s', True)
