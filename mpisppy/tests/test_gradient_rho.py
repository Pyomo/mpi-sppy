###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2024, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
# Author: Ulysse Naepels and D.L. Woodruff
"""
IMPORTANT:
  Unless we run to convergence, the solver, and even solver
version matter a lot, so we often just do smoke tests.
"""

import unittest

import mpisppy.tests.examples.farmer as farmer
import mpisppy.utils.cfg_vanilla as vanilla
from mpisppy.cylinders.spwindow import Field
from mpisppy.extensions.grad_rho import GradRho
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.utils import get_solver
from mpisppy.utils import config

__version__ = 0.3

solver_available,solver_name, persistent_available, persistent_solver_name= get_solver()


def _create_cfg():
    cfg = config.Config()
    cfg.gradient_args()
    cfg.num_scens_required()
    cfg.popular_args()
    cfg.two_sided_args()
    cfg.ph_args()
    cfg.dynamic_rho_args()
    cfg.solver_name = solver_name
    cfg.default_rho = 1
    cfg.grad_order_stat = 0.5
    cfg.max_solver_threads = 1
    return cfg

#*****************************************************************************

class Test_gradient_farmer(unittest.TestCase):
    """ Test the gradient code using farmer."""

    def _create_ph_farmer(self):
        # This causes iter zero to execute, which is overkill to just create ph for farmer
        self.cfg.num_scens = 3
        scenario_creator = farmer.scenario_creator
        scenario_denouement = farmer.scenario_denouement
        all_scenario_names = farmer.scenario_names_creator(self.cfg.num_scens)
        scenario_creator_kwargs = farmer.kw_creator(self.cfg)
        beans = (self.cfg, scenario_creator, scenario_denouement, all_scenario_names)
        hub_dict = vanilla.ph_hub(*beans, scenario_creator_kwargs=scenario_creator_kwargs)
        hub_dict['opt_kwargs']['options']['cfg'] = self.cfg                            
        list_of_spoke_dict = list()
        wheel = WheelSpinner(hub_dict, list_of_spoke_dict)
        wheel.spin()
        if wheel.strata_rank == 0:
            ph_object = wheel.spcomm.opt
            return ph_object

    def setUp(self):
        self.cfg = _create_cfg()
        self.cfg.max_iterations = 0
        self.ph_object = self._create_ph_farmer()
        self.ph_object.options["grad_rho_options"] = {"cfg": self.cfg}


    def test_grad_rho_init(self):
        self.grad_object = GradRho(self.ph_object)

    @staticmethod
    def _reference_xbar(ph):
        """The probability-weighted mean of the current nonant values per
        (node, i) -- the quantity ``_Compute_Xbar`` produces (serial run: all
        scenarios are local, so the global mean is just the local sum)."""
        acc = {}
        for s in ph.local_scenarios.values():
            for node in s._mpisppy_node_list:
                ndn = node.name
                prob = s._mpisppy_data.prob_coeff[ndn]
                for i, v in enumerate(node.nonant_vardata_list):
                    acc[(ndn, i)] = acc.get((ndn, i), 0.0) + prob * v._value
        return acc

    def test_post_iter0_keeps_the_xbar_iter0_set(self):
        # PHBase.Iter0 sets xbar before post_iter0: the mean of the iteration-0
        # solutions, or an xbar WXBarReader supplied. GradRho must use that
        # and not recompute it, or a supplied xbar would be replaced.
        # (Test_iter0_xbar_farmer in test_xbar_w_reader_writer.py checks
        # what Iter0 sets.)
        ph = self.ph_object
        supplied = {}
        for s in ph.local_scenarios.values():
            for k, ndn_i in enumerate(s._mpisppy_data.nonant_indices):
                supplied[ndn_i] = 17.0 + k
                s._mpisppy_model.xbars[ndn_i]._value = supplied[ndn_i]
        self.assertNotEqual(supplied, self._reference_xbar(ph))

        # No BEST_XHAT buffer: without eval_at_xhat GradRho needs no xhat
        # spoke (#973).
        grad = GradRho(ph)
        grad.post_iter0()

        for s in ph.local_scenarios.values():
            for ndn_i in s._mpisppy_data.nonant_indices:
                self.assertEqual(s._mpisppy_model.xbars[ndn_i]._value,
                                 supplied[ndn_i])

class Test_register_receive_fields(unittest.TestCase):
    """Which runs GradRho asks a BEST_XHAT buffer for (#973). Only
    eval_at_xhat reads the incumbent, so only it needs an xhat spoke, and
    then exactly one."""

    class _Spcomm:
        def __init__(self, best_xhat_ranks):
            self.fields_to_ranks = ({} if best_xhat_ranks is None
                                    else {Field.BEST_XHAT: best_xhat_ranks})
            self.registered = []

        def register_recv_field(self, field, origin):
            self.registered.append((field, origin))
            return "buffer"

    def _grad(self, eval_at_xhat, best_xhat_ranks):
        grad = GradRho.__new__(GradRho)
        grad.eval_at_xhat = eval_at_xhat
        grad.best_xhat_buf = None
        grad.opt = type("Opt", (), {})()
        grad.opt.spcomm = self._Spcomm(best_xhat_ranks)
        return grad

    def test_without_eval_at_xhat_registers_nothing(self):
        for ranks in (None, [], [1], [1, 2]):
            with self.subTest(ranks=ranks):
                grad = self._grad(False, ranks)
                grad.register_receive_fields()
                self.assertIsNone(grad.best_xhat_buf)
                self.assertEqual(grad.opt.spcomm.registered, [])

    def test_eval_at_xhat_with_one_provider_registers_it(self):
        grad = self._grad(True, [2])
        grad.register_receive_fields()
        self.assertEqual(grad.opt.spcomm.registered, [(Field.BEST_XHAT, 2)])
        self.assertEqual(grad.best_xhat_buf, "buffer")

    def test_eval_at_xhat_without_one_provider_raises(self):
        for ranks in (None, [], [1, 2]):
            with self.subTest(ranks=ranks):
                grad = self._grad(True, ranks)
                with self.assertRaisesRegex(RuntimeError, "exactly one"):
                    grad.register_receive_fields()


if __name__ == '__main__':
    unittest.main()
