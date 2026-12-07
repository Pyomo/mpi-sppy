###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Four-rank protocol exercise (two hub ranks, one master, one ordinary spoke).

mpiexec -np 4 python -m mpi4py -m pytest -q mpisppy/tests/test_lshaped_transport_mpi.py

This supplies predetermined candidates, not an optimization/convergence loop.
"""

import time
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.cylinders.lshaped_cut_hub import LShapedCutHub
from mpisppy.cylinders.lshaped_master import LShapedMasterSpoke
from mpisppy.cylinders.spoke import Spoke
from mpisppy.cylinders.spwindow import Field
from mpisppy.opt.lshaped_models import (
    LShapedEvaluatorModel,
    LShapedMasterModel,
    _ModelOwner,
)
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.protocol import MasterCandidate
from mpisppy.utils.sputils import attach_root_node


def context():
    return MasterBuildContext(("a", "b"), ("ROOT:0",), {"a": 0.}, ("b",), True, 0.)


def original(name):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 3))
    m.y = pyo.Var(bounds=(0, None))
    m.demand = pyo.Constraint(expr=m.x + m.y >= 2)
    m.cost = pyo.Objective(expr=m.x + 2*m.y)
    m._mpisppy_probability = .4 if name == "a" else .6
    attach_root_node(m, m.x, [m.x])
    return m


class OrdinarySpoke(Spoke):
    def main(self):
        deadline = time.monotonic() + 30
        while not self.got_kill_signal():
            if time.monotonic() > deadline:
                raise RuntimeError("Ordinary spoke did not receive coordinated shutdown")
            time.sleep(.001)


def wait_until(action):
    deadline = time.monotonic() + 30
    while True:
        result = action()
        if result is not None:
            return result
        if time.monotonic() > deadline:
            raise RuntimeError("Timed out waiting for L-shaped protocol progress")
        time.sleep(.001)


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 4, "needs exactly four MPI ranks")
class TestLShapedTransportMPI(unittest.TestCase):
    def run_wheel(self, fault=None, older_cut=False, delivery_limit=1, selected_fixture=False,
                  two_owners=False):
        created, received, errors = [], [], []
        ctx = (MasterBuildContext(("a", "b"), ("ROOT:0",), {"a": 0., "b": 0.}, (), True, 0.)
               if two_owners else context())
        observations = dict(partial_reply=False, reply_ranks=set())

        class EvaluatorForTest(LShapedEvaluatorModel):
            def __init__(self, **kwargs):
                if fault == "schema" and kwargs["mpicomm"].Get_rank() == 1:
                    kwargs["run_id"] += "-different-on-empty-worker"
                super().__init__(**kwargs)

        def master_creator(name):
            created.append(name)
            return original(name)

        def recourse_creator(name, variables):
            created.append(name)
            m = original(name)
            m.cost.set_value(m._mpisppy_probability * 2*m.y)
            return m, pyo.ComponentMap([(variables["ROOT:0"], m.x)])

        def hub_driver(hub):
            handled = 0
            deadline = time.monotonic() + 30
            while handled < 2 or hub.current_candidate is not None:
                candidate = hub.receive_candidate()
                if candidate is not None:
                    if fault == "worker":
                        def injected():
                            if hub.cylinder_rank == 1:
                                raise ArithmeticError("injected worker numerical failure")
                        injected()
                    results = hub.opt.evaluate_local(candidate)
                    if two_owners and hub.cylinder_rank == 1:
                        # Real packets need not have equal lengths or chunk counts.
                        results = tuple(replace(r, termination_condition="optimal: " + "detail "*32)
                                        for r in results)
                    if candidate.candidate_id == 1 and (older_cut or delivery_limit > 1):
                        # Valid but weaker startup-origin cut, not the cut
                        # attached to this candidate's fresh certificate.
                        for pool in hub.opt.cut_pools.values():
                            pool.add(CutRecord('a:older', 'a', 0, .8, ('ROOT:0',), (-.8,),
                                               (('a', -1.),), (1.,)))
                    if candidate.candidate_id == 2:
                        # An explicitly completed no-cut response, separate
                        # from missing data or an interrupted evaluation.
                        results = tuple(replace(r, cut=None) for r in results)
                    selected = None
                    if older_cut and candidate.candidate_id == 2:
                        # Explicit owner-local selection exercises transport
                        # provenance independently of admission. The weaker
                        # old row intentionally would not pass today's
                        # geometric-extra rule, and no anchor is supplied.
                        selected = tuple(pool.record('a:older') for pool in hub.opt.cut_pools.values())
                    elif selected_fixture and candidate.candidate_id == 1:
                        selected = tuple(r.cut for r in results if r.cut is not None) + tuple(
                            pool.record('a:older') for pool in hub.opt.cut_pools.values())
                    if selected is not None:
                        for cut in selected:
                            hub.opt.cut_pools[cut.scenario_id].mark_pending((cut.cut_id,))
                    # Guard the runtime reply path, after model preparation:
                    # neither coefficients nor statuses should be relayed by
                    # a collective gather/merge on the evaluator leader.
                    with patch("mpisppy.utils.lshaped.numeric.gather_numeric",
                               side_effect=AssertionError("Reply payload was gathered")), \
                         patch("mpisppy.cylinders.lshaped_transport.gather_numeric", create=True,
                               side_effect=AssertionError("Reply payload was gathered")), \
                         patch.object(hub.codec, "merge_cut_packets",
                                      side_effect=AssertionError("Reply payload was merged")):
                        hub.submit_evaluations(results, selected_cuts=selected)
                    if two_owners and candidate.candidate_id == 1:
                        sender = hub.evaluation_sender.sender
                        last_chunk = hub.cylinder_comm.bcast(
                            (sender.pending.size-1)//sender.words if hub.cylinder_rank == 0 else None,
                            root=0)
                        if hub.cylinder_rank == 1:
                            original_frame = sender.frame
                            ack = np.empty(2)
                            def delayed_frame():
                                # Wait until the master has consumed every
                                # chunk from owner zero. This deterministically
                                # exposes a complete-but-partial evaluation.
                                if sender.sequence == 1:
                                    hub.window.get(ack, hub.evaluation_sender.remote_rank,
                                                   Field.LSHAPED_EVALUATION_ACK,
                                                   item_offset=0, item_count=2)
                                    if tuple(ack) != (1, last_chunk):
                                        return None
                                return original_frame()
                            sender.frame = delayed_frame
                    handled += 1
                if time.monotonic() > deadline:
                    raise RuntimeError("Hub protocol test timed out")
                time.sleep(.001)

        def master_driver(master):
            if fault == "master":
                def injected():
                    raise ArithmeticError("injected master numerical failure")
                injected()
            if two_owners:
                original_get = master.window.get
                def observed_get(dest, rank, field, item_offset=0, item_count=None):
                    if field == Field.LSHAPED_EVALUATION and item_count is None:
                        observations['reply_ranks'].add(rank)
                    return original_get(dest, rank, field, item_offset, item_count)
                master.window.get = observed_get
            def receive():
                reply = master.receive_evaluation()
                if two_owners and set(master.evaluation_receiver.replies) == {0}:
                    self.assertIsNone(reply)
                    observations['partial_reply'] = True
                return reply
            etas = (0.,)*len(ctx.eta_ids)
            second = (MasterCandidate(2, (0.,), etas) if older_cut else
                      MasterCandidate(2, (3.,), (100.,)*len(etas)))
            for candidate in (MasterCandidate(1, (0.,), etas), second):
                master.publish_candidate(candidate)
                result = wait_until(receive)
                received.append(result)
                for cut in result[0]:
                    row = master.opt.prepare_solver().install_cut(cut)
                    assert row is not None
                    assert master.opt.prepare_solver().install_cut(cut) is None

        class HubForTest(LShapedCutHub):
            def main(self):
                hub_driver(self)

        class MasterForTest(LShapedMasterSpoke):
            def run_driver(self):
                master_driver(self)

        common = dict(all_scenario_names=ctx.scenario_names, context=ctx, run_id="mpi-test")
        hub = dict(hub_class=HubForTest, opt_class=EvaluatorForTest,
                   opt_kwargs=dict(common, subproblem_creator=recourse_creator,
                                   options={"sp_solver": "highs", "max_cuts_per_scenario": delivery_limit}),
                   hub_kwargs={"options": {"payload_words": 4}},
                   rank_count=2)
        master = dict(spoke_class=MasterForTest, opt_class=LShapedMasterModel,
                      opt_kwargs=dict(common, scenario_creator=master_creator,
                                      options={"root_solver": "highs"}),
                      spoke_kwargs={"options": {"payload_words": 4}})
        ordinary = dict(spoke_class=OrdinarySpoke, opt_class=_ModelOwner,
                        opt_kwargs=common, rank_count=1)
        wheel = WheelSpinner(hub, [master, ordinary])
        wheel.spin()
        result = (wheel.strata_rank, wheel.cylinder_rank, created, received, errors, observations)
        return MPI.COMM_WORLD.allgather(result)

    def test_chunked_candidates_cuts_and_empty_completion(self):
        results = self.run_wheel()
        self.assertEqual([r[:2] for r in results], [(0, 0), (0, 1), (1, 0), (2, 0)])
        self.assertEqual([r[2] for r in results], [["a"], [], ["b"], []])
        evaluations = results[2][3]
        self.assertEqual(len(evaluations), 2)
        cuts, statuses = evaluations[0]
        self.assertEqual(len(cuts), 1)
        self.assertAlmostEqual(cuts[0].violation({"ROOT:0": 0.}, {"a": 0.}), 1.6)
        self.assertAlmostEqual(statuses[0]["objective"], 1.6)
        self.assertEqual(evaluations[1][0], ())
        self.assertEqual(evaluations[1][1][0]["objective"], 0.)
        self.assertFalse(any(r[4] for r in results))


    def test_old_origin_cut_has_current_certificate_without_point_rebinding(self):
        results = self.run_wheel(older_cut=True)
        cuts, statuses = results[2][3][1]
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].cut_id, 'a:older')
        self.assertEqual(cuts[0].candidate_id, 0)
        self.assertEqual(cuts[0].generating_point, (1.,))
        self.assertEqual(statuses[0]['candidate_id'], 2)
        self.assertAlmostEqual(statuses[0]['objective'], 1.6)

    def test_multiple_selected_cuts_share_one_current_certificate(self):
        results = self.run_wheel(delivery_limit=2, selected_fixture=True)
        cuts, statuses = results[2][3][0]
        self.assertEqual(len(cuts), 2)
        self.assertEqual(len(statuses), 1)
        self.assertEqual([c.candidate_id for c in cuts], [1, 0])

    def test_two_cut_budget_without_anchor_keeps_primary_only(self):
        results = self.run_wheel(delivery_limit=2)
        cuts, statuses = results[2][3][0]
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].candidate_id, 1)
        self.assertEqual(len(statuses), 1)

    def test_master_collects_two_owners_and_waits_for_delayed_nonleader(self):
        results = self.run_wheel(two_owners=True)
        self.assertEqual([r[2] for r in results], [["a"], ["b"], ["a"], []])
        observations = results[2][5]
        self.assertEqual(observations['reply_ranks'], {0, 1})
        self.assertTrue(observations['partial_reply'])
        first, second = results[2][3]
        self.assertEqual({c.scenario_id for c in first[0]}, {'a', 'b'})
        self.assertEqual({s['scenario_id']: s['objective'] for s in first[1]}, {'a': 1.6, 'b': 2.4})
        self.assertEqual(second[0], ())
        self.assertEqual({s['scenario_id']: s['objective'] for s in second[1]}, {'a': 0., 'b': 0.})




if __name__ == "__main__":
    unittest.main()
