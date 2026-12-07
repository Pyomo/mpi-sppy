###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""The synchronous master must service the hub's entire cancelled reply."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pyomo.environ as pyo

from mpisppy.opt.lshaped_driver import MasterOutcome, _finish_master, master_driver
from mpisppy.opt.lshaped_models import LShapedMasterBase, LShapedMasterModel
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.master import (
    MasterBuildContext,
    MasterDescriptor,
    MasterSolverState,
)


def attach_master_lifecycle(owner):
    """Use today's model-owner methods in the transport-only driver fixtures."""
    for name in ('initialize_master', 'apply_cut_update', 'retain_incumbent'):
        setattr(owner, name, MethodType(getattr(LShapedMasterBase, name), owner))
    owner.published_bound = MethodType(LShapedMasterModel.published_bound, owner)
    owner.solver_state.iteration = 0
    owner.context = MasterBuildContext(tuple(owner.descriptor.eta_variables),
        tuple(owner.descriptor.first_stage_variables), {}, (), True, 0.)
    return owner


class TestLPTimeBudget(unittest.TestCase):
    def test_budget_changes_domains_before_next_solve_without_solver_limit(self):
        class ReachedSolve(Exception):
            pass

        for limit, prior, elapsed, prepared, expected_lp in (
                (None, 100., 100., False, True), (0., 0., 0., False, False),
                (5., 0., 4., False, True), (5., 0., 5., False, False),
                (5., 3., 1., False, True), (5., 3., 2., False, False),
                (5., 8., 0., False, False), (5., 8., 0., True, False),
                (5., 3., 1., True, True), (5., 3., 2., True, False)):
            with self.subTest(limit=limit, prior=prior, elapsed=elapsed, prepared=prepared):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(domain=pyo.Binary)
                model.obj = pyo.Objective(expr=model.x)
                descriptor = MasterDescriptor(model, {'ROOT:0': model.x}, {},
                                              actual_cost=lambda: model.x.value)
                state = MasterSolverState(descriptor, 'highs')
                owner = SimpleNamespace(options={'lp_time_limit': limit},
                    initialize_master=lambda: descriptor, prepare_solver=lambda: state,
                    lshaped_diagnostics={}, start_time=500.-prior)
                if prepared:
                    owner.options['_lp_deadline'] = 100. + max(0., limit-prior)
                    # A freshly constructed master owner must not restart the
                    # deadline passed through preparation, even on a new clock.
                    owner.start_time = 500.
                master = SimpleNamespace(opt=owner, progress=lambda: None,
                    take_controls=lambda: [])
                now = [100.]
                def initialize():
                    now[0] += elapsed
                def solve(owner):
                    self.assertEqual(getattr(state, 'lp_phase', False), expected_lp)
                    self.assertEqual(model.x.is_binary(), not expected_lp)
                    self.assertEqual(model.x.bounds, (0, 1))
                    self.assertNotIn('time_limit', state.effective_solver_options())
                    raise ReachedSolve()
                with patch('mpisppy.opt.lshaped_driver.time.monotonic', side_effect=lambda: now[0]), \
                     patch('mpisppy.opt.lshaped_driver.time.perf_counter', side_effect=lambda: now[0]+400.), \
                     patch('mpisppy.opt.lshaped_driver.SynchronousStabilizer',
                           return_value=SimpleNamespace(initialize=initialize)), \
                     patch('mpisppy.opt.lshaped_driver.next_proposal', return_value=None), \
                     patch('mpisppy.opt.lshaped_driver.solve_master', side_effect=solve):
                    with self.assertRaises(ReachedSolve):
                        master_driver(master)


class TestMasterShutdown(unittest.TestCase):
    def test_stop_and_peer_drain_during_cut_application_ack_are_preserved(self):
        for improves in (False, True):
            with self.subTest(improves=improves):
                model = pyo.ConcreteModel()
                model.x = pyo.Var(bounds=(0, 3), initialize=1.)
                model.eta = pyo.Var(initialize=0.)
                model.obj = pyo.Objective(expr=model.x + model.eta)
                descriptor = MasterDescriptor(model, {'ROOT:0': model.x}, {'a': model.eta},
                                              actual_cost=lambda: model.x.value)
                controls, events = [], []
                ack_started = False
                ack_polls = polls = 0
                result = dict(termination=None, iterations=1, incumbent_id=1 if improves else None,
                              inner_bound=6. if improves else None, outer_bound=0.,
                              first_stage=[1.] if improves else None)
                stopped_result = dict(result, termination='time_limit')
                state = SimpleNamespace(lp_phase=False,
                    install_cut=lambda cut: events.append('install'),
                    finish_lp_phase=lambda: events.append('finish_lp'),
                    set_incumbent=lambda *args, **kwargs: events.append('incumbent'))
                owner = SimpleNamespace(descriptor=descriptor, options={'lp_max_iter': 0},
                    initial_cuts=(), is_minimizing=True, solver_state=state,
                    prepare=lambda: descriptor, prepare_solver=lambda: state)
                attach_master_lifecycle(owner)

                def progress():
                    nonlocal polls, ack_polls
                    polls += 1
                    if polls > 8:
                        raise AssertionError('Lost hub_drained during application-ACK drain')
                    if ack_started:
                        ack_polls += 1
                        if ack_polls == 1:
                            controls.append(dict(kind='stop', result=stopped_result))
                        elif ack_polls == 2:
                            controls.append(dict(kind='hub_drained'))
                    return {}, False

                def take_controls():
                    messages = controls[:]
                    controls.clear()
                    return messages

                def receive_evaluation():
                    controls.append(dict(kind='continue', result=result, cut_update_id=1))
                    cut = CutRecord('runtime', 'a', 1, 2., ('ROOT:0',), (-1.,), (('a', -1.),))
                    return (cut,), (dict(scenario_id='a', objective=5.),)

                def send_control(message):
                    nonlocal ack_started
                    events.append(message['kind'])
                    if message['kind'] == 'cuts_applied':
                        ack_started = True
                    else:
                        self.assertEqual(message, dict(kind='stopped', outer_bound=0.))
                        if improves:
                            self.assertEqual(dict(owner.best_master_solution), {'x': 1., 'eta': 5.})
                            model.x.set_value(2.)
                            model.eta.set_value(-1.)

                master = SimpleNamespace(opt=owner, reference=None, progress=progress, take_controls=take_controls,
                    publish_candidate=lambda candidate: None, receive_evaluation=receive_evaluation,
                    send_control=send_control)
                with patch('mpisppy.opt.lshaped_driver.next_proposal', return_value=None), \
                     patch('mpisppy.opt.lshaped_driver.solve_master',
                           return_value=MasterOutcome('optimal', 0., True)), \
                     patch('mpisppy.opt.lshaped_driver._control_idle', side_effect=(False, False, True)), \
                     patch('mpisppy.opt.lshaped_driver._pause'):
                    master_driver(master)
                self.assertIs(master.result, stopped_result)
                self.assertEqual(events, ['install', 'cuts_applied'] +
                                 (['incumbent'] if improves else []) + ['stopped', 'finish_lp'])
                if improves:
                    self.assertEqual((model.x.value, model.eta.value), (1., 5.))

    def test_peer_drain_precedes_stopped_and_snapshot_restore(self):
        events, controls = [], []
        polls = 0
        stopped = False
        saved = (("x", 3.),)

        def progress():
            nonlocal polls
            polls += 1
            if polls > 7:
                raise AssertionError("Shutdown failed to finish")
            if polls == 5:
                controls.append(dict(kind="hub_drained"))
            # The master's messages drain early. Incoming cancelled cuts keep
            # arriving until poll five; the stopped ACK arrives on poll seven.
            return {}, polls == 1 or (stopped and polls < 7)

        def take_controls():
            messages = controls[:]
            controls.clear()
            return messages

        def send_control(message):
            nonlocal stopped
            self.assertEqual(polls, 5)
            self.assertEqual(message, dict(kind="stopped", outer_bound=2.))
            stopped = True
            events.append("stopped")

        def restore(values):
            self.assertEqual(polls, 7)
            self.assertIs(values, saved)
            events.append("restore")

        owner = SimpleNamespace(
            solver_state=SimpleNamespace(finish_lp_phase=lambda: events.append("finish_lp")),
            best_master_solution=saved,
            validation_cache=SimpleNamespace(restore=restore))
        master = SimpleNamespace(opt=owner, reference=None, progress=progress, take_controls=take_controls,
                                 send_control=send_control)
        result = dict(termination="time_limit", incumbent_id=1)
        with patch("mpisppy.opt.lshaped_driver._pause"):
            _finish_master(master, dict(kind="stop", result=result), latest_bound=2.)
        self.assertEqual(events, ["stopped", "finish_lp", "restore"])
        self.assertIs(master.result, result)

    def test_early_peer_drain_preserves_current_candidate_incumbent(self):
        model = pyo.ConcreteModel()
        model.x = pyo.Var(bounds=(0, 3), initialize=1.)
        model.eta = pyo.Var(initialize=0.)
        model.aux = pyo.Var(initialize=7.)
        model.row = pyo.Constraint(expr=model.aux >= model.x)
        model.obj = pyo.Objective(expr=model.x + model.eta)
        descriptor = MasterDescriptor(model, {"ROOT:0": model.x}, {"a": model.eta},
                                      actual_cost=lambda: model.x.value)
        controls, events = [], []
        polls = receives = 0
        result = dict(termination="iteration_limit", iterations=1, incumbent_id=1,
                      inner_bound=6., outer_bound=0., first_stage=[1.])
        state = SimpleNamespace(lp_phase=False,
            finish_lp_phase=lambda: events.append("finish_lp"),
            set_incumbent=lambda *args, **kwargs: events.append("incumbent"))
        owner = SimpleNamespace(descriptor=descriptor, options={"lp_max_iter": 0},
            initial_cuts=(), is_minimizing=True, solver_state=state,
            prepare=lambda: descriptor, prepare_solver=lambda: state)
        attach_master_lifecycle(owner)

        def progress():
            nonlocal polls
            polls += 1
            if polls > 5:
                raise AssertionError("An already-received drain notification was lost")
            return {}, False

        def take_controls():
            messages = controls[:]
            controls.clear()
            return messages

        def receive_evaluation():
            nonlocal receives
            receives += 1
            if receives == 1:
                # Transport has received/ACKed the payloads and stop, but its
                # earlier candidate-ACK read was stale. The assembled reply
                # remains withheld until the next receive_evaluation call.
                controls.append(dict(kind="stop", result=result))
                return None
            self.assertEqual(receives, 2)
            # The hub can confirm its senders drained before the master driver
            # has been handed that already-acknowledged evaluation.
            controls.append(dict(kind="hub_drained"))
            return (), (dict(scenario_id="a", objective=5.),)

        def send_control(message):
            self.assertEqual(message, dict(kind="stopped", outer_bound=0.))
            self.assertEqual(dict(owner.best_master_solution), {"x": 1., "eta": 5., "aux": 7.})
            events.append("stopped")
            # Finalization must restore the certified snapshot, including its
            # recourse eta, even if model values subsequently change.
            model.x.set_value(2.)
            model.eta.set_value(-1.)
            model.aux.set_value(9.)

        master = SimpleNamespace(opt=owner, reference=None, progress=progress, take_controls=take_controls,
            publish_candidate=lambda candidate: None, receive_evaluation=receive_evaluation,
            send_control=send_control)
        with patch("mpisppy.opt.lshaped_driver.next_proposal", return_value=None), \
             patch("mpisppy.opt.lshaped_driver.solve_master",
                   return_value=MasterOutcome("optimal", 0., True)), \
             patch("mpisppy.opt.lshaped_driver._pause"):
            master_driver(master)
        self.assertEqual(receives, 2)
        self.assertEqual(events, ["incumbent", "stopped", "finish_lp"])
        self.assertEqual(owner.best_candidate_id, 1)
        self.assertEqual((model.x.value, model.eta.value, model.aux.value), (1., 5., 7.))
        self.assertIs(master.result, result)


if __name__ == '__main__':
    unittest.main()
