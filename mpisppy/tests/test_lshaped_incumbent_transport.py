"""Focused polling tests; large-payload exercises run with three MPI ranks."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mpisppy import MPI
from mpisppy.cylinders.lshaped_incumbent import (
    CONTROL, FINISHED, JOB, RESULT, IncumbentEvaluationLink, LShapedIncumbentSpoke,
)
from mpisppy.utils.lshaped.evaluation import EvaluationContextState


def matched_request(*answers):
    request = Mock(spec=['test', 'wait'])
    request.test.side_effect = answers
    message = Mock(spec=['irecv'])
    message.irecv.return_value = request
    return message, request


def empty_spoke(link):
    """No optimization needed to exercise the worker's finish handshake."""
    owner = SimpleNamespace(
        options={'_incumbent_evaluation_link': link}, prepare=Mock(),
        lshaped_diagnostics={}, local_scenario_names=[], extensions=None,
        oracle=SimpleNamespace(subproblem_data=[]),
    )
    cylinder = Mock(spec=['bcast'])
    cylinder.bcast.side_effect = lambda value, root: value
    return SimpleNamespace(opt=owner, cylinder_rank=0, cylinder_comm=cylinder,
                           _warm_solvers=Mock())


class TestIncumbentPolling(unittest.TestCase):
    def test_pending_payload_preserves_order_and_allows_other_channels(self):
        # An envelope is visible, but the sender is still inside a solver.
        first, request = matched_request((False, None), (False, None), (True, 'first'))
        control, _ = matched_request((True, ('stop',)))
        second, _ = matched_request((True, 'second'))
        comm = Mock(spec=['improbe'])  # Blocking probe/recv are deliberately absent.
        comm.improbe.side_effect = [first, control, second, None]
        link = IncumbentEvaluationLink(comm, 1, 1)
        self.assertIsNone(link.poll(2, RESULT))
        self.assertEqual(link.poll(0, CONTROL), ('stop',))
        self.assertIsNone(link.poll(2, RESULT))
        self.assertEqual(comm.improbe.call_count, 2)
        self.assertEqual(link.poll(2, RESULT), 'first')
        self.assertEqual(link.poll(2, RESULT), 'second')
        self.assertIsNone(link.poll(2, RESULT))
        request.wait.assert_not_called()
        self.assertEqual(link.receives, {})
        first.irecv.assert_called_once_with()

    def test_hub_progress_does_not_wait_for_matched_result(self):
        result, request = matched_request((False, None), (True, (7, ('cuts',), 1.5)))
        comm = Mock(spec=['improbe', 'rank'])
        comm.rank = 0
        comm.improbe.side_effect = [result, None, None, None]
        link = IncumbentEvaluationLink(comm, 1, 1)
        link.progress()
        self.assertEqual(link.results, {})
        link.progress()
        self.assertEqual(link.results, {7: (('cuts',), 1.5)})
        request.wait.assert_not_called()

    def test_close_completes_matched_discarded_job(self):
        job, request = matched_request((False, None))
        comm = Mock(spec=['improbe', 'Free'])
        comm.improbe.return_value = job
        link = IncumbentEvaluationLink(comm, 1, 1)
        self.assertIsNone(link.poll(1, JOB))
        link.close()
        request.wait.assert_called_once_with()
        comm.Free.assert_called_once_with()
        self.assertEqual(link.receives, {})

    def test_warmup_does_not_start_solve_while_stop_payload_is_pending(self):
        control, request = matched_request((False, None), (False, None), (True, ('stop',)))
        comm = Mock(spec=['improbe'])
        comm.improbe.return_value = control
        link = IncumbentEvaluationLink(comm, 1, 1)
        spoke = empty_spoke(link)
        owner = spoke.opt
        owner.local_scenario_names = ['s']
        owner._replica_startup_values = {'s': (1.,)}
        owner._evaluation_context = EvaluationContextState(0)
        owner.oracle = Mock(spec=['evaluate_scenario'])
        spoke.cylinder_comm = Mock(spec=['bcast', 'allreduce'])
        spoke.cylinder_comm.bcast.side_effect = lambda value, root: value
        spoke.cylinder_comm.allreduce.return_value = 1
        LShapedIncumbentSpoke._warm_solvers(spoke)
        owner.oracle.evaluate_scenario.assert_not_called()
        self.assertTrue(link.stopping)
        self.assertEqual(request.test.call_count, 3)
        request.wait.assert_not_called()

    def test_finish_acknowledges_only_after_prior_result_sends_complete(self):
        result_send = Mock(spec=['Wait', 'Test'])
        result_send.Test.return_value = False
        final_send = Mock(spec=['Wait'])
        control, _ = matched_request((False, None), (True, ('finish', None)))
        comm = Mock(spec=['improbe', 'isend'])
        comm.improbe.return_value = control
        link = IncumbentEvaluationLink(comm, 1, 1)
        link.requests.append(result_send)

        def send(value, dest, tag):
            result_send.Wait.assert_called_once_with()
            self.assertEqual((value, dest, tag), ((None, None), 0, FINISHED))
            return final_send

        comm.isend.side_effect = send
        spoke = empty_spoke(link)
        LShapedIncumbentSpoke.main(spoke)
        # While the finish payload is incomplete, no JOB channel is probed.
        comm.improbe.assert_called_once_with(source=0, tag=CONTROL)
        final_send.Wait.assert_called_once_with()
        self.assertEqual(link.requests, [])


def until(action):
    deadline = time.monotonic() + 30.
    while True:
        value = action()
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise AssertionError('Timed out polling incumbent transport')
        time.sleep(.001)


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three MPI ranks')
class TestIncumbentTransportMPI(unittest.TestCase):
    def test_large_objects_with_sender_outside_mpi(self):
        comm = MPI.COMM_WORLD.Dup()
        link = IncumbentEvaluationLink(comm, 1, 1)
        # Far larger than mpi4py's default unmatched object-irecv buffer.
        payload = bytes(range(256)) * 32768
        if comm.rank == 2:
            link.send((1, payload, 1.), 0, RESULT)
            link.send((2, payload[::-1], 2.), 0, RESULT)
            # Stand in for a native solve with no intervening MPI calls.
            time.sleep(.2)
            for request in link.requests:
                request.Wait()
            link.requests.clear()
        elif comm.rank == 1:
            link.send(('stop',), 0, CONTROL)
        else:
            self.assertEqual(until(lambda: link.poll(1, CONTROL)), ('stop',))
            self.assertEqual(until(lambda: link.poll(2, RESULT)), (1, payload, 1.))
            self.assertEqual(until(lambda: link.poll(2, RESULT)), (2, payload[::-1], 2.))
            self.assertEqual(link.receives, {})
        link.close()

    def test_shutdown_drains_large_discarded_result_before_final_ack(self):
        comm = MPI.COMM_WORLD.Dup()
        link = IncumbentEvaluationLink(comm, 1, 1)
        payload = b'x' * (8 * 1024 * 1024)
        if comm.rank == 2:
            link.send((1, payload, 1.), 0, RESULT)
            link.send((2, payload, 1.), 0, RESULT)
            LShapedIncumbentSpoke.main(empty_spoke(link))
        elif comm.rank == 0:
            # Termination can race with multiple large, discarded results.
            link.send(('finish', None), 2, CONTROL)

            def finished():
                link.progress()
                return link.finished

            self.assertEqual(until(finished), (None, None))
        # close also completes any result already matched when FINISHED arrived.
        link.close()
