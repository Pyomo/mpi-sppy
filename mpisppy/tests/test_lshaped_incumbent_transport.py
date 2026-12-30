"""Focused polling tests; large-payload exercises run with three MPI ranks."""

import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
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
    def test_stop_is_sent_once_directly_to_every_replica(self):
        comm = Mock(spec=['rank', 'isend'])
        comm.rank = 0
        link = IncumbentEvaluationLink(comm, 3, 2)
        link.stop()
        link.stop()
        self.assertEqual([call.kwargs for call in comm.isend.call_args_list],
                         [dict(dest=rank, tag=CONTROL) for rank in (5, 6, 7)])
        self.assertTrue(all(call.args == (('stop',),) for call in comm.isend.call_args_list))

    def test_warmup_local_queues_are_independent_and_allow_empty_ranks(self):
        for counts in ((2, 2), (2, 0), (0, 2)):
            with self.subTest(counts=counts):
                finished = Barrier(2)
                second_started = Event()
                stopped = [None, None]
                calls = [[], []]

                def run(rank):
                    comm = Mock(spec=['improbe'])
                    comm.improbe.return_value = None
                    link = IncumbentEvaluationLink(comm, 2, 1)
                    spoke = empty_spoke(link)
                    spoke.cylinder_rank = rank
                    owner = spoke.opt
                    owner.local_scenario_names = [f's{i}' for i in range(counts[rank])]
                    owner._replica_startup_values = {name: (1.,) for name in owner.local_scenario_names}
                    owner._evaluation_context = EvaluationContextState(rank)

                    def evaluate(index, candidate_id, values):
                        calls[rank].append(index)
                        if counts == (2, 2):
                            if rank == 0 and index == 0:
                                self.assertTrue(second_started.wait(3.),
                                    'Worker second solve waited for leader first solve')
                            elif rank == 1 and index == 1:
                                second_started.set()

                    def allreduce(value, op):
                        stopped[rank] = value
                        finished.wait(timeout=5.)
                        return any(stopped)

                    owner.oracle = SimpleNamespace(evaluate_scenario=evaluate)
                    # No bcast: there is one completion collective after local work.
                    spoke.cylinder_comm = SimpleNamespace(allreduce=allreduce)
                    LShapedIncumbentSpoke._warm_solvers(spoke)
                    self.assertFalse(link.stopping)
                    self.assertEqual(owner._replica_startup_values, {})

                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [pool.submit(run, rank) for rank in (0, 1)]
                    for future in futures:
                        future.result(timeout=10.)
                self.assertEqual(calls, [list(range(count)) for count in counts])

    def test_each_warmup_rank_checks_deadline_between_local_solves(self):
        for rank in (0, 1):
            with self.subTest(rank=rank):
                comm = Mock(spec=['improbe'])
                comm.improbe.return_value = None
                link = IncumbentEvaluationLink(comm, 2, 1)
                spoke = empty_spoke(link)
                spoke.cylinder_rank = rank
                owner = spoke.opt
                owner.local_scenario_names = ['a', 'b']
                owner._replica_startup_values = dict(a=(1.,), b=(1.,))
                owner._evaluation_context = EvaluationContextState(rank)
                owner.oracle = Mock(spec=['evaluate_scenario'])
                owner.oracle.evaluate_scenario.side_effect = lambda *args: owner.options.update(_solve_deadline=0.)
                spoke.cylinder_comm = SimpleNamespace(allreduce=lambda value, op: value)
                LShapedIncumbentSpoke._warm_solvers(spoke)
                owner.oracle.evaluate_scenario.assert_called_once_with(0, 0, (1.,))
                self.assertTrue(link.stopping)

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
        for rank in (0, 1):
            with self.subTest(rank=rank):
                control, request = matched_request((False, None), (False, None), (True, ('stop',)))
                comm = Mock(spec=['improbe'])
                comm.improbe.return_value = control
                link = IncumbentEvaluationLink(comm, 2, 1)
                spoke = empty_spoke(link)
                spoke.cylinder_rank = rank
                owner = spoke.opt
                owner.local_scenario_names = ['s']
                owner._replica_startup_values = {'s': (1.,)}
                owner._evaluation_context = EvaluationContextState(rank)
                owner.oracle = Mock(spec=['evaluate_scenario'])
                spoke.cylinder_comm = SimpleNamespace(allreduce=lambda value, op: value)
                LShapedIncumbentSpoke._warm_solvers(spoke)
                owner.oracle.evaluate_scenario.assert_not_called()
                self.assertTrue(link.stopping)
                self.assertTrue(link.stop_received)
                self.assertEqual(request.test.call_count, 3)
                request.wait.assert_not_called()

    def test_leader_announces_stop_consumed_during_warmup(self):
        finish, _ = matched_request((True, ('finish', None)))
        comm = Mock(spec=['improbe', 'isend'])
        comm.improbe.return_value = finish
        link = IncumbentEvaluationLink(comm, 2, 1)
        link.stop_received = link.stopping = True
        spoke = empty_spoke(link)
        LShapedIncumbentSpoke.main(spoke)
        self.assertEqual([call.args[0] for call in spoke.cylinder_comm.bcast.call_args_list],
                         [('stop',), ('finish', None)])
        comm.improbe.assert_called_once_with(source=0, tag=CONTROL)

    def test_worker_drains_its_stop_before_following_finish(self):
        stop, request = matched_request((False, None), (True, ('stop',)))
        comm = Mock(spec=['improbe', 'isend'])
        comm.improbe.return_value = stop
        link = IncumbentEvaluationLink(comm, 2, 1)
        spoke = empty_spoke(link)
        spoke.cylinder_rank = 1
        spoke.cylinder_comm.bcast.side_effect = [('stop',), ('finish', None)]
        LShapedIncumbentSpoke.main(spoke)
        self.assertTrue(link.stop_received)
        self.assertEqual(request.test.call_count, 2)
        self.assertEqual(link.receives, {})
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
