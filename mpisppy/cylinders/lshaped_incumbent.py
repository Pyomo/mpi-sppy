"""Independent incumbent certification and retention with hub-owned cut pools.

The private communicator separates these messages from wheel/RMA traffic.
Masters publish jobs directly, so the evaluator keeps working while the hub
solves a separation point. Each replica sends results to its matching hub
owner. Certified bounds travel separately; scenario primals stay on the spoke.
"""

import math
import time
from dataclasses import asdict, dataclass, replace

from mpisppy import MPI, global_toc
from mpisppy.cylinders.spoke import Spoke
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.lshaped.protocol import (
    LShapedProtocolError, MasterCandidate, ScenarioCertificate, validate_statuses,
)


JOB, CONTROL, RESULT, FINISHED, CERTIFICATE, RECEIPT = range(6)


@dataclass(frozen=True)
class IncumbentCertificate:
    candidate: MasterCandidate
    objective: float  # Internal minimization sense, including master-owned cost.
    scenarios: tuple


class IncumbentEvaluationLink:
    """Process-local endpoint. At most one job per producing master is live."""

    def __init__(self, comm, hub_size, master_count):
        self.comm = comm
        self.hub_size = hub_size
        self.master_count = master_count
        self.replica_base = hub_size + master_count
        self.requests = []
        self.receives = {}
        self.results = {}
        self.certificates = []
        self.last_certificate_id = None
        self.pending_candidate = None
        self.pending_snapshot = None
        self.stopping = self.finishing = False
        self.stop_received = False
        self.finished = None

    def send(self, value, destination, tag):
        self.requests.append(self.comm.isend(value, dest=destination, tag=tag))

    def progress_sends(self):
        self.requests[:] = [r for r in self.requests if not r.Test()]
        return bool(self.requests)

    def poll(self, source, tag):
        """Return a completed object without waiting for its payload to arrive.

        A matched probe determines the actual pickle size, avoiding both a
        blocking recv after Iprobe and object irecv's fixed default buffer.
        Keep one request per source/tag to preserve message order and buffer
        ownership while other channels and solver work continue.
        """
        key = source, tag
        request = self.receives.get(key)
        if request is None:
            message = self.comm.improbe(source=source, tag=tag)
            if message is None:
                return None
            request = self.receives[key] = message.irecv()
        complete, value = request.test()
        if not complete:
            return None
        del self.receives[key]
        return value

    def submit(self, candidate, owner):
        if candidate.phase == 'incumbent':
            if self.pending_candidate is not None:
                raise LShapedProtocolError('Unacknowledged incumbent evaluator request')
            self.pending_candidate = candidate.candidate_id
            self.pending_snapshot = (owner.validation_cache.snapshot()
                                     if candidate.incumbent_eligible else None)
            self.send(candidate, self.replica_base, JOB)

    def progress_master(self, owner):
        """Retain a producer snapshot without touching a newer loaded solution."""
        reply = self.poll(self.replica_base, RECEIPT)
        if reply is not None:
            candidate_id, certificate = reply
            if candidate_id != self.pending_candidate:
                raise LShapedProtocolError('Unexpected incumbent certification receipt')
            if certificate is not None:
                owner.retain_replica_incumbent(certificate, self.pending_snapshot)
            self.pending_candidate = self.pending_snapshot = None
        return self.progress_sends() or self.pending_candidate is not None

    def take_certificates(self, cylinder_comm):
        certificates, self.certificates = self.certificates, []
        return cylinder_comm.bcast(certificates if self.comm.rank == 0 else None, root=0)

    def progress(self):
        self.progress_sends()
        source = self.replica_base + self.comm.rank
        while (value := self.poll(source, RESULT)) is not None:
            candidate_id, results, seconds = value
            if candidate_id in self.results:
                raise LShapedProtocolError('Duplicate incumbent evaluator result')
            self.results[candidate_id] = results, seconds
        if self.finished is None:
            self.finished = self.poll(source, FINISHED)
        if self.comm.rank == 0:
            while (certificate := self.poll(self.replica_base, CERTIFICATE)) is not None:
                self.certificates.append(certificate)
                self.last_certificate_id = certificate.candidate.candidate_id

    def ready(self, candidate, cylinder_comm):
        if candidate.phase != 'incumbent':
            return True
        return cylinder_comm.allreduce(candidate.candidate_id in self.results, op=MPI.LAND)

    def take(self, candidate, owner):
        results, seconds = self.results.pop(candidate.candidate_id)
        owner.record_evaluations(candidate, results)
        return results, seconds

    def stop(self):
        if not self.stopping and self.comm.rank == 0:
            # Warm-up queues run independently, including when the replica
            # leader is inside a long solve. Each rank must receive stop itself.
            for destination in range(self.replica_base, self.replica_base+self.hub_size):
                self.send(('stop',), destination, CONTROL)
        self.stopping = True

    def poll_stop(self):
        """Poll the one stop notification sent to each replica rank."""
        if not self.stop_received:
            command = self.poll(0, CONTROL)
            if command is not None:
                if command != ('stop',):
                    raise LShapedProtocolError('Expected incumbent evaluator stop notification')
                self.stop_received = True
        return self.stop_received

    def finish(self, cylinder_comm):
        """Drain results and certificates; final acknowledgments contain no primal."""
        if not self.finishing and self.comm.rank == 0:
            self.send(('finish',), self.replica_base, CONTROL)
        self.finishing = True
        # Different tags can arrive out of order, including eagerly buffered
        # certificates. The final ID is a watermark: the leader must consume
        # every improvement before declaring the evaluator drained.
        complete = self.finished is not None
        if complete and self.comm.rank == 0:
            complete = self.last_certificate_id == self.finished[1] and not self.certificates
        if not cylinder_comm.allreduce(complete, op=MPI.LAND):
            return False
        self.results.clear()
        return not cylinder_comm.allreduce(self.progress_sends(), op=MPI.LOR)

    def finalize_owner(self, owner):
        """Select the winning owners after every cylinder has finished."""
        winner = None
        if self.comm.rank == 0:
            winner = (owner.spcomm.last_ib_idx, owner.spcomm.result['incumbent_id'])
        index, candidate_id = self.comm.bcast(winner, root=0)
        owner._solution_winner = index
        if self.hub_size <= self.comm.rank < self.replica_base:
            if index == self.master_count + 1:
                retained_id, snapshot = getattr(owner, '_replica_master_solution', (None, None))
                if (candidate_id % self.master_count == self.comm.rank - self.hub_size
                        and retained_id != candidate_id):
                    raise LShapedProtocolError('Winning incumbent has no producing-master snapshot')
                owner.best_master_solution = snapshot if retained_id == candidate_id else None
                owner.best_candidate_id = retained_id if retained_id == candidate_id else None
            elif owner.best_candidate_id != candidate_id:
                owner.best_master_solution = None
                owner.best_candidate_id = None
            owner._owns_final_solution = owner.best_master_solution is not None
        else:
            owner._owns_final_solution = index == owner.spcomm.strata_rank
        if getattr(self, 'replica_comm', MPI.COMM_NULL) != MPI.COMM_NULL:
            # Preparation's temporary communicator can now be freed. Writers
            # and denouement still need the equivalent, wheel-owned cylinder.
            owner.mpicomm = owner.spcomm.cylinder_comm
            owner.comms = {name: owner.mpicomm if comm == self.replica_comm else comm
                           for name, comm in owner.comms.items()}
        self.close()

    def close(self):
        # Shutdown has already stopped producers. Complete matched receives
        # too, even when a final control overtook a discarded job/result.
        for request in self.requests:
            request.Wait()
        for request in self.receives.values():
            request.wait()
        self.requests.clear()
        self.receives.clear()
        self.results.clear()
        self.finished = None
        if getattr(self, 'replica_comm', MPI.COMM_NULL) != MPI.COMM_NULL:
            self.replica_comm.Free()
        if self.comm != MPI.COMM_NULL:
            self.comm.Free()


class LShapedIncumbentSpoke(Spoke):
    """Scenario replicas serving raw-master and heuristic candidates only."""

    receive_fields = ()
    converger_spoke_char = 'E'

    def main(self):
        owner = self.opt
        link = owner.options['_incumbent_evaluation_link']
        owner.prepare()
        stats = owner.lshaped_diagnostics['incumbent_evaluator'] = dict(
            evaluations=0, solve_seconds=0., warmup_seconds=0.,
            local_scenarios=len(owner.local_scenario_names), retained_candidate_id=None)
        for name, data in zip(owner.local_scenario_names, owner.oracle.subproblem_data):
            owner.local_scenarios[name]._solver_plugin = data.solver
        if owner.extensions is not None:
            owner.extobject.iter0_post_solver_creation()
        started = time.perf_counter()
        self._warm_solvers()
        stats['warmup_seconds'] = time.perf_counter()-started
        if owner.extensions is not None:
            owner.extobject.post_iter0()
        pending = {}
        owner.best_candidate_id = None
        stopping, cursor = link.stopping, 0
        stop_announced = False
        while True:
            link.progress_sends()
            command = None
            if self.cylinder_rank == 0:
                # Control takes precedence, especially expiration/termination.
                # A stop consumed during local warm-up must still be announced
                # so every rank drains its notification before finalization.
                command = (('stop',) if link.stop_received and not stop_announced
                           else link.poll(0, CONTROL))
                if command is None and (0, CONTROL) not in link.receives:
                    for source in range(link.hub_size, link.replica_base):
                        candidate = link.poll(source, JOB)
                        if candidate is not None:
                            if stopping:
                                link.send((candidate.candidate_id, None), source, RECEIPT)
                            else:
                                if source in pending:
                                    raise LShapedProtocolError('Multiple queued jobs from one master')
                                candidate.validate(owner.context)
                                if candidate.phase != 'incumbent' or (
                                        candidate.candidate_id % link.master_count != source-link.hub_size):
                                    raise LShapedProtocolError('Invalid incumbent evaluation request')
                                pending[source] = candidate
                    if time.monotonic() >= owner.options.get('_solve_deadline', math.inf):
                        stopping = True
                        for source, candidate in pending.items():
                            link.send((candidate.candidate_id, None), source, RECEIPT)
                        pending.clear()
                    if pending and not stopping:
                        sources = list(range(link.hub_size, link.replica_base))
                        sources = sources[cursor:] + sources[:cursor]
                        source = next(s for s in sources if s in pending)
                        cursor = (source-link.hub_size+1) % link.master_count
                        command = ('evaluate', pending.pop(source))
            command = self.cylinder_comm.bcast(command, root=0)
            if command is None:
                time.sleep(.001)
                continue
            kind = command[0]
            if kind == 'stop':
                if self.cylinder_rank == 0:
                    link.stop_received = True
                while not link.poll_stop():
                    link.progress_sends()
                    time.sleep(.001)
                stop_announced = True
                stopping = True
                if self.cylinder_rank == 0:
                    for source, candidate in pending.items():
                        link.send((candidate.candidate_id, None), source, RECEIPT)
                pending.clear()
            elif kind == 'finish':
                # The hub keeps receiving until FINISHED. Drain earlier results
                # first: different tags may complete out of order, and a final
                # acknowledgment must not strand an unmatched large result.
                for request in link.requests:
                    request.Wait()
                link.requests.clear()
                link.send(('finished', owner.best_candidate_id), self.cylinder_rank, FINISHED)
                for request in link.requests:
                    request.Wait()
                link.requests.clear()
                self.result = {'termination': 'stopped'}
                return
            elif kind == 'evaluate':
                candidate = command[1]
                if owner.options.get('display_progress', False) and self.cylinder_rank == 0:
                    global_toc(f'L-shaped incumbent evaluator: evaluation {candidate.candidate_id} '
                               f'({candidate.source}) starting', True)
                owner._lshaped_iteration += 1
                if owner.extensions is not None:
                    owner.extobject.pre_solve_loop()
                started = time.perf_counter()
                results = owner.evaluate_local(candidate, store_cuts=False)
                seconds = time.perf_counter()-started
                stats['evaluations'] += 1
                stats['solve_seconds'] += seconds
                if owner.extensions is not None:
                    owner.extobject.post_solve_loop()
                # Independent solver cut sequences must not collide with hub rows.
                results = tuple(replace(r, cut=replace(r.cut, cut_id='incumbent:'+r.cut.cut_id))
                                if r.cut is not None else r for r in results)
                certificate = self.certify(candidate, results)
                if self.cylinder_rank == 0:
                    if certificate is not None:
                        link.send(certificate, 0, CERTIFICATE)
                    source = link.hub_size + candidate.candidate_id % link.master_count
                    link.send((candidate.candidate_id, certificate), source, RECEIPT)
                link.send((candidate.candidate_id, results, seconds), self.cylinder_rank, RESULT)
            else:
                raise LShapedProtocolError('Unknown incumbent evaluator command')

    def certify(self, candidate, local_results):
        """Certify on the scenario owners and retain only an improving primal."""
        owner = self.opt
        local = tuple(ScenarioCertificate(r.scenario_id, r.candidate_id, r.status, r.objective)
                      for r in local_results)
        results = tuple(r for group in self.cylinder_comm.allgather(local) for r in group)
        validate_statuses([dict(asdict(r), status=r.status.value) for r in results],
                          owner.context, candidate.candidate_id)
        if not candidate.incumbent_eligible or any(r.status.value != 'optimal' for r in results):
            return None
        if candidate.master_cost is None:
            raise LShapedProtocolError('Incumbent evaluation requires actual master-owned cost')
        objective = candidate.master_cost + sum(r.objective for r in results)
        if not math.isfinite(objective):
            raise LShapedProtocolError('Nonfinite incumbent objective')
        external = objective if owner.is_minimizing else -objective
        if not owner.update_best_solution_if_improving(external):
            return None
        owner.best_candidate_id = candidate.candidate_id
        owner.lshaped_diagnostics['incumbent_evaluator']['retained_candidate_id'] = candidate.candidate_id
        return IncumbentCertificate(candidate, objective, results)

    def _warm_solvers(self):
        """Build local solver state while the main cylinder begins warm-up."""
        owner = self.opt
        if owner.options.get('startup_termination') is not None:
            return
        if self.cylinder_rank == 0:
            global_toc('L-shaped incumbent evaluator: preparing recourse at wait-and-see points', True)
        if owner.extensions is not None:
            owner.extobject.pre_solve_loop()
        link = owner.options['_incumbent_evaluation_link']
        with evaluation_scope(owner, 'startup_wait_and_see', 0, namespace='incumbent_startup'):
            for index, name in enumerate(owner.local_scenario_names):
                deadline = owner.options.get('_solve_deadline', math.inf)
                while (not link.poll_stop() and (0, CONTROL) in link.receives
                       and time.monotonic() < deadline):
                    link.progress_sends()
                    time.sleep(.001)
                if link.stop_received or time.monotonic() >= deadline:
                    link.stopping = True
                    break
                values = owner._replica_startup_values.get(name)
                if values is not None:
                    owner.oracle.evaluate_scenario(index, 0, values)
        # Coordinate only after all local queues have finished or stopped.
        link.stopping = self.cylinder_comm.allreduce(link.stopping, op=MPI.LOR)
        if owner.extensions is not None:
            owner.extobject.post_solve_loop()
        owner._replica_startup_values = {}
        if self.cylinder_rank == 0:
            global_toc('L-shaped incumbent evaluator: ready', True)

    def hub_finalize(self):
        if self.opt.extensions is not None:
            self.opt.extobject.post_everything()
