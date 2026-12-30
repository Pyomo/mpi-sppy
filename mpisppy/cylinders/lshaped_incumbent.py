"""Independent incumbent evaluation with hub-owned certification and cut pools.

The private communicator separates these messages from wheel/RMA traffic.
Masters publish jobs directly, so the evaluator keeps working while the hub
solves a separation point. Each replica sends results to its matching hub
owner; only the final retained incumbent's primal values cross that link.
"""

import math
import time
from dataclasses import replace

import pyomo.environ as pyo
from pyomo.core.base.componentuid import ComponentUID

from mpisppy import MPI, global_toc
from mpisppy.cylinders.spoke import Spoke
from mpisppy.utils.lshaped.evaluation import evaluation_scope
from mpisppy.utils.lshaped.protocol import LShapedProtocolError


JOB, CONTROL, RESULT, FINISHED = range(4)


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
        self.remote_winner = None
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

    def submit(self, candidate):
        if candidate.phase == 'incumbent':
            self.send(candidate, self.replica_base, JOB)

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

    def ready(self, candidate, cylinder_comm):
        if candidate.phase != 'incumbent':
            return True
        return cylinder_comm.allreduce(candidate.candidate_id in self.results, op=MPI.LAND)

    def take(self, candidate, owner):
        results, seconds = self.results.pop(candidate.candidate_id)
        owner.record_evaluations(candidate, results)
        return results, seconds

    def release(self, candidate, retained):
        if retained:
            self.remote_winner = candidate.candidate_id
        if self.comm.rank == 0:
            self.send(('release', candidate.candidate_id, retained), self.replica_base, CONTROL)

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

    def finish(self, owner, cylinder_comm):
        """Drain discarded replies and restore only the globally winning primal."""
        if not self.finishing and self.comm.rank == 0:
            self.send(('finish', self.remote_winner), self.replica_base, CONTROL)
        self.finishing = True
        self.progress()
        if not cylinder_comm.allreduce(self.finished is not None, op=MPI.LAND):
            return False
        winner, snapshots = self.finished
        if winner != self.remote_winner:
            raise LShapedProtocolError('Incumbent evaluator returned the wrong final solution')
        if winner is not None:
            if set(snapshots) != set(owner.local_scenario_names):
                raise LShapedProtocolError('Incomplete retained incumbent scenario solution')
            # Row-generation extensions may differ between replicas. Resolve
            # by CUID, never by variable traversal order or object identity.
            for name, values in snapshots.items():
                model = owner.local_scenarios[name]
                cache = pyo.ComponentMap()
                for cuid, value in values:
                    variable = ComponentUID(cuid).find_component_on(model)
                    if variable is None or not variable.is_variable_type():
                        raise LShapedProtocolError(
                            f'Incumbent evaluator variable {name}:{cuid} is absent from the hub model')
                    cache[variable] = value
                if any(v not in cache for v in owner._snapshot_variables[name]):
                    raise LShapedProtocolError('Incomplete retained incumbent variable snapshot')
                model._mpisppy_data.best_solution_cache = cache
                model._mpisppy_data.best_solution_inner_bound = None
            owner._pending_replica_solution = False
        self.results.clear()
        return not self.progress_sends()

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
        pending, snapshots = {}, {}
        retained_id, retained = None, None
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
                            if not stopping:
                                if source in pending:
                                    raise LShapedProtocolError('Multiple queued jobs from one master')
                                candidate.validate(owner.context)
                                if candidate.phase != 'incumbent' or (
                                        candidate.candidate_id % link.master_count != source-link.hub_size):
                                    raise LShapedProtocolError('Invalid incumbent evaluation request')
                                pending[source] = candidate
                    if time.monotonic() >= owner.options.get('_solve_deadline', math.inf):
                        stopping = True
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
                pending.clear()
            elif kind == 'release':
                _, candidate_id, keep = command
                snapshot = snapshots.pop(candidate_id, None)
                if keep:
                    if snapshot is None:
                        raise LShapedProtocolError('Accepted incumbent has no retained primal')
                    retained_id, retained = candidate_id, snapshot
                    stats['retained_candidate_id'] = candidate_id
            elif kind == 'finish':
                winner = command[1]
                if winner is not None and winner != retained_id:
                    raise LShapedProtocolError('Final incumbent is not retained on evaluator')
                # The hub keeps receiving until FINISHED. Drain earlier results
                # first: different tags may complete out of order, and a final
                # acknowledgment must not strand an unmatched large result.
                for request in link.requests:
                    request.Wait()
                link.requests.clear()
                link.send((winner, retained if winner is not None else None),
                          self.cylinder_rank, FINISHED)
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
                if candidate.incumbent_eligible and all(r.status.value == 'optimal' for r in results):
                    if owner._snapshot_names is None:
                        owner._snapshot_names = {
                            name: tuple(str(ComponentUID(v)) for v in variables)
                            for name, variables in owner._snapshot_variables.items()}
                    snapshots[candidate.candidate_id] = {
                        name: tuple(zip(owner._snapshot_names[name], (v.value for v in variables)))
                        for name, variables in owner._snapshot_variables.items()}
                link.send((candidate.candidate_id, results, seconds), self.cylinder_rank, RESULT)
            else:
                raise LShapedProtocolError('Unknown incumbent evaluator command')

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
