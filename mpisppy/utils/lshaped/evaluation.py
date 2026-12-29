###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Scoped, read-only evaluation metadata for L-shaped subproblem extensions."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class LShapedEvaluationContext:
    """One logical point evaluation; ``evaluation_id`` is opaque and run-local."""

    evaluation_id: tuple
    candidate_id: int | None
    source: str
    phase: str


@dataclass
class _Frame:
    context: LShapedEvaluationContext
    children: int = 0
    solving: bool = False


class EvaluationContextState:
    """Allocate IDs at batch boundaries, never at individual scenario solves.

    Separate startup/runtime/local counters keep uneven scenario ownership and
    direct oracle calls from perturbing the distributed evaluation sequence.
    Nested scopes use child IDs and leave the outer sequence untouched.
    """

    def __init__(self, rank):
        self.local_namespace = f'local:{rank}'
        self._sequences = {}
        self._frame = None

    @contextmanager
    def scope(self, source, candidate_id=None, *, namespace='runtime', reuse=False):
        previous = self._frame
        # Scenario calls reuse the surrounding batch. A new oracle evaluation
        # invoked from inside an extension solve is a nested evaluation instead.
        if reuse and previous is not None and not previous.solving:
            yield previous.context
            return
        if previous is None:
            sequence = self._sequences.get(namespace, 0) + 1
            self._sequences[namespace] = sequence
            evaluation_id = (namespace, sequence)
        else:
            previous.children += 1
            evaluation_id = (*previous.context.evaluation_id,
                             self.local_namespace, previous.children)
        context = LShapedEvaluationContext(evaluation_id, candidate_id, source, 'recourse')
        self._frame = _Frame(context)
        try:
            yield context
        finally:
            self._frame = previous

    @contextmanager
    def solve(self, model, phase):
        # Low-level standalone solves still get context. Production paths enter
        # a batch scope first, including workers that own no scenarios.
        source = 'wait_and_see' if phase == 'wait_and_see' else 'external'
        with self.scope(source, namespace=self.local_namespace, reuse=True) as context:
            metadata = model._mpisppy_data
            missing = object()
            previous = getattr(metadata, 'lshaped_evaluation_context', missing)
            previous_phase = getattr(metadata, 'lshaped_phase', missing)
            metadata.lshaped_phase = phase
            metadata.lshaped_evaluation_context = replace(context, phase=phase)
            frame = self._frame
            frame.solving = True
            try:
                yield metadata.lshaped_evaluation_context
            finally:
                frame.solving = False
                if previous is missing:
                    del metadata.lshaped_evaluation_context
                else:
                    metadata.lshaped_evaluation_context = previous
                    if previous_phase is missing:
                        del metadata.lshaped_phase
                    else:
                        metadata.lshaped_phase = previous_phase


def evaluation_scope(owner, source, candidate_id=None, *, namespace='startup', reuse=False):
    """No context is needed for oracle-only use without an SPOpt solve owner."""
    if owner is None:
        return nullcontext()
    return owner._evaluation_context.scope(source, candidate_id, namespace=namespace, reuse=reuse)


def evaluation_source(source):
    """Normalize wire labels to stable extension-facing point categories."""
    if source == 'master_evaluation':
        return 'master'
    if source in ('master', 'stabilized_master', 'rens', 'rins', 'local_search',
                  'startup_reference', 'startup_centered_xbar', 'reference_refresh'):
        return source
    return 'external'
