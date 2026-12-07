###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. See COPYRIGHT.md and LICENSE.md.
###############################################################################
"""Optional numeric recourse feedback for auxiliary-master RENS widening.

No model traversal, probability reweighting, or additional scenario solves.
The collector is installed only when feedback-selected widening is enabled.
"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class GroupFeedback:
    iteration: int
    observation_iteration: int
    candidate_id: int
    scores: tuple


class GroupFeedbackCollector:
    """Exponentially weighted *observations*, aged by the main round counter.

Missing/infeasible evaluations do not add zero observations. A delayed raw
evaluation must match both x and eta of the preceding stabilized main round.
Keep only that immutable reference and one O(groups) weighted average.
"""

    def __init__(self, context, half_life=2., abs_tol=1e-6, rel_tol=1e-8):
        if not math.isfinite(half_life) or half_life <= 0:
            raise ValueError('Group feedback half-life must be positive and finite')
        if any(not math.isfinite(v) or v < 0 for v in (abs_tol, rel_tol)):
            raise ValueError('Group feedback tolerances must be finite and nonnegative')
        self.groups = context.eta_groups
        self.names = frozenset(s for _, members in self.groups for s in members)
        self.half_life, self.abs_tol, self.rel_tol = half_life, abs_tol, rel_tol
        self.iteration = self.observation_iteration = self.candidate_id = 0
        self.scores = (0.,)*len(self.groups)
        self.weight = 0.
        self.pending = None
        self.stats = dict(observations=0, iteration=0, observation_iteration=0,
                          candidate_id=0, scores=self.scores)

    def observe(self, candidate, results, iteration):
        if iteration < self.iteration:
            raise ValueError('Group feedback main iteration cannot decrease')
        self.iteration = iteration
        self.stats['iteration'] = iteration
        raw = False
        if candidate.phase in ('lp', 'mip'):
            self.pending = None
            if (candidate.source == 'stabilized_master' and candidate.screening_values
                    and candidate.screening_eta_values):
                self.pending = (candidate.screening_values, candidate.screening_eta_values, iteration)
            raw = (candidate.source == 'master' and not candidate.screening_values
                   and not candidate.screening_eta_values)
        elif candidate.source == 'master_evaluation':
            pending, self.pending = self.pending, None
            raw = (pending is not None and pending == (candidate.values, candidate.eta_values, iteration)
                   and not candidate.screening_values and not candidate.screening_eta_values)
        if not raw or iteration <= self.observation_iteration or candidate.master_cost is None:
            return False
        by_name = {r.scenario_id: r for r in results}
        if (len(results) != len(self.names) or set(by_name) != self.names
                or len(candidate.eta_values) != len(self.groups)
                or any(r.candidate_id != candidate.candidate_id or r.status.value != 'optimal'
                       or r.objective is None or not math.isfinite(r.objective) for r in results)):
            return False
        # Certificates are already probability-weighted, in minimization sense.
        # Sum a shared eta's members before taking the positive part.
        actual = tuple(sum(by_name[s].objective for s in members) for _, members in self.groups)
        evaluated = candidate.master_cost + sum(actual)
        estimated = candidate.master_cost + sum(candidate.eta_values)
        if not all(math.isfinite(v) for v in (*actual, *candidate.eta_values, evaluated, estimated)):
            return False
        scale = max(1., abs(evaluated), abs(estimated))
        floor = self.abs_tol + self.rel_tol*scale
        sample = tuple((q-eta)/scale if q-eta > floor else 0.
                       for q, eta in zip(actual, candidate.eta_values))
        decay = 2.**(-(iteration-self.observation_iteration)/self.half_life)
        weight = self.weight*decay
        self.scores = tuple((weight*old+new)/(weight+1.) for old, new in zip(self.scores, sample))
        self.weight = weight+1.
        self.observation_iteration, self.candidate_id = iteration, candidate.candidate_id
        self.stats.update(observations=self.stats['observations']+1,
                          observation_iteration=iteration, candidate_id=self.candidate_id,
                          scores=self.scores)
        return True

    def snapshot(self):
        return GroupFeedback(self.iteration, self.observation_iteration, self.candidate_id, self.scores)


def select_feedback_group(feedback, max_age=5, rel_tol=1e-8):
    """Largest persistent normalized deficit; ties use canonical eta order."""
    if (feedback is None or not feedback.candidate_id
            or feedback.iteration-feedback.observation_iteration > max_age
            or not feedback.scores):
        return None
    index = max(range(len(feedback.scores)), key=feedback.scores.__getitem__)
    return index if feedback.scores[index] > rel_tol else None
