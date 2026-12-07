"""Process-independent records for L-shaped separation.

Cuts use the canonical form ``constant + a*x + b*eta <= 0``. Objective and
eta values are in the internal minimization sense; eta is already weighted
by scenario probability. No Pyomo model or solver state belongs in a record.
"""

import math
from dataclasses import dataclass
from enum import Enum


class EvaluationStatus(str, Enum):
    OPTIMAL = "optimal"
    NEEDS_FEASIBILITY = "needs_feasibility"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class CutRecord:
    cut_id: str
    scenario_id: str | None
    candidate_id: int
    constant: float
    variable_ids: tuple
    coefficients: tuple
    eta_coefficients: tuple = ()  # (scenario_id, coefficient) pairs
    generating_point: tuple = ()
    anchor_version: int | None = None
    aggregation_group: str | None = None

    def __post_init__(self):
        if len(self.variable_ids) != len(self.coefficients):
            raise ValueError("Cut variable IDs and coefficients have different lengths")
        if len(set(self.variable_ids)) != len(self.variable_ids):
            raise ValueError("Cut variable IDs must be unique")
        if len({s for s, _ in self.eta_coefficients}) != len(self.eta_coefficients):
            raise ValueError("Cut eta IDs must be unique")
        if self.generating_point and len(self.generating_point) != len(self.variable_ids):
            raise ValueError("Cut generating point has the wrong length")
        values = (self.constant, *self.coefficients,
                  *(c for _, c in self.eta_coefficients), *self.generating_point)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Cut data must be finite")

    def violation(self, values, eta_values):
        """Signed violation at a point identified by stable IDs."""
        return (self.constant
                + sum(c * values[i] for i, c in zip(self.variable_ids, self.coefficients))
                + sum(c * eta_values[i] for i, c in self.eta_coefficients))


@dataclass(frozen=True)
class ScenarioEvaluation:
    scenario_id: str
    candidate_id: int
    status: EvaluationStatus
    termination_condition: str
    cut: CutRecord | None = None
    objective: float | None = None
    # CUID/value pairs, copied before another solve overwrites the model.
    solution: tuple = ()
