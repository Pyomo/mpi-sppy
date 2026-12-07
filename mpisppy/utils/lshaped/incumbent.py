###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Imported-policy proposals and master-side completion for L-shaped solves.

A proposal is never an incumbent certificate. The master completes its own
variables, then scenario owners evaluate the same policy before acceptance.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mpisppy.utils.sputils import read_nonant_tree_csv


@dataclass(frozen=True)
class IncumbentProposal:
    """A first-stage policy proposed for evaluation."""
    values: tuple
    source: str = 'external'


def policy_values(values, size):
    array = np.asarray(values)
    if array.ndim != 1 or len(array) != size or array.dtype.kind not in 'fiu':
        raise ValueError('An incumbent policy must be a real numeric vector in nonant order')
    array = np.asarray(array, dtype='d')
    if not np.isfinite(array).all():
        raise ValueError('Incumbent policy values must be finite')
    return tuple(float(v) for v in array)


def read_incumbent_file(filename, names):
    """Read a first-stage policy from a PH CSV or NPY file."""
    if Path(filename).suffix.lower() == '.npy':
        from mpisppy.confidence_intervals.ciutils import read_xhat
        values = read_xhat(filename, num_stages=2)['ROOT']
    else:
        values = read_nonant_tree_csv(filename, {'ROOT': names}, strict=True)['ROOT']
    return IncumbentProposal(policy_values(values, len(names)), f'file:{filename}')


def next_proposal(owner):
    """Poll one proposal per master iteration; an optional file goes first.

    The callback runs only on the single master rank. It must be nonblocking
    and may drain a numeric inbox fed by an application/other-spoke adapter.
    It returns IncumbentProposal (or a positional vector), or None.
    """
    if owner.initial_incumbent is not None:
        proposal, owner.initial_incumbent = owner.initial_incumbent, None
    elif owner.incumbent_source is not None and owner._source_due:
        owner._source_due = False
        proposal = owner.incumbent_source()
        if proposal is None:
            return None
    else:
        return None
    if not isinstance(proposal, IncumbentProposal):
        proposal = IncumbentProposal(proposal)
    if not isinstance(proposal.source, str) or not proposal.source:
        raise ValueError('Incumbent proposal source must be a nonempty string')
    values = policy_values(proposal.values, owner.nonant_length)
    digest = hashlib.sha256(np.asarray(values, dtype='d').tobytes()).digest()
    if digest in owner._seen_proposals:
        owner.incumbent_evaluations.append(dict(source=proposal.source, status='duplicate'))
        return None
    owner._seen_proposals.add(digest)
    return IncumbentProposal(values, proposal.source)


def complete_policy(owner, proposal):
    """Temporarily fix the policy and complete auxiliary/embedded decisions.

    The returned solve bound applies to this fixed policy, NEVER to the global
    stochastic problem. Original fixes/domains and LP phase are restored even
    on failure. Values remain available until candidate certification finishes.
    """
    from mpisppy.opt.lshaped_driver import solve_master
    variables = tuple(owner.descriptor.first_stage_variables.values())
    integers = set(owner.options.get('original_integer_indices', ()))
    tolerance = owner.options.get('feasibility_tolerance', 1e-6)
    integrality_tolerance = owner.options.get('integrality_tolerance', 1e-5)
    for i, (var, value) in enumerate(zip(variables, proposal.values)):
        if ((var.lb is not None and value < var.lb - tolerance)
                or (var.ub is not None and value > var.ub + tolerance)
                or (var.fixed and abs(value - var.value) > tolerance)
                or (i in integers and abs(value-round(value)) > integrality_tolerance)):
            return None, 'original_domain_or_fix'
    state = owner.prepare_solver()
    was_lp = getattr(state, 'lp_phase', False)
    specs = tuple((v, v.fixed, v.value) for v in variables)
    cutoff = state._objective_cutoff
    cutoff_removed = False
    state.evaluating_policy = True
    try:
        # A search cutoff must not classify a feasible but worse policy as
        # infeasible. Evaluate proposals against the original problem.
        if cutoff is not None:
            if state.persistent:
                state.solver.remove_constraint(cutoff)
            cutoff.deactivate()
            cutoff_removed = True
        if was_lp:
            state.finish_lp_phase()
        for variable, value in zip(variables, proposal.values):
            variable.fix(value)
            if state.persistent:
                state.solver.update_var(variable)
        outcome = solve_master(owner)
        if not outcome.has_primal:
            if outcome.termination not in ('infeasible', 'master_limit'):
                raise RuntimeError(f'Imported-policy completion failed: {outcome.termination}')
            return None, outcome.termination
        if owner.descriptor.validate_candidate is not None:
            if not owner.descriptor.validate_candidate():
                return None, 'candidate_callback'
            if not owner.validation_cache.feasible(tolerance, integrality_tolerance):
                return None, 'candidate_callback_feasibility'
        if not owner.validation_cache.original_domains_feasible(integrality_tolerance):
            return None, 'original_integrality'
        if any(v.value is None or abs(v.value - x) > tolerance
               for v, x in zip(variables, proposal.values)):
            raise RuntimeError('Candidate completion changed the proposed first-stage policy')
        return outcome, None
    finally:
        for variable, fixed, value in specs:
            if fixed:
                variable.fix(value)
            else:
                variable.unfix()
            if state.persistent:
                state.solver.update_var(variable)
        if was_lp:
            state.start_lp_phase()
        if cutoff_removed:
            cutoff.activate()
            if state.persistent:
                state.solver.add_constraint(cutoff)
        state.evaluating_policy = False
