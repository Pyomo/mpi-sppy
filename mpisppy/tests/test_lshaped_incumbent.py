###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Incumbent interchange, fixed-policy completion, and feedback certificates."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo

from mpisppy.opt.lshaped_driver import Coordinator, MasterValidationCache
from mpisppy.tests import test_lshaped_stage0 as oracle_fixtures
from mpisppy.utils.lshaped.data import EvaluationStatus, ScenarioEvaluation
from mpisppy.utils.lshaped.incumbent import (
    IncumbentProposal,
    complete_policy,
    next_proposal,
    read_incumbent_file,
)
from mpisppy.utils.lshaped.master import MasterDescriptor, MasterSolverState
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate
from mpisppy.utils.sputils import write_nonant_tree_csv


class TestIncumbentFiles(unittest.TestCase):
    def test_ph_csv_and_quoted_csv_reorder_indexed_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'policy.csv'
            rows = [('x[a,b]', 2.), ('z', 3.)]
            for quoted in (False, True):
                if quoted:
                    with path.open('w') as stream:
                        csv.writer(stream).writerows(('ROOT', n, v) for n, v in rows)
                else:
                    write_nonant_tree_csv(path, {'ROOT': rows})
                proposal = read_incumbent_file(path, ('z', 'x[a,b]'))
                self.assertEqual(proposal.values, (3., 2.))

    def test_reject_bad_mapping_nonfinite_and_npy_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'policy.csv'
            for contents in ('ROOT,x,1\nROOT,x,2\n', 'ROOT,y,1\n', 'ROOT,x,nan\n'):
                path.write_text(contents)
                with self.assertRaises((RuntimeError, ValueError)):
                    read_incumbent_file(path, ('x',))
            path = path.with_suffix('.npy')
            for array in (np.array([[1.]]), np.array([np.inf]), np.array([1., 2.])):
                np.save(path, array)
                with self.assertRaises(ValueError):
                    read_incumbent_file(path, ('x',))
            np.save(path, np.array([2.]))
            self.assertEqual(read_incumbent_file(path, ('x',)).values, (2.,))


class TestPolicyCompletion(unittest.TestCase):
    def owner(self, solver='highs'):
        m = pyo.ConcreteModel()
        m.x = pyo.Var(domain=pyo.Integers, bounds=(0, 3))
        m.aux = pyo.Var(domain=pyo.Integers, bounds=(0, 3))
        m.row = pyo.Constraint(expr=m.aux >= .5*m.x)
        m.obj = pyo.Objective(expr=m.x+m.aux)
        descriptor = MasterDescriptor(m, {'ROOT:0': m.x}, {}, actual_cost=lambda: pyo.value(m.obj))
        state = MasterSolverState(descriptor, solver)
        owner = SimpleNamespace(descriptor=descriptor, options={'original_integer_indices': (0,)},
                                validation_cache=MasterValidationCache(descriptor), prepare_solver=lambda: state)
        state.start_lp_phase()
        return owner, state, m

    def test_completes_original_integer_auxiliaries_and_restores_lp(self):
        owner, state, m = self.owner()
        outcome, reason = complete_policy(owner, IncumbentProposal((1.,)))
        self.assertIsNone(reason)
        self.assertTrue(outcome.has_primal)
        self.assertEqual(m.aux.value, 1.)
        self.assertTrue(state.lp_phase)
        self.assertFalse(m.x.fixed)
        self.assertTrue(m.x.is_continuous())
        state.finish_lp_phase()
        self.assertTrue(m.x.is_integer())
        self.assertTrue(m.aux.is_integer())

    def test_rejection_and_exception_restore_domains_and_original_fixes(self):
        owner, state, m = self.owner()
        with patch.object(state, 'solve', side_effect=AssertionError('should not solve')):
            self.assertEqual(complete_policy(owner, IncumbentProposal((.5,)))[1], 'original_domain_or_fix')
        m.x.fix(1)
        with patch.object(state, 'solve', side_effect=RuntimeError('numerical failure')):
            with self.assertRaisesRegex(RuntimeError, 'numerical failure'):
                complete_policy(owner, IncumbentProposal((1.,)))
        self.assertTrue(m.x.fixed)
        self.assertEqual(m.x.value, 1.)
        self.assertTrue(state.lp_phase)
        self.assertFalse(state.evaluating_policy)

    def test_tolerated_fixed_value_difference_is_resolved_before_completion(self):
        for lp_phase in (False, True):
            for difference in (-5e-7, 0., 5e-7, 2e-6):
                with self.subTest(lp_phase=lp_phase, difference=difference):
                    model = pyo.ConcreteModel()
                    model.x = pyo.Var(domain=pyo.Integers, bounds=(0, 2), initialize=1.)
                    model.x.fix()
                    model.w = pyo.Var(bounds=(0, 2))
                    model.y = pyo.Var(bounds=(-1000, 1000))
                    model.link = pyo.Constraint(expr=model.y == -1e9*(model.x-1) + 3*model.w)
                    model.obj = pyo.Objective(expr=model.y)
                    descriptor = MasterDescriptor(model, {'ROOT:0': model.x, 'ROOT:1': model.w}, {},
                                                  actual_cost=lambda: pyo.value(model.obj))
                    state = MasterSolverState(descriptor, 'highs')
                    owner = SimpleNamespace(descriptor=descriptor, options={'original_integer_indices': (0,)},
                        validation_cache=MasterValidationCache(descriptor), prepare_solver=lambda: state)
                    if lp_phase:
                        state.start_lp_phase()
                    proposal = IncumbentProposal((1.+difference, .25))
                    with patch.object(state, 'solve', wraps=state.solve) as solve:
                        outcome, reason = complete_policy(owner, proposal)
                    self.assertTrue(model.x.fixed)
                    self.assertEqual(model.x.value, 1.)
                    self.assertFalse(model.w.fixed)
                    self.assertEqual(getattr(state, 'lp_phase', False), lp_phase)
                    self.assertFalse(state.evaluating_policy)
                    if difference > 1e-6:
                        self.assertEqual(reason, 'original_domain_or_fix')
                        solve.assert_not_called()
                    else:
                        self.assertIsNone(reason)
                        self.assertTrue(outcome.has_primal)
                        self.assertEqual(model.w.value, .25)
                        self.assertAlmostEqual(model.y.value, .75)
                        self.assertAlmostEqual(pyo.value(model.link.body), 0.)
                        self.assertTrue(owner.validation_cache.feasible(1e-6))

    def test_proposal_bound_cannot_be_published_as_global(self):
        context = SimpleNamespace(variable_ids=('ROOT:0',), scenario_names=(), embedded_scenarios=(), eta_ids=())
        with self.assertRaisesRegex(LShapedProtocolError, 'global outer bound'):
            MasterCandidate(1, (1.,), (), phase='incumbent', outer_bound=10.).validate(context)

    def test_incumbent_start_does_not_reject_a_worse_feasible_policy(self):
        owner, state, m = self.owner()
        state.set_incumbent(((m.x, 0.), (m.aux, 0.)), use_start=True)
        outcome, reason = complete_policy(owner, IncumbentProposal((2.,)))
        self.assertIsNone(reason)
        self.assertTrue(outcome.has_primal)
        self.assertEqual(m.aux.value, 1.)
        self.assertEqual(len(state.incumbent_values), 2)
        self.assertTrue(state.lp_phase)

    def test_original_master_constraints_reject_policy(self):
        owner, state, m = self.owner()
        m.row.set_value(m.x >= 2.)
        outcome, reason = complete_policy(owner, IncumbentProposal((1.,)))
        self.assertIsNone(outcome)
        self.assertEqual(reason, 'infeasible')
        self.assertFalse(m.x.fixed)
        self.assertTrue(state.lp_phase)

    def test_numeric_source_scheduling_and_duplicate_suppression(self):
        calls = []
        def source():
            calls.append(True)
            return (1.,)
        owner = SimpleNamespace(initial_incumbent=IncumbentProposal((1.,), source='file'),
                                incumbent_source=source, _source_due=True, nonant_length=1,
                                _seen_proposals=set(), incumbent_evaluations=[])
        self.assertEqual(next_proposal(owner).values, (1.,))
        self.assertIsNone(next_proposal(owner))
        self.assertEqual(owner.incumbent_evaluations[0]['status'], 'duplicate')
        self.assertIsNone(next_proposal(owner))
        self.assertEqual(len(calls), 1)

    def test_import_updates_anchor_without_counting_master_iteration(self):
        owner = SimpleNamespace(options={'max_iter': 2}, is_minimizing=True)
        c = Coordinator(owner)
        c.record(MasterCandidate(1, (1.,), (), phase='incumbent', source='PH', master_cost=2.), ())
        self.assertEqual(c.anchor_version, 1)
        self.assertEqual(c.incumbent_source, 'PH')
        self.assertEqual(c.iterations, 0)
        self.assertIsNone(c.termination)
        c.record(MasterCandidate(2, (2.,), (), phase='incumbent', source='worse', master_cost=3.), ())
        self.assertEqual(c.anchor_version, 1)
        self.assertEqual(c.values, (1.,))

    def test_optional_cut_extraction_keeps_objective_and_infeasibility(self):
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle()
        with patch.object(oracle, '_fixing_dual_coefficients', side_effect=AssertionError('dual extraction')):
            result = oracle.evaluate_scenario(0, 1, (1.,), generate_cut=False, save_solution=True)
        self.assertIsNone(result.cut)
        self.assertEqual(result.objective, 8.)
        self.assertEqual(dict(result.solution)['y'], 4.)
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True)
        with patch.object(oracle, '_get_l1_feasibility_problem', side_effect=AssertionError('extra feasibility solve')):
            result = oracle.evaluate_scenario(0, 1, (0.,), generate_cut=False)
        self.assertEqual(result.status.value, 'infeasible')
        self.assertIsNone(result.cut)

    def test_retain_only_extracts_optimality_without_extra_feasibility_solve(self):
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle()
        result = oracle.evaluate_scenario(0, 1, (1.,), generate_cut=True,
                                          generate_feasibility_cut=False)
        self.assertIsNotNone(result.cut)
        self.assertEqual(result.objective, 8.)
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle(bounded=True)
        with patch.object(oracle, '_get_l1_feasibility_problem', side_effect=AssertionError('extra feasibility solve')):
            result = oracle.evaluate_scenario(0, 1, (0.,), generate_cut=True,
                                              generate_feasibility_cut=False)
        self.assertEqual(result.status.value, 'infeasible')
        self.assertIsNone(result.cut)

    def test_retain_only_still_diagnoses_ambiguous_recourse(self):
        oracle, _ = oracle_fixtures.TestNumericOracle()._oracle()
        ambiguous = ScenarioEvaluation('a', 1, EvaluationStatus.NEEDS_FEASIBILITY, 'infeasibleOrUnbounded')
        diagnosed = ScenarioEvaluation('a', 1, EvaluationStatus.INFEASIBLE, 'infeasibleOrUnbounded')
        with patch.object(oracle, 'evaluate_recourse', return_value=ambiguous), \
             patch.object(oracle, 'evaluate_feasibility', return_value=diagnosed) as diagnosis:
            result = oracle.evaluate_scenario(0, 1, (0.,), generate_cut=True,
                                              generate_feasibility_cut=False)
        diagnosis.assert_called_once()
        self.assertEqual(result.status, EvaluationStatus.INFEASIBLE)
        self.assertIsNone(result.cut)


if __name__ == '__main__':
    unittest.main()
