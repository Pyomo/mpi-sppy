###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Owner selection, compact storage, exact equality, and progress semantics."""

import unittest
import weakref
from dataclasses import replace
from fractions import Fraction
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.cylinders.spwindow import Field
from mpisppy.opt.lshaped_driver import Coordinator, hub_driver
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.utils.lshaped.evaluation import EvaluationContextState
from mpisppy.utils.lshaped.admission import select_local, select_refresh_local
from mpisppy.utils.lshaped.cut_pool import (
    PoolCoordinates,
    ScenarioCutPool,
    make_cut_pools,
)
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus, ScenarioEvaluation
from mpisppy.utils.lshaped.protocol import (
    LShapedProtocolError,
    MasterCandidate,
    transport_sizes,
)


def context(size=3):
    return SimpleNamespace(variable_ids=tuple(f'x{i}' for i in range(size)),
                           scenario_names=('a', 'b'), embedded_scenarios=(), aggregation_groups=())


class TestScenarioCutPool(unittest.TestCase):
    def setUp(self):
        self.context = context()
        self.pool = ScenarioCutPool('a', PoolCoordinates(self.context))

    def cut(self, name='first', constant=2., coefficients=(1.,), variables=('x0',), eta=True, origin=1):
        return CutRecord(name, 'a', origin, constant, variables, coefficients,
                         (('a', -1.),) if eta else (), tuple(0. for _ in variables))

    def test_exact_canonical_equality_zeros_order_and_provenance(self):
        original = self.cut(coefficients=(1., 2.), variables=('x0', 'x2'), constant=-0.)
        first = self.pool.add(original)
        duplicate = CutRecord('new-id', 'a', 8, 0., ('x2', 'x1', 'x0'), (2., -0., 1.),
                              (('b', -0.), ('a', -1.)), (5., 6., 7.), anchor_version=4)
        self.assertEqual(self.pool.add(duplicate), first)
        self.assertEqual(len(self.pool), 1)
        retained = self.pool.record(first)
        self.assertEqual(retained.candidate_id, 1)
        self.assertEqual(retained.generating_point, (0., 0.))
        self.assertFalse(np.signbit(retained.constant))
        self.pool.add(replace(original, cut_id='scaled', coefficients=(2., 4.), eta_coefficients=(('a', -2.),)))
        self.pool.add(replace(original, cut_id='other-eta', eta_coefficients=(('b', -1.),)))
        self.assertEqual(len(self.pool), 3)  # no scaling/eta-ownership equivalence

    def test_digest_collision_still_compares_exact_row(self):
        with patch('mpisppy.utils.lshaped.cut_pool._digest', return_value=b'collision'):
            self.pool.add(self.cut())
            self.pool.add(self.cut('different', constant=3.))
            self.pool.add(self.cut('duplicate'))
        self.assertEqual(len(self.pool), 2)
        with self.assertRaisesRegex(LShapedProtocolError, 'reused'):
            self.pool.add(self.cut('first', constant=8.))
        with self.assertRaisesRegex(LShapedProtocolError, 'belong'):
            self.pool.add(replace(self.cut(), scenario_id='b'))

    def test_cleanup_is_valid_at_box_corners_and_preserves_budget_including_roundoff(self):
        self.context.first_stage_bounds = ((2.5, 2.5), (-3., 8.), (-5., 4.))
        self.pool = make_cut_pools(self.context, ('a',))['a']
        original = self.cut(constant=17.3, coefficients=(3.7, 4e-13, -5e-13),
                            variables=('x0', 'x1', 'x2'))
        key = self.pool.add(original)
        cleaned = self.pool.record(key)
        self.assertEqual(cleaned.variable_ids, ())
        self.assertEqual(cleaned.generating_point, ())
        self.assertEqual(cleaned.eta_coefficients, original.eta_coefficients)
        for corner in product(*self.context.first_stage_bounds):
            # Exact arithmetic on the stored floats checks the direction of
            # compensation, not just closeness under ordinary float rounding.
            old = Fraction(original.constant) + sum(Fraction(g)*Fraction(x)
                for g, x in zip(original.coefficients, corner))
            weakening = old-Fraction(cleaned.constant)
            self.assertGreaterEqual(weakening, 0)
            self.assertLessEqual(weakening, Fraction(1e-9))
        stats = self.pool.coordinates.cleanup_stats
        self.assertEqual(stats['fixed_terms_removed'], 1)
        self.assertEqual(stats['tiny_terms_removed'], 2)
        self.assertGreater(stats['max_weakening'], 0.)
        self.assertLessEqual(stats['max_weakening'], 1e-9)
        # Duplicate insertion does not duplicate storage or cleanup counters.
        self.assertEqual(self.pool.add(replace(original, cut_id='again')), key)
        self.assertEqual(self.pool.add(cleaned), key)
        self.assertEqual(stats['rows_cleaned'], 1)

    def test_cleanup_retains_wide_unbounded_terms_but_removes_fixed_terms(self):
        self.context.first_stage_bounds = ((1., 1.), (0., 1e6), (0., None))
        self.pool = make_cut_pools(self.context, ('a',))['a']
        original = self.cut(constant=2., coefficients=(2., 1e-12, 1e-13),
                            variables=('x0', 'x1', 'x2'))
        original = replace(original, generating_point=(1., 2., 3.))
        cleaned = self.pool.record(self.pool.add(original))
        self.assertEqual(cleaned.variable_ids, ('x1', 'x2'))
        self.assertEqual(cleaned.generating_point, (2., 3.))
        self.assertLessEqual(cleaned.constant, 4.)
        self.assertAlmostEqual(cleaned.constant, 4.)

    def test_cleanup_budget_is_summed_and_zero_disables_cleanup(self):
        self.context.first_stage_bounds = ((0., 1000.), (0., 1000.), (0., 0.))
        original = self.cut(coefficients=(8e-13, 8e-13, 1.), variables=('x0', 'x1', 'x2'))
        for budget in (0., 1e-9, 2e-9):
            with self.subTest(budget=budget):
                pool = make_cut_pools(self.context, ('a',), {'cut_cleanup_max_loss': budget})['a']
                cleaned = pool.record(pool.add(original))
                self.assertEqual(cleaned.variable_ids,
                    ('x0', 'x1', 'x2') if budget == 0 else ('x0', 'x1') if budget == 1e-9 else ())
        pool = make_cut_pools(self.context, ('a',), {'cut_cleanup_abs_tol': 0.})['a']
        self.assertEqual(pool.record(pool.add(original)).variable_ids, ('x0', 'x1'))

    def test_cleanup_retains_terms_when_constant_roundoff_exceeds_budget(self):
        self.context.first_stage_bounds = ((1., 1.), (0., 1.), (0., 1.))
        self.pool = make_cut_pools(self.context, ('a',))['a']
        original = self.cut(constant=1e12, coefficients=(1., 1e-13), variables=('x0', 'x1'))
        cleaned = self.pool.record(self.pool.add(original))
        self.assertEqual(cleaned, original)

    def test_cleanup_compensation_brackets_underflowed_products(self):
        self.context.first_stage_bounds = ((1e-100, 1e-100), (0., 1.), (0., 1.))
        self.pool = make_cut_pools(self.context, ('a',))['a']
        original = self.cut(constant=0., coefficients=(-1e-300,))
        cleaned = self.pool.record(self.pool.add(original))
        self.assertEqual(cleaned.variable_ids, ())
        exact = Fraction(-1e-300)*Fraction(1e-100)
        self.assertLessEqual(Fraction(cleaned.constant), exact)
        self.assertLessEqual(exact-Fraction(cleaned.constant), Fraction(1e-9))

    def test_cleanup_applies_to_feasibility_rows_and_uses_global_bounds(self):
        self.context.first_stage_bounds = ((0., 1.), (0., 1.), (0., 1.))
        pools = make_cut_pools(self.context, ('a', 'b'))
        self.assertIs(pools['a'].coordinates.bounds, pools['b'].coordinates.bounds)
        original = self.cut(coefficients=(1., -1e-13), variables=('x0', 'x1'), eta=False)
        for recipient in (0, 1):
            pools['a'].coordinates.recipient = recipient
            cleaned = pools['a'].record(pools['a'].add(original))
            self.assertEqual(cleaned.variable_ids, ('x0',))
            self.assertEqual(cleaned.eta_coefficients, ())
            self.assertLessEqual(cleaned.constant, 2.-1e-13)
        self.assertEqual(pools['a'].coordinates.cleanup_stats['rows_cleaned'], 1)

    def test_refresh_feasibility_budget_ties_and_delivery_history(self):
        for cut in (self.cut('opt-strong', constant=10.), self.cut('feas-weak', constant=1., eta=False),
                    self.cut('feas-strong', constant=2., eta=False), self.cut('opt-tie', constant=10.,
                                                                         coefficients=(2.,))):
            self.pool.add(cut)
        owner = SimpleNamespace(context=self.context, cut_pools={'a': self.pool}, options={})
        candidate = MasterCandidate(1, (0., 0., 0.), (0., 0.), phase='cut_refresh',
                                    source='neighborhood', incumbent_eligible=False)
        selected = select_refresh_local(owner, candidate)
        self.assertEqual([c.cut_id for c in selected], ['feas-strong', 'opt-strong'])
        # Pending rows are excluded, and feasibility has its own budget.
        pending = select_refresh_local(owner, candidate)
        self.assertEqual([c.cut_id for c in pending], ['feas-weak', 'opt-tie'])
        self.pool.mark_delivered(c.cut_id for c in selected)
        self.pool.mark_delivered(c.cut_id for c in pending)
        self.assertEqual(select_refresh_local(owner, candidate), ())
        self.pool.add(self.cut('new', constant=11.))
        self.assertEqual(select_refresh_local(owner, replace(candidate, eta_values=(100., 0.))), ())

    def test_bootstrap_rounds_reserve_required_rows_without_redelivery(self):
        ws = self.pool.add(self.cut('wait-and-see', origin=0))
        first = self.pool.select_bootstrap(ws)
        self.pool.mark_pending(c.cut_id for c in first)
        duplicate = self.pool.add(self.cut('xbar-same', origin=0))
        self.assertEqual(self.pool.select_bootstrap(duplicate), ())
        xbar = self.pool.add(self.cut('xbar-stronger', constant=3., origin=0))
        second = self.pool.select_bootstrap(xbar)
        self.pool.mark_pending(c.cut_id for c in second)
        self.pool.mark_delivered(c.cut_id for c in (*first, *second))
        self.assertEqual(len(self.pool), 2)
        self.assertEqual(self.pool.select_bootstrap(ws), ())
        self.assertEqual(self.pool.select_bootstrap(xbar), ())

    def test_duplicate_suppression_does_not_spin_with_open_gap(self):
        cut = self.cut(constant=10., coefficients=(), variables=())
        # Explicit no-variable row, already installed in the master.
        cut = replace(cut, variable_ids=(), generating_point=())
        key = self.pool.add(cut)
        self.pool.mark_pending((key,))
        self.pool.mark_delivered((key,))
        self.pool.add(replace(cut, cut_id='same-again', candidate_id=2))
        candidate = MasterCandidate(2, (0., 0., 0.), (0., 0.), master_cost=0., outer_bound=0.)
        result = ScenarioEvaluation('a', 2, EvaluationStatus.OPTIMAL, 'optimal',
                                    replace(cut, cut_id='same-again', candidate_id=2), 10.)
        owner = SimpleNamespace(options={'max_iter': 100, 'abs_gap': 0., 'rel_gap': 0.},
                                is_minimizing=True, context=self.context,
                                cut_pools={'a': self.pool}, _fresh_cut_ids=[('a', key)])
        selected = select_local(owner, candidate)
        violated = bool(selected)
        self.assertFalse(violated)
        coordinator = Coordinator(owner)
        coordinator.record(candidate, (result,), violated=violated)
        self.assertTrue(coordinator.retry_master_gap)
        self.assertIsNone(coordinator.termination)
        coordinator.conclude(candidate, violated=violated)
        self.assertEqual(coordinator.termination, 'no_progress')
        self.assertEqual(coordinator.upper, 10.)

    def test_40000_coordinate_scoring_uses_compact_rows_and_shared_maps(self):
        ctx = context(40000)
        pools = make_cut_pools(ctx, ('a', 'b'))
        self.assertIs(pools['a'].coordinates, pools['b'].coordinates)
        coefficients = tuple(float(i % 7 + 1) for i in range(40000))
        cut = CutRecord('dense', 'a', 0, 1., ctx.variable_ids, coefficients, (('a', -1.),))
        pools['a'].add(cut)
        row = pools['a']._rows[0]
        self.assertIsInstance(row.coefficients, np.ndarray)
        self.assertEqual(row.coefficients.nbytes, 8*40000)
        self.assertFalse(any(isinstance(value, CutRecord) for value in vars(row).values()))
        values = np.ones(40000)
        owner = SimpleNamespace(context=ctx, cut_pools=pools, options={}, _fresh_cut_ids=[('a', 'dense')])
        candidate = MasterCandidate(1, tuple(values), (1.+sum(coefficients), 0.))
        with patch.object(CutRecord, 'violation', side_effect=AssertionError('ID-based rescore')), \
             patch.object(pools['a'], 'record', side_effect=AssertionError('unselected materialization')):
            self.assertEqual(pools['a'].affine_value('dense', values), 1.+sum(coefficients))
            self.assertEqual(select_local(owner, candidate), ())
        _, default = transport_sizes(ctx, {})
        _, multiple = transport_sizes(ctx, {'max_cuts_per_scenario': 20})
        self.assertGreater(multiple, default)
        self.assertEqual(transport_sizes(ctx, {'max_cuts_per_scenario': 20, 'max_message_bytes': 1234})[1], 1234)

    def test_invalid_delivery_budgets(self):
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(LShapedProtocolError):
                transport_sizes(self.context, {'max_cuts_per_scenario': limit})

    def test_consumed_record_batches_are_released_before_next_idle_poll(self):
        from mpisppy.utils.lshaped.master import MasterBuildContext
        ctx = MasterBuildContext(('a',), ('x0',), {}, (), True, 0.)
        model = pyo.ConcreteModel()
        model.y = pyo.Var(initialize=10.)
        owner = SimpleNamespace(context=ctx, local_scenario_names=('a',), decomposed_scenarios=('a',),
            _evaluation_context=EvaluationContextState(0),
            options={'max_iter': 1, 'abs_gap': 0., 'rel_gap': 0.}, is_minimizing=True,
            cut_pools=make_cut_pools(ctx, ('a',)), aggregation=None, _structure_dirty=set())
        def evaluate_scenario(index, candidate_id, values, **kwargs):
            cut = CutRecord('raw', 'a', candidate_id, 10., ('x0',), (1.,), (('a', -1.),), values)
            return ScenarioEvaluation('a', candidate_id, EvaluationStatus.OPTIMAL, 'optimal', cut, 10.)
        owner.prepare = lambda: SimpleNamespace(evaluate_scenario=evaluate_scenario)
        owner.evaluate_local = lambda candidate, **kwargs: LShapedEvaluatorModel.evaluate_local(owner, candidate, **kwargs)
        owner.record_evaluations = lambda candidate, results: LShapedEvaluatorModel.record_evaluations(owner, candidate, results)
        owner.select_cuts = lambda candidate: LShapedEvaluatorModel.select_cuts(owner, candidate)
        owner.update_best_solution_if_improving = lambda objective: setattr(
            owner, 'best_scenario_solutions', {'a': {'y': pyo.value(model.y)}})
        references, replies = [], []
        candidate = MasterCandidate(1, (0.,), (0.,), master_cost=0., outer_bound=0.)
        calls = 0
        def receive_candidate():
            nonlocal calls
            calls += 1
            if calls == 1:
                return candidate
            # This is the next idle poll, before any subsequent evaluation.
            self.assertEqual(len(references), 2)
            self.assertTrue(all(reference() is None for reference in references))
            self.assertFalse(hasattr(owner, 'latest_evaluations'))
            self.assertEqual(owner.cut_pools['a']._rows[0].delivery, 'delivered')
            self.assertEqual(owner.cut_pools['a'].record('raw').constant, 10.)
            self.assertEqual(owner.best_scenario_solutions, {'a': {'y': 10.}})
            self.assertEqual(model.y.value, 10.)
            return None
        def submit(results, selected_cuts):
            self.assertIsNot(results[0].cut, selected_cuts[0])
            references.extend((weakref.ref(results[0].cut), weakref.ref(selected_cuts[0])))
            LShapedEvaluatorModel.mark_cuts_delivered(owner, selected_cuts)
        hub = SimpleNamespace(opt=owner, cylinder_comm=MPI.COMM_SELF,
            global_rank=0, screen_trace=lambda: None, outgoing_idle=lambda: True,
            endpoint=SimpleNamespace(senders={Field.LSHAPED_CONTROL: SimpleNamespace(busy=False)}),
            receive_candidate=receive_candidate,
            _on_leader=lambda action: action(), submit_evaluations=submit,
            send_control=lambda message: replies.append(message), send_boundsout=lambda: None,
            take_controls=lambda: [{'kind': 'stopped'}] if replies else [], progress=lambda: ({}, False),
            InnerBoundUpdate=lambda value, **kwargs: value, OuterBoundUpdate=lambda value: value,
            determine_termination=lambda **kwargs: False)
        with patch('mpisppy.opt.lshaped_driver._pause'):
            hub_driver(hub)
        self.assertEqual(calls, 2)
        self.assertEqual(hub.result['termination'], 'iteration_limit')
        owner.cut_pools = make_cut_pools(ctx, ('a',))
        calls = 0
        replies.clear()
        with patch.object(hub, 'submit_evaluations', side_effect=RuntimeError('publication failed')), \
             self.assertRaisesRegex(RuntimeError, 'publication failed'):
            hub_driver(hub)
        self.assertEqual(owner.cut_pools['a']._rows[0].delivery, 'pending')
        self.assertEqual(replies, [])  # failure did not become a normal stop/result


if __name__ == '__main__':
    unittest.main()
