"""Geometric admission, retained evaluations, and complete group bundles."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from mpisppy import MPI
from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.tests.test_lshaped_aggregation import context
from mpisppy.utils.lshaped.admission import (
    AdmissionAnchor,
    choose_extra,
    intersection,
    retain_anchor,
    select_grouped,
    select_local,
    select_refresh_local,
)
from mpisppy.utils.lshaped.aggregation import FixedAggregation
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.data import CutRecord, EvaluationStatus, ScenarioEvaluation
from mpisppy.utils.lshaped.evaluation import EvaluationContextState
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate


def owner(grouped=False, limit=2):
    ctx = context(names=('a', 'b') if grouped else ('a',), n=1,
                  groups=None if grouped else ())
    pools = make_cut_pools(ctx, ctx.scenario_names)
    result = SimpleNamespace(context=ctx, cut_pools=pools,
        extensions=None, _structure_dirty=set(), _evaluation_context=EvaluationContextState(0),
        options={'max_cuts_per_scenario': limit}, mpicomm=MPI.COMM_SELF,
        _fresh_cut_ids=[], _evaluation_ids=[], local_scenario_names=ctx.scenario_names)
    result.aggregation = FixedAggregation(ctx, pools) if grouped else None
    result.admission_anchor = AdmissionAnchor(1, np.ones(1), np.zeros(len(ctx.eta_ids)))
    return result


def add(o, scenario, evaluation, current, anchored, fresh=False):
    key = o.cut_pools[scenario].add(CutRecord(f'{scenario}:{evaluation}', scenario, evaluation,
        current, ('ROOT:0',), (anchored-current,), ((scenario, -1.),)))
    o.cut_pools[scenario].evaluation_rows[evaluation] = key
    if evaluation not in o._evaluation_ids:
        o._evaluation_ids.append(evaluation)
        o._evaluation_ids.sort()
    if fresh:
        o._fresh_cut_ids.append((scenario, key))
    return key


class TestGeometricAdmission(unittest.TestCase):
    def test_centered_startup_delivers_nonviolated_primary_cuts(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                o = owner(grouped=grouped, limit=1)
                for name in o.context.scenario_names:
                    add(o, name, 2, 1., -1., fresh=True)
                candidate = MasterCandidate(2, (0.,), (10.,)*len(o.context.eta_ids),
                    phase='warmup', source='startup_centered_xbar', incumbent_eligible=False)
                def select(point):
                    selected = select_local(o, point)
                    return select_grouped(o, point, selected) if grouped else selected
                self.assertEqual(select(replace(candidate, source='startup_reference')), ())
                cuts = select(candidate)
                self.assertEqual(len(cuts), 1)
                self.assertEqual(cuts[0].constant, 2. if grouped else 1.)
                LShapedEvaluatorModel.mark_cuts_delivered(o, cuts)
                self.assertEqual(select(candidate), ())  # Do not resend installed cuts.

    def test_feasibility_keeps_its_budget_and_incomplete_group_skips(self):
        for complete in (False, True):
            with self.subTest(complete=complete):
                o = owner(grouped=True, limit=1)
                add(o, 'a', 2, 1., -1., fresh=True)
                add(o, 'b', 2 if complete else 1, 1., -1., fresh=complete)
                feasibility = CutRecord('feas', 'a', 2, 1., ('ROOT:0',), (-1.,))
                o.cut_pools['a'].add(feasibility)
                candidate = MasterCandidate(2, (0.,), (0.,))
                rows = select_grouped(o, candidate, select_local(o, candidate))
                self.assertIn(feasibility, rows)
                self.assertEqual(o.cut_pools['a'].numeric_row('feas').delivery, 'pending')
                optimality = [row for row in rows if row.eta_coefficients]
                if complete:
                    aggregate, = optimality
                    self.assertEqual(aggregate.constant, 2.)
                    self.assertEqual(aggregate.coefficients, (-4.,))
                    self.assertEqual(aggregate.eta_coefficients, (('g', -1.),))
                else:
                    self.assertEqual(optimality, [])

    def test_pool_refresh_selects_without_evaluation_or_anchor(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                o = owner(grouped=grouped, limit=1)
                del o.admission_anchor
                for name in o.context.scenario_names:
                    add(o, name, 2, 2., -2., fresh=True)
                    add(o, name, 4, 4., -1.)
                candidate = MasterCandidate(7, (0.,), (0.,)*len(o.context.eta_ids),
                    phase='cut_refresh', source='neighborhood', incumbent_eligible=False)
                def select():
                    return LShapedEvaluatorModel.aggregate_selected(o, candidate,
                        select_refresh_local(o, candidate))
                cuts = select()
                self.assertEqual(len(cuts), 1)
                self.assertAlmostEqual(cuts[0].constant, 8. if grouped else 4.)
                LShapedEvaluatorModel.mark_cuts_delivered(o, cuts)
                if grouped:
                    # The strongest aggregate is already installed; don't
                    # deliver it again or manufacture a new evaluation bundle.
                    self.assertEqual(select(), ())
                else:
                    self.assertEqual(select()[0].cut_id, 'a:2')
                self.assertEqual(o._evaluation_ids, [2, 4])
                codec = NumericCodec(o.context, multiple_masters=True)
                self.assertEqual(codec.unpack_candidate(codec.pack_candidate(candidate)), candidate)
                with self.assertRaises(LShapedProtocolError):
                    replace(candidate, incumbent_eligible=True).validate(o.context)

    def test_adaptive_feedback_credits_only_newly_admitted_primary(self):
        o = owner()
        o.options['stabilization_adaptive_alpha'] = True
        add(o, 'a', 1, 4., -1.)  # stronger pooled extra receives no credit
        primary = add(o, 'a', 2, 2., -2., True)
        candidate = MasterCandidate(2, (.8,), (.3,), source='stabilized_master',
                                    screening_values=(0.,), screening_eta_values=(0.,))
        selected = select_local(o, candidate)
        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0].cut_id, primary)
        np.testing.assert_allclose(o._alpha_cut_feedback, (2., -1.5, 1.))
        # Pending/already delivered rows cannot earn credit twice.
        select_local(o, candidate)
        np.testing.assert_equal(o._alpha_cut_feedback, (0., 0., 0.))
        # A rank with no local scenarios still contributes three zero scalars.
        o.cut_pools = {}
        select_local(o, candidate)
        np.testing.assert_equal(o._alpha_cut_feedback, (0., 0., 0.))

    def test_furthest_intersection_not_largest_master_violation(self):
        o = owner()
        add(o, 'a', 1, 100., -100.)
        winner = add(o, 'a', 2, 4., -1.)
        primary = add(o, 'a', 3, 2., -2., True)
        selected = select_local(o, MasterCandidate(3, (0.,), (0.,)))
        self.assertEqual([r.cut_id for r in selected], [primary, winner])
        self.assertEqual(o.cut_pools['a'].numeric_row('a:1').delivery, 'available')

    def test_residual_screen_precedes_intersection_ranking(self):
        # The furthest row is almost relieved already; a shorter intersection
        # with a steeper slope is the only significant additional separation.
        scores = [('tiny', 2e-7, -1e-8), ('useful', 3., -1.)]
        self.assertEqual(choose_extra(scores, (1., -1.), 1.1e-7, 1e-6), 'useful')

    def test_eta_only_direction_and_first_screen(self):
        o = owner()
        o.admission_anchor = AdmissionAnchor(1, np.zeros(1), np.array([10.]))
        add(o, 'a', 1, 7., 7.)
        add(o, 'a', 2, -1., -1.)
        add(o, 'a', 3, 2., 2., True)
        rows = select_local(o, MasterCandidate(3, (0.,), (0.,)))
        self.assertEqual([r.cut_id for r in rows], ['a:3', 'a:1'])
        self.assertEqual(o.cut_pools['a'].numeric_row('a:2').delivery, 'available')
        self.assertAlmostEqual(intersection(7., -3., 1e-7, 1e-6), .7)

    def test_no_anchor_primary_only_and_budget(self):
        for anchor, limit in ((False, 5), (True, 1), (True, 5)):
            with self.subTest(anchor=anchor, limit=limit):
                o = owner(limit=limit)
                if not anchor:
                    del o.admission_anchor
                add(o, 'a', 1, 4., -1.)
                add(o, 'a', 2, 2., -2., True)
                rows = select_local(o, MasterCandidate(2, (0.,), (0.,)))
                self.assertEqual(len(rows), 2 if anchor and limit > 1 else 1)

    def test_actual_master_snapshot_and_numeric_roundtrip(self):
        o = owner(limit=1)
        add(o, 'a', 1, 2., -2., True)
        candidate = MasterCandidate(1, (1.,), (100.,), source='stabilized_master',
                                    screening_values=(0.,), screening_eta_values=(0.,))
        codec = NumericCodec(o.context)
        candidate = codec.unpack_candidate(codec.pack_candidate(candidate))
        self.assertEqual(candidate.screening_eta_values, (0.,))
        self.assertEqual(len(select_local(o, candidate)), 1)
        with self.assertRaises(LShapedProtocolError):
            replace(candidate, screening_eta_values=()).validate(o.context)

    def test_background_retention_duplicate_membership_then_later_admission(self):
        o = owner()
        def evaluate(i, cid, values, **kwargs):
            self.assertTrue(kwargs['generate_cut'])
            cut = CutRecord(f'a:{cid}', 'a', cid, 4., ('ROOT:0',), (-5.,), (('a', -1.),))
            return ScenarioEvaluation('a', cid, EvaluationStatus.OPTIMAL, 'optimal', cut, 4.)
        o.prepare = lambda: SimpleNamespace(evaluate_scenario=evaluate)
        background = MasterCandidate(1, (0.,), (0.,), phase='incumbent', deliver_cuts=False)
        first = LShapedEvaluatorModel.evaluate_local(o, background)
        self.assertIsNotNone(first[0].cut)
        self.assertEqual(select_local(o, background), ())
        LShapedEvaluatorModel.evaluate_local(o, replace(background, candidate_id=2))
        self.assertEqual(len(o.cut_pools['a']), 1)
        self.assertEqual(o.cut_pools['a'].evaluation_rows, {1: 'a:1', 2: 'a:1'})
        o._fresh_cut_ids = []
        add(o, 'a', 3, 2., -2., True)
        rows = select_local(o, MasterCandidate(3, (0.,), (0.,)))
        self.assertEqual([r.cut_id for r in rows], ['a:3', 'a:1'])

    def test_anchor_costs_and_versioned_cache(self):
        o = owner(grouped=True)
        candidate = MasterCandidate(1, (1.,), (0.,))
        certificates = [SimpleNamespace(scenario_id=s, objective=q) for s, q in (('a', .25), ('b', 1.5))]
        retain_anchor(o, candidate, certificates, 3)
        self.assertEqual(tuple(o.admission_anchor.eta_values), (1.75,))
        self.assertFalse(o.admission_anchor.values.flags.writeable)
        key = add(o, 'a', 1, 2., 0.)
        pool = o.cut_pools['a']
        with patch.object(pool, 'affine_value', wraps=pool.affine_value) as scoring:
            self.assertEqual(pool.anchor_value(key, o.admission_anchor), 0.)
            self.assertEqual(pool.anchor_value(key, o.admission_anchor), 0.)
            self.assertEqual(scoring.call_count, 1)
            retain_anchor(o, replace(candidate, values=(.5,)), certificates, 4)
            self.assertEqual(pool.anchor_value(key, o.admission_anchor), 1.)
            self.assertEqual(scoring.call_count, 2)

    def test_material_anchor_violation_is_an_error(self):
        with self.assertRaisesRegex(LShapedProtocolError, 'certified admission anchor') as caught:
            intersection(1., .01, 1e-7, 1e-6)
        self.assertIn('anchor_violation=0.01', str(caught.exception))
        self.assertIn(f'feasibility_tolerance={1e-6:.17g} (absolute)', str(caught.exception))
        self.assertEqual(intersection(1., 1e-8, 1e-7, 1e-6,
            diagnostic=lambda key: self.fail('unexpected diagnostic work')), 1.)
        for grouped in (False, True):
            for bad_primary in (False, True):
                with self.subTest(grouped=grouped, bad_primary=bad_primary):
                    o = owner(grouped=grouped)
                    for s in o.context.scenario_names:
                        add(o, s, 1, 2., -1. if bad_primary else .01)
                        add(o, s, 2, 1., .01 if bad_primary else -1., fresh=True)
                    candidate = MasterCandidate(2, (0.,), (0.,)*len(o.context.eta_ids))
                    with self.assertRaises(LShapedProtocolError) as error:
                        selection = select_local(o, candidate)
                        if grouped:
                            select_grouped(o, candidate, selection)
                    message = str(error.exception)
                    self.assertIn('anchor_version=1', message)
                    self.assertIn('candidate_id=2', message)
                    self.assertIn('role=primary' if bad_primary else 'role=extra', message)
                    for field in ('anchor_affine_value=', 'anchor_eta_term=', 'value_scale=',
                                  'scaled_anchor_violation=', 'master_violation='):
                        self.assertIn(field, message)
                    evaluation = 2 if bad_primary else 1
                    if grouped:
                        self.assertIn("group_id='g', group_size=2", message)
                        self.assertIn(f'bundle_evaluation_id={evaluation}', message)
                    else:
                        self.assertIn(f"scenario_id='a', cut_id='a:{evaluation}'", message)
                        self.assertIn('absolute_term_sum=', message)

    def test_scale_aware_anchor_tolerance_preserves_cuts_and_detects_bad_rows(self):
        # Reported target-case cancellation: two ~27113 terms differ by 1.1e-6.
        for grouped in (False, True):
            for primary in (False, True):
                for sign in (-1, 1):
                    for relative, violation, rejects in ((1e-9, 1.10365726868622e-6, False),
                            (0., 1.10365726868622e-6, True), (1e-9, .01, True)):
                        with self.subTest(grouped=grouped, primary=primary, sign=sign,
                                          relative=relative, violation=violation):
                            o = owner(grouped=grouped)
                            o.options['cut_anchor_rel_tol'] = relative
                            constant = sign*30218.786105299721
                            anchor_eta = sign*27113.161185474182
                            count = len(o.context.scenario_names)
                            evaluation = 276 if primary else 274
                            for name in o.context.scenario_names:
                                add(o, name, evaluation, constant/count,
                                    (anchor_eta+violation)/count, fresh=primary)
                            o.admission_anchor = AdmissionAnchor(21, np.ones(1), np.array([anchor_eta]))
                            candidate = MasterCandidate(276, (0.,), (constant-1.0224612196907401e-6,))
                            def select():
                                return LShapedEvaluatorModel.aggregate_selected(o, candidate,
                                    select_local(o, candidate))
                            if rejects:
                                with self.assertRaisesRegex(LShapedProtocolError, 'certified admission anchor') as error:
                                    select()
                                self.assertIn('effective_anchor_tolerance=', str(error.exception))
                                self.assertIn('cut_anchor_rel_tol=', str(error.exception))
                            else:
                                cuts = select()
                                if not primary:
                                    # Master separation is below its numerical
                                    # allowance: keep the optional row pooled.
                                    self.assertEqual(cuts, ())
                                    self.assertEqual(o.lshaped_diagnostics['cut_admission']['ambiguous_extras'], 1)
                                    continue
                                self.assertEqual(len(cuts), 1)
                                # Tolerance affects scoring only, never shifts a row.
                                self.assertAlmostEqual(cuts[0].constant, constant)
                                self.assertAlmostEqual(cuts[0].coefficients[0], anchor_eta+violation-constant)

    def test_anchor_scale_is_lazy_and_nonfinite_scores_still_fail(self):
        self.assertEqual(intersection(1., 1e-8, 1e-7, 1e-6,
            anchor_relative_tolerance=1e-9,
            anchor_scale=lambda key: self.fail('unnecessary scale computation')), 1.)
        self.assertEqual(intersection(1., 1.1e-6, 1e-7, 1e-6,
            anchor_relative_tolerance=1e-9, anchor_scale=lambda key: 27113.,
            diagnostic=lambda key: self.fail('unnecessary diagnostics')), 1.)
        for violation, anchored in ((float('nan'), 0.), (1., float('inf'))):
            with self.assertRaisesRegex(LShapedProtocolError, 'Nonfinite admission score'):
                intersection(violation, anchored, 1e-7, 1e-6,
                    anchor_relative_tolerance=1e-9, anchor_scale=lambda key: 27113.)
        with self.assertRaisesRegex(LShapedProtocolError, 'Invalid admission anchor scale'):
            intersection(1., 1e-3, 1e-7, 1e-6,
                anchor_relative_tolerance=1e-9, anchor_scale=lambda key: float('inf'))

    def test_uncertain_primary_keeps_delivery_but_suppresses_ambiguous_extra(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                o = owner(grouped=grouped)
                count = len(o.context.scenario_names)
                for name in o.context.scenario_names:
                    add(o, name, 1, .02/count, -1e-5/count)
                    add(o, name, 2, 5e-7/count, -5e-7/count, fresh=True)
                candidate = MasterCandidate(2, (0.,), (0.,))
                rows = LShapedEvaluatorModel.aggregate_selected(o, candidate,
                    select_local(o, candidate))
                self.assertEqual(len(rows), 1)
                self.assertAlmostEqual(rows[0].constant, 5e-7)
                self.assertAlmostEqual(rows[0].coefficients[0], -1e-6)
                stats = o.lshaped_diagnostics['cut_admission']
                self.assertEqual(stats, dict(selection_calls=1, primary_uncertain=1,
                    extra_candidates=1, ambiguous_extras=1, extra_selected=0))
                for name, pool in o.cut_pools.items():
                    self.assertEqual(pool.numeric_row(f'{name}:1').delivery, 'available')
                # No retirement: the same pooled row is useful at a later point.
                o._fresh_cut_ids.clear()
                rows = LShapedEvaluatorModel.aggregate_selected(o, replace(candidate, candidate_id=3),
                    select_local(o, replace(candidate, candidate_id=3)))
                self.assertEqual(len(rows), 1)
                self.assertAlmostEqual(rows[0].constant, .02)

    def test_extra_requires_incremental_benefit_above_uncertainty(self):
        for grouped in (False, True):
            for useful in (False, True):
                with self.subTest(grouped=grouped, useful=useful):
                    o = owner(grouped=grouped)
                    count = len(o.context.scenario_names)
                    for name in o.context.scenario_names:
                        add(o, name, 1, (1.+1e-6)/count, -1./count)
                        if useful:
                            add(o, name, 2, 3./count, -1./count)
                        add(o, name, 3, 1./count, -1./count, fresh=True)
                    candidate = MasterCandidate(3, (0.,), (0.,))
                    rows = LShapedEvaluatorModel.aggregate_selected(o, candidate,
                        select_local(o, candidate))
                    self.assertEqual([r.constant for r in rows], [1., 3.] if useful else [1.])
                    stats = o.lshaped_diagnostics['cut_admission']
                    self.assertEqual(stats['ambiguous_extras'], 1)
                    self.assertEqual(stats['extra_selected'], int(useful))

    def test_large_scale_extra_with_meaningful_benefit_keeps_original_row(self):
        for grouped in (False, True):
            with self.subTest(grouped=grouped):
                o = owner(grouped=grouped)
                count = len(o.context.scenario_names)
                anchor_eta = 5659.3656985529706
                master_eta = 6214.5642019610059-.25798584121730528
                o.admission_anchor = AdmissionAnchor(16, np.ones(1), np.array([anchor_eta]))
                for name in o.context.scenario_names:
                    add(o, name, 1, 6214.5642019610059/count,
                        5659.3657113531226/count)
                    add(o, name, 2, (master_eta+.1)/count, (anchor_eta-.1)/count, fresh=True)
                candidate = MasterCandidate(2, (0.,), (master_eta,))
                rows = LShapedEvaluatorModel.aggregate_selected(o, candidate,
                    select_local(o, candidate))
                self.assertEqual(len(rows), 2)
                self.assertAlmostEqual(rows[1].constant, 6214.5642019610059)
                self.assertAlmostEqual(rows[1].coefficients[0], 5659.3657113531226-6214.5642019610059)
                self.assertEqual(o.lshaped_diagnostics['cut_admission']['extra_selected'], 1)

    def test_extra_screen_uses_master_scale_even_with_small_anchor_cost(self):
        for grouped in (False, True):
            for sign in (-1., 1.):
                with self.subTest(grouped=grouped, sign=sign):
                    o = owner(grouped=grouped)
                    count = len(o.context.scenario_names)
                    for name in o.context.scenario_names:
                        add(o, name, 1, (sign*1e6+1e-4)/count, -1e-6/count)
                    candidate = MasterCandidate(2, (0.,), (sign*1e6,))
                    rows = LShapedEvaluatorModel.aggregate_selected(o, candidate,
                        select_local(o, candidate))
                    self.assertEqual(rows, ())
                    self.assertEqual(o.lshaped_diagnostics['cut_admission']['ambiguous_extras'], 1)

    def test_ambiguous_primary_does_not_hide_invalid_extras(self):
        for violation, anchored in ((1., .01), (float('nan'), 0.), (1., float('inf'))):
            with self.subTest(violation=violation, anchored=anchored):
                with self.assertRaises(LShapedProtocolError):
                    choose_extra([('bad', violation, anchored)], (5e-7, -5e-7), 1e-7, 1e-6)

    def test_group_scores_complete_bundles_not_individual_intersections(self):
        o = owner(grouped=True)
        # a's favorite and b's favorite belong to different evaluations.
        add(o, 'a', 1, 9., -1.)
        add(o, 'b', 1, 1., -99.)
        add(o, 'a', 2, 2., -3.)
        add(o, 'b', 2, 8., -1.)
        add(o, 'a', 3, 1., -1., True)
        add(o, 'b', 3, 1., -1., True)
        candidate = MasterCandidate(3, (0.,), (0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual([r.constant for r in rows], [2., 10.])
        self.assertEqual(rows[1].coefficients, (-14.,))  # Complete evaluation 2.
        self.assertEqual(o.aggregation._pending_local[2:][0][2], 'a:2')

    def test_grouped_feedback_credits_aggregate_primary_only(self):
        o = owner(grouped=True)
        for name in ('a', 'b'):
            add(o, name, 1, 4., -1.)  # stronger extra is not alpha evidence
            add(o, name, 2, 2., -2., True)
        candidate = MasterCandidate(2, (.8,), (.6,), source='stabilized_master',
                                    screening_values=(0.,), screening_eta_values=(0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual(len(rows), 2)
        np.testing.assert_allclose(o._alpha_cut_feedback, (4., -3., 1.))
        # An aggregate already pending/delivered cannot earn credit twice.
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual(rows, ())
        np.testing.assert_equal(o._alpha_cut_feedback, (0., 0., 0.))

    def test_grouped_feedback_does_not_mistake_extra_for_duplicate_primary(self):
        o = owner(grouped=True, limit=1)
        for name in ('a', 'b'):
            add(o, name, 1, 4., -1.)
            add(o, name, 2, 2., -2., True)
        candidate = MasterCandidate(2, (.8,), (.6,), source='stabilized_master',
                                    screening_values=(0.,), screening_eta_values=(0.,))
        select_grouped(o, candidate, select_local(o, candidate))
        o.aggregation.mark_delivered()
        o.options['max_cuts_per_scenario'] = 2
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].constant, 8.)
        np.testing.assert_equal(o._alpha_cut_feedback, (0., 0., 0.))

    def test_grouped_feedback_does_not_credit_extra_when_primary_not_violated(self):
        o = owner(grouped=True)
        for name in ('a', 'b'):
            add(o, name, 1, 4., -1.)
            add(o, name, 2, -.5, -1., True)
        candidate = MasterCandidate(2, (.8,), (.6,), source='stabilized_master',
                                    screening_values=(0.,), screening_eta_values=(0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].constant, 8.)
        np.testing.assert_equal(o._alpha_cut_feedback, (0., 0., 0.))

    def test_duplicate_bundle_membership_and_incomplete_bundles(self):
        o = owner(grouped=True)
        add(o, 'a', 1, 1., -1.)
        add(o, 'b', 1, 4., -1.)
        # Evaluation 2 repeats a's canonical row but has no b contribution.
        self.assertEqual(add(o, 'a', 2, 1., -1.), 'a:1')
        add(o, 'b', 3, 100., 0.)  # A different incomplete evaluation, not mixed.
        add(o, 'a', 4, 1., -1., True)
        add(o, 'b', 4, 1., -1., True)
        candidate = MasterCandidate(4, (0.,), (0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual([r.constant for r in rows], [2., 5.])
        self.assertEqual(o.cut_pools['a'].evaluation_rows[4], 'a:1')

    def test_group_scalar_reductions_precede_selected_coefficient_reductions(self):
        o = owner(grouped=True)
        for evaluation, (current, anchored) in enumerate(((2., -3.), (3., -1.), (1., -1.)), 1):
            for s in ('a', 'b'):
                add(o, s, evaluation, current, anchored, evaluation == 3)
        shapes = []
        class Comm:
            def Get_rank(self): return 0
            def Get_size(self): return 2
            def Allreduce(self, source, target, op):
                shapes.append(('scores', source.shape))
                target[:] = source
            def Reduce(self, source, target, op, root):
                shapes.append(('coefficients', source.shape))
                target[:] = source
            def gather(self, obj, root):
                return [obj, {} if isinstance(obj, dict) else ()]
            def bcast(self, obj, root): return obj
            def alltoall(self, packets): return [packets[0], {}]
            def allgather(self, obj): return [obj, []]
        o.mpicomm = Comm()
        candidate = MasterCandidate(3, (0.,), (0.,))
        rows = select_grouped(o, candidate, select_local(o, candidate))
        self.assertEqual(len(rows), 2)
        self.assertEqual(shapes, [('scores', (1, 3, 3)), ('coefficients', (2, 2))])


if __name__ == '__main__':
    unittest.main()
