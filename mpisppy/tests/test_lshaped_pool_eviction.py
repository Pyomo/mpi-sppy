"""Owner-pool expiration and approximate anti-eviction history."""

import unittest
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from mpisppy.opt.lshaped_models import LShapedEvaluatorModel
from mpisppy.tests.test_lshaped_admission import add, owner
from mpisppy.tests.test_lshaped_aging import install
from mpisppy.utils.lshaped.admission import select_grouped, select_local
from mpisppy.utils.lshaped.aging import CutAging
from mpisppy.utils.lshaped.cut_pool import _rounded_fingerprint, make_cut_pools
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.pool_eviction import advance_pool_iteration
from mpisppy.utils.lshaped.protocol import MasterCandidate


class TestPoolEviction(unittest.TestCase):
    def pool(self, **options):
        ctx = SimpleNamespace(variable_ids=('x',), scenario_names=('a',), embedded_scenarios=())
        return make_cut_pools(ctx, ('a',), options)['a']

    def row(self, name='first', coefficient=-2., constant=1., candidate=1, eta=True):
        return CutRecord(name, 'a', candidate, constant, ('x',), (coefficient,),
                         (('a', -1.),) if eta else (), (.5,))

    def test_age_window_frees_arrays_aliases_and_cache(self):
        pool = self.pool()
        cut = self.row()
        key = pool.add(cut)
        pool.evaluation_rows.update({1: key, 2: key})
        pool._anchor_values[key] = 1.
        array = weakref.ref(pool.numeric_row(key).coefficients)
        pool.coordinates.iteration = 29
        self.assertEqual(pool.evict(), set())
        # A duplicate that is only generated/inspected is not a selection.
        self.assertEqual(pool.add(replace(cut, cut_id='duplicate', candidate_id=2)), key)
        pool.coordinates.iteration = 30
        self.assertEqual(pool.evict(), {key})
        self.assertIsNone(array())
        self.assertEqual(pool.evaluation_rows, {})
        self.assertEqual(pool._anchor_values, {})
        self.assertEqual(pool._by_id, {})
        self.assertEqual(pool._buckets, {})
        self.assertGreater(pool.coordinates.eviction_stats['bytes_freed'], 0)

    def test_regenerated_rounded_match_is_protected_but_never_deduplicated(self):
        pool = self.pool()
        pool.add(self.row())
        pool.coordinates.iteration = 30
        pool.evict()
        nearby = self.row('nearby', coefficient=-2.-1e-10, candidate=2)
        key = pool.add(nearby)
        self.assertTrue(pool.numeric_row(key).eviction_protected)
        self.assertEqual(pool.record(key), nearby)
        exact = pool.add(self.row('regenerated', candidate=3))
        self.assertNotEqual(key, exact)
        self.assertEqual(len(pool), 2)
        self.assertTrue(pool.numeric_row(exact).eviction_protected)
        pool.coordinates.iteration = 200
        self.assertEqual(pool.evict(), set())
        self.assertEqual(pool.coordinates.eviction_stats['regenerated_protected'], 2)
        self.assertEqual(pool.coordinates.eviction_stats['rounded_regenerations'], 1)

    def test_existing_duplicates_do_not_become_permanently_protected(self):
        pool = self.pool()
        key = pool.add(self.row())
        pool.add(self.row('same'))
        self.assertFalse(pool.numeric_row(key).eviction_protected)
        pool.coordinates.iteration = 30
        self.assertEqual(pool.evict(), {key})

    def test_exact_fingerprints_and_disabled_eviction(self):
        pool = self.pool(cut_pool_hash_digits=0)
        pool.add(self.row())
        pool.coordinates.iteration = 30
        pool.evict()
        key = pool.add(self.row('nearby', coefficient=-2.-1e-10))
        self.assertFalse(pool.numeric_row(key).eviction_protected)
        exact = pool.add(self.row('exact'))
        self.assertTrue(pool.numeric_row(exact).eviction_protected)
        pool = self.pool(cut_pool_age_limit=0)
        pool.add(self.row())
        pool.coordinates.iteration = 200
        self.assertEqual(pool.evict(), set())

    def test_startup_feasibility_and_either_recipient_are_protected(self):
        pool = self.pool()
        keys = [pool.add(self.row(name, coefficient=-i-1., candidate=0 if name == 'startup' else 1,
                    eta=name != 'feasibility')) for i, name in enumerate(('startup', 'feasibility', 'main', 'heuristic'))]
        pool.mark_pending((keys[2],))
        pool.coordinates.recipient = 1
        pool.mark_pending((keys[3],))
        pool.mark_delivered((keys[3],))
        pool.coordinates.recipient = 0
        pool.coordinates.iteration = 200
        self.assertEqual(pool.evict(), set())

    def test_rounding_carry_extremes_constant_and_eta_are_part_of_identity(self):
        pool = self.pool()
        for a, b in ((9.999999999, 10.), (1e300, 1e300*(1.+1e-10)),
                     (1e-300, 1e-300*(1.+1e-10))):
            left = pool.numeric_row(pool.add(self.row(str(a), coefficient=a)))
            right = pool.numeric_row(pool.add(self.row(str(b), coefficient=b)))
            self.assertEqual(_rounded_fingerprint(left, 8), _rounded_fingerprint(right, 8))
        subnormal = pool.numeric_row(pool.add(self.row('subnormal', coefficient=np.nextafter(0., 1.))))
        self.assertIsInstance(_rounded_fingerprint(subnormal, 8), bytes)
        left = pool.numeric_row(pool.add(self.row('left')))
        right = pool.numeric_row(pool.add(self.row('constant', constant=2.)))
        self.assertNotEqual(_rounded_fingerprint(left, 8), _rounded_fingerprint(right, 8))
        other_eta = pool.numeric_row(pool.add(replace(self.row('eta'), eta_coefficients=(('a', -2.),))))
        self.assertNotEqual(_rounded_fingerprint(left, 8), _rounded_fingerprint(other_eta, 8))

    def test_compaction_preserves_live_lookup_and_exact_dedup(self):
        pool = self.pool()
        old = pool.add(self.row())
        pool.coordinates.iteration = 10
        live = pool.add(self.row('live', coefficient=-3.))
        pool.coordinates.iteration = 30
        self.assertEqual(pool.evict(), {old})
        self.assertEqual(pool.add(self.row('duplicate', coefficient=-3.)), live)
        self.assertEqual(pool.affine_value(live, np.array([2.])), -5.)

    def test_retirement_ack_grants_a_full_grace_period(self):
        o = owner(limit=1)
        o.options['cut_age_limit'] = 1
        key = add(o, 'a', 1, 1., 0., True)
        candidate = MasterCandidate(1, (0.,), (0.,))
        aging = CutAging(o)
        install(o, aging, candidate, select_local(o, candidate))
        advance_pool_iteration(o, 50)
        retired = aging.plan(replace(candidate, candidate_id=2, eta_values=(2.,)), 0)
        aging.stage(replace(candidate, candidate_id=2), (), retired, 0)
        advance_pool_iteration(o, 60)
        self.assertIn(key, o.cut_pools['a']._by_id)
        aging.acknowledge(2)
        advance_pool_iteration(o, 89)
        self.assertIn(key, o.cut_pools['a']._by_id)
        advance_pool_iteration(o, 90)
        self.assertNotIn(key, o.cut_pools['a']._by_id)
        self.assertFalse(aging.entries[key].installed)

    def test_grouped_source_is_pinned_by_either_master_until_ack(self):
        o = owner(grouped=True, limit=1)
        o.options['cut_age_limit'] = 1
        for name in o.cut_pools:
            add(o, name, 1, 1., 0., True)
        candidate = MasterCandidate(1, (0.,), (0.,))
        ages = []
        for recipient in (0, 1):
            LShapedEvaluatorModel.select_recipient(o, recipient)
            aging = CutAging(o, heuristic=bool(recipient))
            rows = select_grouped(o, candidate, select_local(o, candidate))
            install(o, aging, candidate, rows)
            ages.append((aging, rows[0].cut_id))
        advance_pool_iteration(o, 40)
        for recipient in (0, 1):
            LShapedEvaluatorModel.select_recipient(o, recipient)
            aging, key = ages[recipient]
            current = replace(candidate, candidate_id=2, eta_values=(3.,))
            retired = aging.plan(current, 0)
            aging.stage(current, (), retired, 0)
            advance_pool_iteration(o, 80+recipient*20)
            self.assertTrue(all(len(p) == 1 for p in o.cut_pools.values()))
            aging.acknowledge(2)
        advance_pool_iteration(o, 129)
        self.assertTrue(all(len(p) == 1 for p in o.cut_pools.values()))
        advance_pool_iteration(o, 130)
        self.assertTrue(all(len(p) == 0 for p in o.cut_pools.values()))
        self.assertEqual(o._evaluation_ids, [])


if __name__ == '__main__':
    unittest.main()
