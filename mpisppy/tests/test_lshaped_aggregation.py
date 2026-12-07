###############################################################################
# mpi-sppy: MPI-based Stochastic Programming in PYthon
#
# Copyright (c) 2026, Lawrence Livermore National Security, LLC, Alliance for
# Sustainable Energy, LLC, The Regents of the University of California, et al.
# All rights reserved. Please see the files COPYRIGHT.md and LICENSE.md for
# full copyright and license information.
###############################################################################
"""Fixed-group validity, constituent history, and bounded reductions."""

import unittest
from dataclasses import replace

import pyomo.environ as pyo

from mpisppy import MPI
from mpisppy.utils.lshaped.aggregation import (
    AggregationSelection,
    FixedAggregation,
    baseline_cut,
    normalize_groups,
)
from mpisppy.utils.lshaped.cut_pool import make_cut_pools
from mpisppy.utils.lshaped.data import CutRecord
from mpisppy.utils.lshaped.master import MasterBuildContext
from mpisppy.utils.lshaped.numeric import NumericCodec
from mpisppy.utils.lshaped.prepare import (
    scenario_metadata,
    split_recourse,
)
from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate
from mpisppy.utils.lshaped.startup import initialize
from mpisppy.utils.sputils import attach_root_node


def context(names=('a', 'b'), n=2, groups=None):
    groups = (('g', names),) if groups is None else groups
    return MasterBuildContext(names, tuple(f'ROOT:{i}' for i in range(n)),
                              dict.fromkeys(names, 0.), (), True, 0., groups)


def cut(s, key, constant, coefficient=0., candidate=0):
    return CutRecord(key, s, candidate, constant, ('ROOT:0',), (coefficient,), ((s, -1.),))


class TestFixedAggregation(unittest.TestCase):
    def test_count_groups_are_balanced_canonical_and_exclude_embedded(self):
        names = tuple(f's{i}' for i in range(25))
        embedded = ('s3', 's8')
        decomposed = tuple(s for s in names if s not in embedded)
        for count in (1, 2, 7, 12, len(decomposed)):
            with self.subTest(count=count):
                options = {'cut_group_count': count}
                groups = normalize_groups(names, embedded, options)
                self.assertEqual(len(groups), count)
                self.assertEqual(groups, tuple(sorted(groups)))
                self.assertEqual(groups, normalize_groups(names, embedded,
                    dict(options, cut_aggregation='groups')))
                sizes = [len(members) for _, members in groups]
                self.assertLessEqual(max(sizes)-min(sizes), 1)
                self.assertEqual(sizes, sorted(sizes, reverse=True))
                self.assertEqual([s for _, members in groups for s in members],
                                 list(decomposed))
                self.assertEqual(groups, normalize_groups(names, embedded,
                    {'cut_aggregation': 'groups', 'cut_groups': dict(groups)}))
                self.assertEqual(options, {'cut_group_count': count})

    def test_count_group_errors(self):
        for count in (0, -1, True, 1.5, '2', 3):
            with self.subTest(count=count), self.assertRaisesRegex(ValueError, 'cut_group_count'):
                normalize_groups(('a', 'b', 'c'), ('c',), {'cut_group_count': count})
        for extra in ({'cut_aggregation': 'single'}, {'cut_aggregation': 'multicut'},
                      {'cut_groups': {'g': ['a', 'b']}}, {'cut_groups': {}}):
            with self.subTest(extra=extra), self.assertRaisesRegex(ValueError, 'cut_group_count'):
                normalize_groups(('a', 'b'), (), dict(cut_group_count=1, **extra))
        with self.assertRaisesRegex(ValueError, 'decomposed scenarios'):
            normalize_groups(('a',), ('a',), {'cut_group_count': 1})
        self.assertEqual(normalize_groups(('a',), (), {'cut_group_count': None}), ())

    def test_batch_size_must_be_positive_integer(self):
        for invalid in (0, -1, 1.5, True, None):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, 'aggregation_batch_size'):
                FixedAggregation(context(), {}, batch_size=invalid)

    def test_partial_batches_match_single_row_reductions_and_reuse_buffers(self):
        names = tuple(f's{i}' for i in range(5))
        ctx = context(names, n=3, groups=tuple((f'g{i}', (s,)) for i, s in enumerate(names)))
        pools = make_cut_pools(ctx, names)
        chosen = {}
        for i, (name, pool) in enumerate(pools.items()):
            chosen[name] = tuple(pool.add(CutRecord(f'{name}:{j}', name, 1, float(10+i-j),
                (f'ROOT:{i%3}',), (float(-i-j-1),), ((name, -1.),))) for j in range(2))
        selection = AggregationSelection((), chosen)
        candidate = MasterCandidate(1, (0., 0., 0.), (0., 100., 0., 0., 0.))
        class Comm:
            def __init__(self): self.shapes, self.buffers = [], []
            def Get_rank(self): return 0
            def Get_size(self): return 2
            def gather(self, data, root): return [data, {} if isinstance(data, dict) else ()]
            def bcast(self, data, root): return data
            def Reduce(self, send, recv, op, root):
                assert send.flags.c_contiguous and recv.flags.c_contiguous
                self.shapes.append(send.shape)
                self.buffers.append((id(send.base), id(recv.base)))
                recv[:] = send
        baseline = FixedAggregation(ctx, pools, batch_size=1).combine(
            candidate, selection, Comm(), 0, limit=2, reserve=False)
        for size in (3, 8):
            with self.subTest(batch_size=size):
                state, comm = FixedAggregation(ctx, pools, batch_size=size), Comm()
                empty = AggregationSelection((), dict.fromkeys(names, ()))
                no_rows = state.combine(candidate, empty, comm, 0, reserve=False)
                self.assertEqual(no_rows.cuts, ())
                self.assertEqual(comm.shapes, [])
                self.assertIsNone(state._send)
                self.assertIsNone(state._recv)
                preview = state.combine(candidate, selection, comm, 0, limit=2, reserve=False)
                self.assertEqual(preview, baseline)
                self.assertEqual([s[0] for s in comm.shapes], [size]*(10//size) + [10%size])
                self.assertEqual(len(set(comm.buffers)), 1)
                buffers = (id(state._send), id(state._recv))
                # A later shorter selection reuses the same allocation. Sparse
                # supports differ between groups: uncleared slots corrupt it.
                shorter = AggregationSelection((), {name: keys[:1] for name, keys in chosen.items()})
                expected = FixedAggregation(ctx, pools, batch_size=1).combine(
                    candidate, shorter, Comm(), 0, reserve=False)
                again = state.combine(candidate, shorter, comm, 0, reserve=False)
                self.assertEqual(again, expected)
                self.assertEqual((id(state._send), id(state._recv)), buffers)

    def test_group_normalization_and_partition_errors(self):
        names = ('a', 'b', 'c')
        self.assertEqual(normalize_groups(names, ('c',), {}), ())
        self.assertEqual(normalize_groups(names, ('c',), {'cut_aggregation': 'single'}),
                         (('all_recourse', ('a', 'b')),))
        self.assertEqual(normalize_groups(names, (), {'cut_aggregation': 'groups',
            'cut_groups': {'z': ['c', 'a'], 'b': ['b']}}), (('b', ('b',)), ('z', ('a', 'c'))))
        for options in ({'cut_aggregation': 'bad'}, {'cut_groups': {'g': ['a', 'b']}},
                        {'cut_aggregation': 'groups'},
                        *({'cut_aggregation': 'groups', 'cut_groups': groups} for groups in (
                            {'g': []}, {'g': ['a']}, {'g': ['a', 'a', 'b']},
                            {'g': ['a', 'b', 'c']}, {'g': ['a', 'b'], 'h': ['a']}, {'': ['a', 'b']}))):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    normalize_groups(names, ('c',), options)

    def test_no_double_weight_and_reuse_delivered_contributors(self):
        ctx = context()
        pools = make_cut_pools(ctx, ctx.scenario_names)
        pools['a'].add(cut('a', 'a0', 1., -.25))
        pools['b'].add(cut('b', 'b0', 6., -1.5))
        for name, pool in pools.items():
            pool.mark_pending((name+'0',))
            pool.mark_delivered((name+'0',))
        candidate = MasterCandidate(1, (0., 0.), (0.,))
        state = FixedAggregation(ctx, pools)
        selection = AggregationSelection((), {'a': ('a0',), 'b': ('b0',)})
        rows = state.combine(candidate, selection, MPI.COMM_SELF, 0)
        self.assertEqual(len(rows), 1)
        self.assertIsNone(rows[0].scenario_id)
        self.assertEqual(rows[0].aggregation_group, 'g')
        self.assertEqual(rows[0].constant, 7.)
        self.assertEqual(rows[0].coefficients, (-1.75,))
        self.assertEqual(rows[0].eta_coefficients, (('g', -1.),))
        state.mark_delivered()
        for pool in pools.values():
            self.assertIn(rows[0].cut_id, pool.aggregation_history)
        # Runtime rebuilds owner-local history from the startup pools. It must
        # suppress the already installed aggregate before admitting new rows.
        state = FixedAggregation(ctx, pools)
        self.assertEqual(state.combine(candidate, selection, MPI.COMM_SELF), ())
        self.assertTrue(state.owns_group('g'))
        # A stronger new b row can combine with delivered a0; no scenario-row
        # delivery flag can suppress that constituent.
        pools['b'].add(cut('b', 'b1', 8., -.5, candidate=1))
        selection = AggregationSelection((), {'a': ('a0',), 'b': ('b1',)})
        next_rows = state.combine(replace(candidate, candidate_id=2), selection, MPI.COMM_SELF)
        self.assertEqual(len(next_rows), 1)
        self.assertNotEqual(rows[0].cut_id, next_rows[0].cut_id)
        self.assertEqual(next_rows[0].constant, 9.)

    def test_diagonal_slots_identity_and_group_violation(self):
        ctx = context()
        pools = make_cut_pools(ctx, ctx.scenario_names)
        pools['a'].add(cut('a', 'a0', 4.))
        pools['b'].add(cut('b', 'b0', 8.))
        pools['b'].add(cut('b', 'b1', 6.))
        selection = AggregationSelection((), {'a': ('a0',), 'b': ('b0', 'b1')})
        state = FixedAggregation(ctx, pools)
        candidate = MasterCandidate(1, (0., 0.), (0.,))
        rows = state.combine(candidate, selection, MPI.COMM_SELF, 0, limit=2)
        self.assertEqual([r.constant for r in rows], [12., 10.])
        state.mark_delivered()
        self.assertEqual(state.combine(replace(candidate, candidate_id=2), selection,
                                       MPI.COMM_SELF, 0, limit=2), ())
        # Equivalent source rows with different creation IDs/order get the same
        # aggregate identity; metadata collection order is immaterial.
        other = make_cut_pools(ctx, tuple(reversed(ctx.scenario_names)))
        other['a'].add(cut('a', 'different-a', 4.))
        other['b'].add(cut('b', 'different-b', 8.))
        state2 = FixedAggregation(ctx, other)
        alternate = AggregationSelection((), {'a': ('different-a',), 'b': ('different-b',)})
        row = state2.combine(candidate, alternate, MPI.COMM_SELF, 0)[0]
        self.assertEqual(row.cut_id, rows[0].cut_id)
        # A high group eta suppresses an otherwise unchanged aggregate.
        empty = FixedAggregation(ctx, other).combine(replace(candidate, eta_values=(100.,)),
            alternate, MPI.COMM_SELF, 0)
        self.assertEqual(empty, ())

    def test_finite_baseline_fallback_and_codec_group_ownership(self):
        for bad in (None, float('inf'), float('nan')):
            with self.assertRaises(LShapedProtocolError):
                baseline_cut('a', bad)
        self.assertEqual(baseline_cut('a', -5.).constant, -5.)
        ctx = context()
        candidate = MasterCandidate(1, (0., 0.), (0.,))
        codec = NumericCodec(ctx)
        row = CutRecord('aggregate:g', None, 1, -5., (), (), (('g', -1.),), aggregation_group='g')
        self.assertEqual(codec.unpack_cuts(codec.pack_cuts((row,), candidate), candidate), (row,))
        for bad in (replace(row, scenario_id='a'), replace(row, aggregation_group='unknown'),
                    replace(row, eta_coefficients=(('a', -1.),))):
            with self.assertRaises(LShapedProtocolError):
                codec.pack_cuts((bad,), candidate)
        packet = codec.pack_cuts((row,), candidate)
        packet[-1] = -2.
        with self.assertRaisesRegex(LShapedProtocolError, 'eta support'):
            codec.unpack_cuts(packet, candidate)

    def test_group_names_and_scenario_names_have_distinct_wire_coordinates(self):
        ctx = context(('a', 'b', 'c'), n=1, groups=(('b', ('a', 'c')), ('a', ('b',))))
        codec = NumericCodec(ctx)
        self.assertEqual(codec.scenario_index['b'], 1)
        self.assertEqual(codec.eta_index['b'], 0)
        candidate = MasterCandidate(1, (2.,), (10., 20.))
        self.assertEqual(codec.unpack_candidate(codec.pack_candidate(candidate)), candidate)
        row = CutRecord('group-b', None, 1, 7., ('ROOT:0',), (2.,),
                        (('b', -1.),), aggregation_group='b')
        self.assertEqual(codec.unpack_cuts(codec.pack_cuts((row,), candidate), candidate), (row,))
        source = replace(row, scenario_id='b', aggregation_group=None)
        for invalid in (source, replace(row, eta_coefficients=(('a', -1.), ('c', -1.)))):
            with self.assertRaises(LShapedProtocolError):
                codec.pack_cuts((invalid,), candidate)
        with self.assertRaisesRegex(LShapedProtocolError, 'eta length'):
            replace(candidate, eta_values=(1., 2., 3.)).validate(ctx)
        statuses = [dict(scenario_id=s, candidate_id=1, status='optimal',
                        termination_condition='optimal', objective=float(i))
                    for i, s in enumerate(ctx.scenario_names)]
        packet = codec.pack_statuses(statuses, 1)
        self.assertEqual(codec.unpack_statuses(packet)['scenarios'], statuses)

    def test_startup_unbounded_scenario_uses_supplied_eta_baseline(self):
        cache = {}
        for name in ('a', 'b'):
            model = pyo.ConcreteModel()
            model.x = pyo.Var(bounds=(0, None))
            model.y = pyo.Var(bounds=(0, None))
            if name == 'b':
                model.limit = pyo.Constraint(expr=model.x <= 3)
            model.obj = pyo.Objective(expr=-model.x)
            model._mpisppy_probability = .25 if name == 'a' else .75
            attach_root_node(model, -model.x, [model.x])
            cache[name] = model
        metadata = {s: scenario_metadata(m, 2) for s, m in cache.items()}
        ctx = context(n=1)
        state, rows = initialize(MPI.COMM_SELF, cache, metadata, ctx, {'sp_solver': 'highs'},
                                 split_recourse)
        pools = state[3]
        self.assertEqual(pools['a'].numeric_row('a:eta-lower-bound').constant, 0.)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row.aggregation_group == 'g' for row in rows))
        for x in (0., 2., 3.):
            for row in rows:
                self.assertLessEqual(row.violation({'ROOT:0': x}, {'g': 0.}), 1e-7)
        self.assertEqual(len(pools['a'].aggregation_history), 2)

    def test_300_scenarios_40000_coordinates_use_bounded_reusable_batches(self):
        names = tuple(f's{i}' for i in range(300))
        groups = tuple((f'g{i}', (s,)) for i, s in enumerate(names))
        ctx = context(names, 40000, groups)
        pools = make_cut_pools(ctx, names)
        for s in names:
            pools[s].add(cut(s, s+':row', 1/300, 2/300))
        selection = AggregationSelection((), {s: (s+':row',) for s in names})
        class Comm:
            def __init__(self):
                self.buffers = []
                self.shapes = []
            def Get_rank(self):
                return 0
            def Get_size(self):
                return 2
            def gather(self, data, root):
                # Only small IDs/signatures can enter this collective.
                if isinstance(data, dict):
                    assert all(isinstance(key, str) and all(isinstance(sig, bytes) for _, sig in entries)
                               for key, entries in data.items())
                    return [data, {}]
                assert all(isinstance(key, str) for key in data)
                return [data, ()]
            def bcast(self, data, root):
                return data
            def Reduce(self, send, recv, op, root):
                assert send.shape == recv.shape
                assert send.shape[1] == 40001 and send.shape[0] <= 8
                self.shapes.append(send.shape)
                self.buffers.append((id(send.base), id(recv.base)))
                recv[:] = send
        comm = Comm()
        state = FixedAggregation(ctx, pools)
        rows = state.combine(MasterCandidate(1, (0.,)*40000, (0.,)*len(ctx.eta_ids)), selection,
                             comm, 0)
        self.assertEqual(len(rows), 300)
        self.assertEqual(len(comm.shapes), 38)
        self.assertEqual(comm.shapes[-1], (4, 40001))
        self.assertEqual(state._send.nbytes, 8*40001*8)
        self.assertEqual(len(set(comm.buffers)), 1)
        self.assertAlmostEqual(sum(row.constant for row in rows), 1.)
        self.assertAlmostEqual(sum(row.coefficients[0] for row in rows), 2.)

        # A large configured cap does not allocate unused rows for small runs.
        small = context(names, 40000, (('g', names),))
        small_state = FixedAggregation(small, make_cut_pools(small, names), batch_size=100)
        for s in names:
            small_state.pools[s].add(cut(s, s+':row', 1/300, 2/300))
        small_state.combine(MasterCandidate(1, (0.,)*40000, (0.,)), selection,
                            Comm(), 0)
        self.assertEqual(small_state._send.shape, (1, 40001))


if __name__ == '__main__':
    unittest.main()
