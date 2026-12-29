"""Solution grouping semantics and distributed startup integration."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import pdist, squareform

from mpisppy import MPI
from mpisppy.utils.lshaped.grouping import (
    cluster_distances,
    coordinate_scales,
    distributed_solution_groups,
    scale_manifest,
    validate_grouping_options,
)
from mpisppy.utils.lshaped.master import MasterBuildContext


class TestSolutionGrouping(unittest.TestCase):
    def test_threshold_budget_and_complete_link_not_chaining(self):
        names = ('a', 'b', 'c', 'outlier')
        matrix = squareform(pdist(np.array([[0.], [.1], [.2], [1.]])))
        groups, info = cluster_distances(names, matrix, threshold=.11)
        self.assertEqual(info['group_count'], 3)
        self.assertIn(('outlier',), dict(groups).values())
        self.assertLessEqual(info['maximum_distance'], .11)
        groups, info = cluster_distances(names, matrix, threshold=.11, max_count=2)
        self.assertEqual(list(dict(groups).values()), [('a', 'b', 'c'), ('outlier',)])
        self.assertEqual(info['threshold_group_count'], 3)
        self.assertTrue(info['cap_forced'])
        self.assertAlmostEqual(info['maximum_distance'], .2)
        _, info = cluster_distances(names, matrix, max_count=2)
        self.assertEqual(info['group_count'], 2)
        self.assertIsNone(info['threshold_group_count'])
        _, info = cluster_distances(names, matrix, threshold=1., max_count=3)
        self.assertEqual(info['group_count'], 1)  # Budget is not a size target.
        self.assertFalse(info['cap_forced'])

    def test_zero_distances_singleton_and_no_scenarios(self):
        for n in (0, 1, 4):
            names = tuple(str(i) for i in range(n))
            groups, info = cluster_distances(names, np.zeros((n, n)), threshold=0.)
            self.assertEqual(len(groups), min(1, n))
            self.assertEqual(info['maximum_distance'], 0.)
        _, info = cluster_distances(('a', 'b'), np.zeros((2, 2)), max_count=20)
        self.assertEqual(info['group_count'], 2)

    def test_scales_exclude_fixed_and_require_unbounded_override(self):
        bounds = ((0., 10.), (7., 7.), (None, None))
        with self.assertRaisesRegex(ValueError, r'cut_group_scales\[2\]'):
            coordinate_scales(bounds)
        indices, scales = coordinate_scales(bounds, [None, None, 100.])
        np.testing.assert_array_equal(indices, [0, 2])
        np.testing.assert_array_equal(scales, [10., 100.])
        indices, scales = coordinate_scales(bounds, [None, None, 0.])
        np.testing.assert_array_equal(indices, [0])
        np.testing.assert_array_equal(scales, [10.])
        for supplied in ([1.], [-1., None, 100.], [True, None, 100.],
                         [1., None, np.inf], [1., None, np.nan]):
            with self.subTest(supplied=supplied), self.assertRaises(ValueError):
                coordinate_scales(bounds, supplied)

    def test_option_conflicts_and_invalid_thresholds(self):
        self.assertFalse(validate_grouping_options({}))
        self.assertTrue(validate_grouping_options({'cut_group_max_count': 2}))
        for extra in ({'cut_group_count': 2}, {'cut_groups': {}},
                      {'cut_aggregation': 'single'}, {'cut_grouping': 'contiguous'}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                validate_grouping_options(dict(cut_group_threshold=.1, **extra))
        for value in (-1., float('nan'), float('inf'), True, '0.1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_grouping_options({'cut_group_threshold': value})
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_grouping_options({'cut_group_max_count': value})
        with self.assertRaises(ValueError):
            validate_grouping_options({'cut_grouping': 'solution'})

    def test_exact_rms_distance_ignores_fixed_and_probability(self):
        context = MasterBuildContext(('a', 'b', 'c'), ('x', 'fixed', 'y'),
            dict.fromkeys(('a', 'b', 'c'), None), (), True, 0.,
            first_stage_bounds=((0., 10.), (5., 5.), (0., 100.)))
        summaries = {'a': (0., (0., 5., 0.)), 'b': (0., (1., 5., 10.)),
                     'c': (0., (10., 5., 100.))}
        with patch('mpisppy.utils.lshaped.grouping.COORDINATES_PER_BLOCK', 1):
            groups, info = distributed_solution_groups(MPI.COMM_SELF, summaries, context,
                {'cut_group_threshold': .11})
        self.assertEqual(list(dict(groups).values()), [('a', 'b'), ('c',)])
        self.assertAlmostEqual(info['maximum_distance'], .1)
        self.assertEqual(info['active_coordinates'], 2)
        self.assertEqual(info['fixed_coordinates'], 1)
        summaries['a'] = (None, summaries['a'][1])
        with self.assertRaisesRegex(ValueError, 'optimal wait-and-see'):
            distributed_solution_groups(MPI.COMM_SELF, summaries, context,
                {'cut_group_max_count': 1})

    def test_all_fixed_coordinates_have_zero_distance(self):
        context = MasterBuildContext(('a', 'b'), ('x',), {'a': None, 'b': None}, (), True, 0.,
                                     first_stage_bounds=((3., 3.),))
        groups, info = distributed_solution_groups(MPI.COMM_SELF,
            {'a': (1., (3.,)), 'b': (2., (3.,))}, context,
            {'cut_group_threshold': 0.})
        self.assertEqual(list(dict(groups).values()), [('a', 'b')])
        self.assertEqual(info['active_coordinates'], 0)
        self.assertEqual(info['maximum_distance'], 0.)

    def test_zero_scales_exclude_coordinates_from_rms_and_grouping(self):
        context = MasterBuildContext(('a', 'b', 'c'), ('x', 'aux', 'free', 'fixed'),
            dict.fromkeys(('a', 'b', 'c'), None), (), True, 0.,
            first_stage_bounds=((0., 10.), (0., 100.), (None, None), (5., 5.)))
        summaries = {'a': (0., (0., 0., -1e6, 5.)),
                     'b': (0., (1., 100., 1e6, 5.)),
                     'c': (0., (2., 50., 0., 5.))}
        # The retained distance is .1, not .1/sqrt(3). Auxiliary variation
        # cannot split the groups; excluded dimensions cannot dilute distance.
        for threshold, count in ((.11, 2), (.09, 3)):
            groups, info = distributed_solution_groups(MPI.COMM_SELF, summaries, context,
                {'cut_group_threshold': threshold, 'cut_group_scales': [None, 0, 0, None]})
            self.assertEqual(len(groups), count)
            self.assertAlmostEqual(info['maximum_distance'], .1 if count == 2 else 0.)
            self.assertEqual(info['active_coordinates'], 1)
            self.assertEqual(info['fixed_coordinates'], 1)
            self.assertEqual(info['excluded_coordinates'], 2)
        groups, info = distributed_solution_groups(MPI.COMM_SELF, summaries, context,
            {'cut_group_threshold': 0., 'cut_group_scales': [0, 0, 0, 0]})
        self.assertEqual(list(dict(groups).values()), [('a', 'b', 'c')])
        self.assertEqual(info['maximum_distance'], 0.)
        self.assertEqual(info['active_coordinates'], 0)
        self.assertEqual(info['fixed_coordinates'], 1)
        self.assertEqual(info['excluded_coordinates'], 3)

    def test_scale_agreement_is_compact_and_preserves_local_options(self):
        import pickle

        from mpisppy.utils.lshaped.prepare import _options_manifest
        scales = [None]*39999 + [100.]
        options = {'cut_group_max_count': 20, 'cut_group_scales': scales, 'cfg': object()}
        manifest = _options_manifest(options)
        self.assertIs(options['cut_group_scales'], scales)
        self.assertNotIn('cfg', manifest)
        self.assertLess(len(pickle.dumps(manifest)), 200)
        self.assertEqual(scale_manifest([None, 100]), scale_manifest((None, 100.)))
        self.assertNotEqual(scale_manifest([None, 100]), scale_manifest([None, 101]))
        self.assertEqual(scale_manifest([None, 0]), scale_manifest([None, -0.]))
        self.assertNotEqual(scale_manifest([None, 0]), scale_manifest([None, 1]))
        with self.assertRaises(ValueError):
            scale_manifest([None, float('nan')])

    def test_generic_configuration_and_scale_file(self):
        import json
        import tempfile
        from pathlib import Path

        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils.cfg_vanilla import lshaped_runtime_options
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'scales.json'
            path.write_text(json.dumps([None, 0, 100.]))
            cfg = configuration()
            cfg.import_argparse(cfg.create_parser('grouping').parse_args([
                '--lshaped-cut-group-threshold', '.05', '--lshaped-cut-group-max-count', '20',
                '--lshaped-cut-group-scales-file', str(path)]))
            options = lshaped_runtime_options(cfg)
            self.assertEqual(options['cut_aggregation'], 'groups')
            self.assertEqual(options['cut_group_threshold'], .05)
            self.assertEqual(options['cut_group_max_count'], 20)
            self.assertEqual(options['cut_group_scales'], [None, 0, 100.])
            cfg.lshaped_cut_groups_file = '/not/read/on/conflict.json'
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                lshaped_runtime_options(cfg)
            cfg.lshaped_cut_groups_file = None
            cfg.lshaped_legacy = True
            with self.assertRaisesRegex(ValueError, 'lshaped_legacy'):
                lshaped_runtime_options(cfg)


@unittest.skipUnless(MPI.COMM_WORLD.Get_size() == 3, 'requires three ranks')
class TestSolutionGroupingMPI(unittest.TestCase):
    def test_all_singletons_use_multicut_without_aggregation(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario

        for neighborhood in (False, True):
            with self.subTest(neighborhood=neighborhood), patch(
                    'mpisppy.utils.lshaped.aggregation.FixedAggregation',
                    side_effect=AssertionError('Singletons must not initialize aggregation')):
                result = solve_lshaped(('a', 'b'), scenario,
                    dict(root_solver='highs', sp_solver='highs',
                         neighborhood_master=neighborhood, cut_group_threshold=0.,
                         max_cuts_per_scenario=2, max_iter=40, lp_max_iter=2,
                         abs_gap=1e-6, rel_gap=0.))
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, 8.75)
                self.assertAlmostEqual(result.outer_bound, 8.75)
                self.assertEqual(result.wheel.spcomm.opt.context.aggregation_groups, ())
                self.assertEqual(result.wheel.spcomm.opt.context.eta_ids, ('a', 'b'))
                info = result.local_diagnostics['solution_grouping']
                self.assertEqual(info['group_count'], 2)
                self.assertIn('using multicut', info['summary'])

    def test_xpress_persistent_integer_startup_and_neighborhood(self):
        import pyomo.environ as pyo

        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_startup import scenario
        if not pyo.SolverFactory('xpress_persistent').available(exception_flag=False):
            self.skipTest('Xpress unavailable')
        result = solve_lshaped(('a', 'b'), scenario,
            dict(root_solver='xpress_persistent', sp_solver='xpress_persistent',
                 root_solver_options={'threads': 1}, sp_solver_options={'threads': 1},
                 neighborhood_master=True, cut_group_threshold=0., cut_group_max_count=1,
                 max_iter=40, lp_max_iter=2, abs_gap=1e-6, rel_gap=0.))
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 8.75)
        self.assertAlmostEqual(result.outer_bound, 8.75)
        info = result.local_diagnostics['solution_grouping']
        self.assertTrue(info['cap_forced'])
        self.assertEqual(info['group_count'], 1)

    def test_distributed_distances_match_serial_with_empty_owner_and_short_block(self):
        comm = MPI.COMM_WORLD
        names = ('a', 'b', 'c', 'd')
        bounds = ((0., 10.), (0., 100.), (0., 2.), (4., 4.))
        context = MasterBuildContext(names, ('x', 'y', 'z', 'fixed'), dict.fromkeys(names, None),
                                      (), True, 0., first_stage_bounds=bounds)
        values = np.array([[0., 0., 0., 4.], [1., 10., .2, 4.],
                           [9., 90., 1.8, 4.], [10., 100., 2., 4.]])
        # Deliberately different ownership order; rank 1 owns nothing.
        selected = (2, 0) if comm.rank == 0 else (3, 1) if comm.rank == 2 else ()
        summaries = {names[i]: (0., tuple(values[i])) for i in selected}
        for scales, active in ((None, [0, 1, 2]), ([None, 0, None, None], [0, 2]),
                               ([0, 0, 0, 0], [])):
            with self.subTest(scales=scales):
                matrix = (squareform(pdist(values[:, active]/np.array([10., 100., 2.])[active]))
                          / np.sqrt(len(active)) if active else np.zeros((4, 4)))
                expected, _ = cluster_distances(names, matrix, threshold=.15)
                with patch('mpisppy.utils.lshaped.grouping.COORDINATES_PER_BLOCK', 2):
                    groups, info = distributed_solution_groups(comm, summaries, context,
                        {'cut_group_threshold': .15, 'cut_group_scales': scales})
                self.assertEqual(groups, expected)
                self.assertAlmostEqual(info['maximum_distance'], .1 if active else 0.)
                self.assertEqual(info['active_coordinates'], len(active))
                self.assertEqual(info['excluded_coordinates'], 3-len(active))
    def abort_mid_block_distance_failure(self):
        from scipy.spatial.distance import cdist
        comm = MPI.COMM_WORLD
        context = MasterBuildContext(('a', 'b'), ('x',), {'a': None, 'b': None}, (), True, 0.,
                                     first_stage_bounds=((0., 1.),))
        summaries = {('a', 'b')[comm.rank]: (0., (float(comm.rank),))} if comm.rank < 2 else {}
        def fail_one(*args, **kwargs):
            if comm.rank == 0:
                raise RuntimeError('injected distance failure')
            return cdist(*args, **kwargs)
        with patch('scipy.spatial.distance.cdist', side_effect=fail_one):
            distributed_solution_groups(comm, summaries, context,
                {'cut_group_max_count': 1})

    def test_scale_manifest_detects_rank_disagreement_before_solves(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_stage0 import NAMES, accounting_scenario
        for neighborhood in (False, True):
            with self.subTest(neighborhood=neighborhood), self.assertRaisesRegex(ValueError, 'agree'):
                solve_lshaped(NAMES, accounting_scenario,
                    dict(root_solver='highs', sp_solver='highs', cut_group_max_count=2,
                         cut_group_scales=[1.+MPI.COMM_WORLD.rank], neighborhood_master=neighborhood))

    def test_public_startup_explicit_master_embedding_and_neighborhood(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_aggregation_mpi import TestFixedAggregationMPI
        from mpisppy.tests.test_lshaped_stage0 import (
            NAMES,
            accounting_scenario,
            explicit_master,
        )
        expected = TestFixedAggregationMPI().expected()
        for neighborhood, embedded in ((False, ()), (True, ()), (False, ('low', 'mid')), (False, NAMES)):
            with self.subTest(neighborhood=neighborhood, embedded=embedded):
                options = TestFixedAggregationMPI().options(cut_group_threshold=0., cut_group_max_count=1,
                    neighborhood_master=neighborhood)
                result = solve_lshaped(NAMES, accounting_scenario, options,
                    root_scenarios=embedded, master_creator=None if embedded else explicit_master)
                self.assertEqual(result.termination, 'optimal')
                self.assertAlmostEqual(result.inner_bound, expected, places=6)
                self.assertAlmostEqual(result.outer_bound, expected, places=6)
                info = result.local_diagnostics['solution_grouping']
                self.assertEqual(info['group_count'], int(len(embedded) < len(NAMES)))
                self.assertEqual({s for group in info['groups'].values() for s in group}, set(NAMES)-set(embedded))
                if not embedded:
                    self.assertTrue(info['cap_forced'])
                    self.assertEqual(info['threshold_group_count'], 3)
                    self.assertAlmostEqual(info['maximum_distance'], .8)

    def test_early_startup_exit_does_not_claim_a_partition(self):
        from mpisppy.opt.lshaped import solve_lshaped
        from mpisppy.tests.test_lshaped_stage0 import NAMES, accounting_scenario
        for extra, expected in (({'max_iter': 0}, 'iteration_limit'), ({'time_limit': 0.}, 'time_limit')):
            result = solve_lshaped(NAMES, accounting_scenario,
                dict(root_solver='highs', sp_solver='highs', cut_group_max_count=2, **extra))
            self.assertEqual(result.termination, expected)
            self.assertNotIn('solution_grouping', result.local_diagnostics)


if __name__ == '__main__':
    unittest.main()
