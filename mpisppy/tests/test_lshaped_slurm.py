"""Shared Slurm deadlines and their propagation into all L-shaped cylinders."""
import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mpisppy import MPI
from mpisppy.opt.lshaped_driver import Coordinator
from mpisppy.tests.test_lshaped_integration import configuration
from mpisppy.tests.test_lshaped_neighborhood import scenario
from mpisppy.utils import cfg_vanilla
from mpisppy.utils.lshaped.prepare import _materialize_lshaped_cylinders
from mpisppy.utils.sputils import slurm_deadline


class TestLShapedSlurmOptions(unittest.TestCase):
    def test_generic_cli_forwards_buffer_without_a_run_time_limit(self):
        cfg = configuration()
        self.assertNotIn('slurm_buffer_seconds', cfg_vanilla.lshaped_runtime_options(cfg))
        cfg.import_argparse(cfg.create_parser('lshaped').parse_args([
            '--slurm-buffer-seconds', '120']))
        options = cfg_vanilla.lshaped_runtime_options(cfg)
        self.assertEqual(options['slurm_buffer_seconds'], 120.)
        self.assertIsNone(options.get('time_limit'))

    def test_shared_deadline_validation_and_expired_allocation(self):
        for value in ('nan', 'inf', 'not-a-time'):
            with self.subTest(value=value), patch.dict(os.environ, SLURM_JOB_END_TIME=value):
                with self.assertRaisesRegex(RuntimeError, 'SLURM_JOB_END_TIME'):
                    slurm_deadline({'slurm_buffer_seconds': 0})
        with patch.dict(os.environ, SLURM_JOB_END_TIME='1000'), \
                patch('mpisppy.utils.sputils.time.time', return_value=1100), \
                patch('mpisppy.utils.sputils.time.perf_counter', return_value=500):
            self.assertEqual(slurm_deadline({'slurm_buffer_seconds': 60}), (340., 1000., 60.))


@unittest.skipUnless(MPI.COMM_WORLD.size == 3, 'requires three MPI ranks')
class TestLShapedSlurmMPI(unittest.TestCase):
    def options(self, **extra):
        return dict(root_solver='highs', sp_solver='highs',
                    stabilization_initial_reference='xbar',
                    stabilization_initial_reference_weight=0., **extra)

    def test_earliest_deadline_reaches_all_cylinders_and_coordinator(self):
        for heuristic in (False, True):
            for run_limit, expected in ((None, 540.), (120., 120.), (900., 540.)):
                with self.subTest(heuristic=heuristic, run_limit=run_limit):
                    before = time.monotonic()
                    with patch.dict(os.environ, SLURM_JOB_END_TIME=str(time.time()+600.)):
                        hub, spokes = _materialize_lshaped_cylinders(
                            ('low', 'high'), scenario, self.options(
                                slurm_buffer_seconds=60., time_limit=run_limit,
                                neighborhood_master=heuristic), comm=MPI.COMM_WORLD)
                    self.assertEqual(len(spokes), 2 if heuristic else 1)
                    for cylinder in (hub, *spokes):
                        options = cylinder['opt_kwargs']['options']
                        deadline = options['_solve_deadline']
                        self.assertLessEqual(deadline, before+expected+.1)
                        self.assertGreater(deadline, before+expected-10.)
                        self.assertLessEqual(options['time_limit'], expected+.1)
                        coordinator = Coordinator(SimpleNamespace(options=options, is_minimizing=True))
                        with patch('mpisppy.opt.lshaped_driver.time.monotonic', return_value=deadline-.01):
                            self.assertFalse(coordinator.expired())
                        with patch('mpisppy.opt.lshaped_driver.time.monotonic', return_value=deadline+.01):
                            self.assertTrue(coordinator.expired())

    def test_missing_environment_fails_collectively_before_scenario_construction(self):
        creator = Mock(side_effect=AssertionError('unexpected scenario construction'))
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(Exception, 'SLURM_JOB_END_TIME'):
            _materialize_lshaped_cylinders(('low', 'high'), creator,
                self.options(slurm_buffer_seconds=60.), comm=MPI.COMM_WORLD)
        creator.assert_not_called()
