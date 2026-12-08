"""Independent heuristic mailboxes, delivery state, and shared recourse."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from mpisppy import MPI
from mpisppy.cylinders.lshaped_master import LShapedExtraNeighborhoodSpoke
from mpisppy.opt.lshaped import solve_lshaped
from mpisppy.opt.lshaped_driver import NEIGHBORHOOD_SOURCES
from mpisppy.opt.lshaped_models import LShapedMasterModel
from mpisppy.tests.test_lshaped_neighborhood import explicit, scenario
from mpisppy.utils.lshaped.defaults import neighborhood_master_count


class TestMultipleNeighborhoodConfiguration(unittest.TestCase):
    def test_out_of_order_heuristic_streams_have_independent_observation_ids(self):
        from mpisppy.opt.lshaped_driver import Coordinator
        from mpisppy.utils.lshaped.protocol import LShapedProtocolError, MasterCandidate
        coordinator = Coordinator(SimpleNamespace(options={}))
        second = MasterCandidate(5, (2.,), (0., 0.), phase='incumbent', source='neighborhood')
        first = MasterCandidate(1, (2.,), (0., 0.), phase='incumbent', source='neighborhood')
        coordinator.observe(second, heuristic=True, recipient=2)
        coordinator.observe(first, heuristic=True, recipient=1)
        self.assertEqual(coordinator.iterations, 0)
        with self.assertRaises(LShapedProtocolError):
            coordinator.observe(second, heuristic=True, recipient=2)

    def test_aging_diagnostics_are_independent_per_recipient(self):
        from mpisppy.utils.lshaped.aging import CutAging
        owner = SimpleNamespace(options={}, mpicomm=MPI.COMM_SELF)
        states = [CutAging(owner, heuristic=bool(i), recipient=i) for i in range(3)]
        keys = ('cut_aging', 'heuristic_cut_aging', 'heuristic_cut_aging_2')
        for i, key in enumerate(keys):
            self.assertIs(owner.lshaped_diagnostics[key], states[i].stats)
        states[2].stats['retired'] = 1
        self.assertEqual(states[1].stats['retired'], 0)

    def test_factory_and_generic_configuration(self):
        from mpisppy.tests.test_lshaped_integration import configuration
        from mpisppy.utils import cfg_vanilla
        cfg = configuration()
        cfg.lshaped_neighborhood_master = True
        cfg.lshaped_neighborhood_master_count = 2
        hub = cfg_vanilla.lshaped_hub(cfg, scenario, None, ('low', 'high'))
        self.assertEqual(len(hub['required_spokes']), 3)
        self.assertIs(hub['required_spokes'][2]['spoke_class'], LShapedExtraNeighborhoodSpoke)
        self.assertTrue(all(s['rank_count'] == 1 for s in hub['required_spokes']))
        self.assertEqual(hub['opt_kwargs']['options']['max_cuts_per_scenario'], 2)
        for invalid in (0, 3, True, 1.5, '2'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                neighborhood_master_count(dict(neighborhood_master=True, neighborhood_master_count=invalid))
        self.assertEqual(neighborhood_master_count({}), 0)
        self.assertEqual(neighborhood_master_count({'neighborhood_master': True}), 1)

    def test_mailboxes_do_not_share_fields(self):
        from mpisppy.cylinders.lshaped_master import (
            LShapedMasterSpoke,
            LShapedNeighborhoodSpoke,
        )
        from mpisppy.cylinders.lshaped_transport import CHANNELS, MAIN_FIELDS
        from mpisppy.cylinders.spcommunicator import _GLOBAL_OR_SCALAR_FIELDS
        classes = (LShapedMasterSpoke, LShapedNeighborhoodSpoke, LShapedExtraNeighborhoodSpoke)
        sends = [set(c.send_fields) for c in classes]
        self.assertTrue(all(s <= _GLOBAL_OR_SCALAR_FIELDS for s in sends))
        for i in range(3):
            for j in range(i):
                self.assertFalse(sends[i] & sends[j])
        for cls in classes:
            for field in CHANNELS:
                mapped = cls.field_map.get(field, field)
                self.assertEqual(MAIN_FIELDS.get(mapped, mapped), field)

    def test_invalid_spoke_count_override_is_rejected_before_preparation(self):
        from mpisppy.utils.lshaped.prepare import (
            _prepare_lshaped_cylinders,
            lshaped_cylinders,
        )
        for invalid in (True, 1.0):
            hub, spokes = lshaped_cylinders(('low', 'high'), scenario,
                dict(root_solver='highs', sp_solver='highs', neighborhood_master=True))
            spokes[1]['opt_kwargs']['options']['neighborhood_master_count'] = invalid
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'neighborhood_master_count must be 1 or 2'):
                _prepare_lshaped_cylinders(hub, spokes, MPI.COMM_SELF)


@unittest.skipUnless(MPI.COMM_WORLD.size in (4, 6), 'requires four or six ranks')
class TestMultipleNeighborhoodMPI(unittest.TestCase):
    def run_case(self, **overrides):
        from mpisppy.opt import lshaped_driver
        original = lshaped_driver.solve_master
        def delayed(owner):
            if isinstance(owner, LShapedMasterModel) and owner.solver_state.iteration > 1:
                time.sleep(.3)
            return original(owner)
        options = dict(root_solver='highs', sp_solver='highs', neighborhood_master=True,
            neighborhood_master_count=2, synchronous_stabilization=False,
            lp_max_iter=3, lp_recourse_rel_tol=None, abs_gap=1e-7, rel_gap=0., max_iter=30,
            cut_age_limit=1, payload_words=8, control_payload_words=8)
        options.update(overrides)
        with patch.object(lshaped_driver, 'solve_master', delayed):
            return solve_lshaped(('low', 'high'), scenario, options,
                                 master_creator=(None if options.get('cut_aggregation') in ('single', 'groups')
                                                 else explicit))

    def test_both_heuristics_evaluate_without_id_collisions(self):
        result = self.run_case()
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)
        rows = [r for r in result.incumbent_evaluations if r['source'] in NEIGHBORHOOD_SOURCES]
        self.assertEqual({r['candidate_id'] % 3 for r in rows}, {1, 2})
        ids = [r['candidate_id'] for r in rows]
        self.assertEqual(len(ids), len(set(ids)))

    def test_grouped_persistent_delivery_and_aging(self):
        result = self.run_case(root_solver='xpress_persistent', sp_solver='xpress_persistent',
            root_solver_options={'threads': 1}, sp_solver_options={'threads': 1},
            cut_aggregation='groups', cut_groups={'low': ['low'], 'high': ['high']},
            aggregation_batch_size=1)
        self.assertEqual(result.termination, 'optimal')
        self.assertAlmostEqual(result.inner_bound, 6.25)
        self.assertAlmostEqual(result.outer_bound, 6.25)

    def test_mip_notification_reaches_both_heuristics(self):
        from mpisppy.opt.lshaped_neighborhood import LShapedNeighborhoodModel
        notified = []
        original = LShapedNeighborhoodModel.main_mip_started
        def notification(owner):
            notified.append(True)
            return original(owner)
        with patch.object(LShapedNeighborhoodModel, 'main_mip_started', notification):
            result = self.run_case(lp_max_iter=0)
        if MPI.COMM_WORLD.rank >= MPI.COMM_WORLD.size-2:
            self.assertTrue(notified)
        self.assertEqual(result.termination, 'optimal')

    def test_zero_iteration_stop_drains_all_channels(self):
        result = self.run_case(max_iter=0)
        self.assertEqual(result.termination, 'iteration_limit')

    def abort_bootstrap_failure_on_extra_master(self):
        from mpisppy.utils.lshaped.numeric import NumericCodec
        original = NumericCodec.unpack_cuts
        def decode(codec, *args, **kwargs):
            if MPI.COMM_WORLD.rank == MPI.COMM_WORLD.size-1:
                raise ValueError('extra-master bootstrap decode failure')
            return original(codec, *args, **kwargs)
        with patch.object(NumericCodec, 'unpack_cuts', decode):
            self.run_case()


if __name__ == '__main__':
    unittest.main()
