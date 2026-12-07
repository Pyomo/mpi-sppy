"""Run with six MPI ranks: reserve one spoke rank alongside ordinary spokes.

This exercises the generic reservation through WheelSpinner and actual RMA
communication before the new L-shaped master spoke exists.
"""

import math
import unittest

from mpisppy import MPI
from mpisppy.spin_the_wheel import WheelSpinner
from mpisppy.tests.test_flexible_rank_cylinders import EF_OPT
from mpisppy.tests.test_flexible_rank_cylinders import _build_dicts as xhat_dicts
from mpisppy.tests.test_flexible_rank_duals import _build_dicts as lagrangian_dicts
from mpisppy.tests.utils import get_solver

comm = MPI.COMM_WORLD
available, _, _, _ = get_solver()


@unittest.skipUnless(comm.size == 6, 'requires six MPI ranks')
@unittest.skipUnless(available, 'requires a supported solver')
class TestFixedRankCylinders(unittest.TestCase):
    def test_reserved_rank_with_additional_spoke(self):
        hub, spokes = xhat_dicts(10, 40, 1, 1)
        spokes[0]['rank_count'] = 1
        _, other = lagrangian_dicts(10, 40, 1, .5)
        wheel = WheelSpinner(hub, spokes + other)
        wheel.spin()
        self.assertEqual(wheel.spcomm.rank_counts, [3, 1, 2])
        self.assertEqual(wheel.spcomm.cylinder_comm.size,
                         wheel.spcomm.rank_counts[wheel.spcomm.cylinder_index])
        bounds = (wheel.BestInnerBound, wheel.BestOuterBound) if comm.rank == 0 else None
        inner, outer = comm.bcast(bounds, root=0)
        self.assertTrue(math.isfinite(inner))
        self.assertLessEqual(outer, EF_OPT + 1e-5)
        self.assertGreaterEqual(inner, EF_OPT - 1e-5)
        self.assertLess(abs(inner - EF_OPT), .01*abs(EF_OPT))


if __name__ == '__main__':
    unittest.main()
