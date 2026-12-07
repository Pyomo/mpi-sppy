"""Numeric RENS widening, including tolerance and effective integer domains."""
import hashlib
import math
import unittest

import numpy as np

from mpisppy.utils.lshaped.neighborhood import (
    neighborhood_signature,
    rens_bounds,
    widen_rens_bounds,
)


class TestRENSBounds(unittest.TestCase):
    def test_binary_agreement_retains_only_common_fixings(self):
        original = ((0, 1),)*4
        ordinary = rens_bounds((0., 1., .3, 1.), original, 1e-5)
        other = rens_bounds((0., 0., .8, 1.), original, 1e-5)
        self.assertEqual(widen_rens_bounds((ordinary, other)),
                         ((0, 0), (0, 1), (0, 1), (1, 1)))

    def test_general_integer_ranges_expand_and_clip(self):
        original = ((0.2, 6.8), (None, None), (-3.2, -1.1))
        ordinary = rens_bounds((2.2, -4.1, -3.1), original, 1e-5)
        other = rens_bounds((4.1, 2., -2.1), original, 1e-5)
        self.assertEqual(widen_rens_bounds((ordinary, other)), ((2, 5), (-5, 2), (-3, -2)))

    def test_snap_before_floor_and_ceiling(self):
        ordinary = rens_bounds((1.+5e-6, 2.-5e-6, -2.-5e-6), ((None, None),)*3, 1e-5)
        self.assertEqual(ordinary, ((1, 1), (2, 2), (-2, -2)))
        outside = rens_bounds((1.+2e-5, 2.-2e-5, -2.-2e-5), ((None, None),)*3, 1e-5)
        self.assertEqual(outside, ((1, 2), (1, 2), (-3, -2)))

    def test_duplicates_and_different_points_same_effective_box(self):
        ordinary = rens_bounds((.2, 2.2), ((0, 1), (0, 5)), 1e-5)
        other = rens_bounds((.8, 2.8), ((0, 1), (0, 5)), 1e-5)
        combined = widen_rens_bounds(iter((ordinary, other, ordinary)))
        self.assertEqual(combined, ordinary)
        self.assertEqual(neighborhood_signature(combined), neighborhood_signature(ordinary))

    def test_hull_contains_every_input_box_and_respects_original_domains(self):
        original = ((0, 1), (-3, 7), (4, 4))
        boxes = [rens_bounds(values, original, 1e-5)
                 for values in ((0., -2.5, 4.), (1., 6.2, 4.), (.5, 3., 4.))]
        result = widen_rens_bounds(boxes)
        for box in boxes:
            for (lo, hi), (outer_lo, outer_hi), (lb, ub) in zip(box, result, original):
                self.assertLessEqual(outer_lo, lo)
                self.assertGreaterEqual(outer_hi, hi)
                self.assertGreaterEqual(outer_lo, lb)
                self.assertLessEqual(outer_hi, ub)

    def test_inconsistent_inputs_and_empty_integer_set(self):
        self.assertEqual(rens_bounds((), (), 1e-5), ())
        self.assertEqual(widen_rens_bounds(((), ())), ())
        bad = rens_bounds((0.,), ((1, 2),), 1e-5)
        self.assertEqual(bad, ((1, 0),))
        for boxes in ((), (bad,), (((0, 1),), ((0, 1), (0, 1)))):
            with self.assertRaises(ValueError):
                widen_rens_bounds(boxes)
        with self.assertRaises(ValueError):
            rens_bounds((1., 2.), ((0, 3),), 1e-5)

    def test_signature_preserves_existing_encoding_including_rins(self):
        bounds = ((0, 0), None, (-3, 4))
        prior = hashlib.sha256(np.asarray([(0, 0), (math.nan, math.nan), (-3, 4)],
                                         dtype='d').tobytes()).digest()
        self.assertEqual(neighborhood_signature(bounds), prior)


if __name__ == '__main__':
    unittest.main()
