"""Tests for the near-contact turn theorem's numerical certificates."""
from fractions import Fraction as F
import unittest

from . import turns as t


class TurnGrowth(unittest.TestCase):
    def test_optical_bounds(self):
        t.replay()

    def test_enclosure_against_original_width_and_no_global_change(self):
        original = t.replay()
        initial_scale = t.w.S
        lo, hi = F(original.l, initial_scale), F(original.h, initial_scale)
        for bits in (64, 100, 192):
            l, h = t.threshold(bits)
            self.assertTrue(lo <= l <= h <= hi)
            self.assertLess(h-l, F(1 << 20, 1 << bits))
            self.assertEqual(t.w.S, initial_scale)
            lo, hi = l, h

    def test_integer_rounding(self):
        self.assertEqual(t.turns_at_delta(F(1, 10**6)), (750, 3500, F(7001, 2)))
        for n in (3501, 10**18, (1 << 120)+17):
            d = F(49, 4*n*n)
            self.assertEqual(t.turns_at_delta(d)[1], n)
            self.assertEqual(t.turns_at_delta(F(49, 4*n*n+1))[1], n+1)
            self.assertEqual(t.turns_at_delta(F(49, 4*n*n-1))[1], n)
            self.assertEqual(t.turns_at_delta(F(9, 16*n*n))[0], n)

    def test_table(self):
        for m, expected in [
            (11, F(12475297, 4194304)),
            (20, F(408790471425, 137438953472)),
            (40, F(898939753311224718846217, 302231454903657293676544)),
        ]:
            self.assertEqual(t.rational_case(m), (expected, 1 << (m-1), 7 << (m-1)))

    def test_rational_family_at_higher_precision(self):
        for m in (11, 21, 42, 80, 150):
            eps, necessary, n = t.rational_case(m)
            lo, hi = t.threshold(2*m+100)
            self.assertLessEqual(eps.denominator, 4**m)
            self.assertTrue(0 < eps-hi <= eps-lo <= F(1, 10**6))
            self.assertLessEqual(necessary**2*(eps-lo), F(9, 16))
            self.assertGreaterEqual(n*n*(eps-hi), F(49, 4))

    def test_malformed_inputs(self):
        for d in (0, -1, F(1, 999999)):
            self.assertRaises(ValueError, t.turns_at_delta, d)
        for m in (0, 10, 12.5):
            self.assertRaises(ValueError, t.rational_case, m)
        self.assertRaises(ValueError, t.threshold, 63)


if __name__ == '__main__':
    unittest.main()
