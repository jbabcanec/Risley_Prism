"""Rational decisions arbitrarily close to the algebraic diameter threshold."""
from fractions import Fraction as Q
import unittest

from .compare import integer_count, pair_sign
from .turns import threshold


class Comparison(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(pair_sign((0, 0), (0, 0), 0), -1)
        self.assertEqual(pair_sign((0, 0), (1000, 0), 100), 1)
        self.assertEqual(pair_sign((0, 0), ('189.212787320', 0), 0), -1)
        self.assertEqual(pair_sign((0, 0), ('189.212787322', 0), 0), 1)
        self.assertEqual(pair_sign((0, 0), ('100/3', '12/5'), '2.2'), -1)

    def test_sides_of_threshold(self):
        for bits in (64, 128, 256, 512):
            lo, hi = threshold(bits)
            for e, sign, count in ((lo, 1, 3), (hi, -1, 2)):
                self.assertEqual(pair_sign((-69, -69), (69, 69), e), sign)
                n, schedule = integer_count(e)
                self.assertEqual(n, count)
                self.assertEqual(len(schedule), n)
                self.assertEqual(schedule[1][1]-schedule[0][1], Q(1, 2))
                self.assertEqual(schedule[1][0]-schedule[0][0], Q(-1, 4))
                if n == 2:
                    _, upper = threshold(2*bits)
                    self.assertLessEqual(Q(49, 4*schedule[0][1]**2), e-upper)

    def test_scope(self):
        self.assertEqual(integer_count('2.973')[0], 3)
        self.assertEqual(integer_count(50)[0], 2)
        self.assertRaises(ValueError, integer_count, 51)
        self.assertRaises(ValueError, integer_count, '2.972')
        self.assertRaises(TypeError, integer_count, 2.98)
        self.assertRaises(ValueError, pair_sign, (0, 0), (1, 1), -1)


if __name__ == '__main__':
    unittest.main()
