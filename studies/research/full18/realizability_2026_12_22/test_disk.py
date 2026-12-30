"""Deterministic checks of the construction and rejection of invalid evidence."""
from dataclasses import replace
from fractions import Fraction as F
import unittest

if __package__:
    from .disk import build, replay, V, check_constants
else:
    from disk import build, replay, V, check_constants


class Construction(unittest.TestCase):
    def test_global_bounds(self):
        check_constants()

    def test_rotation_order_and_perturbed_evidence(self):
        # Origin, rim, quadrants, repeat. No fitting or generated scanners.
        pts = ((0, 0), (78, 0), (0, 78), (-78, 0), (0, -78), (0, 0))
        eps = F(1, 100)
        program = build(pts, eps)
        self.assertTrue(replay(pts, eps, program))
        self.assertEqual(program.period_turns, 20000)
        self.assertLess(program.times[-1], len(pts)*program.period_turns/V)
        self.assertFalse(replay(pts, eps, replace(program, times=program.times[::-1])))
        self.assertFalse(replay(pts[::-1][1:]+pts[:1], eps, program))
        self.assertFalse(replay(pts, eps, replace(program, last_slope=F(0))))

    def test_scope(self):
        with self.assertRaises(ValueError):
            build([(78, 1)], 1)
        with self.assertRaises(ValueError):
            build([(0, 0)], 0)
        with self.assertRaises(TypeError):
            build([(0.1, 0)], 1)


if __name__ == "__main__":
    unittest.main()
