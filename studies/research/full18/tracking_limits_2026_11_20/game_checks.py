"""Replay obstruction inequalities and the finite feedback filter."""

from fractions import Fraction as Q
import unittest

if __package__:
    from . import game
else:
    import game


class TrackingGameTests(unittest.TestCase):
    def test_directed_pi_constants(self):
        def atan_bounds(x):
            lower = sum((-1)**j * x**(2*j+1)/(2*j+1) for j in range(10))
            return lower, lower + x**21/21
        lo5, hi5 = atan_bounds(Q(1, 5))
        lo239, hi239 = atan_bounds(Q(1, 239))
        self.assertLess(game.PI_LOW, 16*lo5-4*hi239)
        self.assertGreater(game.PI_HIGH, 16*hi5-4*lo239)

    def test_slew_caps(self):
        for angle in (Q(0), Q(1, 11), Q(1), Q(1, 2), Q(13)):
            w, beta = Q(1), Q(2)
            h = game.slew_time_upper(angle, w, beta)
            self.assertGreaterEqual(h * w, angle)
            self.assertGreaterEqual(beta * h**2 / 4, angle)
            if angle * beta > w**2:
                self.assertEqual(w * h - w**2 / beta, angle)
        self.assertEqual(game.slew_time_upper(Q(3), Q(2), None), Q(3, 2))
        self.assertEqual(game.planar_pair_speed_lower(0, 1, 2), 0)
        self.assertGreater(game.planar_pair_speed_lower(Q(1, 100), Q(2, 5), 1), 0)

    def test_winding_constants(self):
        e, w, a, field = Q(1, 100), Q(2, 5), Q(1), Q(1, 2)
        exterior = field - Q(2) * e
        b = Q(27, 10**6)
        # The lower enclosure of pi supplies the rigorous outward upper bound.
        upper = w * (4 * e / game.PI_LOW + b)
        self.assertLess(upper, Q(510376, 10**8))
        self.assertLess(upper**2 / b, Q(965, 1000))
        self.assertGreater(1 / upper, Q(1959, 10))
        self.assertTrue(game.square_loop_obstruction(e, b, w, upper + Q(1, 10**8),
                                                     a, exterior, field))
        self.assertFalse(game.square_loop_obstruction(e, b, w, 1, a, exterior, field))
        self.assertTrue(game.circle_obstruction(e, Q(1001, 100000), w, Q(41, 10000),
                                                a, exterior, field))
        self.assertFalse(game.circle_obstruction(e, e, w, 1, a, exterior, field))
        self.assertFalse(game.circle_obstruction(e, Q(1001, 100000), w, Q(41, 10000),
                                                 a, exterior, field, coordinate_error=True))

    def test_greatest_fixed_point_retains_a_causal_branch(self):
        cells = {"L": ["L0", "bad"], "R": ["R0", "dead"]}
        neighbors = {"L": {"L", "R"}, "R": {"L", "R"}}
        edges = [("L","L0","R","R0"), ("L","L0","L","L0"),
                 ("R","R0","L","L0"), ("R","R0","R","R0"),
                 ("L","bad","L","L0"), ("L","bad","R","dead")]
        live, policy = game.invariant_anchors(cells, neighbors, edges)
        self.assertEqual(live, {"L": {"L0"}, "R": {"R0"}})
        for cell, anchors in live.items():
            for anchor in anchors:
                for nxt in neighbors[cell]:
                    self.assertIn((cell, anchor, nxt, policy[cell, anchor, nxt]), edges)
        empty, responses = game.invariant_anchors(cells, neighbors, edges[1:])
        self.assertEqual(empty, {"L": set(), "R": set()})
        self.assertEqual(responses, {})


if __name__ == "__main__":
    unittest.main()
