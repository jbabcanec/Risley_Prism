"""Run with python -m unittest discover -s <this directory> -p test_circulation.py."""
import unittest

if __package__:
    from .circulation import solve, verify_counts, verify_walk, walk
else:
    from circulation import solve, verify_counts, verify_walk, walk


class CirculationTests(unittest.TestCase):
    def replay(self, M, h, edges):
        counts = solve(M, h, edges)
        self.assertIsNotNone(counts)
        self.assertTrue(verify_counts(M, h, edges, counts))
        order = walk(M, h, edges, counts)
        self.assertTrue(verify_walk(M, h, edges, order, counts))
        self.assertTrue(verify_walk(M, h, edges, order))
        self.assertFalse(verify_walk(M, h, edges, order[:-1], counts))
        return counts, order

    def test_equal_totals_do_not_imply_prescribed_mean(self):
        # A directed simple cycle on the grid modulo 80. Every step has
        # both a 4 and a 6 so the speed constraint pins the duration.
        M, h = 16, (1, 1, 1)
        u = (0, 0, 0)
        edges = []
        for d in [(4, 6, 6), (6, 4, 6), (6, 6, 4)]*5:
            edges.append((u, d))
            u = tuple((a+b) % (5*M) for a, b in zip(u, d))
        self.assertEqual(u, (0, 0, 0))
        self.assertEqual(len(set(v for v, _ in edges)), 15)
        self.assertEqual([sum(d[i] for _, d in edges) for i in range(3)], [80]*3)
        self.assertIsNone(solve(M, h, edges))
        # Even 16 repeats have mean 16/15 despite an integral duration.
        self.assertFalse(verify_counts(M, h, edges, [16]*15))
        self.assertFalse(verify_walk(M, h, edges, list(range(15))*16))

    def test_signed_and_stationary(self):
        edges = [((0, 0, 3), (4, -8, 0)), ((4, 2, 3), (6, -12, 0))]
        self.assertEqual(self.replay(2, (1, -2, 0), edges)[0], (1, 1))

    def test_nonprimitive_duration(self):
        edges = [((0,), (-10,))]
        self.assertFalse(verify_counts(2, (-2,), edges, (1,)))
        self.assertEqual(self.replay(2, (-2,), edges)[0], (2,))

    def test_fractional_pivot(self):
        # Parallel loops with distinct signed labels. Positive counts must
        # have ratio 2:3 because the deviations are -15 and +10.
        edges = [((0,), (85,)), ((0,), (110,))]
        self.assertEqual(self.replay(1, (20,), edges)[0], (2, 3))

    def test_connected_branching_and_walk_order(self):
        edges = [((0,), (6,)), ((1,), (4,)), ((0,), (5,)), ((1,), (5,))]
        counts, _ = self.replay(1, (1,), edges)
        self.assertFalse(verify_walk(1, (1,), edges, (0, 1, 2, 3), counts))
        self.assertFalse(verify_walk(1, (1,), edges, (0, 3, 1, 2), (2, 2, 2, 2)))

    def test_mandatory_support(self):
        # A stationary loop on each vertex is balanced but disconnected.
        edges = [((0,), (5,)), ((1,), (5,))]
        self.assertIsNone(solve(1, (1,), edges))
        self.assertFalse(verify_counts(1, (1,), edges, (1, 1)))
        # Adding only one directed bridge cannot give it positive flow.
        edges.append(((0,), (6,)))
        self.assertIsNone(solve(1, (1,), edges))
        self.assertFalse(verify_counts(1, (1,), edges, (1, 1, 0)))
        self.assertIsNone(solve(1, (1,), []))

    def test_large_signed_labels(self):
        # The two labels would coincide under binary64 rounding.
        k = 10**25
        edges = [((0,), (5*k-5,)), ((0,), (5*k+10,))]
        self.assertEqual(self.replay(1, (k,), edges)[0], (2, 1))

    def test_invalid_inputs(self):
        for bad in [((5,), (5,)), ((0,), (7,)), ((0,), (4.0,)), ((1, 1), (5,))]:
            with self.assertRaises(ValueError):
                solve(1, (1,), [bad])
            self.assertFalse(verify_counts(1, (1,), [bad], (1,)))
            self.assertFalse(verify_walk(1, (1,), [bad], (0,)))
        with self.assertRaises(ValueError):
            walk(1, (1,), [((0,), (5,))], (0,))


if __name__ == "__main__":
    unittest.main()
