"""Run with python -B test_word.py. No scanner simulations or third-party packages."""

from fractions import Fraction
from itertools import product
import unittest

if __package__:
    from .word import Allocation, Atom, Hall, Prefix, rational_times, solve, verify
else:
    from word import Allocation, Atom, Hall, Prefix, rational_times, solve, verify


def brute(word, n, ordered):
    """Enumerate all maps from rows to atoms, with no greedy or graph step."""
    for ids in product(range(len(word)), repeat=n):
        if ordered and tuple(sorted(ids)) != ids:
            continue
        if any(j not in word[i].allowed for j, i in enumerate(ids)):
            continue
        if all(a.kind == "open" or ids.count(i) <= 1 for i, a in enumerate(word)):
            return True
    return False


class TestWord(unittest.TestCase):
    def test_exhaustive(self):
        decisions = 0
        for n in range(4):
            alphabet = [Atom(k, {i for i in range(n) if mask & (1 << i)})
                        for k in ("point", "open") for mask in range(1 << n)]
            for size in range(4):
                for word in product(alphabet, repeat=size):
                    for ordered in (True, False):
                        decisions += 1
                        w = solve(word, n, ordered=ordered)
                        self.assertEqual(isinstance(w, Allocation), brute(word, n, ordered))
                        self.assertTrue(verify(word, n, w, ordered=ordered))
                        if isinstance(w, Prefix):
                            for j, length in enumerate(w.lengths):
                                best = max(r for r in range(n + 1)
                                           if brute(word[:j], r, True))
                                self.assertEqual(length, best)
                        elif isinstance(w, Hall):
                            neighbors = {i for r in w.rows
                                         for i, a in enumerate(word) if r in a.allowed}
                            self.assertEqual(neighbors, set(w.neighbors))
                            self.assertLess(len(neighbors), len(set(w.rows)))
                            self.assertTrue(all(word[i].kind == "point" for i in neighbors))
                        else:
                            bounds = [(2*j, 2*j + int(a.kind == "open"))
                                      for j, a in enumerate(word)]
                            times = rational_times(word, bounds, w, ordered=ordered)
                            self.assertEqual(len(set(times)), n)
                            if ordered:
                                self.assertEqual(times, tuple(sorted(times)))
                            for r, t in enumerate(times):
                                lo, hi = bounds[w.by_row[r]]
                                self.assertTrue(lo == t == hi or lo < t < hi)
        self.assertEqual(decisions, 2 * sum(sum((2 << n) ** k for k in range(4))
                                            for n in range(4)))

    def test_long_alternating_path(self):
        n = 1200
        word = [Atom("point", {i, (i-1) % n}) for i in range(n)]
        word[-1] = Atom("point", {n - 2})
        # Force the last row to use the first point, shifting all the others.
        self.assertEqual(solve(word, n, ordered=False), Allocation(tuple(range(1, n)) + (0,)))
        self.assertTrue(verify(word[:-1], n, solve(word[:-1], n, ordered=False),
                               ordered=False))

    def test_bad_evidence(self):
        word = [Atom("point", {0, 1}), Atom("open", {2})]
        for bad in (Allocation((0, 0, 1)), Allocation((-1, 0, 1)), Prefix((0, 0, 0)),
                    Prefix((0, 2, 2)), Prefix((0, 1, 2)), Prefix((0, 1, 3)),
                    Prefix((0, 1)), Hall((0, 1), (0,))):
            self.assertFalse(verify(word, 3, bad))
        for bad in (Hall((0, 0), (0,)), Hall((0, 1), ()), Hall((0, 1, 2), (0, 1)),
                    Hall((0, 1), (1,)), Allocation((0, 0, 1)), Prefix((0, 1, 1))):
            self.assertFalse(verify(word, 3, bad, ordered=False))
        rev = [Atom("point", {1}), Atom("point", {0})]
        self.assertFalse(verify(rev, 2, Allocation((1, 0))))
        self.assertTrue(verify(rev, 2, Allocation((1, 0)), ordered=False))

    def test_rational_endpoints(self):
        word = [Atom("point", {0}), Atom("open", {1, 2}), Atom("point", {3})]
        x = Fraction(1, 10**40)
        times = rational_times(word, [(0, 0), (0, x), (x, x)], solve(word, 4))
        self.assertEqual(times, (0, x / 3, 2 * x / 3, x))
        for bad in ([(0, 0), (0, 1), (0, 0)], [(0, 0), (0, 0), (1, 1)],
                    [(0, 0), (0, 1.0), (1, 1)], [(0, 0), (0, 1)]):
            with self.assertRaises(ValueError):
                rational_times(word, bad, solve(word, 4))
        with self.assertRaises(ValueError):
            rational_times([Atom("point", {0}), Atom("point", {1})],
                           [(1, 1), (1, 1)], Allocation((0, 1)))
        with self.assertRaises(ValueError):
            solve([Atom("point", {1})], 1)
        with self.assertRaises(ValueError):
            Atom("closed", {0})


if __name__ == "__main__":
    unittest.main()
