"""Structural tests for the free-time generator. Run with python -B."""

from fractions import Fraction as Q
from itertools import product
from time import perf_counter
import unittest

try:
    import numpy as np
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("floating construction requires NumPy") from exc

if __package__:
    from .bounds import Rays, arithmetic, in_prior
    from .fast_disk import _base, _bench, _ordered, _unordered, proposals
else:
    from bounds import Rays, arithmetic, in_prior
    from fast_disk import _base, _bench, _ordered, _unordered, proposals


def replay(points, epsilon, x, times, ordered=True, deadline=None):
    """Convert decimal proposals to exact inputs for strict interval replay."""
    def rational(v):
        return Q(str(float(v)))
    ctx = arithmetic(96)
    x = tuple(map(rational, x))
    ts = tuple(map(rational, times))
    if (not in_prior(x, "december", ctx) or len(set(ts)) != len(points)
            or len(ts) != len(points) or min(ts) < 0
            or (deadline is not None and max(ts) > rational(deadline))
            or (ordered and ts != tuple(sorted(ts)))):
        return False
    rays = Rays(tuple((v, v) for v in x), "december", ctx)
    for row, t in zip(points, ts):
        spot = rays.trace(rays.orientations(t, t), strict=True)
        for target, axis in zip(row, spot):
            center = rational(target) * ctx.S
            if max(center - axis.l, axis.h - center) > rational(epsilon)*ctx.S:
                return False
    return True


def pattern(n):
    """Geometric disk sampling independent of the forward model."""
    i = np.arange(n)
    radius = 78*np.sqrt(i/(n - 1))
    return np.column_stack((radius*np.cos(2.4*i), radius*np.sin(2.4*i)))


class TestDisk(unittest.TestCase):
    def check(self, points, ordered, limit=None, eps=.01):
        x, times = next(proposals(points, eps, limit, ordered, perf_counter() + 10))
        self.assertTrue(replay(points, eps, x, times, ordered, limit))
        return times.max()

    def test_continuous_coverage_and_velocity(self):
        bench = _bench(.30)
        delta = np.linspace(-np.pi, np.pi, 257)
        u = bench[1]*np.exp(1j*delta)
        pos, jac = _base(bench, u, True)
        self.assertLess(abs(pos[0]), 1.e-11)
        self.assertGreater(abs(pos[128]), 78.)
        num = (_base(bench, u*np.exp(1.e-5j)) - _base(bench, u*np.exp(-1.e-5j))) / 2.e-5
        np.testing.assert_allclose(jac, num, rtol=1.e-9, atol=1.e-8)

    def test_cyclic_schedulers(self):
        # Check the shortest lifts and circular covers against all branch
        # assignments. Repeated residues can later be separated in time.
        options = ((0, 2), (1, 3), (2, np.inf), (.5, 1.5))
        for cols in product(options, repeat=4):
            hits = np.asarray(cols).T
            best_order, best_free = np.inf, np.inf
            for choice in product(*cols):
                if np.inf in choice:
                    continue
                travel = sum((b-a) % 4 for a, b in zip(choice, choice[1:]))
                best_order = min(travel, best_order)
                sorted_pts = sorted(choice)
                gaps = np.diff(sorted_pts + [sorted_pts[0]+4])
                best_free = min(best_free, 4-max(gaps))
            self.assertEqual(_ordered(hits, 4)[1].max(), best_order)
            self.assertEqual(_unordered(hits, 4)[1].max(), best_free)

    def test_disk_strict_replay(self):
        points = pattern(200)
        self.check(points, True, 2000.)
        self.check(points[::-1], False, 2000.)
        self.check(points[::9]*.03, True)

    def test_point_ring_duplicates(self):
        self.check([[78., 0.]], True, 0.)
        self.check([[0., 0.]]*4, True, 1.)
        self.check([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], True, .25)
        self.check([[0., 0.], [1., 2.], [1., 2.], [0., 0.]], False)

    def test_fallthrough(self):
        for eps, limit, stop in ((0., 1., np.inf), (.01, 0., np.inf), (.01, 1., 0.)):
            self.assertEqual(list(proposals([[0, 0], [1, 1]], eps, limit, True, stop)), [])
        self.assertEqual(list(proposals([[90, 0]], .01, None, True, np.inf)), [])


if __name__ == "__main__":
    unittest.main()
