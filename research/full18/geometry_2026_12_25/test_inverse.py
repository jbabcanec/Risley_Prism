"""Numerical checks of the geometry inverse and its nonuniqueness report."""
import json
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose

from .inverse import solve
from .model import trace


def synthetic():
    p = np.array([105., -147., 71., .13, .17, .11, .2, .7, 1.3,
                  1.47, 1.51, 1.53, 114., 8.3, .016, -.021, .4, -.7])
    h = [1.7, 4.6, 2.4]
    times = np.arange(80) / 1024
    directions = np.r_[p[:12], p[14:16]]
    return p, h, times, directions


def example():
    p, h, times, directions = synthetic()
    span = np.repeat([2., .04, .2, .05, .01], [3, 3, 3, 3, 2])
    seed = directions + .3 * span * np.random.default_rng(37).uniform(-1, 1, 14)
    return dict(directions=seed.tolist(), times=times.tolist(),
                observations=trace(p, times, h).tolist(), epsilon_mm=1e-7,
                direction_bounds=np.c_[seed-span, seed+span].tolist())


class InverseTests(unittest.TestCase):
    def setUp(self):
        self.p, self.h, self.t, self.v = synthetic()
        self.y = trace(self.p, self.t, self.h)

    def test_free_lengths_without_hardware_inputs(self):
        fit = solve(**example())
        self.assertEqual(fit["status"], "NUMERICAL_FIT")
        self.assertFalse(fit["unique_claimed"])
        lengths = fit["representative_mm"]
        assert_allclose([lengths[k] for k in ("g", "d", "h2", "h3")],
                        [8.3, 114., 4.6, 2.4], rtol=0, atol=1e-5)
        family = fit["equivalent_settings"]
        self.assertIsNone(family["h1_upper_mm"])
        self.assertFalse(family["h1_lower_inclusive"])
        self.assertLess(family["h1_lower_mm"], self.h[0])
        for h1, plane in [(1.7, 0.), (8.9, 11.2), (19., 55.)]:
            p = np.array(fit["parameters"])
            p[16:] = np.array(family["w_mm"]) - h1*np.array(family["first_glass_slope"]) - plane*np.array(family["launch_slope"])
            predicted = trace(p, self.t, [h1, lengths["h2"], lengths["h3"]], plane)
            assert_allclose(predicted, self.y, atol=1e-7, rtol=0)

    def test_common_thickness_as_an_unknown(self):
        y = trace(self.p, self.t, [4.5]*3, 7.8)
        fit = solve(self.v, self.t, y, 1e-7, launch_distance=7.8, thicknesses="common")
        self.assertAlmostEqual(fit["representative_mm"]["h1"], 4.5, places=6)
        self.assertNotIn("equivalent_settings", fit)

    def test_known_unequal_with_nonzero_reference(self):
        y = trace(self.p, self.t, self.h, 13.)
        fit = solve(self.v, self.t, y, 1e-7, launch_distance=13., thicknesses=self.h)
        assert_allclose(fit["parameters"], self.p, rtol=0, atol=1e-6)

    def test_bounded_family(self):
        fit = solve(self.v, self.t, self.y, 1e-7, bounds_mm={"h1":[1., 4.]})
        f = fit["equivalent_settings"]
        self.assertEqual((f["h1_lower_mm"], f["h1_upper_mm"]), (1., 4.))
        self.assertTrue(f["h1_lower_inclusive"] and f["h1_upper_inclusive"])

    def test_reference_transfer(self):
        h = 4.5
        L = 1.4
        actual = trace(self.p, self.t, [h]*3, L)
        c = 3 / h
        ref = self.p.copy()
        ref[12:14] *= c
        ref[16:] = c*(ref[16:] + (L-2*h)*np.tan(ref[14:16]))
        assert_allclose(trace(ref, self.t, [3.]*3, 6.), c*actual, atol=1e-12, rtol=0)

    def test_incompatible_or_bad_input(self):
        y = self.y.copy()
        y[-1, 1] += 20.
        self.assertEqual(solve(self.v, self.t, y, 1e-6)["status"], "UNRESOLVED")
        for bad in ([-1, 2, 4], [1., 2.], "other"):
            with self.assertRaises(ValueError):
                solve(self.v, self.t, self.y, 1e-6, thicknesses=bad)
        with self.assertRaises(ValueError):
            solve(self.v, self.t, self.y, 1e-6, bounds_mm={"fake":[1, 2]})


if __name__ == "__main__":
    unittest.main()

