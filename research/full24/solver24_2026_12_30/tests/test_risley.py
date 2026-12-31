"""Tests of the solver package. Run from the folder above: python -m unittest"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from risley.__main__ import angle_between, main, read
from risley.check import check
from risley.model import light_passes, spots
from risley.ranges import HEADLINE, ranges
from risley.solve import solve, to_setup, to_visible

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
TRUTH = np.array(list(json.loads((EXAMPLES / "truth.json").read_text(encoding="utf-8"))["exact.csv and noisy.csv"].values()))


def textbook(setup, t, size=1.0):
    """The same scanner traced with unit normals and the vector form of Snell's law, for any
    thickness. Nothing is shared with risley.model."""
    x = np.asarray(setup, float)
    ray = np.array([x[20], x[21], 1.0]) / np.sqrt(1 + x[20] ** 2 + x[21] ** 2)
    at = np.array([x[22] * size, x[23] * size, -2.0 * size])
    index, vertex = 1.0, 0.0
    for j in range(3):
        c, s = np.cos(2 * np.pi * x[j] * t), np.sin(2 * np.pi * x[j] * t)
        for face, plane, after in ((3 + 2 * j, vertex, x[15 + j]), (9 + 2 * j, vertex + size, 1.0)):
            slope = np.array([c * x[face] - s * x[face + 1], s * x[face] + c * x[face + 1]])
            normal = np.array([-slope[0], -slope[1], 1.0]) / np.sqrt(1 + slope @ slope)
            at = at + ray * ((np.array([0, 0, plane]) - at) @ normal) / (ray @ normal)
            ratio, cosine = index / after, ray @ normal
            ray = ratio * ray + (np.sqrt(1 - ratio ** 2 * (1 - cosine ** 2)) - ratio * cosine) * normal
            index = after
        vertex += size * (1 + (x[19] if j < 2 else x[18]))
    return (at + ray * (vertex - at[2]) / ray[2])[:2] / size


def some_setups(count):
    rng = np.random.default_rng(7)
    while count:
        tilt, toward = np.tan(np.radians(rng.uniform(0, 15, 6))), rng.uniform(0, 2 * np.pi, 6)
        x = np.r_[rng.uniform(-0.17, 0.17, 3), np.c_[tilt * np.cos(toward), tilt * np.sin(toward)].ravel(), rng.uniform(1.45, 1.9, 3),
                  rng.uniform(10, 100), rng.uniform(0.5, 5), rng.uniform(-0.03, 0.03, 2), rng.uniform(-2, 2, 2)]
        if light_passes(x, np.arange(40)):
            count -= 1
            yield x


class Model(unittest.TestCase):
    def test_against_textbook_refraction_at_any_size(self):
        for x in some_setups(12):
            mine = spots(x, np.arange(40))
            for size in (1.0, 3.0, 0.0254):
                other = np.array([textbook(x, t, size) for t in range(40)])
                self.assertLess(np.max(abs(mine - other)), 1e-11)

    def test_visible_numbers_are_an_exact_change_of_variables(self):
        for x in some_setups(12):
            self.assertLess(np.max(abs(to_setup(to_visible(x)) - x)), 1e-11)


class ExactScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = read(EXAMPLES / "exact.csv", 1)
        cls.answer = solve([[float(a), float(b)] for a, b in cls.rows])

    def test_all_24_numbers_come_back(self):
        self.assertLess(np.max(abs(self.answer.setup - TRUTH)), 1e-10)
        self.assertTrue(self.answer.light_passes)

    def test_wrong_prism_orders_do_not_fit(self):
        self.assertGreater(self.answer.orders[1][0], 100 * self.answer.orders[0][0])

    def test_the_check_proves_the_fit_and_rejects_a_moved_spot(self):
        self.assertTrue(check(self.answer.setup, self.rows, 1e-11))
        moved = [list(r) for r in self.rows]
        moved[50][0] += 1
        self.assertFalse(check(self.answer.setup, moved, 0.5))


class NoisyScan(unittest.TestCase):
    def test_ranges_hold_the_true_setup_and_their_ends_are_proved(self):
        rows = read(EXAMPLES / "noisy.csv", 1)
        points = np.array([[float(a), float(b)] for a, b in rows])
        tolerance = 0.00165
        self.assertLess(np.max(abs(points - spots(TRUTH, np.arange(200)))), tolerance)
        answer = solve(points)
        wanted = [HEADLINE[i] for i in (0, 3, 6, 9)]         # a speed, a wedge, a glass, the screen
        for (name, low, high, a, b), (_, item) in zip(ranges(points, tolerance, answer.setup, what=wanted), wanted):
            true = item(TRUTH) if callable(item) else TRUTH[item]
            self.assertTrue(low <= true <= high, "%s: %g is not in %g to %g" % (name, true, low, high))
            self.assertTrue(check(a, rows, tolerance) and check(b, rows, tolerance), name)


class WedgeAngle(unittest.TestCase):
    def test_against_the_unit_normals_of_the_faces(self):
        for x in some_setups(12):
            for j in range(3):
                a, b = x[3 + 2 * j: 5 + 2 * j], x[9 + 2 * j: 11 + 2 * j]
                u, v = np.r_[-a, 1] / np.sqrt(1 + a @ a), np.r_[-b, 1] / np.sqrt(1 + b @ b)
                self.assertAlmostEqual(angle_between(a, b), 2 * np.degrees(np.arcsin(np.linalg.norm(u - v) / 2)), places=10)
        plate = angle_between((0.1, 0.2), (0.1, 0.2))
        self.assertEqual(plate, 0)


class CommandLine(unittest.TestCase):
    def run_it(self, *argv):
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            code = main([str(a) for a in argv])
        return code, shown.getvalue()

    def test_a_file_in_other_units_gives_the_same_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            big, out = Path(folder) / "big.csv", Path(folder) / "out.json"
            big.write_text("".join("%r,%r\n" % (float(3 * a), float(3 * b)) for a, b in read(EXAMPLES / "exact.csv", 1)), encoding="utf-8")
            code, shown = self.run_it(big, "--thickness", 3, "--rate", 20, "--json", out)
            found = np.array(list(json.loads(out.read_text(encoding="utf-8"))["numbers"].values()))
        self.assertEqual(code, 0)
        self.assertLess(np.max(abs(found - TRUTH)), 1e-9)
        self.assertIn("screen 125, gap 8", shown)
        self.assertIn("1.3000000  -1.9000000   0.7000000", shown)

    def test_a_tolerance_that_is_too_small_is_reported(self):
        code, shown = self.run_it(EXAMPLES / "noisy.csv", "--tolerance", "0.001", "--ranges")
        self.assertEqual(code, 1)
        self.assertIn("No setup found within the tolerance", shown)


if __name__ == "__main__":
    unittest.main()
