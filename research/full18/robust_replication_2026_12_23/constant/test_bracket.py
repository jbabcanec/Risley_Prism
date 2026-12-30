"""Actual interval and registration replays, including a moving scanner."""
from copy import deepcopy
from fractions import Fraction as Q
import json
import unittest
from unittest.mock import patch

from research.full18.window_inverse_2026_12_22 import inverse, solve
from research.full18.window_inverse_2026_12_22.test_verify import ARC, arc
from .bracket import approximate, verify


TRIANGLE = [(-1, 0), (1, 0), (Q(15, 17), Q(8, 17))]


class BracketTests(unittest.TestCase):
    def check(self, points, gap, k, **kwargs):
        d = approximate(iter(points), gap, k, **kwargs)
        copy = json.loads(json.dumps(d))
        self.assertTrue(verify(points[::-1] + points, gap, k, copy))
        lo, hi = Q(d["lower_mm"]), Q(d["upper_mm"])
        self.assertTrue(0 <= lo <= hi <= Q(d["checked_mm"]))
        self.assertEqual(hi - lo, Q(d["width_mm"]))
        self.assertEqual(hi - lo <= Q(gap), d["status"] == "CERTIFIED")
        return d

    def test_singleton_free_translation(self):
        for k in (1, 2, 3):
            d = self.check([(10**21, "-4/13")]*2, "1e-30", k, budget=0)
            self.assertEqual((d["lower_mm"], d["upper_mm"]), ("0", "0"))
            self.assertEqual(d["witness"]["count"], 1)

    def test_irrational_optimum(self):
        # Any connected image near both points needs overlapping disks.
        # Their common midpoint attains the bound sqrt(1/2).
        for k in (1, 2, 3):
            d = self.check([(0, 0), (1, 1)], ".0001", k, budget=None)
            self.assertEqual(d["status"], "CERTIFIED")
            self.assertLess(Q(d["lower_mm"])**2, Q(1, 2))
            self.assertLessEqual(Q(1, 2), Q(d["upper_mm"])**2)

    def test_both_oracle_answers(self):
        for k in (1, 2, 3):
            d = self.check(TRIANGLE, ".05", k, budget=1)
            self.assertEqual(d["status"], "CERTIFIED")
            self.assertEqual(d["exclusion"]["receipt"]["status"], "NO")
            self.assertEqual(d["witness"]["receipt"]["status"], "YES")
            self.assertLess(Q(d["upper_mm"]), Q(d["checked_mm"]))

    def test_budget_carries_over_and_prior_bracket_survives(self):
        original, calls = solve.decide, []
        def track(*args, budget):
            result = original(*args, budget=budget)
            calls.append((budget, result["visited"], result["status"]))
            return result
        zero = self.check(TRIANGLE, ".001", 3, budget=0)
        with patch.object(solve, "decide", side_effect=track):
            d = approximate(TRIANGLE, ".001", 3, budget=1)
        self.assertTrue(verify(TRIANGLE, ".001", 3, d))
        self.assertEqual(calls[-1], (0, 0, "UNKNOWN"))
        self.assertEqual(sum(v for _, v, _ in calls), 1)
        self.assertEqual(d["status"], "PARTIAL")
        self.assertLess(Q(d["upper_mm"]), Q(zero["upper_mm"]))
        self.assertGreater(Q(d["lower_mm"]), 0)
        self.assertEqual(d["witness"]["receipt"]["status"], "YES")

    def test_unknown_first_query(self):
        d = self.check([(i, 0) for i in range(5)], ".1", 3, budget=0)
        self.assertEqual((d["status"], d["lower_mm"], d["upper_mm"]),
                         ("PARTIAL", "0", "2"))
        self.assertIsNone(d["exclusion"])

    def test_extent_bound_and_exclusion_seed(self):
        d = self.check([(i, 0) for i in range(0, 601, 30)], 5, 1, budget=0)
        self.assertEqual(d["exclusion"]["kind"], "extent")
        p = [(i, 0) for i in range(5)]
        seed = inverse.recover(p, ".45", discover=False)
        d = self.check(p, ".01", 2, budget=0, seed=seed)
        self.assertEqual(d["lower_mm"], "9/20")
        self.assertEqual(d["exclusion"]["kind"], "disconnected")

    def test_moving_seed_uses_verified_error(self):
        p, e = arc(20), Q(".08")
        _, _, h = inverse._setup(p, e)
        z = inverse.window.certify(p, e, ARC, 2)
        w = dict(kind="continuous_v1", count=1, status="FEASIBLE",
                 settings=list(map(str, ARC)), duration_s="2",
                 translation_mm=["0", "0"], proof=z, upper_mm=z["upper_mm"])
        seed = inverse._result(h, 1, None, w)
        d = self.check(p, ".05", 1, budget=0, seed=seed)
        self.assertEqual(d["status"], "CERTIFIED")
        self.assertEqual(d["upper_mm"], z["upper_mm"])
        self.assertLess(Q(d["upper_mm"]), e)
        with self.assertRaises(ValueError):
            approximate(p[:-1], ".05", 1, budget=0, seed=seed)

    def test_reject_tampering(self):
        d = self.check(TRIANGLE, ".001", 3, budget=1)
        for key, val in [("status", "CERTIFIED"), ("width_mm", "0"),
                         ("upper_mm", "0"), ("lower_mm", "1"),
                         ("exclusion", None), ("checked_mm", "1")]:
            self.assertFalse(verify(TRIANGLE, ".001", 3, dict(d, **{key: val})))
        bad = deepcopy(d)
        bad["witness"]["receipt"]["translation_mm"][0] = "7"
        self.assertFalse(verify(TRIANGLE, ".001", 3, bad))
        self.assertFalse(verify(TRIANGLE, ".001", 2, d))
        self.assertFalse(verify(TRIANGLE, ".01", 3, d))
        self.assertFalse(verify(TRIANGLE[:-1], ".001", 3, d))

    def test_invalid_inputs(self):
        for p, gap, k, n in [([], 1, 1, 0), ([(1, 2, 3)], 1, 1, 0),
                             (TRIANGLE, 0, 1, 0), (TRIANGLE, 1, 4, 0),
                             (TRIANGLE, 1, True, 0), (TRIANGLE, 1, 1, -1)]:
            with self.assertRaises(ValueError):
                approximate(p, gap, k, budget=n)


if __name__ == "__main__":
    unittest.main()
