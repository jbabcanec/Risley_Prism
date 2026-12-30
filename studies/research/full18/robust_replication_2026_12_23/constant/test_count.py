"""Replay count certificates and check that slack never changes the target."""
from copy import deepcopy
from fractions import Fraction as Q
import json
import unittest
from unittest.mock import patch

from research.full18.window_inverse_2026_12_22 import extent, inverse, solve
from research.full18.window_inverse_2026_12_22.test_verify import COUPLED, sample
from . import count
from .test_bracket import TRIANGLE


class CountTests(unittest.TestCase):
    def check(self, p, e, g, **options):
        d = count.decide(iter(p), e, g, **options)
        self.assertTrue(count.verify(p[::-1] + p, e, g, json.loads(json.dumps(d))))
        return d

    def test_zero_and_disconnected(self):
        d = self.check([(3, 1)], 0, 1, exact=True, budget=None)
        self.assertEqual((d["status"], d["guaranteed_count"]), ("MINIMUM", 1))
        for t in (0, ".99"):
            d = self.check([(-1, 0), (1, 0)], t, 1, exact=True, budget=None)
            self.assertEqual(d["status"], "NO")
            self.assertEqual(d["lower_count"], "infinity")
            self.assertEqual(d["guaranteed_count"], "infinity")
            self.assertEqual(d["exclusion"]["excludes_through"], 3)

    def test_slack_only_and_budget_stop(self):
        for exact, n in [(False, 0), (True, 2)]:
            d = self.check(TRIANGLE, ".98", ".05", exact=exact, budget=n)
            self.assertEqual((d["status"], d["guaranteed_count"]), ("GAP", 1))
            self.assertEqual(d["upper_count"], "infinity")
            self.assertIsNone(d["target_witness"])
            self.assertGreater(Q(d["gap_witness"]["upper_mm"]), Q(".98"))
            fake = dict(d, status="MINIMUM", target_witness=d["gap_witness"],
                        gap_witness=None, upper_count=1)
            self.assertFalse(count.verify(TRIANGLE, ".98", ".05", fake))

    def test_unknown_and_bad_input(self):
        p = [(i, 0) for i in range(5)]
        d = self.check(p, 1, ".01", budget=0)
        self.assertEqual((d["status"], d["lower_count"], d["upper_count"]),
                         ("UNKNOWN", 1, "infinity"))
        self.assertIsNone(d["guaranteed_count"])
        with self.assertRaises(ValueError):
            count.decide(p, 1, 0)
        with self.assertRaises(ValueError):
            count.decide(p, 1, ".1", budget=-1)

    def test_real_oracle_gap_and_adaptive_exact(self):
        # Bypass only the optional static prefilter. The solver, search,
        # registration and replay below use the actual optical implementation.
        original, calls = solve.decide, []
        def track(p, e, g, k, *, budget):
            d = original(p, e, g, k, budget=budget)
            calls.append((e, g, d["status"]))
            return d
        with patch.object(extent, "stationary", return_value=None):
            a = self.check(TRIANGLE, ".98", ".05", budget=None)
            self.assertEqual(a["status"], "GAP")
            with patch.object(solve, "decide", side_effect=track):
                d = self.check(TRIANGLE, "1.01", ".1", exact=True, budget=8)
        self.assertEqual(d["status"], "MINIMUM")
        self.assertEqual(calls[0], (Q("1.01"), Q(".1"), "YES"))
        self.assertEqual(calls[1], (Q(".91"), Q(".1"), "NO"))
        self.assertTrue(any(g < Q(".1") for _, g, _ in calls))
        self.assertIsNone(d["exclusion"])
        self.assertLessEqual(Q(d["target_witness"]["upper_mm"]), Q("1.01"))

    def test_seeded_minimum_and_partial_moving_scan(self):
        for k in (2, 3):
            x = COUPLED.copy()
            if k == 2:
                x[3] = Q(0)
            p, t = sample(x, 8, 300), Q(".2")
            _, _, h = inverse._setup(p, t)
            z = inverse.window.certify(p, t, x, 8)
            self.assertIsNotNone(z)
            w = dict(kind="continuous_v1", count=k, status="FEASIBLE",
                     settings=list(map(str, x)), duration_s="8",
                     translation_mm=["0", "0"], proof=z, upper_mm=z["upper_mm"])
            seed = inverse._result(h, 1, None, w)
            d = self.check(p, t, ".001", seed=seed, exact=True, budget=0)
            self.assertEqual((d["lower_count"], d["upper_count"]), (2, k))
            self.assertEqual(d["exclusion"]["kind"], "convexity")
            self.assertEqual(d["status"], "MINIMUM" if k == 2 else "UNKNOWN")
            bad = deepcopy(d)
            bad["exclusion"] = None
            self.assertFalse(count.verify(p, t, ".001", bad))
            with self.assertRaises(ValueError):
                count.decide(p, t/2, ".001", seed=seed, budget=0)


if __name__ == "__main__":
    unittest.main()
