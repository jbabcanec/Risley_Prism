"""Regression controls for stock model order, sampling aliases and closed bands."""

from fractions import Fraction as Q
import unittest

import numpy as np

if __package__:
    from . import fast_yes as fit
else:
    import fast_yes as fit
from timed_trace import timed_result


class FastYesChecks(unittest.TestCase):
    def test_two_tones_refit_at_their_own_model_order(self):
        times = 1.2 + np.arange(119) / 10
        rates = np.array([.22, .4])
        weights = np.array([4 - .1j, 3 + .2j])
        z = 1.2j + np.exp(2j*np.pi*times[:, None]*rates) @ weights
        dc, estimated, amp = next(fit._modes(z, times, 3.5, 1e-4))
        self.assertEqual(len(estimated), 2)
        np.testing.assert_allclose(np.sort(estimated), rates, atol=1e-7, rtol=0)
        predicted = dc + np.exp(2j*np.pi*times[:, None]*estimated) @ amp
        np.testing.assert_allclose(predicted, z, atol=1e-7, rtol=0)

    def test_jittered_pair_with_duplicate_and_scrambled_readings(self):
        times = [Q(3*i, 4) + Q((i*13) % 11, 50000) for i in range(131)]
        scanner = np.r_[.044, 0, -.028, fit.STOCK_SLOPE, 0, fit.STOCK_SLOPE,
                        .13, 0, -.09, [fit.INDEX]*3, 131, 7, .01, .006, 1, .2]
        positions = fit.forward_batch(scanner[None, :], times=np.array(times, float))
        pairs = [tuple(Q(str(round(float(v), 5))) for v in row) for row in positions.reshape(-1, 2)]
        times.append(times[23])
        pairs.append((pairs[23][0] + Q(1, 1000), pairs[23][1]))
        order = np.random.default_rng(51).permutation(len(times))
        times, pairs = [times[i] for i in order], [pairs[i] for i in order]
        chart = fit.propose(times, pairs, Q(1, 100), stock_only=True)
        self.assertIsNotNone(chart)
        self.assertIsNotNone(timed_result(times, pairs, Q(1, 100), chart))
        active = [abs(float(Q(chart[f"r{j}"]))) for j in (1, 2, 3)]
        self.assertEqual(sorted(active), [0., fit.STOCK_SLOPE, fit.STOCK_SLOPE])
        self.assertIsNone(fit.propose([*times, times[0]], [*pairs, (20, 20)], Q(1, 100)))

    def test_inapplicable_inputs_are_proposal_misses(self):
        self.assertIsNone(fit.propose([], [], 0))
        self.assertIsNone(fit.propose([str(i) for i in range(7)], [(0, "1/3")]*7, "1/100"))
        self.assertIsNone(fit.propose(range(10), [(0, i) for i in range(10)], 0))
        with self.assertRaises(ValueError):
            fit.propose([1, 2], [[2, 3]], 1)

    def test_independently_perturbed_wedges_stay_within_spec_after_conversion(self):
        times = [Q(i, 17) + Q((i*31) % 13, 50000) for i in range(211)]
        angles = 3 + 53/60 + np.array([-26, 29, -21])/3600
        scanner = np.r_[[.27, -.62, .44], np.tan(np.deg2rad(angles)), [.14, -.11, .07],
                        [fit.INDEX]*3, 116.5, 11.3, .003, -.007, .85, -.22]
        positions = fit.forward_batch(scanner[None, :], times=np.array(times, float)).reshape(-1, 2)
        noise = np.random.default_rng(724).uniform(-.0009, .0009, positions.shape)
        pairs = [tuple(Q(str(v)) for v in row) for row in positions + noise]
        tolerance = Q(1, 500)
        candidate = fit.propose(times, pairs, tolerance)
        self.assertTrue(fit.stock_wedges(candidate))
        self.assertIsNotNone(timed_result(times, pairs, tolerance, candidate))
        self.assertTrue(any(abs(float(Q(candidate[f"r{j}"]))) != fit.STOCK_SLOPE for j in (1, 2, 3)))
        lower, upper = fit.stock_slope_bounds()
        for r in (lower - Q(1, 10**18), upper + Q(1, 10**18)):
            self.assertFalse(fit.stock_wedges(candidate | {"r1": str(r)}))


if __name__ == "__main__":
    unittest.main()
