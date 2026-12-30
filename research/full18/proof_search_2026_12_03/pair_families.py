"""Do setups with two strong wedges turning together in opposite orientation (first-order tones
that cancel) come close to the limacon scan? Part of the YES side of TARGET.md: the finder never
started in that family. Not a proof of anything; a search for matches.

Starts: elements 1 and 2 at the same speed (0.246 or 0.491 turns per second) with equal and
opposite wedges of 7 to 17 degrees, element 3 at the other data speed, or (third family) element
3 nearly flat and the pair asked to make both tones. Least squares on all 18 numbers within the
ranges of TARGET.md, then the largest error pushed down by linear programs. 140 seconds.
Run on December 3, 2026 (seed 9): output in pair_families.log.

    python -B pair_families.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import time

import numpy as np
from scipy.optimize import least_squares

import checkpoint_region as cr

bf = cr.blind_fit
LOW, HIGH = bf.LOW, bf.HIGH


def main(seconds=140, seed=9):
    rng = np.random.default_rng(seed)
    best = {}
    t0 = time.perf_counter()
    k = 0
    while time.perf_counter() - t0 < seconds:
        k += 1
        cfg = ["pair makes both tones", "pair at 0.246 + rotor at 0.491", "pair at 0.491 + rotor at 0.246"][k % 3]
        x = LOW + (HIGH - LOW) * rng.random(18)
        f = {0: (0.2459, 0.2459, rng.uniform(-3, 3)), 1: (0.2459, 0.2459, 0.491), 2: (0.491, 0.491, 0.2459)}[k % 3]
        x[0:3] = f
        r = rng.uniform(0.12, 0.3)
        x[3] = r
        x[4] = r * rng.uniform(0.8, 1.2)
        x[5] = rng.uniform(0, 0.1) if k % 3 == 0 else rng.uniform(0.02, 0.2)
        x[6] = rng.uniform(-1.5, 1.5)
        x[7] = x[6] - np.pi if x[6] > 0 else x[6] + np.pi
        x = np.clip(x, LOW + 1e-9, HIGH - 1e-9)
        try:
            sol = least_squares(lambda v: bf.forward(v) - cr.TARGET, x, jac=bf.jacobian, bounds=(LOW, HIGH), x_scale="jac", max_nfev=200)
            y = bf.tighten_max_error(sol.x, cr.TARGET)
        except Exception:
            continue
        err = 1000 * np.max(abs(bf.forward(y) - cr.TARGET))
        tones = np.abs((y[9:12] - 1) * y[3:6] * cr.levers(y))
        big = tones.max() > 2.5
        if np.isfinite(err) and cr.physical(y):
            key = cfg + (" (a tone over 2.5 mm kept)" if big else " (drifted to small tones)")
            if key not in best or err < best[key][0]:
                best[key] = (err, np.round(tones, 2).tolist(), np.round(y[0:3], 4).tolist())
    print("starts", k)
    for key, v in sorted(best.items()):
        print("%-60s best %.1f um, tones %s mm, speeds %s" % (key, v[0], v[1], v[2]))


if __name__ == "__main__":
    main()
