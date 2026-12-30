"""The direct solver on the three setups of setups.py, exact spots.

Everything is read by direct24.py. Nothing of the December search is used.

    python -B run_exact.py
"""
import sys
import time
from fractions import Fraction as Q

import numpy as np

import direct24                                          # first: it sets the path to the December 29 files
import checker24
import model24
from setups import SETUPS

if __name__ == "__main__":
    np.seterr(all="ignore")
    # the coordinate change is exact both ways
    for x in SETUPS.values():
        assert np.max(abs(direct24.to_setup(direct24.from_setup(x)) - x)) < 1e-12
    for name, truth in SETUPS.items():
        assert model24.is_physical(truth), name + ": the light does not pass"
        data = model24.forward(truth).reshape(200, 2)
        z = data[:, 0] + 1j * data[:, 1]
        t0 = time.perf_counter()
        speeds = direct24.read_speeds(z)
        t1 = time.perf_counter()
        trails = []
        table, (y, size) = direct24.solve(data, speeds, trails)
        t2 = time.perf_counter()
        x = direct24.to_setup(y)
        print(f"\n{name} setup, exact spots. Speeds read: {np.round(speeds, 5)} in {t1 - t0:.3f} s. Everything after that: {t2 - t1:.2f} s")
        print("  the six orders, 21 numbers, glass held at 1.5")
        for value, order, y21, trail in table:
            print("    speeds in beam order %-26s misfit %10.4g um after %2d steps" % (np.round(y21[0:3], 4), value, len(trail) - 1))
        print("  right order, step by step (um): " + " ".join("%.3g" % s for s, _ in table[0][3]))
        print("  glass released (um):            " + " ".join("%.3g" % s for s, _ in trails[0]))
        print("  steps in the right order %d, largest difference from the truth in the 24 numbers %.2g, light passes: %s"
              % (len(table[0][3]) + len(trails[0]) - 2, np.max(abs(x - truth)), model24.is_physical(x)))
        pairs = [(Q.from_float(float(a)), Q.from_float(float(b))) for a, b in data]
        got = checker24.check(pairs, Q(1, 10 ** 9), x)
        print("  exact check: %s, every spot within %.2g um" % (got["status"], 1000 * got.get("max_error_mm", float("nan"))))
        sys.stdout.flush()
