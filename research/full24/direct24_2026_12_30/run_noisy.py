"""The direct solver on the setups of setups.py with errors, and the range of every number.

The first two scans are the ones of one_scan.py: spots rounded to 1 um plus a whole number of micrometres
from -5 to 5 (seed 20261229). So every coordinate is within 5.5 um of the true spot, and the ranges
are computed for epsilon = 5.5 um.

    python -B run_noisy.py reference|tilted|edge
"""
import json
import sys
import time
from fractions import Fraction as Q
from pathlib import Path

import numpy as np

import direct24                                          # first: it sets the path to the December 29 files
import checker24
import model24
import ranges
from setups import SETUPS

HERE = Path(__file__).resolve().parent
EPS = 0.0055


def noisy(truth, seed=20261229):
    spots = model24.forward(truth).reshape(200, 2)
    rng = np.random.default_rng(seed)
    return (np.round(spots * 1000) + rng.integers(-5, 6, spots.shape)) / 1000


def exact_check(data, x, epsilon):
    pairs = [(Q(int(round(1000 * a)), 1000), Q(int(round(1000 * b)), 1000)) for a, b in data]
    return checker24.check(pairs, epsilon, x)


def bend(j):
    """Size of the wedge vector of prism j as a slope."""
    def f(x):
        u, v = x[9 + 2 * j] - x[3 + 2 * j], x[10 + 2 * j] - x[4 + 2 * j]
        return np.sqrt(u * u + v * v)
    return f


def main():
    name = sys.argv[1]
    truth = SETUPS[name]
    np.seterr(all="ignore")
    data = noisy(truth)
    target, z = data.ravel(), data[:, 0] + 1j * data[:, 1]
    t0 = time.perf_counter()
    speeds = direct24.read_speeds(z)
    table, (y24, size24) = direct24.solve(data, speeds)
    t1 = time.perf_counter()
    print(f"{name} setup, spots with errors up to 5.5 um. Solved in {t1 - t0:.2f} s")
    for value, order, y21, trail in table:
        print("    speeds in beam order %-26s misfit %8.3f um after %2d steps" % (np.round(y21[0:3], 4), value, len(trail) - 1))
    y21 = table[0][2]
    print("  21 numbers, glass held at 1.5: RMS %.3f um. Glass released: RMS %.3f um, indices %s"
          % (table[0][0], size24, np.round(y24[21:24], 3)))
    x21 = direct24.to_setup(y21)
    got = exact_check(data, x21, Q(1, 100))
    print("  exact check of the 21-number answer against the 10 um tolerance: %s, largest error %.3f um"
          % (got["status"], 1000 * got.get("max_error_mm", float("nan"))))

    inside, worst = ranges.start_inside(y21, target, EPS)
    print("  smallest largest error found: %.4f um" % (1000 * worst))
    t2 = time.perf_counter()
    wanted = [("speed %d" % (j + 1), ranges.quantity(j), lambda x, j=j: x[j]) for j in range(3)]
    wanted += [("wedge %d (slope)" % (j + 1), ranges.quantity(function=bend(j)), bend(j)) for j in range(3)]
    wanted += [(f"entrance slope {j + 1}{c}", ranges.quantity(3 + 2 * j + k), lambda x, i=3 + 2 * j + k: x[i])
               for j in range(3) for k, c in enumerate("xy")]
    wanted += [("glass %d" % (j + 1), ranges.quantity(15 + j), lambda x, j=j: x[15 + j]) for j in range(3)]
    wanted += [("screen (mm)", ranges.quantity(18), lambda x: x[18]), ("gap (mm)", ranges.quantity(19), lambda x: x[19])]
    wanted += [("incident slope x", ranges.quantity(20), lambda x: x[20]), ("incident slope y", ranges.quantity(21), lambda x: x[21])]
    wanted += [("offset x (mm)", ranges.quantity(22), lambda x: x[22]), ("offset y (mm)", ranges.quantity(23), lambda x: x[23])]
    rows = []
    print("  how far each number can go with every spot within 5.5 um (both ends put through the exact checker)")
    print("    %-20s %12s %12s %12s %12s   exact check" % ("number", "true", "lowest", "highest", "width"))
    for label, gradient, value in wanted:
        ends = []
        for sign in (-1, 1):
            y, worst = ranges.walk(inside, target, EPS, lambda t, s=sign, g=gradient: s * g(t))
            x = direct24.to_setup(y)
            status = exact_check(data, x, Q(55001, 10 ** 7))
            ends.append((float(value(x)), status["status"], x.tolist()))
        rows.append(dict(number=label, true=float(value(truth)), low=ends[0][0], high=ends[1][0],
                         checks=[ends[0][1], ends[1][1]], low_setup=ends[0][2], high_setup=ends[1][2]))
        print("    %-20s %12.6f %12.6f %12.6f %12.2g   %s %s"
              % (label, value(truth), ends[0][0], ends[1][0], ends[1][0] - ends[0][0], ends[0][1], ends[1][1]), flush=True)
    print("  seconds for the ranges: %.0f" % (time.perf_counter() - t2))
    (HERE / f"ranges_{name}.json").write_text(json.dumps(dict(setup=name, epsilon_um=5.5, rows=rows), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
