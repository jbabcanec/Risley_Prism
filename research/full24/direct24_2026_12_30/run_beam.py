"""Does tilting the incoming beam make the glass visible? The theory says the glass of a prism enters
the scan only through the direction the beam has when it arrives there.

Same three wedges as the reference setup, same errors (up to 5.5 um, seed 20261229), four launches.
Ranges as in run_noisy.py. The launch lies outside the December search class, so the limits on tilt
and offset are widened here, and the ends are checked with the exact trace without the class test.

    python -B run_beam.py TILT_DEGREES OFFSET_MM
"""
import sys
from fractions import Fraction as Q

import numpy as np

import direct24                                          # first: it sets the path to the December 29 files
import checker24
import model24
import ranges
from one_scan import X0
from run_noisy import noisy

EPS = 0.0055


def exact_ok(data, x, epsilon):
    spots = checker24.trace(list(x), len(data), 96)
    if spots is None:
        return False
    worst = Q(0)
    for hit, row in zip(spots, data):
        for interval, seen in zip(hit, row):
            lo, hi = (checker24._fraction(r) for r in interval._mpi_)
            t = Q(int(round(1000 * seen)), 1000)
            worst = max(worst, abs(lo - t), abs(hi - t))
    return worst <= epsilon


def main():
    tilt, offset = float(sys.argv[1]), float(sys.argv[2])
    np.seterr(all="ignore")
    truth = X0.copy()
    truth[20:22] *= np.tan(np.deg2rad(tilt)) / np.hypot(*X0[20:22])
    truth[22:24] *= offset / np.hypot(*X0[22:24])
    low, high = ranges.LOW.copy(), ranges.HIGH.copy()
    low[20:22], high[20:22], low[22:24], high[22:24] = -0.6, 0.6, -20.0, 20.0
    print("beam tilted %.1f deg, offset %.1f mm, light passes: %s" % (tilt, offset, model24.is_physical(truth)))
    s = np.linalg.svd(1000 / 20 * direct24.jacobian(direct24.from_setup(truth))[:, [21, 22, 23]] * 0.01, compute_uv=False)
    data = noisy(truth)
    target, z = data.ravel(), data[:, 0] + 1j * data[:, 1]
    table, (y24, size24) = direct24.solve(data, direct24.read_speeds(z))
    print("  misfits of the six orders (um): " + "  ".join("%.1f" % row[0] for row in table) + "   best order right: %s"
          % bool(np.allclose(table[0][2][0:3], truth[0:3], atol=1e-3)))
    x = direct24.to_setup(y24)
    y = direct24.from_setup(np.clip(x, low, high))
    inside, worst = ranges.start_inside(y, target, EPS, low, high)
    print("  smallest largest error found: %.4f um" % (1000 * worst))
    for label, i in (("glass 1", 15), ("glass 2", 16), ("glass 3", 17), ("screen (mm)", 18), ("gap (mm)", 19)):
        ends = []
        for sign in (-1, 1):
            grad = ranges.quantity(i)
            e, _ = ranges.walk(inside, target, EPS, lambda t, s=sign, g=grad: s * g(t), low, high)
            xe = direct24.to_setup(e)
            ends.append((xe[i], exact_ok(data, xe, Q(55001, 10 ** 7))))
        print("    %-12s true %8.3f   range %9.4f to %9.4f   width %8.4f   ends exact: %s %s"
              % (label, truth[i], ends[0][0], ends[1][0], ends[1][0] - ends[0][0], ends[0][1], ends[1][1]), flush=True)


if __name__ == "__main__":
    main()
