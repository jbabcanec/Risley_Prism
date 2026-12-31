"""python -m risley SPOTS.csv [options]

SPOTS.csv holds one spot per line, x,y, in the order of the exposures. A header line is allowed.
Lengths are in prism thicknesses. For a file in other units give the thickness in that unit:

    python -m risley spots_mm.csv --thickness 3 --rate 20 --tolerance 0.005 --ranges
"""
import argparse
import csv
import json
import sys
from fractions import Fraction

import numpy as np

from .check import check
from .model import NAMES
from .ranges import EVERYTHING, HEADLINE, ranges
from .solve import solve


def read(path, unit):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for line in csv.reader(stream):
            if not line or line[0].lstrip().startswith("#"):
                continue
            try:
                rows.append((Fraction(line[0].strip()) / unit, Fraction(line[1].strip()) / unit))
            except ValueError:
                if rows:
                    raise
    return rows


def angle_between(a, b):
    """Angle in degrees between two faces with the slopes a and b, that is, between (-a, 1) and (-b, 1)."""
    across = np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2 + (a[0] * b[1] - a[1] * b[0]) ** 2)
    return np.degrees(np.arctan2(across, 1 + a[0] * b[0] + a[1] * b[1]))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m risley", description="Find three rotating wedge prisms from the spots they draw.")
    p.add_argument("spots", help="CSV file, one x,y per exposure")
    p.add_argument("--tolerance", type=Fraction, help="largest error of a coordinate, in the unit of the file")
    p.add_argument("--ranges", action="store_true", help="how far each number can go within the tolerance")
    p.add_argument("--all", action="store_true", help="with --ranges: all 24 numbers instead of the main 11")
    p.add_argument("--glass", type=float, nargs=2, default=(1.45, 1.55), metavar=("LOW", "HIGH"), help="limits for the glass in --ranges")
    p.add_argument("--thickness", type=Fraction, default=Fraction(1), help="prism thickness in the unit of the file")
    p.add_argument("--rate", type=float, default=None, help="exposures per second, to print speeds in turns per second")
    p.add_argument("--json", metavar="FILE", help="write the setup and the ranges to a file")
    a = p.parse_args(argv)
    if a.ranges and a.tolerance is None:
        p.error("--ranges needs --tolerance")
    exact = read(a.spots, a.thickness)
    points = np.array([[float(x), float(y)] for x, y in exact])
    unit, turn = float(a.thickness), a.rate or 1.0
    s = solve(points)
    x = s.setup
    tilt = lambda u, v: np.degrees(np.arctan(np.hypot(u, v)))
    line = lambda name, values, form: print("  %-27s" % name + "".join(form % v for v in values))
    print("%d spots, %d steps" % (len(points), len(s.steps) - 1))
    print("  %-27s%12s%12s%12s" % ("in beam order", "prism 1", "prism 2", "prism 3"))
    line("speed (turns per %s)" % ("second" if a.rate else "exposure"), x[0:3] * turn, "%12.7f")
    line("wedge (degrees)", [angle_between(x[3 + 2 * j: 5 + 2 * j], x[9 + 2 * j: 11 + 2 * j]) for j in range(3)], "%12.4f")
    line("entrance tilt (degrees)", [tilt(x[3 + 2 * j], x[4 + 2 * j]) for j in range(3)], "%12.4f")
    line("exit tilt (degrees)", [tilt(x[9 + 2 * j], x[10 + 2 * j]) for j in range(3)], "%12.4f")
    line("glass index", x[15:18], "%12.6f")
    print("  screen %.6g, gap %.6g, beam slope (%.6g, %.6g), beam position (%.6g, %.6g)"
          % (x[18] * unit, x[19] * unit, x[20], x[21], x[22] * unit, x[23] * unit))
    print("  RMS misfit %.3g. The other five prism orders stop at %.3g or more." % (s.misfit * unit, s.orders[1][0] * unit))
    worst = check(x, exact)
    print("  exact check: " + ("the light is not proved to pass" if worst is None else "every coordinate within %.3g" % (worst * unit)))
    if a.ranges and worst is not None and worst * unit > a.tolerance:
        print("  This setup has the smallest sum of squares. The ranges below start from one within the tolerance.")
    out = dict(numbers=dict(zip(NAMES, x.tolist())), rms_misfit=s.misfit, proved_largest_error=worst,
               units="prism thicknesses and exposures")
    if a.tolerance is not None and s.misfit > 1e-9:
        tol = a.tolerance / a.thickness
        if not a.ranges:
            print("  The spots carry errors, so this is one setup among many. Add --ranges to see what is fixed.")
        else:
            print("\nEvery setup within %.4g per coordinate, glass between %g and %g" % (float(a.tolerance), *a.glass))
            print("  %-24s%14s%14s   both ends proved" % ("", "at least", "at most"))
            out["ranges"] = {}
            try:
                found = ranges(points, float(tol) * (1 - 1e-9), x, tuple(a.glass), EVERYTHING if a.all else HEADLINE)
            except ValueError as problem:
                print("  " + str(problem))
                return 1
            for name, low, high, lo_setup, hi_setup in found:
                proved = check(lo_setup, exact, tol) and check(hi_setup, exact, tol)
                scale = turn if name.startswith("speed") else unit if name in ("screen distance", "gap") or name.startswith("beam position") else 1.0
                print("  %-24s%14.7g%14.7g   %s" % (name, low * scale, high * scale, "yes" if proved else "no"), flush=True)
                out["ranges"][name] = dict(low=low, high=high, proved=bool(proved))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as stream:
            json.dump(out, stream, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
