"""The realistic class, its exact checker, and the blind test on it.

December 1, 2026. The user: the glass need not be found blind, it is about 1.5, and everything
should be realistic. Ranges taken as realistic (mine, stated in every report):

    glass index of each wedge     1.45 .. 1.55   (GLASS below; since the user's correction of
                                  December 1: 1.0 .. 1.55, an element may hold only air or vacuum)
    beam tilt, two directions     -2 .. 2 degrees
    wedge angle of each wedge     -18 .. 18 degrees (sign = which way the thick side points)
    start angle of each wedge     any (-90 .. 90 degrees with the sign of the wedge covers the turn)
    speed of each wedge           -3.5 .. 3.5 turns per second
    screen distance               50 .. 200 mm
    gap                           2 .. 15 mm
    beam offset, two directions   -5 .. 5 mm

Against the original prior: glass 1.45 to 1.55 instead of 1.3 to 1.8, tilt 2 degrees instead of
25, start angle any instead of within 18 degrees. Everything else is the same.

One test: draw all 18 numbers uniformly over these ranges, trace 200 spots at 20 per second,
round to 1 um, add up to 5 um to each coordinate. The finder gets the spots and the tolerance of
10 um. A result counts only if the exact tracer (practical_2026_11_18/timed_trace.trace_rays,
exact fractions with outward rounding) puts every spot within 10 um with the beam through every
face, and every number is inside the ranges above in exact comparison.

    python -B realistic.py [seed] [count]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction as Q
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path.insert(0, str(FULL18 / "practical_2026_11_18"))
import finder                                            # noqa: E402
import blind_fit                                         # noqa: E402
import timed_trace                                       # noqa: E402

NOISE = 5
EPS = Q(1, 100)
TIMES_EXACT = [Q(k, 20) for k in range(200)]
# rational numbers just inside the limits, so that "inside" below is a proof
TAN_TILT = Q(349207, 10 ** 7)                            # below tan(2 degrees) = 0.034920769...
TAN_WEDGE = Q(3249196, 10 ** 7)                          # below tan(18 degrees) = 0.324919696...
TAN_SPEED = Q(6128007, 10 ** 7)                          # below tan(31.5 degrees): 3.5 turns per second
GLASS = (1.0, 1.55)                                      # index range of each element
INDEX = (Q(1), Q(31, 20))


def use_realistic_ranges():
    """Search limits of the finder for this class (they are limits of the search, not answers)."""
    # every limit a hair inside the class, so that a fit that ends on a limit is still inside
    # the class when its numbers are compared exactly
    inside_by = 1 - 1e-9
    blind_fit.LOW[0:3], blind_fit.HIGH[0:3] = -3.4999, 3.4999
    blind_fit.LOW[3:6], blind_fit.HIGH[3:6] = -float(TAN_WEDGE) * inside_by, float(TAN_WEDGE) * inside_by
    blind_fit.LOW[6:9], blind_fit.HIGH[6:9] = -np.pi / 2 - 0.02, np.pi / 2 + 0.02
    blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = GLASS[0] + 1e-9, GLASS[1] - 1e-9
    blind_fit.LOW[14:16], blind_fit.HIGH[14:16] = -float(TAN_TILT) * inside_by, float(TAN_TILT) * inside_by
    finder.NOMINAL = ((1.50, 125.0, 8.5), (1.50, 80.0, 5.0), (1.50, 170.0, 12.0), (1.47, 125.0, 12.0), (1.53, 100.0, 4.0))


def inside(chart):
    return (all(INDEX[0] <= chart[f"n{j}"] <= INDEX[1] and abs(chart[f"r{j}"]) <= TAN_WEDGE and abs(chart[f"v{j}"]) <= TAN_SPEED
                for j in (1, 2, 3))
            and abs(chart["tx"]) <= TAN_TILT and abs(chart["ty"]) <= TAN_TILT
            and abs(chart["bx"]) <= 5 and abs(chart["by"]) <= 5 and 2 <= chart["g"] <= 15 and 50 <= chart["d"] <= 200)


def native(chart):
    """The 18 numbers in everyday units; the direction of each wedge's thick side at time zero in degrees."""
    out = {"speeds_turns_per_s": [20 / math.pi * math.atan(float(chart[f"v{j}"])) for j in (1, 2, 3)],
           "wedge_angles_deg": [math.degrees(math.atan(abs(float(chart[f"r{j}"])))) for j in (1, 2, 3)],
           "thick_side_at_start_deg": [(math.degrees(2 * math.atan(float(chart[f"p{j}"]))) + (180 if chart[f"r{j}"] < 0 else 0)) % 360
                                       for j in (1, 2, 3)],
           "glass": [float(chart[f"n{j}"]) for j in (1, 2, 3)],
           "screen_mm": float(chart["d"]), "gap_mm": float(chart["g"]),
           "tilt_deg": [math.degrees(math.atan(float(chart[k]))) for k in ("tx", "ty")],
           "offset_mm": [float(chart[k]) for k in ("bx", "by")]}
    return out


def exact_check(pairs, epsilon, chart):
    """Exact check for the realistic class. Returns a dict with status YES or UNKNOWN."""
    chart = {k: Q(v) for k, v in chart.items()}
    if not inside(chart):
        return {"status": "UNKNOWN", "reason": "a number is outside the realistic ranges"}
    for bits in (96, 160, 256):
        try:
            traced = timed_trace.trace_rays(TIMES_EXACT, chart, bits)
        except ArithmeticError:
            traced = None
        if traced is None:
            continue
        outputs, guards = traced
        worst = Q(0)
        for hit, row in zip(outputs, pairs):
            for interval, target in zip(hit, row):
                worst = max(worst, abs(Q(interval.lower) - target), abs(Q(interval.upper) - target))
        if worst <= epsilon:
            return {"status": "YES", "max_error_display": float(worst), "scanner_native_approximate": native(chart),
                    "check": "exact fractions, outward rounding, %d bits" % bits}
    return {"status": "UNKNOWN", "reason": "the exact trace does not confirm the fit"}


def draw(rng):
    nat = np.r_[rng.uniform(-3.499, 3.499, 3), rng.uniform(-17.99, 17.99, 3), rng.uniform(-90, 90, 3), rng.uniform(GLASS[0] + 1e-4, GLASS[1] - 1e-4, 3),
                rng.uniform(50, 200), rng.uniform(2, 15), rng.uniform(-1.999, 1.999, 2), rng.uniform(-5, 5, 2)]
    x = nat.copy()
    x[3:6] = np.tan(np.deg2rad(nat[3:6]))
    x[6:9] = np.deg2rad(nat[6:9])
    x[14:16] = np.tan(np.deg2rad(nat[14:16]))
    return nat, x


def scans(seed, count):
    rng = np.random.default_rng(seed)
    made = no_light = 0
    while made < count:
        nat, x = draw(rng)
        screen, physical = blind_fit.forward_batch(x[None, :], check_physical=True)
        if not physical[0] or not np.isfinite(screen).all():
            no_light += 1
            continue
        spots = screen[:, 0].reshape(200, 2)
        data = (np.round(spots * 1000) + rng.integers(-NOISE, NOISE + 1, spots.shape)) / 1000
        yield made, nat, x, data, no_light
        made += 1


def difference(found, nat):
    side = (nat[6:9] + np.where(nat[3:6] < 0, 180.0, 0.0)) % 360
    turn = np.array(found["thick_side_at_start_deg"]) - side
    return dict(speed=float(np.max(abs(np.array(found["speeds_turns_per_s"]) - nat[:3]))),
                wedge_deg=float(np.max(abs(np.array(found["wedge_angles_deg"]) - abs(nat[3:6])))),
                start_deg=float(np.max(abs((turn + 180) % 360 - 180))),
                glass=float(np.max(abs(np.array(found["glass"]) - nat[9:12]))),
                screen_mm=float(abs(found["screen_mm"] - nat[12])), gap_mm=float(abs(found["gap_mm"] - nat[13])),
                tilt_deg=float(np.max(abs(np.array(found["tilt_deg"]) - nat[14:16]))),
                offset_mm=float(np.max(abs(np.array(found["offset_mm"]) - nat[16:18]))))


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261206
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    known_glass = len(sys.argv) > 3 and sys.argv[3] == "known_glass"
    use_realistic_ranges()
    rows, solved, no_light = [], 0, 0
    tag = ("realistic_known_glass" if known_glass else "realistic") + "_n1"      # glass range 1.0 to 1.55
    for index, nat, x, data, no_light in scans(seed, count):
        if known_glass:                      # the glass of each wedge is given to the finder; the other 15 numbers are not
            blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = nat[9:12] - 1e-7, nat[9:12] + 1e-7
        answer, report = finder.recover(data, checker=exact_check, seconds=300)
        row = dict(index=index, truth=nat.tolist(), solved=answer is not None, seconds=report["seconds"], reader=report.get("reader"),
                   tried=[t["speeds"] for t in report["tried"]])
        if answer is not None:
            solved += 1
            row["found"] = answer["scanner_native_approximate"]
            row["max_error_um"] = 1000 * answer["max_error_display"]
            row["difference"] = difference(row["found"], nat)
        rows.append(row)
        d = row.get("difference")
        print("scan %3d  %s %4.0f s  %s" % (index, "RECOVERED" if row["solved"] else "missed   ", row["seconds"],
              ("worst spot %.1f um; off the true setup: wedge %.3f deg, glass %.4f, screen %.2f mm"
               % (row["max_error_um"], d["wedge_deg"], d["glass"], d["screen_mm"])) if d else
              "true speeds %s wedges %s" % (np.round(nat[:3], 3).tolist(), np.round(nat[3:6], 1).tolist())), flush=True)
        (HERE / f"{tag}_results_{seed}.json").write_text(json.dumps(dict(seed=seed, no_light=no_light, rows=rows), indent=1), encoding="utf-8")
    print("DONE %s, seed %d: %d of %d recovered and exactly checked; %d draws gave no light"
          % (tag, seed, solved, len(rows), no_light), flush=True)


if __name__ == "__main__":
    main()
