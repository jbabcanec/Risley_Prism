"""What does a second scan, with the screen moved back by a known distance, add? (Path 2b.)

No measured two-screen scan exists. This is a check on the model only: a bench-like setting
(elements 1 and 3 wedges of 3.88 degrees, element 2 a plate, glass 1.515, screen 50 mm, gap 5 mm,
speeds and start angles of the limacon fit, clock 0.05 s per row, 128 rows) is traced at screen
50 mm and at 150 mm (DELTA = 100 mm).

Part A. Exact structure: the difference of the two scans divided by DELTA is the direction of
the outgoing ray at every row. It must not depend on screen, gap or beam offset at all.

Part B. Alternatives: a setting with one number forced to a wrong value, every other number fitted
(least squares, then the largest error pushed down by linear programs). The largest error over
every spot of the scan(s) is printed. A small number means the wrong value matches as well as that;
it is an explicit setting, so it is an upper bound on how well that wrong value can match. A large
number from one start is not a proof that nothing better exists.

    python -B two_screen_check.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, linprog

HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "blind_full_prior_2026_12_01"
sys.path.insert(0, str(BLIND))
import finder                                            # noqa: E402,F401  (puts blind_fit on the path)
import blind_fit as bf                                   # noqa: E402
import real_realistic as rr                              # noqa: E402

rr.set_ranges()
bf.LOW[9:12] = 1.0 + 1e-9
bf.HIGH[3:6] = np.tan(np.deg2rad(18)) * (1 - 1e-9)
bf.LOW[3:6] = -bf.HIGH[3:6]
rr.set_clock(128)
LOW, HIGH = bf.LOW.copy(), bf.HIGH.copy()
DELTA = 100.0
ANCHOR = np.array(__import__("json").loads((BLIND / "real_realistic_results.json").read_text())["limacon_1_2"]["x"])


def bench(wedge_deg, glass=1.515, screen=50.0, gap=5.0):
    x = np.zeros(18)
    x[0], x[2] = ANCHOR[0], ANCHOR[2]
    x[6], x[8] = ANCHOR[6], ANCHOR[8]
    x[3] = x[5] = np.tan(np.deg2rad(wedge_deg))
    x[9:12] = glass
    x[12], x[13] = screen, gap
    return x


def shifted(x):
    y = x.copy()
    y[12] += DELTA
    return y


def residual(x, data, screens):
    r = bf.forward(x) - data[0]
    return np.r_[r, bf.forward(shifted(x)) - data[1]] if screens == 2 else r


def jac(x, screens):
    j = bf.jacobian(x)
    return np.vstack([j, bf.jacobian(shifted(x))]) if screens == 2 else j


def minimax(x, free, data, screens, steps=25):
    r = residual(x, data, screens)
    for _ in range(steps):
        scale = max(np.max(abs(r)), 1e-14)
        j = jac(x, screens)[:, free]
        cols = np.maximum(np.max(abs(j), axis=0), 1e-12)
        a = j / cols
        lhs = np.column_stack([np.vstack([a, -a]), -np.ones(2 * len(r))])
        improved = False
        for width in (1.0, 0.1, 0.01, 0.001):
            span = width * (HIGH[free] - LOW[free])
            lo = np.maximum(LOW[free] - x[free], -span) * cols / scale
            hi = np.minimum(HIGH[free] - x[free], span) * cols / scale
            lp = linprog(np.r_[np.zeros(len(free)), 1], A_ub=lhs, b_ub=np.r_[-r, r] / scale,
                         bounds=list(zip(lo, hi)) + [(0, None)], method="highs", options={"time_limit": 20})
            if not lp.success:
                continue
            step = lp.x[:-1] * scale / cols
            for back in (1, 0.5, 0.25, 0.125):
                trial = x.copy()
                trial[free] = np.clip(x[free] + back * step, LOW[free], HIGH[free])
                new = residual(trial, data, screens)
                if np.max(abs(new)) < np.max(abs(r)):
                    x, r, improved = trial, new, True
                    break
            if improved:
                break
        if not improved:
            break
    return x, np.max(abs(r))


def fit(start, fixed, data, screens):
    free = np.array([k for k in range(18) if k not in fixed])
    x = np.clip(start, LOW + 1e-12, HIGH - 1e-12)

    def res(v):
        y = x.copy()
        y[free] = v
        return residual(y, data, screens)

    def jfree(v):
        y = x.copy()
        y[free] = v
        return jac(y, screens)[:, free]

    sol = least_squares(res, x[free], jac=jfree, bounds=(LOW[free], HIGH[free]), x_scale="jac", max_nfev=400)
    x[free] = sol.x
    return minimax(x, free, data, screens)


def wedge_deg(x):
    return np.round(np.degrees(np.arctan(np.abs(x[3:6]))), 3).tolist()


RESULTS = {"delta_mm": DELTA, "part_a_mrad": {}, "part_b": []}


def part_a():
    x = bench(3.88)
    base = (bf.forward(shifted(x)) - bf.forward(x)) / DELTA
    print("Part A: (scan at screen + 100 mm minus scan at screen) / 100 mm, change in mrad when one number moves")
    for name, k, step in (("screen +30 mm", 12, 30.0), ("gap +4 mm", 13, 4.0), ("offset x +1 mm", 16, 1.0),
                          ("glass 1 +0.03", 9, 0.03), ("wedge 1 +0.2 deg", 3, np.tan(np.deg2rad(4.08)) - np.tan(np.deg2rad(3.88))),
                          ("tilt x +0.2 deg", 14, np.tan(np.deg2rad(0.2)))):
        y = x.copy()
        y[k] += step
        d = (bf.forward(shifted(y)) - bf.forward(y)) / DELTA
        print("  %-18s %.3g" % (name, 1000 * np.max(abs(d - base))))
        RESULTS["part_a_mrad"][name] = float(1000 * np.max(abs(d - base)))


def part_b():
    print("\nPart B: one number forced to a wrong value, all other numbers fitted; largest error over all spots")
    for wedge in (3.88, 15.0):
        x = bench(wedge)
        one = [bf.forward(x)]
        two = [bf.forward(x), bf.forward(shifted(x))]
        print("\n bench: wedges %.2f deg (elements 1 and 3), glass 1.515, screen 50 mm, gap 5 mm" % wedge)
        cases = []
        for screen in (100.0, 150.0):
            start = x.copy()
            start[12] = screen
            for j, lev_old, lev_new in ((0, 50 + 10 + 2 * 3 / 1.515, screen + 10 + 2 * 3 / 1.515), (2, 50.0, screen)):
                start[3 + j] *= lev_old / lev_new
            cases.append(("screen forced to %.0f mm (true 50)" % screen, start, [12]))
        for glass in (1.45, 1.35, 1.25):
            start = x.copy()
            start[9:12] = glass
            slope = np.tan(np.deg2rad(wedge)) * 0.515 / (glass - 1)
            if slope > HIGH[3]:
                continue
            start[3] = start[5] = slope
            cases.append(("glass forced to %.2f (true 1.515)" % glass, start, [9, 10, 11]))
        for label, start, fixed in cases:
            for screens, data in ((1, one), (2, two)):
                y, err = fit(start, fixed, data, screens)
                RESULTS["part_b"].append(dict(bench_wedge_deg=wedge, case=label, screens=screens, error_um=float(1000 * err),
                                              wedges_deg=wedge_deg(y), screen_mm=float(y[12]), x=y.tolist()))
                print("  %-36s %s: %8.2f um   wedges %s deg, screen %.1f mm" % (
                    label, "one screen " if screens == 1 else "two screens", 1000 * err, wedge_deg(y), y[12]))


if __name__ == "__main__":
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    part_a()
    part_b()
    (HERE / "two_screen_results.json").write_text(__import__("json").dumps(RESULTS, indent=1), encoding="utf-8")
