"""Checkpoint 1 of the proof search (TARGET.md). Not part of any proof: a measurement that decides
whether a box search over the ranges of TARGET.md can finish on the limacon scan.

Coordinates. The scan fixes a few combinations of the 18 numbers sharply and the rest only
weakly. The sharp ones (the "chart"): the three speeds, the three first-order tones
A_j = (n_j - 1) r_j L_j exp(i angle_j at mid time) with L_j the lever of element j, and the spot
c of the beam with all wedges flat. The weak ones ("hidden"): the three indices, screen distance,
gap and the two beam tilts. At fixed hidden numbers and fixed chart, the 18 numbers are fixed.

Part A. For hidden numbers on 1-D sweeps through the best known setting, and at random points of
the hidden ranges, fit everything else (speeds, wedges, start angles, offset) to the scan and
record the best largest error. This shows how much of the hidden ranges comes close to the scan.

Part B. At near-best points, the box half widths in the hidden numbers (chart held fixed) at which
the second-order remainder of the spot reaches 12 um. A box search at the 50 um criterion against
a best match near 74 um needs remainders below about 12 um.

    python -B checkpoint_region.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares, linprog

HERE = Path(__file__).resolve().parent
BLIND = HERE.parent / "blind_full_prior_2026_12_01"
sys.path.insert(0, str(BLIND))
import finder                                            # noqa: E402,F401  (puts blind_fit on the path)
import blind_fit                                         # noqa: E402
import real_realistic                                    # noqa: E402

real_realistic.set_ranges()
blind_fit.LOW[9:12] = 1.0 + 1e-9                        # index 1.0 to 1.55 (TARGET.md)
SCAN = HERE.parent / "guarantee_2026_11_30" / "real_scans" / "thorlabs_fig10_limacon_1_2.csv"
DATA = np.loadtxt(SCAN, delimiter=",", skiprows=1)[:144][16:, 1:3]
real_realistic.set_clock(len(DATA))
TARGET = DATA.ravel()
TC = float(blind_fit.TIMES.mean())
LOW, HIGH = blind_fit.LOW, blind_fit.HIGH
HIDDEN = [9, 10, 11, 12, 13, 14, 15]
NAMES = ["n1", "n2", "n3", "screen", "gap", "tilt x", "tilt y"]
FREE = [0, 1, 2, 3, 4, 5, 6, 7, 8, 16, 17]
ANCHOR = np.array(json.loads((BLIND / "real_realistic_results.json").read_text())["limacon_1_2"]["x"])


def levers(x):
    n, d, g = x[9:12], x[12], x[13]
    return np.array([d + 2 * g + 3 / n[1] + 3 / n[2], d + g + 3 / n[2], d])


def flat_spot(x):
    t = x[14:16]
    q0 = t / np.sqrt(1 + t @ t)
    return x[16:18] + t * (6 + 2 * x[13] + x[12]) + sum(3 * q0 / np.sqrt(n * n - q0 @ q0) for n in x[9:12])


def to_chart(x):
    tone = (x[9:12] - 1) * x[3:6] * levers(x) * np.exp(1j * (x[6:9] + 2 * np.pi * x[0:3] * TC))
    return x[0:3].copy(), tone, flat_spot(x)


def from_chart(speeds, tone, spot, hidden):
    x = np.zeros(18)
    x[0:3], x[HIDDEN] = speeds, hidden
    r = np.abs(tone) / ((x[9:12] - 1) * levers(x))
    p = (np.angle(tone) - 2 * np.pi * speeds * TC + np.pi) % (2 * np.pi) - np.pi
    flip = np.abs(p) > np.pi / 2
    r[flip] *= -1
    p[flip] -= np.sign(p[flip]) * np.pi
    x[3:6], x[6:9] = r, p
    x[16:18] = spot - flat_spot(x)
    return x


def worst(x):
    return float(np.max(np.abs(blind_fit.forward(x) - TARGET)))


def physical(x):
    return bool(blind_fit.forward_batch(x[None, :], check_physical=True)[1][0])


def minimax(x, steps=15):
    r = blind_fit.forward(x) - TARGET
    best = float(np.max(np.abs(r)))
    lo_b, hi_b, span = LOW[FREE], HIGH[FREE], (HIGH - LOW)[FREE]
    for _ in range(steps):
        jac = blind_fit.jacobian(x)[:, FREE]
        cols = np.maximum(np.max(np.abs(jac), axis=0), 1e-12)
        a = jac / cols
        lhs = np.column_stack([np.vstack([a, -a]), -np.ones(2 * len(r))])
        improved = False
        for width in (1.0, 0.1, 0.01, 0.001):
            lo = np.maximum(lo_b - x[FREE], -width * span) * cols
            hi = np.minimum(hi_b - x[FREE], width * span) * cols
            lp = linprog(np.r_[np.zeros(len(FREE)), 1], A_ub=lhs, b_ub=np.r_[-r, r], bounds=list(zip(lo, hi)) + [(0, None)],
                         method="highs", options={"time_limit": 5.0})
            if not lp.success:
                continue
            step = lp.x[:-1] / cols
            for back in (1.0, 0.5, 0.25, 0.125):
                trial = x.copy()
                trial[FREE] = np.clip(x[FREE] + back * step, lo_b, hi_b)
                new = blind_fit.forward(trial) - TARGET
                value = float(np.max(np.abs(new)))
                if np.isfinite(value) and value < best:
                    x, r, best, improved = trial, new, value, True
                    break
            if improved:
                break
        if not improved:
            break
    return x, best


def fit_rest(x):
    """Best largest error with the hidden numbers of x held fixed."""
    lo, hi = LOW[FREE], HIGH[FREE]

    def residual(v):
        y = x.copy()
        y[FREE] = v
        return blind_fit.forward(y) - TARGET

    def jac(v):
        y = x.copy()
        y[FREE] = v
        return blind_fit.jacobian(y)[:, FREE]

    start = np.clip(x[FREE], lo + 1e-12 * (hi - lo), hi - 1e-12 * (hi - lo))
    best = (float("inf"), x)
    with np.errstate(all="ignore"):
        for use_squares in (False, True):
            try:
                y = x.copy()
                y[FREE] = start
                if use_squares:
                    sol = least_squares(residual, start, jac=jac, bounds=(lo, hi), x_scale="jac", max_nfev=300,
                                        ftol=1e-13, xtol=1e-13, gtol=1e-13)
                    y[FREE] = sol.x
                y, value = minimax(y, steps=40)
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(value) and physical(y) and value < best[0]:
                best = (value, y)
    return best[1], best[0]


def start_from(chart, hidden):
    x = from_chart(*chart, hidden)
    return np.clip(x, LOW, HIGH)


def sweep(base, k, values):
    """Continuation along hidden number k, outward from the base value in both directions."""
    out = {}
    order_up = sorted(v for v in values if v >= base[HIDDEN[k]])
    order_down = sorted((v for v in values if v < base[HIDDEN[k]]), reverse=True)
    for order in (order_up, order_down):
        current = base.copy()
        for v in order:
            hidden = current[HIDDEN].copy()
            hidden[k] = v
            x, value = fit_rest(start_from(to_chart(current), hidden))
            out[float(v)] = value
            if np.isfinite(value):
                current = x
    return [out[float(v)] for v in values]


def remainder_widths(x, level=0.012):
    """Half widths in each hidden number (chart fixed) at which the largest second-order remainder
    of the spots reaches `level` mm, one number at a time; then the joint box with those half widths
    divided by m, for the m that brings the joint remainder to `level`."""
    chart = to_chart(x)
    h0 = x[HIDDEN].copy()
    span = (HIGH - LOW)[HIDDEN]

    def phi(h):
        return blind_fit.forward(from_chart(*chart, h))

    f0 = phi(h0)
    jac = np.empty((len(f0), len(h0)))
    for k in range(len(h0)):
        e = np.zeros(len(h0))
        e[k] = 1e-6 * span[k]
        jac[:, k] = (phi(h0 + e) - phi(h0 - e)) / (2 * e[k])

    def rem(delta):
        return float(np.max(np.abs(phi(h0 + delta) - f0 - jac @ delta)))

    single = []
    for k in range(len(h0)):
        lo_w, hi_w = 0.0, span[k]
        for _ in range(40):
            w = 0.5 * (lo_w + hi_w)
            e = np.zeros(len(h0))
            e[k] = w
            value = max(rem(e), rem(-e))
            if not np.isfinite(value) or value > level:
                hi_w = w
            else:
                lo_w = w
        single.append(lo_w)
    single = np.array(single)
    rng = np.random.default_rng(3)
    signs = rng.choice([-1.0, 1.0], size=(64, len(h0)))

    def joint(m):
        return max(rem(s * single / m) for s in signs)

    lo_m, hi_m = 1.0, 64.0
    if joint(1.0) <= level:
        hi_m = 1.0
    else:
        for _ in range(25):
            m = np.sqrt(lo_m * hi_m)
            if joint(m) > level:
                lo_m = m
            else:
                hi_m = m
    return single, hi_m


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    start = time.perf_counter()
    report = {}
    x0, value0 = fit_rest(ANCHOR)
    print("anchor: stored %.2f um, refit with hidden numbers fixed %.2f um" % (1000 * worst(ANCHOR), 1000 * value0), flush=True)
    report["anchor_um"] = 1000 * value0
    report["anchor_x"] = x0.tolist()

    # Part A, sweeps
    grids = [np.linspace(1.02, 1.55, 12), np.linspace(1.0 + 1e-6, 1.55, 6), np.linspace(1.02, 1.55, 12),
             np.linspace(20, 200, 13), np.linspace(0.5, 15, 12), np.linspace(-1, 1, 11) * np.tan(np.deg2rad(2)) * 0.999,
             np.linspace(-1, 1, 11) * np.tan(np.deg2rad(2)) * 0.999]
    report["sweeps"] = {}
    for k, grid in enumerate(grids):
        values = sweep(x0, k, grid)
        report["sweeps"][NAMES[k]] = dict(values=[float(v) for v in grid], best_um=[1000 * v for v in values])
        print("sweep %-7s " % NAMES[k] + " ".join("%7.1f" % (1000 * v) if np.isfinite(v) else "      -" for v in values),
              "  (%.0f s)" % (time.perf_counter() - start), flush=True)
        (HERE / "checkpoint_region_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # Part A, random hidden numbers
    rng = np.random.default_rng(20261203)
    rows = []
    chart0 = to_chart(x0)
    for i in range(240):
        hidden = LOW[HIDDEN] + (HIGH - LOW)[HIDDEN] * rng.random(len(HIDDEN))
        x, value = fit_rest(start_from(chart0, hidden))
        rows.append(dict(hidden=hidden.tolist(), best_um=1000 * value, x=x.tolist()))
        if i % 20 == 19:
            finite = np.array([r["best_um"] for r in rows])
            print("random %3d: below 100 um %d, below 150 um %d, below 300 um %d, no fit %d  (%.0f s)"
                  % (i + 1, np.sum(finite < 100), np.sum(finite < 150), np.sum(finite < 300), np.sum(~np.isfinite(finite)),
                     time.perf_counter() - start), flush=True)
            report["random"] = rows
            (HERE / "checkpoint_region_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    # Part B, box widths at the anchor and at the three best random points
    near = sorted((r for r in rows if np.isfinite(r["best_um"])), key=lambda r: r["best_um"])[:3]
    report["widths"] = []
    for x, label in [(x0, "anchor")] + [(np.array(r["x"]), "random %.1f um" % r["best_um"]) for r in near]:
        single, m = remainder_widths(x)
        span = (HIGH - LOW)[HIDDEN]
        boxes = float(np.prod(span / (2 * single / m)))
        report["widths"].append(dict(point=label, half_width_single=single.tolist(), joint_divisor=m,
                                     boxes_per_hidden_range=boxes))
        print("%-18s half widths (one at a time): " % label + " ".join("%s %.3g" % (n, w) for n, w in zip(NAMES, single))
              + "; joint divisor %.2f; boxes to cover the hidden ranges at that size: %.3g" % (m, boxes), flush=True)
        (HERE / "checkpoint_region_results.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("DONE %.0f s" % (time.perf_counter() - start), flush=True)


if __name__ == "__main__":
    main()
