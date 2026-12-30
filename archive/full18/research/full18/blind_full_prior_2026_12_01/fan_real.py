"""The fan law on the measured two-wedge scans, with nothing supplied about the optics.

For two wedges the fan law reads   spot_k - c = A1_k E1_k + A2_k E2_k   with E_i a unit vector
that turns with wedge i and A1, A2 positive. Given the turn per row and the direction at row 0
of each wedge, and the centre c, the two factors at every row follow from the spot by solving
two equations in two unknowns. No wedge angle, glass, distance or alignment enters.

What is fitted: the centre (2 numbers), the turn per row of each wedge (2) and its direction at
row 0 (2). Criterion: the two factors should change as little as possible from row to row
(they are constant for an ideal thin wedge and vary by some percent for a real one).
What is assumed: rows equally spaced in time; the first 16 rows left out (motors starting).

    python -B fan_real.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
SCANS = HERE.parent / "guarantee_2026_11_30" / "real_scans"
# name, label, number of rows of the first copy of the series in the figure (two series are stored twice)
NAMES = (("limacon_1_2", "limacon, bench ratio 2", 144), ("trifolium_1_m2", "trifolium, bench ratio -2", 144),
         ("rose_1_m10", "rose, bench ratio -10", 720), ("rose_1_10", "rose, bench ratio 10, dropped samples", 719))
SKIP = 16


def factors(z, rows, p):
    """The two factors at every row for centre p[0:2], turns per row p[2:4] (in turns), directions p[4:6]."""
    e1 = np.exp(1j * (2 * np.pi * p[2] * rows + p[4]))
    e2 = np.exp(1j * (2 * np.pi * p[3] * rows + p[5]))
    w = z - (p[0] + 1j * p[1])
    det = (e1 * e2.conjugate()).imag                      # sine of the angle from wedge 2 to wedge 1
    a1 = (w * e2.conjugate()).imag / det
    a2 = -(w * e1.conjugate()).imag / det
    return a1, a2, det


def fit(z, rows):
    spec = np.fft.fft((z - z.mean()) * np.hanning(len(z)), 1 << 16)
    freqs = np.fft.fftfreq(1 << 16)
    order = np.argsort(-abs(spec))
    f1 = freqs[order[0]]
    f2 = next(freqs[i] for i in order if abs(freqs[i] - f1) > 1.2 / len(z))
    basis = np.exp(2j * np.pi * rows[:, None] * np.array([0.0, f1, f2]))
    w = np.linalg.lstsq(basis, z, rcond=None)[0]

    def resid(p):
        a1, a2, det = factors(z, rows, p)
        good = abs(det) > 0.35                            # rows where the two wedge directions are not nearly parallel
        # every row counts with the weight |sine of the angle between the wedges|, so rows where
        # the two directions are nearly parallel (factors badly determined) do not dominate
        return np.r_[abs(det) * (a1 / np.median(a1[good]) - 1), abs(det) * (a2 / np.median(a2[good]) - 1)]

    start = np.r_[w[0].real, w[0].imag, f1, f2, np.angle(w[1]), np.angle(w[2])]
    best = None
    for jitter in (0.0, 1e-4, -1e-4):
        p0 = start.copy()
        p0[2:4] += jitter
        sol = least_squares(resid, p0, loss="soft_l1", f_scale=0.02, x_scale=[0.1, 0.1, 1e-4, 1e-4, 0.05, 0.05], max_nfev=400)
        if best is None or sol.cost < best.cost:
            best = sol
    return best.x


def main():
    out = {}
    for name, label, count in NAMES:
        table = np.loadtxt(SCANS / f"thorlabs_fig10_{name}.csv", delimiter=",", skiprows=1)[:count]
        rows = table[SKIP:, 0] - table[SKIP, 0]
        z = table[SKIP:, 1] + 1j * table[SKIP:, 2]
        p = fit(z, rows)
        a1, a2, det = factors(z, rows, p)
        good = abs(det) > 0.35
        slow, fast = sorted((p[2], p[3]), key=abs)
        big = [a for a in (a1, a2)]
        out[name] = dict(rows=int(len(rows)), rows_used=int(good.sum()), turn_per_row_deg=[360 * slow, 360 * fast], ratio=fast / slow,
                         factor_mm=[float(np.median(a[good])) for a in big],
                         factor_spread_percent=[float(100 * np.std(a[good]) / abs(np.median(a[good]))) for a in big],
                         rows_with_a_negative_factor=int(((a1[good] * np.sign(np.median(a1[good])) < 0) | (a2[good] * np.sign(np.median(a2[good])) < 0)).sum()),
                         centre_mm=[float(p[0]), float(p[1])])
        r = out[name]
        print("%-40s rows %3d  turn per row %7.3f and %7.3f deg  ratio %8.4f" % (label, r["rows"], *r["turn_per_row_deg"], r["ratio"]))
        print("%-40s factors %.3f and %.3f mm, changing by %.1f%% and %.1f%% (one standard deviation); rows with a negative factor: %d of %d"
              % ("", abs(r["factor_mm"][0]), abs(r["factor_mm"][1]), *r["factor_spread_percent"], r["rows_with_a_negative_factor"], r["rows_used"]))
    (HERE / "fan_real_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
