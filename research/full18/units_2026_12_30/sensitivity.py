"""Section 7 of the manuscript with pure numbers.

Unit of length: the prism thickness. Unit of time: one exposure. The unknowns are the 24 numbers
themselves (turns per exposure, face slopes, indices, distances in thicknesses), with no further
scaling. G is the record divided by sqrt(2 m), so |L v| is the root-mean-square change of a spot
coordinate, in thicknesses, for a change v of the unknowns.

    python -B sensitivity.py 24     general wedges at the reference setup of Appendix B.5
    python -B sensitivity.py 18     square entrance faces at the setup of Figure 8
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recover24_2026_12_29"))
import model24                                            # noqa: E402

H = 3.0                                                   # thickness and frame rate used inside model24
S = 20.0
TO_MODEL = np.array([S] * 3 + [1.0] * 15 + [H, H] + [1.0] * 2 + [H, H])
REFERENCE = np.array([0.065, -0.095, 0.035,
                      0.020, 0.035, -0.030, 0.015, 0.025, -0.020,
                      0.205, 0.080, 0.110, -0.120, 0.150, 0.095,
                      1.475, 1.525, 1.500, 125 / 3, 8 / 3, 0.0175, -0.0262, 2 / 3, -1.0])
NAMES = (["N1", "N2", "N3"] + [f"in{j}{c}" for j in (1, 2, 3) for c in "xy"] + [f"out{j}{c}" for j in (1, 2, 3) for c in "xy"]
         + ["n1", "n2", "n3", "d", "g", "sx", "sy", "bx", "by"])


def record(x, m):
    """Spots of m consecutive exposures in thicknesses. x: the 24 pure numbers, or a batch of them."""
    x = np.asarray(x)
    batch = np.atleast_2d(x) * TO_MODEL
    out = model24.forward_batch(batch, times=np.arange(m) / S) / H
    return out[:, 0] if x.ndim == 1 else out


def derivative(x, m):
    return record(np.asarray(x, float) + 1e-22j * np.eye(24), m).imag / 1e-22


def L24(x, m):
    return derivative(x, m) / np.sqrt(2 * m)


def tell(v, k=5):
    order = np.argsort(-abs(v))[:k]
    return ", ".join(f"{NAMES[i]} {v[i]:+.2f}" for i in order)


def responses(L):
    """r_i of Eq. (19): response to one unknown when all others may compensate. It does not depend
    on how the other unknowns are scaled. A misfit eps leaves unknown i free by eps / r_i."""
    return 1 / np.linalg.norm(np.linalg.pinv(L, rcond=1e-15), axis=1)


def general():
    X0 = REFERENCE
    print("0. Freedom 1 / r_i of each unknown per unit of RMS misfit (columns: 23 exposures, 200 exposures)")
    r23, r200 = responses(L24(X0, 23)), responses(L24(X0, 200))
    for i, name in enumerate(NAMES):
        print(f"   {name:6s} {1 / r23[i]:12.4g}  {1 / r200[i]:12.4g}")
    print("   first index alone against the misalignment of the beam (offset and tilt times f), 200 exposures: f, r")
    for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
        x = X0.copy()
        x[20:24] *= f
        print(f"     {f:7.4f}  {responses(L24(x, 200))[15]:.4g}")
    print()
    print("1. Singular values of L at the reference setup")
    for m in (23, 200):
        _, s, vt = np.linalg.svd(L24(X0, m))
        print(f"   m = {m}: " + " ".join(f"{v:.3g}" for v in s))
        for k in (23, 22, 21):
            print(f"      direction {k + 1} ({s[k]:.3g}): {tell(vt[k])}")
    print("\n2. Smallest singular value c against the number of exposures m")
    for m in (12, 13, 14, 16, 23, 46, 92, 200, 800):
        s = np.linalg.svd(L24(X0, m), compute_uv=False)
        print(f"   m = {m:4d}   c = {s[-1]:.4g}   (largest {s[0]:.3g})")
    print("\n3. All twelve face slopes multiplied by f, m = 200. Columns: f, s1, s11, s12, s13, s24")
    for f in (1.0, 0.5, 0.25, 0.125):
        x = X0.copy()
        x[3:15] *= f
        s = np.linalg.svd(L24(x, 200), compute_uv=False)
        print(f"   {f:6.3f}  {s[0]:.4g}  {s[10]:.4g}  {s[11]:.4g}  {s[12]:.4g}  {s[23]:.4g}")
    print("\n4. Screen distance d in thicknesses, other lengths fixed, m = 200. Columns: d, s1, c")
    for d in (20 / 3, 20, 125 / 3, 400 / 3, 1250 / 3, 4000 / 3):
        x = X0.copy()
        x[18] = d
        s = np.linalg.svd(L24(x, 200), compute_uv=False)
        print(f"   {d:8.1f}  {s[0]:.4g}  {s[-1]:.4g}")
    print("\n5. Offset and incident slope multiplied by f (beam toward the axis), m = 200. Columns: f, s23, c")
    for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
        x = X0.copy()
        x[20:24] *= f
        s = np.linalg.svd(L24(x, 200), compute_uv=False)
        print(f"   {f:7.4f}  {s[-2]:.4g}  {s[-1]:.4g}")
    print("\n6. Inequality (18): size of K and of the straight-line range")
    for m in (23, 200):
        l0 = L24(X0, m)
        _, s, vt = np.linalg.svd(l0)
        c, h = s[-1], 1e-8
        e = np.zeros(24)
        e[0] = h
        K = np.linalg.norm(L24(X0 + e, m) - l0, 2) / h
        v, t = vt[-1], 1e-5
        second = (record(X0 + t * v, m) + record(X0 - t * v, m) - 2 * record(X0, m)) / np.sqrt(2 * m)
        d2 = np.linalg.norm(second) / t ** 2
        print(f"   m = {m}: c = {c:.4g}, K >= {K:.4g} (along N1), needs eps < c^2/(4K) = {c * c / (4 * K):.3g};"
              f" along the weakest direction the second derivative is {d2:.4g},"
              f" so the straight line fails near {2 * c / d2:.3g}")
    print("\n7. First glass index shifted, the other 23 numbers refitted to the exact 200-position record")
    target = record(X0, 200)
    free = [i for i in range(24) if i != 15]
    size = np.array([0.05] * 3 + [0.01745] * 12 + [0.01] * 3 + [1 / 3] * 2 + [0.01745] * 2 + [1 / 3] * 2)[free]
    print("   shift     RMS         max        entrance tilt 1 (deg)   exit tilt 1 (deg)   wedge 1 (deg)   light passes")
    for sign in (1, -1):
        start = X0.copy()
        for shift in (0.02, 0.05, 0.10, 0.15, 0.20):
            trial = start.copy()
            trial[15] = X0[15] + sign * shift

            def resid(u, base=trial):
                y = base.copy()
                y[free] = base[free] + u * size
                return 3000 * (record(y, 200) - target)

            sol = least_squares(resid, np.zeros(23), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
            x = trial.copy()
            x[free] = trial[free] + sol.x * size
            r = record(x, 200) - target
            tilt = lambda a, b: np.degrees(np.arctan(np.hypot(a, b)))
            print(f"   {sign * shift:+.2f}   {np.sqrt(np.mean(r ** 2)):.3e}  {np.max(abs(r)):.3e}"
                  f"   {tilt(x[3], x[4]):10.3f}   {tilt(x[9], x[10]):18.3f}   {tilt(x[9] - x[3], x[10] - x[4]):12.3f}"
                  f"      {model24.is_physical(x * TO_MODEL)}")
            start = x


# ---------------------------------------------------------------- square entrance faces, 18 unknowns

FIG8 = dict(N=(0.065, -0.095, 0.035), wedge=(12.0, 9.0, 10.0), phase=(10.0, -13.0, 6.0), n=(1.475, 1.525, 1.500),
            d=125 / 3, g=8 / 3, tilt=(1.0, -1.5), b=(2 / 3, -1.0))
NAMES18 = ["N1", "N2", "N3", "a1", "a2", "a3", "phi1", "phi2", "phi3", "n1", "n2", "n3", "d", "g", "bx", "by", "ox", "oy"]


def chart18(third=10.0, beam=1.0, **change):
    """The 18 numbers: turns per exposure, wedge angles, phases, indices, d, g, launch tilts, offset. Angles in radians."""
    s = dict(FIG8, **change)
    w = (s["wedge"][0], s["wedge"][1], third)
    return np.r_[s["N"], np.deg2rad(w), np.deg2rad(s["phase"]), s["n"], s["d"], s["g"],
                 beam * np.deg2rad(s["tilt"]), beam * np.array(s["b"])]


def to24(c):
    """The 24 numbers of a square-entrance setup. Works on complex steps."""
    c = np.atleast_2d(c)
    x = np.zeros((c.shape[0], 24), dtype=c.dtype)
    x[:, 0:3] = c[:, 0:3]
    for j in range(3):
        x[:, 9 + 2 * j] = np.tan(c[:, 3 + j]) * np.cos(c[:, 6 + j])
        x[:, 10 + 2 * j] = np.tan(c[:, 3 + j]) * np.sin(c[:, 6 + j])
    x[:, 15:18], x[:, 18], x[:, 19] = c[:, 9:12], c[:, 12], c[:, 13]
    x[:, 20:22], x[:, 22:24] = np.tan(c[:, 14:16]), c[:, 16:18]
    return x


def L18(c, m):
    return record(to24(np.asarray(c, float) + 1e-22j * np.eye(18)), m).imag / 1e-22 / np.sqrt(2 * m)


def square():
    print("Square entrance faces, setup of Figure 8. Angles in radians.")
    for m in (17, 200):
        s = np.linalg.svd(L18(chart18(), m), compute_uv=False)
        print(f"   m = {m}: c = {s[-1]:.4g}; all: " + " ".join(f"{v:.3g}" for v in s))
    print("\n   index per unit of RMS misfit at 200 exposures: response of n1 with the others free %.4g" % responses(L18(chart18(), 200))[9])
    print("\n   beam toward the axis: factor, c, response of the first index, 200 exposures")
    for f in (1, 1 / 2, 1 / 4, 1 / 8, 1 / 16):
        l = L18(chart18(beam=f), 200)
        print("     %.4f  %.4g  %.4g" % (f, np.linalg.svd(l, compute_uv=False)[-1], responses(l)[9]))
    print("\n   freedom 1 / r_i of each unknown per unit of RMS misfit, 17 and 200 exposures")
    r17, r200 = responses(L18(chart18(), 17)), responses(L18(chart18(), 200))
    for i, name in enumerate(NAMES18):
        print("     %-5s %12.4g %12.4g" % (name, 1 / r17[i], 1 / r200[i]))
    print("\n   third wedge flattened, 17 exposures: angle (deg), c, largest components of the weakest direction")
    for a in (10.0, 1.0, 0.01, 0.001, 0.0001):
        _, s, vt = np.linalg.svd(L18(chart18(third=a), 17))
        order = np.argsort(-abs(vt[-1]))[:3]
        print("     %8.4f  %.4g   %s" % (a, s[-1], ", ".join("%s %.4f" % (NAMES18[i], abs(vt[-1][i])) for i in order)))
    angles = np.logspace(-6, 1, 141)
    rows = []
    for a in angles:
        l17, l200 = L18(chart18(third=a), 17), L18(chart18(third=a), 200)
        r = responses(l17)
        rows.append([float(a), float(np.linalg.svd(l17, compute_uv=False)[-1]), float(np.linalg.svd(l200, compute_uv=False)[-1]),
                     float(r[2]), float(r[8]), float(r[11])])
    (HERE / "figure8.json").write_text(json.dumps(dict(columns=["third wedge angle (deg)", "c, 17 exposures", "c, 200 exposures",
                                                                "response of speed 3", "response of phase 3", "response of index 3"],
                                                       rows=rows), indent=0), encoding="utf-8")
    print("\n   141 angles written to figure8.json")


if __name__ == "__main__":
    np.seterr(all="ignore")
    {"24": general, "18": square}[sys.argv[1]]()
