"""Sensitivity of the record to the 24 unknowns, at the reference setup of the proof note.

Deterministic calculations for Section 7 of the manuscript. No random draws.
Units of a parameter step: 1 turn per second, 1 degree of face tilt (slope tan 1 deg), 0.01 of
glass index, 1 mm, 1 degree of incident tilt. G is the record in micrometres divided by
sqrt(2 m), so |L v| is the root-mean-square change of a coordinate for a step v.

    python -B sens24.py
"""
import sys
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_2026_12_29"))
import model24                                            # noqa: E402
from one_scan import X0                                   # noqa: E402
from stack import MP                                      # noqa: E402
from wedge import spot_wedges                             # noqa: E402

DEG = np.tan(np.deg2rad(1.0))
SCALE = np.array([1.0] * 3 + [DEG] * 12 + [0.01] * 3 + [1.0, 1.0] + [DEG] * 2 + [1.0, 1.0])
SHORT = (["N1", "N2", "N3"] + [f"in{j}{c}" for j in (1, 2, 3) for c in "xy"] + [f"out{j}{c}" for j in (1, 2, 3) for c in "xy"]
         + ["n1", "n2", "n3", "d", "g", "sx", "sy", "bx", "by"])


def record(x, m):
    return 1000 * model24.forward_batch(np.asarray(x, float)[None, :], times=np.arange(m) / 20)[:, 0]


def L(x, m):
    J = model24.forward_batch(np.asarray(x, float) + 1e-22j * np.eye(24), times=np.arange(m) / 20).imag / 1e-22
    return 1000 / np.sqrt(2 * m) * J * SCALE


def direction(v):
    order = np.argsort(-abs(v))[:5]
    return ", ".join(f"{SHORT[i]} {v[i]:+.2f}" for i in order)


def main():
    print("1. Singular values of L at the reference setup (um per unit)")
    for m in (23, 200):
        _, s, vt = np.linalg.svd(L(X0, m))
        print(f"   m = {m}: " + " ".join(f"{v:.3g}" for v in s))
        for k in (23, 22, 21):
            print(f"      direction {k + 1} ({s[k]:.3g}): {direction(vt[k])}")

    print("\n2. Smallest singular value c against the number of exposures m")
    for m in (12, 13, 14, 16, 23, 46, 92, 200, 800):
        s = np.linalg.svd(L(X0, m), compute_uv=False)
        print(f"   m = {m:4d}   c = {s[-1]:.4g}   (largest {s[0]:.3g})")

    print("\n3. All twelve face slopes multiplied by f, m = 200. Columns: f, s1, s11, s12, s13, s24")
    for f in (1.0, 0.5, 0.25, 0.125):
        x = X0.copy()
        x[3:15] *= f
        s = np.linalg.svd(L(x, 200), compute_uv=False)
        print(f"   {f:6.3f}  {s[0]:.4g}  {s[10]:.4g}  {s[11]:.4g}  {s[12]:.4g}  {s[23]:.4g}")

    print("\n4. Screen distance d (mm), other lengths fixed, m = 200. Columns: d, s1, c")
    for d in (20, 60, 125, 400, 1250, 4000):
        x = X0.copy()
        x[18] = d
        s = np.linalg.svd(L(x, 200), compute_uv=False)
        print(f"   {d:6d}  {s[0]:.4g}  {s[-1]:.4g}")

    print("\n5. Offset and incident slope multiplied by f (beam toward the axis), m = 200. Columns: f, s23, c")
    for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
        x = X0.copy()
        x[20:24] *= f
        s = np.linalg.svd(L(x, 200), compute_uv=False)
        print(f"   {f:7.4f}  {s[-2]:.4g}  {s[-1]:.4g}")

    print("\n6. Inequality (18): size of K and of the straight-line range")
    for m in (23, 200):
        l0 = L(X0, m)
        _, s, vt = np.linalg.svd(l0)
        c = s[-1]
        h = 1e-6
        e = np.zeros(24)
        e[0] = h
        K = np.linalg.norm(L(X0 + SCALE * e, m) - l0, 2) / h
        v = vt[-1]
        t = 1e-3
        g0 = record(X0, m) / np.sqrt(2 * m)
        second = (record(X0 + t * SCALE * v, m) + record(X0 - t * SCALE * v, m)) / np.sqrt(2 * m) - 2 * g0
        d2 = np.linalg.norm(second) / t ** 2
        print(f"   m = {m}: c = {c:.4g}, K >= {K:.4g} (along N1), needs eps < c^2/(4K) = {c * c / (4 * K):.3g} um;"
              f" along the weakest direction the second derivative is {d2:.4g} um per unit^2,"
              f" so the straight line fails near {2 * c / d2:.3g} units")

    print("\n7. First glass index shifted, the other 23 numbers refitted to the exact 200-position record")
    target = record(X0, 200)
    free = [i for i in range(24) if i != 15]
    print("   shift     RMS (um)   max (um)   entrance tilt 1 (deg)   exit tilt 1 (deg)   wedge 1 (deg)   physical")
    for sign in (1, -1):
        start = X0.copy()
        for shift in (0.02, 0.05, 0.10, 0.15, 0.20):
            trial = start.copy()
            trial[15] = X0[15] + sign * shift

            def resid(u, base=trial):
                y = base.copy()
                y[free] = base[free] + u * SCALE[free]
                return record(y, 200) - target

            sol = least_squares(resid, np.zeros(23), method="lm", xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=4000)
            x = trial.copy()
            x[free] = trial[free] + sol.x * SCALE[free]
            r = record(x, 200) - target
            tilt = lambda a, b: np.degrees(np.arctan(np.hypot(a, b)))
            print(f"   {sign * shift:+.2f}   {np.sqrt(np.mean(r ** 2)):9.4f}  {np.max(abs(r)):9.4f}"
                  f"   {tilt(x[3], x[4]):10.3f}   {tilt(x[9], x[10]):18.3f}   {tilt(x[9] - x[3], x[10] - x[4]):12.3f}"
                  f"      {model24.is_physical(x)}")
            start = x

    print("\n8. Rank of the 23-exposure Jacobian under special conditions (50 digits, columns scaled to unit length)")
    mp.mp.dps = 50
    step = mp.mpf(10) ** -30
    times = [mp.mpf(k) / 20 for k in range(23)]

    def rank(label, x):
        cols = []
        for j in range(24):
            y = [mp.mpf(float(v)) for v in x]
            y[j] = mp.mpc(y[j], step)
            col = []
            for t in times:
                p = spot_wedges(y, t, ops=MP, check=False)
                col.extend([mp.im(p[0]) / step, mp.im(p[1]) / step])
            n = mp.sqrt(sum(v * v for v in col))
            cols.append([v / n for v in col])
        s = sorted([abs(v) for v in mp.svd_r(mp.matrix(cols).T, compute_uv=False)], reverse=True)
        r = sum(1 for v in s if v / s[0] > mp.mpf(10) ** -30)
        print(f"   {label:52s} rank {r}   smallest over largest {mp.nstr(s[-1] / s[0], 3)}")

    rank("reference setup", X0)
    x = X0.copy(); x[20:24] = 0.0
    rank("beam along the axis through the first vertex", x)
    x = X0.copy(); x[0] = 0.0
    rank("first rotor at rest", x)
    x = X0.copy(); x[2] = 0.0
    rank("third rotor at rest", x)
    x = X0.copy(); x[0:3] = 5.0, 10.0, -5.0
    rank("rates 5, 10, -5 at 20 per second (period 4)", x)
    x = X0.copy(); x[1] = 2 * x[0]
    rank("N2 = 2 N1", x)
    x = X0.copy(); x[0:3] = 1.0, 2.0, 3.0
    rank("rates 1, 2, 3", x)
    x = X0.copy(); x[1] = -x[0]
    rank("N2 = -N1", x)
    x = X0.copy(); x[1] = x[0]
    rank("N1 = N2", x)
    x = X0.copy(); x[1] = x[0]; x[2] = x[0]
    rank("all three rates equal", x)


if __name__ == "__main__":
    main()
