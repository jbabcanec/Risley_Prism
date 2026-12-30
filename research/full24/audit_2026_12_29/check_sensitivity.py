"""Singular values of the scaled record Jacobian at the Figure 8 scanner.

Scaling as in Eq. (16) of the manuscript: one unit is 1 Hz, 1 degree, 0.01 in
index or 1 mm, and the record is in micrometres divided by sqrt(2m). The
smallest singular value is the quantity c of Section 7.2.

Printed: the full spectrum for 17 and 200 exposures, the composition of the
weakest directions, and how the spectrum moves when the source offset, the
wedge angles or all lengths are rescaled. Orientation FFF unless stated.
"""
import cmath
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack import spot


class CX:
    sqrt = staticmethod(cmath.sqrt)
    sin = staticmethod(cmath.sin)
    cos = staticmethod(cmath.cos)
    tan = staticmethod(cmath.tan)
    pi = math.pi

    @staticmethod
    def re(x):
        return x.real


NAMES = ["N1", "N2", "N3", "a1", "a2", "a3", "ph1", "ph2", "ph3", "n1", "n2", "n3",
         "d", "g", "bx_tilt", "by_tilt", "bx", "by"]
DEG = math.pi / 180
SCALE = np.r_[np.ones(3), DEG * np.ones(6), 0.01 * np.ones(3), 1, 1, DEG, DEG, 1, 1]


def reference(A=10.0):
    return np.r_[1.3, -1.9, 0.7, np.deg2rad([12, 9, A, 10, -13, 6]),
                 1.475, 1.525, 1.5, 125, 8, np.deg2rad([1, -1.5]), 2, -3]


def jac(par, m, orient="FFF", h=(3, 3, 3), L0=6, s=20.0, unit=SCALE):
    times = [k / s for k in range(m)]
    step = 1e-20
    cols = []
    for j in range(18):
        y = [complex(v) for v in par]
        y[j] += 1j * step * unit[j]
        col = []
        for t in times:
            p = spot(y, t, orient, h, L0, ops=CX, check=False)
            col.extend([p[0].imag / step, p[1].imag / step])
        cols.append(col)
    J = np.array(cols).T * 1000 / math.sqrt(2 * m)
    return J


def spectrum(par, m, **kw):
    J = jac(par, m, **kw)
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    return S, Vt


def show(v):
    order = np.argsort(-np.abs(v))[:5]
    return ", ".join(f"{NAMES[i]} {v[i]:+.3f}" for i in order)


def main():
    import itertools
    np.set_printoptions(linewidth=200, precision=4, suppress=False)
    par = reference()
    for m in (17, 200):
        S, Vt = spectrum(par, m)
        print(f"m = {m}: singular values (um per unit)")
        print("   ", " ".join(f"{x:.3g}" for x in S))
        print("    c =", S[-1], " 1/c =", 1 / S[-1], "units per um")
        for k in (17, 16, 15):
            print(f"    direction {k + 1}: {show(Vt[k])}")

    print()
    print("Scaling of the spectrum, m = 200. Columns: factor, s1, s11, s12, s18")
    base = reference()
    for label, idx in (("source offset b", (16, 17)), ("wedge angles", (3, 4, 5)),
                       ("launch tilt", (14, 15))):
        print(label)
        for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
            p = base.copy()
            for i in idx:
                p[i] = base[i] * f
            S, _ = spectrum(p, 200)
            print(f"   {f:7.4f}  {S[0]:.4g}  {S[10]:.4g}  {S[11]:.4g}  {S[17]:.4g}")
    print("source offset and launch tilt together (beam toward the axis)")
    for f in (1.0, 0.5, 0.25, 0.125, 0.0625):
        p = base.copy()
        for i in (14, 15, 16, 17):
            p[i] = base[i] * f
        S, _ = spectrum(p, 200)
        print(f"   {f:7.4f}  {S[0]:.4g}  {S[10]:.4g}  {S[11]:.4g}  {S[17]:.4g}")

    print("screen distance d (mm), other lengths fixed")
    for d in (20, 60, 125, 400, 1250, 4000, 12500):
        p = base.copy()
        p[12] = d
        S, _ = spectrum(p, 200)
        print(f"   {d:7d}  {S[0]:.4g}  {S[10]:.4g}  {S[11]:.4g}  {S[17]:.4g}")

    print("number of exposures m at 20 samples/s")
    for m in (9, 10, 12, 17, 34, 68, 200, 800):
        S, _ = spectrum(base, m)
        print(f"   {m:5d}  {S[0]:.4g}  {S[10]:.4g}  {S[11]:.4g}  {S[17]:.4g}")

    print("dilation of every length by k with the record still in um and length units mm")
    for k in (1, 3, 10):
        p = base.copy()
        for i in (12, 13, 16, 17):
            p[i] = base[i] * k
        S, _ = spectrum(p, 200, h=(3 * k,) * 3, L0=6 * k)
        print(f"   {k:5d}  {S[0]:.4g}  {S[10]:.4g}  {S[11]:.4g}  {S[17]:.4g}")

    print("the eight orientations, m = 200, same parameter values")
    for o in ("".join(q) for q in itertools.product("FT", repeat=3)):
        S, _ = spectrum(base, 200, orient=o)
        print(f"   {o}  s1 {S[0]:.4g}  s11 {S[10]:.4g}  s12 {S[11]:.4g}  s18 {S[17]:.4g}")


if __name__ == "__main__":
    main()
