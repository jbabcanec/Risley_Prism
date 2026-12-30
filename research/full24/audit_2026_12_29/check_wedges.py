"""Three general two-faced wedges: is the record locally one-to-one?

A. The general trace reproduces the eight one-tilted-face arrangements.
B. Rank of the record Jacobian for random general wedges (24 unknowns), and of
   the time-weighted matrix [J, TJ], whose rank can be at most 2*24 - 3 = 45.
C. The same for wedges whose two tilts lie in one plane (21 unknowns, at most 39).
D. Rank of the 24-column Jacobian at catalogue wedges (one face square) and for
   a beam on the rotation axis.
Derivatives are complex-step at 50 digits, 30 exposures at 20 samples/s,
columns normalized. A ratio near 1e-50 is an exact rank loss. These are
numerical rank checks at sample points, not exact certificates.
"""
import itertools
import math
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack import spot, MP, Unphysical
from wedge import spot_wedges, from_word
from check_sensitivity import reference

mp.mp.dps = 50
STEP = mp.mpf(10) ** -25
M = 30
TIMES = [mp.mpf(k) / 20 for k in range(M)]
FT = [k / 20 for k in range(M)]


def physical(W):
    try:
        for t in FT:
            spot_wedges(W, t)
        return True
    except Unphysical:
        return False


def normalized(A):
    B = A.copy()
    for j in range(A.cols):
        s = mp.sqrt(sum(A[i, j] ** 2 for i in range(A.rows)))
        for i in range(A.rows):
            B[i, j] = A[i, j] / s
    return B


def svals(A):
    return sorted([abs(s) for s in mp.svd_r(A, compute_uv=False)], reverse=True)


def jacobian(fun, v0):
    """fun maps a parameter list to the 24-vector W. Returns the 2M x len(v0) Jacobian."""
    v = [mp.mpf(x) for x in v0]
    cols = []
    for j in range(len(v)):
        y = list(v)
        y[j] = mp.mpc(v[j], STEP)
        W = fun(y)
        col = []
        for t in TIMES:
            p = spot_wedges(W, t, ops=MP, check=False)
            col.extend([mp.im(p[0]) / STEP, mp.im(p[1]) / STEP])
        cols.append(col)
    return mp.matrix(cols).T


def ranks(J, label):
    n = J.cols
    s = svals(normalized(J))
    big = mp.matrix(J.rows, 2 * n)
    for i in range(J.rows):
        for j in range(n):
            big[i, j] = J[i, j]
            big[i, n + j] = (i // 2) * J[i, j]
    sb = svals(normalized(big))
    tol = mp.mpf(10) ** -35
    r1 = sum(1 for x in s if x / s[0] > tol)
    r2 = sum(1 for x in sb if x / sb[0] > tol)
    print(f"{label:44s} rank J {r1}/{n} (last ratio {mp.nstr(s[-1] / s[0], 3)})   "
          f"rank [J,TJ] {r2} of at most {2 * n - 3} (ratio at that index {mp.nstr(sb[2 * n - 4] / sb[0], 3)},"
          f" next {mp.nstr(sb[2 * n - 3] / sb[0], 3)})")
    return r1, r2


def draw_general(rng):
    W = [0.0] * 24
    for j in range(3):
        W[j] = rng.uniform(-3.4, 3.4)
        wedge = math.tan(math.radians(rng.uniform(4, 14)))
        a = rng.uniform(0, 2 * math.pi)
        tilt = math.tan(math.radians(rng.uniform(0.5, 6)))
        c = rng.uniform(0, 2 * math.pi)
        wx, wy = wedge * math.cos(a), wedge * math.sin(a)
        cx, cy = tilt * math.cos(c), tilt * math.sin(c)
        W[3 + 2 * j], W[4 + 2 * j] = cx - wx / 2, cy - wy / 2
        W[9 + 2 * j], W[10 + 2 * j] = cx + wx / 2, cy + wy / 2
        W[15 + j] = rng.uniform(1.35, 1.75)
    W[18], W[19] = rng.uniform(20, 200), rng.uniform(0.5, 15)
    W[20], W[21] = [math.tan(math.radians(rng.uniform(-3, 3))) for _ in range(2)]
    W[22], W[23] = rng.uniform(-3, 3), rng.uniform(-3, 3)
    return W


def main():
    rng = random.Random(20261229)

    # A. agreement with the one-tilted-face trace
    worst = 0.0
    for orient in ("".join(p) for p in itertools.product("FT", repeat=3)):
        par = list(reference())
        W = from_word(par, orient)
        for t in FT[:17]:
            a = spot(par, t, orient)
            b = spot_wedges(W, t)
            worst = max(worst, abs(a[0] - b[0]), abs(a[1] - b[1]))
    print("A. general trace against the eight one-tilted-face arrangements, largest difference (mm)", worst)
    assert worst < 1e-10

    print("B. general wedges, 24 unknowns")
    for k in range(4):
        while True:
            W = draw_general(rng)
            if physical(W):
                break
        ranks(jacobian(lambda v: v, W), f"   random general wedges #{k + 1}")

    print("C. wedges with both tilts in one plane, 21 unknowns (slopes a_in, a_out and one azimuth per prism)")

    def planar(v):
        W = [0] * 24
        W[0:3] = v[0:3]
        for j in range(3):
            a_in, a_out, phi = v[3 + 3 * j], v[4 + 3 * j], v[5 + 3 * j]
            c, s = mp.cos(phi), mp.sin(phi)
            W[3 + 2 * j], W[4 + 2 * j] = a_in * c, a_in * s
            W[9 + 2 * j], W[10 + 2 * j] = a_out * c, a_out * s
        W[15:24] = v[12:21]
        return W

    for k in range(3):
        while True:
            v = [rng.uniform(-3.4, 3.4) for _ in range(3)]
            for j in range(3):
                wedge = math.tan(math.radians(rng.uniform(4, 14)))
                tilt = math.tan(math.radians(rng.uniform(-6, 6)))
                v += [tilt - wedge / 2, tilt + wedge / 2, rng.uniform(0, 2 * math.pi)]
            v += [rng.uniform(1.35, 1.75) for _ in range(3)]
            v += [rng.uniform(20, 200), rng.uniform(0.5, 15)]
            v += [math.tan(math.radians(rng.uniform(-3, 3))) for _ in range(2)]
            v += [rng.uniform(-3, 3), rng.uniform(-3, 3)]
            if physical([float(x) for x in planar([mp.mpf(x) for x in v])]):
                break
        ranks(jacobian(planar, v), f"   random planar wedges #{k + 1}")

    print("D. catalogue wedges and special beams inside the 24-unknown family")
    par = list(reference())
    for orient in ("FFF", "TFF", "TFT", "TTT"):
        ranks(jacobian(lambda v: v, from_word(par, orient)), f"   Figure 8 values, arrangement {orient}")
    axis = list(par)
    axis[14] = axis[15] = axis[16] = axis[17] = 0.0
    for orient in ("FFF", "TFF"):
        ranks(jacobian(lambda v: v, from_word(axis, orient)), f"   beam on the axis, arrangement {orient}")
    W = draw_general(random.Random(7))
    W[20] = W[21] = W[22] = W[23] = 0.0
    if physical(W):
        ranks(jacobian(lambda v: v, W), "   beam on the axis, general wedges")


if __name__ == "__main__":
    main()
