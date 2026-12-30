"""Rank of the 17-exposure record map and of its time-weighted extension.

For each of the eight prism orientations and several random scanners, form the
34 x 18 Jacobian J of the record and the 34 x 36 matrix [J, TJ], where T
multiplies each coordinate pair by its tick number. The manuscript uses

    rank J = 18,   rank [J, TJ] = 33,   J_omega = T J_phi

for the FFF order (Appendix A.2). Derivatives are complex-step at 60 digits.
Columns are normalized before the singular value decomposition, so the printed
ratios are scale free. These are numerical rank checks at sample points.
They are evidence for the generic rank, and they are not exact certificates.
"""
import itertools
import math
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stack import spot, MP, FL, Unphysical

mp.mp.dps = 60
STEP = mp.mpf(10) ** -30
ORIENTS = ["".join(p) for p in itertools.product("FT", repeat=3)]
M = 17


def draw(rng, far):
    return ([rng.uniform(-3.4, 3.4) for _ in range(3)]
            + [math.radians(rng.uniform(3, 17)) for _ in range(3)]
            + [rng.uniform(0.2, 6.0) for _ in range(3)]
            + [rng.uniform(1.35, 1.75) for _ in range(3)]
            + [rng.uniform(20, 200) * (50 if far else 1), rng.uniform(0.5, 15)]
            + [math.radians(rng.uniform(-4, 4)) for _ in range(2)]
            + [rng.uniform(-3, 3) for _ in range(2)])


def physical(par, times, orient):
    try:
        for t in times:
            spot(par, t, orient)
        return True
    except Unphysical:
        return False


def jacobian(par, times, orient):
    x = [mp.mpf(v) for v in par]
    cols = []
    for j in range(18):
        y = list(x)
        y[j] = mp.mpc(x[j], STEP)
        col = []
        for t in times:
            p = spot(y, mp.mpf(t), orient, ops=MP, check=False)
            col.extend([mp.im(p[0]) / STEP, mp.im(p[1]) / STEP])
        cols.append(col)
    return mp.matrix(cols).T          # 34 x 18


def normalized(A):
    B = A.copy()
    for j in range(A.cols):
        s = mp.sqrt(sum(A[i, j] ** 2 for i in range(A.rows)))
        for i in range(A.rows):
            B[i, j] = A[i, j] / s
    return B


def svals(A):
    return sorted([abs(s) for s in mp.svd_r(A, compute_uv=False)], reverse=True)


def main():
    rng = random.Random(20261229)
    times = [mp.mpf(k) / 20 for k in range(M)]
    ftimes = [k / 20 for k in range(M)]
    print("orient  far   s18/s1 of J     s33/s1 of [J,TJ]   s34/s1 of [J,TJ]   max|J_w - T J_phi|")
    worst18, worst33, worst34 = 1.0, 1.0, 0.0
    for orient in ORIENTS:
        for far in (False, True):
            for _ in range(2):
                while True:
                    par = draw(rng, far)
                    if physical(par, ftimes, orient):
                        break
                J = jacobian(par, times, orient)
                # identity J_omega = T J_phi with omega = 2 pi N / s, s = 20
                ident = mp.mpf(0)
                for j in range(3):
                    for k in range(M):
                        for c in range(2):
                            lhs = J[2 * k + c, j] * 20 / (2 * mp.pi)
                            rhs = k * J[2 * k + c, 6 + j]
                            ident = max(ident, abs(lhs - rhs))
                TJ = J.copy()
                for i in range(34):
                    for j in range(18):
                        TJ[i, j] = (i // 2) * J[i, j]
                big = mp.matrix(34, 36)
                for i in range(34):
                    for j in range(18):
                        big[i, j] = J[i, j]
                        big[i, 18 + j] = TJ[i, j]
                s = svals(normalized(J))
                # drop the three duplicated columns T J_phi before normalizing
                keep = [j for j in range(36) if j not in (24, 25, 26)]
                red = mp.matrix(34, 33)
                for i in range(34):
                    for jj, j in enumerate(keep):
                        red[i, jj] = big[i, j]
                sb = svals(normalized(red))
                sfull = svals(normalized(big))
                r18 = s[17] / s[0]
                r33 = sb[32] / sb[0]
                r34 = sfull[33] / sfull[0]
                worst18 = min(worst18, r18)
                worst33 = min(worst33, r33)
                worst34 = max(worst34, r34)
                print(orient, "  ", "yes" if far else "no ", " ", mp.nstr(r18, 4), "      ",
                      mp.nstr(r33, 4), "        ", mp.nstr(r34, 4), "        ", mp.nstr(ident, 3))
    print("smallest s18/s1", mp.nstr(worst18, 4), " smallest s33/s1", mp.nstr(worst33, 4),
          " largest s34/s1", mp.nstr(worst34, 4))


if __name__ == "__main__":
    main()
