"""Exact expansion of the coupled three-wedge map in the wedge slopes and the launch.

Complex notation. u_j = r_j exp(i phi_j) is the slope vector of wedge j, v_j its conjugate,
q the launch transverse momentum (unit direction, transverse part), w its conjugate.
The screen position is expanded in (u, v, q, w) jointly, with exact rational coefficients,
up to total degree ORDER. It is exactly affine in the geometry (c, cb, g, d), where

    c = b + q * ((6 + 2 g + d) / zeta0 + 9 / h0)

is the screen position of the undeviated ray (b = source offset), zeta0 = sqrt(1 - q w),
h0 = sqrt(n^2 - q w).  Index n = 1.51509, thickness 3, source distance 6, as in the stock model.

The grading variable s multiplies every one of u, v, q, w, so truncation in s is truncation in
total degree.
"""
from fractions import Fraction
import pickle
import sys
import time
from pathlib import Path

from sympy.polys.domains import QQ
from sympy.polys.rings import ring
from sympy.polys.ring_series import rs_mul, rs_nth_root, rs_series_inversion

HERE = Path(__file__).resolve().parent
N = QQ(151509, 100000)
N2 = N * N
THICK, SOURCE = QQ(3), QQ(6)
NAMES = ("s", "u1", "v1", "u2", "v2", "u3", "v3", "q", "w", "c", "cb", "g", "d")
RING, *GENS = ring(NAMES, QQ)
S, U1, V1, U2, V2, U3, V3, Q, W, C, CB, G, D = GENS
SWAP = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9}


def conj(p):
    out = {}
    for mon, coef in p.terms():
        new = list(mon)
        for a, b in SWAP.items():
            new[a] = mon[b]
        out[tuple(new)] = coef
    return RING.from_dict(out)


def expand(order):
    """Screen position z(s) as a ring element, exact through s**order."""
    prec = order + 1

    def mul(a, b):
        return rs_mul(a, b, S, prec)

    def inv(a):
        return rs_series_inversion(a, S, prec)

    def sqrt1(a):
        """Square root of a series whose constant term is 1."""
        return rs_nth_root(a, 2, S, prec)

    q, qb = S * Q, S * W
    one = RING.one
    qq = mul(q, qb)
    zeta0 = sqrt1(one - qq)
    h0 = N * sqrt1(one - qq * (1 / N2))
    reach = mul(2 * G + D, inv(zeta0)) + 9 * inv(h0)
    x = C - mul(q, reach)
    xb = conj(x)
    for j, (u, ub) in enumerate(((S * U1, S * V1), (S * U2, S * V2), (S * U3, S * V3))):
        qq = mul(q, qb)
        h = N * sqrt1(one - qq * (1 / N2))
        uq = (mul(ub, q) + mul(u, qb)) * QQ(1, 2)
        inc = h - uq
        disc = mul(inc, inc) - (one + mul(u, ub)) * (N2 - 1)
        kick = (N2 - 1) * inv(inc + sqrt1(disc))
        zout = h - kick
        ux = (mul(ub, x) + mul(u, xb)) * QQ(1, 2)
        glass = mul(THICK + ux, inv(inc))
        x = x + mul(glass, q)
        xb = conj(x)
        q, qb = q + mul(kick, u), qb + mul(kick, ub)
        ux = (mul(ub, x) + mul(u, xb)) * QQ(1, 2)
        air = mul((D if j == 2 else G) - ux, inv(zout))
        x = x + mul(air, q)
        xb = conj(x)
    return x


def terms(poly):
    """List of (degree, mode k in Z^3, exponents dict, Fraction coefficient)."""
    out = []
    for mon, coef in poly.terms():
        k = (mon[1] - mon[2], mon[3] - mon[4], mon[5] - mon[6])
        out.append((mon[0], k, mon[1:], Fraction(int(coef.numerator), int(coef.denominator))))
    return out


if __name__ == "__main__":
    order = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    start = time.perf_counter()
    z = expand(order)
    listed = terms(z)
    print("order", order, ":", len(listed), "terms,", round(time.perf_counter() - start, 1), "s")
    with open(HERE / f"series_order{order}.pkl", "wb") as fh:
        pickle.dump(listed, fh)
    for deg in range(0, min(order, 3) + 1):
        rows = [t for t in listed if t[0] == deg]
        print("degree", deg, ":", len(rows), "terms")
        if deg <= 1:
            for _, k, mon, coef in rows:
                label = "*".join(f"{n}^{e}" if e > 1 else n for n, e in zip(NAMES[1:], mon) if e)
                print("    mode", k, " ", float(coef), " ", label or "1")
