"""A prism disappears when its rotation angle goes to imaginary infinity.

Claim A. Take any chain of general wedges. Continue the spot analytically in
the angle of one prism, theta_j = alpha - iT with T large, on the sheet where
both of its refraction roots satisfy E/P -> +1. Then the spot tends to the
spot of the same chain with that prism removed (replaced by air).

Claim B. On each of the other three sheets of that prism the spot diverges.

Reason in one line: with zeta = exp(i theta) -> infinity the face slope has
components s_+ = sigma zeta -> infinity and s_- = conj(sigma)/zeta -> 0 with
s_+ s_- fixed. The root with E ~ P gives the momentum change
q_+ -> q_+ + Delta/q_-, q_- and Z unchanged, with Delta = m_b^2 - m_a^2. It
does not involve the slope. The two faces of one prism have Delta = +nu and
-nu, so they cancel, and both planes degenerate to the same set x_- = 0.

This script checks the claims numerically for random general
wedges at 80 digits: each of the three prisms, both directions (zeta -> infinity and
zeta -> 0), and two prisms sent away together.
"""
import math
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wedges import draw_general, physical

mp.mp.dps = 80
H = (3, 3, 3)
L0 = 6


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def rot(v, th):
    c, s = mp.cos(th), mp.sin(th)
    return (c * v[0] - s * v[1], s * v[0] + c * v[1])


def spot_angles(W, theta, sheets):
    """Spot for given (possibly complex) rotor angles.

    sheets[k] for face k = 0..5 is 'p' (principal root, the physical one for
    real data), '+' (root with E/P near +1) or '-' (root with E/P near -1).
    """
    surf = []
    z = 0
    for j in range(3):
        surf.append((z, rot((W[3 + 2 * j], W[4 + 2 * j]), theta[j]), W[15 + j]))
        surf.append((z + H[j], rot((W[9 + 2 * j], W[10 + 2 * j]), theta[j]), 1))
        z = z + H[j] + (W[19] if j < 2 else W[18])
    s0 = (W[20], W[21])
    norm = mp.sqrt(1 + dot(s0, s0))
    q = (s0[0] / norm, s0[1] / norm)
    Z = 1 / norm
    x = (W[22], W[23])
    zz = -L0
    na = 1
    for k, (vertex, s, nb) in enumerate(surf):
        r = (q[0] / Z, q[1] / Z)
        tau = (vertex + dot(s, x) - zz) / (1 - dot(s, r))
        x = (x[0] + tau * r[0], x[1] + tau * r[1])
        zz = zz + tau
        if nb == na:
            continue                      # no index step: the plane does nothing
        P = Z - dot(s, q)
        D = 1 + dot(s, s)
        E = mp.sqrt(P * P + D * (nb * nb - na * na))
        if sheets[k] == "+" and mp.re(E / P) < 0:
            E = -E
        if sheets[k] == "-" and mp.re(E / P) > 0:
            E = -E
        mu = (nb * nb - na * na) / (P + E) if abs(P + E) > abs(P - E) else (E - P) / D
        q = (q[0] - mu * s[0], q[1] - mu * s[1])
        Z = Z + mu
        na = nb
    tau = z - zz
    return (x[0] + tau * q[0] / Z, x[1] + tau * q[1] / Z)


def removed(W, which):
    V = list(W)
    for j in which:
        V[15 + j] = 1          # index one: the prism is air
    return V


def size(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


def main():
    rng = random.Random(11)
    while True:
        W = draw_general(rng)
        if physical(W):
            break
    W = [mp.mpf(v) for v in W]
    real = [mp.mpf("0.7"), mp.mpf("-1.9"), mp.mpf("2.3")]
    print("Random general wedges. Real angles", [str(a) for a in real])
    print()
    print("Claim A: |spot - spot with the prism removed| on the sheet E/P -> +1")
    print("prism  direction        T=6          T=12         T=18         T=24")
    for j in range(3):
        for sign, name in ((-1, "zeta -> inf"), (+1, "zeta -> 0  ")):
            row = []
            for T in (6, 12, 18, 24):
                th = list(real)
                th[j] = real[j] + sign * 1j * T
                sheets = ["p"] * 6
                sheets[2 * j] = sheets[2 * j + 1] = "+"
                y = spot_angles(W, th, sheets)
                ref = spot_angles(removed(W, [j]), real, ["p"] * 6)
                row.append(mp.nstr(size(y, ref), 3))
            print(f"  {j + 1}    {name}   " + "   ".join(f"{r:>10s}" for r in row))
    print()
    print("Claim B: |spot| on the other sheets of the same prism, zeta -> inf")
    print("prism  sheets (in,out)   T=6          T=12         T=18         T=24")
    for j in range(3):
        for a, b in (("+", "-"), ("-", "+"), ("-", "-")):
            row = []
            for T in (6, 12, 18, 24):
                th = list(real)
                th[j] = real[j] - 1j * T
                sheets = ["p"] * 6
                sheets[2 * j], sheets[2 * j + 1] = a, b
                y = spot_angles(W, th, sheets)
                row.append(mp.nstr(max(abs(y[0]), abs(y[1])), 3))
            print(f"  {j + 1}      ({a},{b})        " + "   ".join(f"{r:>10s}" for r in row))
    print()
    print("Two prisms sent away together at different rates, all four roots on the + sheet:")
    for pair, rates in (((1, 2), (1, 2)), ((0, 2), (2, -1)), ((0, 1), (-1, -3))):
        row = []
        for T in (6, 12, 18):
            th = list(real)
            sheets = ["p"] * 6
            for j, c in zip(pair, rates):
                th[j] = real[j] - 1j * T * c
                sheets[2 * j] = sheets[2 * j + 1] = "+"
            y = spot_angles(W, th, sheets)
            ref = spot_angles(removed(W, pair), real, ["p"] * 6)
            row.append(mp.nstr(size(y, ref), 3))
        print(f"  prisms {pair[0] + 1},{pair[1] + 1} at rates {rates}: " + "   ".join(row))
    print()
    print("Rate of approach: (spot - limit) * zeta should tend to a constant vector (first Laurent coefficient).")
    j = 2
    for T in (10, 14, 18):
        th = list(real)
        th[j] = real[j] - 1j * T
        sheets = ["p"] * 6
        sheets[4] = sheets[5] = "+"
        y = spot_angles(W, th, sheets)
        ref = spot_angles(removed(W, [j]), real, ["p"] * 6)
        zeta = mp.exp(1j * th[j])
        print(f"  T = {T}: ", mp.nstr((y[0] - ref[0]) * zeta, 8), mp.nstr((y[1] - ref[1]) * zeta, 8))


if __name__ == "__main__":
    main()
