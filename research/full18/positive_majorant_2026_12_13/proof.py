"""Replay the prior-wide inequalities in README.md. No observations are used.

Only fractions and integer arithmetic enter the tests. A root is bounded by
two adjacent multiples of 10**-24, using the integer square root. Each contour
evaluation propagates a single endpoint monotonically, as proved in the note.
"""

from fractions import Fraction as F
from itertools import product
from math import isqrt


def require(condition):
    if not condition:
        raise ArithmeticError("certificate inequality failed")


def root(value, upper=False):
    require(value > 0)
    unit = 10**24
    digit = isqrt(value.numerator * unit**2 // value.denominator)
    return F(digit + int(upper), unit)


U, N, Q0, B = F(13, 40), F(31, 20), F(1, 20), F(177, 25)
R = F(7, 4)


def contour(weights, upper=True):
    """One-sided enclosure of M(weights) with three positive rational weights."""
    def denominator_root(x):
        return root(x, upper=not upper)

    p = r = Q0
    x = y = B + 6 * Q0 / denominator_root(1 - Q0**2)
    for w, length in zip(weights, (15, 15, 200)):
        u, v = U * w, U / w
        s, c = p * r, (v * p + u * r) / 2
        h = denominator_root(N**2 - s)
        inc = h - c
        disc = inc**2 - (1 + U**2) * (N**2 - 1)
        require(inc > 0 and disc > F(9, 100000))
        k = (N**2 - 1) / (inc + denominator_root(disc))
        pp, rr = p + k * u, r + k * v
        require(pp * rr < F(868, 1000))
        z = denominator_root(1 - pp * rr)
        a = denominator_root(1 - s)
        require(c < a and k < h)
        px, py = x + 3 * p / a, y + 3 * r / a
        t = (v * px + u * py) / 2 * k / (z * (1 - c / a))
        x = px + length * pp / z + t * (u + p / a)
        y = py + length * rr / z + t * (v + r / a)
        p, r = pp, rr
    return x


def check_modes():
    # The 18-degree tangent squared is 1 - 2/sqrt(5).
    require(5 * (1 - U**2)**2 < 4)
    angle = F(22, 7 * 90)
    require(2 * (angle / (1 - angle**2 / 2))**2 < Q0**2)
    require(50 < B**2)
    mass = contour((F(1),) * 3, upper=False)
    require(223 < mass <= contour((F(1),) * 3))
    corners = sum(contour(w) for w in product((R, 1 / R), repeat=3))
    axial = contour((F(6),) * 3) + contour((F(1, 6),) * 3)
    require(corners < 3350 and axial < 2220)
    print("M(1) > 223, eight contours < 3350, two axial contours < 2220")

    def tail(k, h):
        return F(1566) / (R**(k + 1) - 8) + F(1774, 6**(h + 1) - 2)

    for k, h, nanometres in ((23, 7, 3358), (26, 9, 459), (29, 10, 85)):
        require(tail(k, h) * 10**6 < nanometres)
        print(f"truncation at ({k}, {h}) < {nanometres} nm")
    modes = set()
    for a, b, c in product(range(-26, 27), repeat=3):
        if abs(a) + abs(b) + abs(c) > 26 or abs(a + b + c) > 9:
            continue
        key = ((14 * a - 13 * b) % 547, (a + b + c) % 19)
        require(key not in modes)
        modes.add(key)
    require(len(modes) == 9853)
    print("9853 distinct frequency residues on the 547 x 19 grid")


Q = (Q0, F(".238"), F(".445"), F(".6935"))
Z = (F(".998"), F(".971"), F(".895"), F(".720"))
K = (F("1.051"), F("1.157"), F("1.390"))
LOW = F(".951")
DELTA = (F("2.5"), F("4.5"), F("8.7"))


def check_fan():
    require(LOW**2 * (1 + U**2) < 1)
    for q, z in zip(Q, Z):
        require(q**2 + z**2 < 1)
    entry = B + 6 * Q0 / Z[0]
    for j, (q, k, delta) in enumerate(zip(Q, K, DELTA)):
        for n in (F(1), N):
            h = root(n**2 - q**2)
            require(2 * k * (h - U * q) > n + 1 + (1 + U**2) * k**2 * (n - 1))
        require(q + k * U * (N - 1) < Q[j + 1])
        require(delta * (1 - U * q / Z[j]) > U * (entry + 3 * q / Z[j]))
        entry += 18 * Q[j + 1] / Z[j + 1]
    print("kick ratios, axial cosines and exit heights certified")

    for minimum, radii, norm in ((20, (367, 445, 611), 841), (50, (287, 343, 446), 632)):
        require(sum(r**2 for r in radii) < norm**2)
        for d, g in product((F(minimum), F(200)), (F(".5"), *DELTA[:2], F(15))):
            last = d - DELTA[2]
            block = last + (3 + DELTA[2]) / N
            lo = (block + (3 + g) / N + max(0, g - DELTA[0]),
                  block + max(0, g - DELTA[1]), last)
            for i, r in enumerate(radii):
                hi = (d + 3) / Z[3] + sum((g + 3) / Z[j + 1] for j in range(i, 2))
                a, b = LOW * lo[i], K[i] * hi
                require(0 < a < b)
                require(1000 * (b - a) < r * (b + a))
                require((a + b) / 2 > d + (2 - i) * (3 + g))
        print(f"d >= {minimum}: relative radii < {radii} / 1000, norm < {norm} / 1000")


if __name__ == "__main__":
    check_modes()
    check_fan()
