"""The spot of m rotating wedges near one instant, with its derivatives in all unknowns.

Around the time t0 the spot is P(t0 + u) = c_0 + c_1 u + c_2 u^2 + ...  path() returns the first
K coefficients for a chain of m = 2 or 3 prisms, each with two tilted faces, and their derivatives
in the 6m + 6 numbers of the setup:

    m    angular rates of the rotors, radians per unit of time
    2m   entrance slopes at time 0:  a1x a1y a2x a2y ...
    2m   exit slopes at time 0
    m    glass indices
    1    distance from the last exit vertex to the screen
    1    air gap between neighboring prisms
    2    slopes of the incident ray
    2    offset of the incident ray on the plane L0 = 2 before the first vertex

Lengths are in prism thicknesses. For m = 3 this is the order of model24.py and of the proof notes.

A series is an array with one row for each power of u: the value in column 0, then the derivatives.
The entries may be floats, gmpy2 numbers or mpmath intervals. The functions that are not plain
arithmetic (square root, cosine, sine) and the test for a positive number are passed in as `num`.
"""
from collections import namedtuple

import numpy as np

H, L0 = 1, 2
Numbers = namedtuple("Numbers", "kind sqrt cos sin positive")


def unknowns(m):
    return 6 * m + 6


def dual(a, b):
    """Product of two numbers that carry derivatives."""
    out = b * a[0]                                        # arrays stand on the left: mpmath needs that
    out[1:] = out[1:] + a[1:] * b[0]
    return out


def mul(a, b):
    K = len(a)
    out = np.zeros(a.shape, dtype=a.dtype)
    for i in range(K):
        out[i:] = out[i:] + b[:K - i] * a[i, 0]
        out[i:, 1:] = out[i:, 1:] + np.outer(b[:K - i, 0], a[i, 1:])
    return out


def _row(value, derivatives, kind):
    return np.concatenate((np.array([value], dtype=kind), derivatives))


def div(a, b):
    q = np.zeros(a.shape, dtype=a.dtype)
    for k in range(len(a)):
        r = a[k].copy()
        for i in range(1, k + 1):
            r = r - dual(b[i], q[k - i])
        v = r[0] / b[0, 0]
        q[k] = _row(v, (r[1:] - b[0, 1:] * v) / b[0, 0], a.dtype)
    return q


def root(a, sqrt):
    s = np.zeros(a.shape, dtype=a.dtype)
    v = sqrt(a[0, 0])
    s[0] = _row(v, a[0, 1:] / (2 * v), a.dtype)
    for k in range(1, len(a)):
        r = a[k].copy()
        for i in range(1, k):
            r = r - dual(s[i], s[k - i])
        w = r[0] / (2 * v)
        s[k] = _row(w, (r[1:] - s[0, 1:] * (2 * w)) / (2 * v), a.dtype)
    return s


def turning(rate, i, t0, K, NP, num):
    """cos and sin of rate * (t0 + u) as series in u, with the derivative in the rate, unknown i.
    For t0 = 0 the coefficients are exact fractions of powers of the rate."""
    c, s = np.zeros((K, 1 + NP), dtype=num.kind), np.zeros((K, 1 + NP), dtype=num.kind)
    if t0 == 0:
        power, previous, factorial = 1, 0, 1
        for k in range(K):
            if k:
                previous, power, factorial = power, power * rate, factorial * k
            sign, target = (1, 1, -1, -1)[k % 4], (c, s)[k % 2]
            target[k, 0] = sign * power / factorial
            if k:
                target[k, 1 + i] = sign * k * previous / factorial
        return c, s
    if K != 1:
        raise ValueError("away from time 0 only the value of the spot is needed")
    c[0, 0], s[0, 0] = num.cos(rate * t0), num.sin(rate * t0)
    c[0, 1 + i], s[0, 1 + i] = -t0 * s[0, 0], t0 * c[0, 0]
    return c, s


def path(x, m, K, num, t0=0):
    NP = unknowns(m)

    def constant(value):
        a = np.zeros((K, 1 + NP), dtype=num.kind)
        a[0, 0] = value
        return a

    v = []
    for i in range(NP):
        a = constant(x[i])
        a[0, 1 + i] = 1
        v.append(a)
    one = constant(1)
    entrance, leave, index = m, 3 * m, 5 * m
    screen, gap, incident, offset = 6 * m, 6 * m + 1, 6 * m + 2, 6 * m + 4
    faces, z = [], constant(0)
    for j in range(m):
        c, s = turning(x[j], j, t0, K, NP, num)
        for first, after, vertex in ((entrance + 2 * j, v[index + j], z), (leave + 2 * j, one, z + H * one)):
            sx, sy = v[first], v[first + 1]
            slope = (mul(c, sx) - mul(s, sy), mul(s, sx) + mul(c, sy))
            faces.append((vertex, slope, after, one + mul(sx, sx) + mul(sy, sy)))
        z = z + H * one + (v[gap] if j < m - 1 else v[screen])
    slopes = v[incident], v[incident + 1]
    Z = div(one, root(one + mul(slopes[0], slopes[0]) + mul(slopes[1], slopes[1]), num.sqrt))
    q = tuple(mul(w, Z) for w in slopes)
    at, before = constant(-L0), one
    pos = (v[offset], v[offset + 1])
    for number, (vertex, slope, after, D) in enumerate(faces):
        r = div(q[0], Z), div(q[1], Z)
        den = one - mul(slope[0], r[0]) - mul(slope[1], r[1])
        num.positive(den[0, 0], "incidence denominator")
        tau = div(vertex + mul(slope[0], pos[0]) + mul(slope[1], pos[1]) - at, den)
        if number:
            num.positive(tau[0, 0], "axial travel")
        pos = tuple(p + mul(tau, w) for p, w in zip(pos, r))
        at = at + tau
        P = Z - mul(slope[0], q[0]) - mul(slope[1], q[1])
        num.positive(P[0, 0], "P")
        step = mul(after, after) - mul(before, before)
        radicand = mul(P, P) + mul(D, step)
        num.positive(radicand[0, 0], "radicand")
        mu = div(step, P + root(radicand, num.sqrt))
        q = tuple(w - mul(mu, s) for w, s in zip(q, slope))
        Z = Z + mu
        num.positive(Z[0, 0], "axial momentum")
        before = after
    tau = z - at
    num.positive(tau[0, 0], "flight to the screen")
    return tuple(p + mul(tau, div(w, Z)) for p, w in zip(pos, q))


def table(x, m, num, exposures=False):
    """3m + 3 pairs of numbers and the square matrix of their derivatives: the Taylor coefficients at
    time 0, the k-th multiplied by k!, or the positions at the exposures t = 0, 1, ..., 3m + 2."""
    K = 3 * m + 3
    values, rows, factorial = [], [], 1
    if not exposures:
        spot = path(x, m, K, num)
    for k in range(K):
        if exposures:
            spot, row = path(x, m, 1, num, t0=k), 0
        else:
            factorial, row = factorial * k if k else 1, k
        for series in spot:
            values.append(factorial * series[row, 0])
            rows.append([factorial * e for e in series[row, 1:]])
    return values, rows
