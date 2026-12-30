"""Checks behind third_order.md, the third-order expansion of the spot.

1. One face: the formula for the change of momentum against the series of the exact law of refraction.
2. One prism: change of direction and sideways shift, as identities between polynomials.
3. The lines of the reference scan from the short formula against the exact ray trace, and how the
   difference shrinks when all slopes are made smaller.
4. The closed form of the lines at 2 N_i - N_j and the test for the order of two prisms, also for
   wedges with one square face.

    python -B third_order.py        writes third_order.log through the shell
"""
import numpy as np
import sympy as sp

import trace
from lines import EPS, torus_lines
from trace import L0, REFERENCE


def one_face():
    """Vectors as pairs. Slopes and transverse momentum carry the bookkeeping factor e."""
    e = sp.symbols("e")
    ma, mb = sp.symbols("m_a m_b", positive=True)
    s = sp.Matrix(sp.symbols("s_x s_y", real=True))
    k = sp.Matrix(sp.symbols("k_x k_y", real=True))
    kz = sp.sqrt(ma ** 2 - e ** 2 * k.dot(k))
    P, D = kz - e ** 2 * s.dot(k), 1 + e ** 2 * s.dot(s)
    mu = (mb ** 2 - ma ** 2) / (P + sp.sqrt(P ** 2 + D * (mb ** 2 - ma ** 2)))
    series = sp.series(mu, e, 0, 3).removeO()
    claim = (mb - ma) * (1 + e ** 2 * (k.dot(k) / (2 * ma * mb) + s.dot(k) / mb - s.dot(s) * (mb - ma) / (2 * mb)))
    print("1. one face, exact series minus formula:", sp.simplify(sp.expand(series - claim)))


def one_prism():
    """Vectors as complex numbers, conjugates as separate symbols."""
    a, ac, b, bc, S, Sc, X, Xc, n = sp.symbols("a ac b bc S Sc X Xc n")

    def dot(u, v):
        return (u[0] * v[1] + u[1] * v[0]) / 2

    def kick(s, k, ma, mb):
        """Third-order part of -mu s."""
        return -(mb - ma) * s[0] * (dot(k, k) / (2 * ma * mb) + dot(s, k) / mb - dot(s, s) * (mb - ma) / (2 * mb))

    A, B, K, R = (a, ac), (b, bc), (S, Sc), (X, Xc)
    inside = (S - (n - 1) * a, Sc - (n - 1) * ac)
    delta, deltac = (n - 1) * (b - a), (n - 1) * (bc - ac)
    kappa = b + a / n
    sigma = (n - 1) * (b * bc - a * ac / n - (n - 1) * ac * b / n)
    sigmac = (n - 1) * (b * bc - a * ac / n - (n - 1) * a * bc / n)
    change = kick(A, K, 1, n) + kick(B, inside, n, 1)
    own = change.subs({S: 0, Sc: 0})
    first = change - own - (delta * S * Sc / (2 * n) + delta * kappa * Sc / 2 + sigma * S / 2)
    # the ray crosses the faces at the heights a.X and b.X above the vertex planes
    ha, hb = dot(A, R), dot(B, R)
    glass, after = inside[0] / n, S + delta
    shift = ha * (S - glass) - hb * (after - glass)
    second = shift - (-dot((delta, deltac), R) * S / n - delta * kappa * Xc / 2 - sigmac * X / 2)
    print("2. one prism, direction minus formula:", sp.simplify(sp.expand(first)), "  shift minus formula:", sp.simplify(sp.expand(second)))


class Lines(dict):
    """A sum of lines: exponents of the rotors -> complex amplitude."""

    def __add__(self, other):
        out = Lines(self)
        for k, v in other.items():
            out[k] = out.get(k, 0) + v
        return out

    def __mul__(self, other):
        if not isinstance(other, Lines):
            return Lines({k: v * other for k, v in self.items()})
        out = Lines()
        for k, v in self.items():
            for l, w in other.items():
                key = tuple(p + q for p, q in zip(k, l))
                out[key] = out.get(key, 0) + v * w
        return out

    __rmul__ = __mul__

    def bar(self):
        return Lines({tuple(-p for p in k): np.conj(v) for k, v in self.items()})


def dot(u, v):
    return 0.5 * (u * v.bar() + u.bar() * v)


def numbers(x, m=3):
    a = x[m:3 * m:2] + 1j * x[m + 1:3 * m:2]
    b = x[3 * m:5 * m:2] + 1j * x[3 * m + 1:5 * m:2]
    n, d, g = x[5 * m:6 * m], x[6 * m], x[6 * m + 1]
    s0, p0 = complex(*x[6 * m + 2:6 * m + 4]), complex(*x[6 * m + 4:6 * m + 6])
    D = np.array([d + sum(g + 1 / n[i] for i in range(j + 1, m)) for j in range(m)])
    return a, b, n, d, g, s0, p0, (n - 1) * (b - a), b + a / n, D


def formula(x, m=3):
    """Eqs. (6) and (7): center and circles to first order, and the third-order part."""
    a, b, n, d, g, s0, p0, delta, kappa, D = numbers(x, m)
    zero = (0,) * m
    unit = [tuple(int(i == j) for i in range(m)) for j in range(m)]
    straight = L0 + d + (m - 1) * g + sum(1 / n)
    first = Lines({zero: p0 + straight * s0})
    for j in range(m):
        first = first + Lines({unit[j]: delta[j] * D[j] - (n[j] - 1) / n[j] * a[j]})
    S, X, third = Lines({zero: s0}), Lines({zero: p0 + L0 * s0}), Lines()
    for j in range(m):
        dj, kj = Lines({unit[j]: delta[j]}), Lines({unit[j]: kappa[j]})
        third = third + D[j] * (dj * dot(S, S) * (1 / (2 * n[j])) + 0.5 * dj * kj * S.bar())
        third = third + -1 * (dot(dj, X) * S * (1 / n[j]) + 0.5 * dj * kj * X.bar())
        X = X + S * (1 / n[j])
        S = S + dj
        length = g if j < m - 1 else d
        third = third + 0.5 * length * dot(S, S) * S
        X = X + S * length
    return first, third


def scaled(x, f):
    y = x.copy()
    y[3:15] *= f
    y[20:22] *= f
    return y


def scan():
    print("3. lines of the reference scan above the error level %.5f" % (EPS * 2 ** 0.5))
    main = {(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)}
    exact = torus_lines(REFERENCE)
    first, third = formula(REFERENCE)
    print("   center and circles, relative difference of the first-order formula: " + ", ".join("%.4f" % (abs(exact[k] - first[k]) / abs(exact[k])) for k in sorted(main)))
    print("   line          exact       formula     relative difference of size, of the complex amplitude")
    worst = []
    for k in sorted((k for k in exact if k not in main and abs(exact[k]) > EPS * 2 ** 0.5), key=lambda k: -abs(exact[k])):
        v, w = exact[k], third.get(k, 0)
        worst.append((abs(abs(v) - abs(w)) / abs(v), abs(v - w) / abs(v)))
        print("   %-12s %9.6f  %9.6f    %6.3f  %6.3f" % (k, abs(v), abs(w), *worst[-1]))
    w = np.array(worst)
    print("   sizes differ by %.3f to %.3f, complex amplitudes by %.3f to %.3f, medians %.3f and %.3f" % (w[:, 0].min(), w[:, 0].max(), w[:, 1].min(), w[:, 1].max(), *np.median(w, axis=0)))
    print("   the same with all slopes multiplied by f: largest and median relative difference of these lines")
    keys = [k for k in exact if k not in main and abs(exact[k]) > EPS * 2 ** 0.5]
    for f in (1.0, 0.5, 0.25, 0.125):
        y = scaled(REFERENCE, f)
        e, (_, t) = torus_lines(y), formula(y)
        r = np.array([abs(e[k] - t.get(k, 0)) / abs(e[k]) for k in keys])
        print("   f = %.3f   largest %.4f   median %.4f" % (f, r.max(), np.median(r)))


def order_test(x, name):
    a, b, n, d, g, s0, p0, delta, kappa, D = numbers(x)
    A = delta * D - (n - 1) / n * a
    exact = torus_lines(x)
    print("   " + name)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        ell = (j - i) * g + sum(1 / n[l] for l in range(i + 1, j))
        for first, second in ((i, j), (j, i)):
            k = [0, 0, 0]
            k[first], k[second] = 2, -1
            if first == i:
                closed = 0.5 * delta[i] ** 2 * np.conj(delta[j]) * (D[j] - ell / n[j])
            else:
                closed = 0.5 * delta[j] * np.conj(delta[i]) * (delta[j] * D[j] + kappa[j] * (D[j] - ell))
            r = exact[tuple(k)] / (exact[tuple(int(q == first) for q in range(3))] ** 2 * np.conj(exact[tuple(int(q == second) for q in range(3))]))
            c = closed / (A[first] ** 2 * np.conj(A[second]))
            print("      2 N%d - N%d %s   exact lines: %7.4f at %7.1f deg     closed form: %7.4f at %7.1f deg     in units of 1/(2 D_1^2): %6.2f"
                  % (first + 1, second + 1, "(first is earlier)" if first == i else "(first is later)  ", 1000 * abs(r), np.degrees(np.angle(r)), 1000 * abs(c), np.degrees(np.angle(c)), (r * 2 * D[0] ** 2).real))


def main():
    one_face()
    one_prism()
    scan()
    print("4. line at 2 N_i - N_j divided by A_i^2 conj(A_j), times 1000")
    order_test(REFERENCE, "reference setup")
    square = REFERENCE.copy()
    square[9:15] -= square[3:9]
    square[3:9] = 0
    order_test(square, "the same wedge vectors with square entrance faces")
    turned = REFERENCE.copy()
    turned[3:9] -= turned[9:15]
    turned[9:15] = 0
    order_test(turned, "the same wedge vectors with square exit faces")


if __name__ == "__main__":
    main()
