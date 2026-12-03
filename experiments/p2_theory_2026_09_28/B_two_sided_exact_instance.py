"""Exact check of the two-sided bound of Theorem 1 (note B) on instances.

For frequencies x_r in (1/q) Z with q in {4, 6} the Gram matrix
G = E^* E, E_{k,r} = exp(2 pi i k x_r), k = 0..K-1, has entries in
Q(zeta_q), and since G is Hermitian its characteristic polynomial has
coefficients in Q(zeta_q) intersect R = Q. sympy computes that polynomial
exactly and counts its real roots in a rational interval by Sturm
sequences (`Poly.count_roots`, exact over QQ). The check is:

    all R eigenvalues of G lie in [K - 1/delta, K + 1/delta],

delta = min circular separation of the x_r. This verifies the conclusion
of Theorem 1 on the listed instances; the theorem itself is proved in the
note. No floating point is used.

Run: python experiments/p2_theory_2026_09_28/B_two_sided_exact_instance.py
"""
from fractions import Fraction as Fr
import sympy as sp

lam = sp.symbols('lam')


def circ_sep(xs):
    d = Fr(1, 2)
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            t = (xs[i] - xs[j]) % 1
            d = min(d, t, 1 - t)
    return d


def gram_exact(K, xs):
    R = len(xs)
    E = sp.Matrix(K, R, lambda k, r: sp.exp(2 * sp.pi * sp.I * sp.Rational(xs[r].numerator, xs[r].denominator) * k))
    G = (E.H * E).applyfunc(lambda e: sp.nsimplify(sp.expand(e), rational=False))
    return G


def check(K, xs):
    xs = [Fr(x) for x in xs]
    R = len(xs)
    delta = circ_sep(xs)
    lo = Fr(K) - 1 / delta
    hi = Fr(K) + 1 / delta
    G = gram_exact(K, xs)
    cp = sp.Poly(sp.expand(G.charpoly(lam).as_expr()), lam)
    coeffs = [sp.nsimplify(sp.simplify(c)) for c in cp.all_coeffs()]
    assert all(c.is_Rational for c in coeffs), coeffs
    cpq = sp.Poly(coeffs, lam, domain='QQ')
    lo_s, hi_s = sp.Rational(lo.numerator, lo.denominator), sp.Rational(hi.numerator, hi.denominator)
    # Sturm counts distinct roots; count with multiplicity via the
    # square-free decomposition (exact over QQ).
    _, sqf = cpq.sqf_list()
    inside = sum(mult * fac.count_roots(lo_s, hi_s) for fac, mult in sqf)
    below = sum(mult * fac.count_roots(-sp.oo, lo_s) for fac, mult in sqf)
    total = sum(mult * fac.count_roots(-sp.oo, sp.oo) for fac, mult in sqf)
    assert total == R, (total, R)          # Hermitian: all R eigenvalues real
    ok = inside == R
    print(f"K = {K:3d}, x = {[str(x) for x in xs]}, delta = {delta}, "
          f"[K - 1/delta, K + 1/delta] = [{lo}, {hi}]: "
          f"{inside}/{R} eigenvalues inside, {below} at or below the lower end -> "
          f"{'OK' if ok else 'FAIL'}")
    assert ok
    return cpq


if __name__ == '__main__':
    check(8, ['0', '1/6', '1/3', '1/2'])
    check(8, ['0', '1/6', '1/2', '5/6'])
    check(13, ['0', '1/6', '1/2', '2/3'])
    check(6, ['0', '1/4', '1/2'])
    check(9, ['0', '1/4', '1/2', '3/4'])
    check(7, ['0', '1/6', '1/3'])
    check(10, ['0', '1/3', '1/2'])
    print("all instances satisfy the two-sided bound exactly")
