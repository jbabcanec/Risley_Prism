"""Finite-field certificate for the degree of the sharp two-active diameter.

See Degree.md for the characteristic-zero argument and branch justification.
Only standard-library integer operations are used. No floating approximations.
"""

from itertools import product
from math import isqrt


P = 727561
NON_SQUARE = 19


def base(prime, zeta):
    """Check the cyclotomic specialization and return t, r, n, Lambda."""
    assert prime > 5 and all(prime % d for d in range(2, isqrt(prime)+1))
    assert pow(zeta, 180, prime) == 1
    assert all(pow(zeta, 180//d, prime) != 1 for d in (2, 3, 5))

    def tangent(j):
        x = pow(zeta, j, prime)
        return (x-1)*pow(pow(zeta, 45, prime)*(x+1), -1, prime) % prime

    t, r = tangent(2), tangent(18)
    n = 31*pow(20, -1, prime) % prime
    return t, r, n, (n*n+2*(n*n-1)*t*t) % prime


def inv(x):
    return pow(x, -1, P)


def roots(x):
    """Return both nonzero base-field roots. Check each answer directly."""
    x %= P
    assert x and pow(x, (P-1)//2, P) == 1
    odd = (P-1)//8
    y = pow(x, (odd+1)//2, P)
    twist = pow(NON_SQUARE, odd, P)
    for _ in range(4):
        if y*y % P == x:
            assert y != P-y and (P-y)**2 % P == x
            return y, P-y
        y = y*twist % P
    raise ArithmeticError("missing square root")


def extension_roots(x):
    """Both roots in coordinates 1, j with j^2 = 19."""
    assert x % P
    if pow(x, (P-1)//2, P) == 1:
        return [(s, 0) for s in roots(x)]
    return [(0, s) for s in roots(x*inv(NON_SQUARE))]


def signed_spots(a, l, z, H, r, n):
    """All branch choices for one signed ray. See Degree.md for the formula."""
    T = 6*inv(z) % P
    I = (H-r*a) % P
    U = (3+r*(l+T*a))*inv(I) % P
    M = (1+r*r)*(n*n-1) % P
    assert (z*z+a*a-1) % P == (H*H+a*a-n*n) % P == 0
    for S in roots(I*I-M):
        k = (I-S)*inv(1+r*r) % P
        b = (a+r*k) % P
        assert ((H-k)**2+b*b-1) % P == 0
        V = (18-H*U)*inv(H-k) % P
        for h in roots(n*n-b*b):
            i = (h-r*b) % P
            Y = (3+r*(l+(T+U)*a+V*b))*inv(i) % P
            R = (i*i-M) % P
            N = ((1+r*r)*b+r*i) % P
            D = ((1+r*r)*h-i) % P
            den = inv(D*D-R)
            for x, y in extension_roots(R):
                assert (x*x+NON_SQUARE*y*y-R) % P == (2*x*y) % P == 0
                # Quotient (N-r*s)/(D+s) in F_P[j].
                re = (N*D+r*R-(N+r*D)*x)*den % P
                im = -(N+r*D)*y*den % P
                assert (re*(D+x)+NON_SQUARE*im*y-N+r*x) % P == 0
                assert (im*(D+x)+re*y+r*y) % P == 0
                yield (((T+U)*a+(V+Y)*b+(221-h*Y)*re) % P,
                       (221-h*Y)*im % P)


def certify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    t0, _, n0, lam0 = base(1801, 17)
    assert (t0, n0, lam0) == (868, 812, 383)
    assert pow(lam0, 900, 1801) == 1800
    t, r, n, lam = base(P, 235863)
    assert (t, r, n, lam) == (138024, 75709, 327404, 278440)
    assert pow(NON_SQUARE, (P-1)//2, P) == P-1
    groups = {}
    for d in roots(lam):
        scores = set()
        for w, z in product(roots(2), roots(inv(1+2*t*t))):
            H, B, A = d*z % P, w*t*z % P, 5*w % P
            pos = list(signed_spots(B, -A, z, H, r, n))
            neg = list(signed_spots(-B, A, z, H, r, n))
            assert len(pos) == len(neg) == 8
            for (_, u), (_, v) in product(pos, neg):
                b = (u+v) % P
                scores.add(min(b, P-b))
        assert len(scores) == 20 and 0 not in scores
        groups[d] = scores
    assert set(groups) == {110457, 617104}
    assert groups[110457].isdisjoint(groups[617104])
    return groups


if __name__ == '__main__':
    for d, scores in sorted(certify().items()):
        print(f"d = {d}, absolute extension coefficients = {sorted(scores)}")
    print("Neither set contains zero. The two sets are disjoint.")
