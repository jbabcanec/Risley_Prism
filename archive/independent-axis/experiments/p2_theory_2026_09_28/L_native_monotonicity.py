"""Exact rational inequalities for L_full_prior_extension.md.

No optical records or parameter evaluations. The three root enclosures
bound a declared continuum by the monotonicity argument in that note.
"""
from fractions import Fraction as F
from math import isqrt


def root(x):
    den = 2**80
    k = isqrt(x.numerator * den**2 // x.denominator)
    lo, hi = F(k, den), F(k + 1, den)
    assert lo * lo <= x < hi * hi
    return lo, hi


c, n = F(31, 100), F(9, 5)
wlo, whi = root(1 - c*c)
for lo, hi, floor in [(F(3, 5), F(7, 10), F(43, 100)),
                      (F(7, 10), F(3, 4), F(19, 50)),
                      (F(3, 4), F(4, 5), F(31, 100))]:
    _, Bhi = root(n*n - lo*lo)
    qlo = lo*wlo - Bhi*c
    assert qlo > 0
    _, Rhi = root(1-qlo*qlo)
    vhi = Rhi*whi-qlo*c
    v0lo, _ = root(1-hi*hi)
    bound = v0lo**3 * (wlo+lo*c/Bhi)**2 / ((1-qlo*qlo)*vhi)
    assert bound > floor > F(3, 10)
    print(f"Ratio bound on [{lo},{hi}] exceeds {floor}.")

m, p1, p2 = F(327, 1000), F(103, 10), F(51)
assert F(423, 1000)*F(951, 1000)+F(7, 4)*c < F(945, 1000)
assert F(945, 1000)*F(951, 1000)-F(327, 1000)*c < F(4, 5)
assert F(181, 20)/(1-m*F(35, 100)) < p1
assert p1+(15+m*p1)*F(4, 3) < 35
assert F(187, 5)/(1-m*F(4, 5)) < p2
assert F(102, 100)*F(95, 100)-F(4, 5)*c > F(7, 10)
assert F(3, 10)*(50-m*p2) > 9
assert F(10, 13)*(3-m*p2)+F(3, 10)*(50+m*p2) > 9
assert (2-m*p1+9)*F(95, 100)-F(47, 100)*p1 > 2
assert (50-m*p2)*F(95, 100)-F(47, 100)*p2 > 7
assert 5+(15+m*p1)*20+(F(117, 100)*p1+m*5)*F(4, 3) < 400
assert 400+3*F(324, 100)/F(102, 100)**3*7 < 500
assert 200*(33/F(1, 10)+26/F(1, 100)) + (
    1540/F(7, 100)+F(684, 10)*82/F(49, 10000)) < 2000000
assert 500*4+7*(38*250+200*64) < 1000000
assert 38*200+200*40 < 1000000
print("Both native tilt-monotonicity margins and continuity constants proved.")
