"""Exact identities and continuum inequalities for P; no optical data."""
from fractions import Fraction as F
import sympy as s

# M's constants after substitution of the declared positive wedge scale.
a, h, ca = s.symbols('a h ca', positive=True)
a0 = 1 / a
a_t = h**2 * a0 / 2
a_c = a_t / (4 * ca)
assert s.cancel(a_c - h**2 / (8 * ca * a)) == 0
assert s.cancel(h**2 * a_c / 2 - h**4 / (16 * ca * a)) == 0
assert s.cancel(h**4 * a_c / 40 - h**6 / (320 * ca * a)) == 0
assert F(1, 10**6)**2 / (8 * 20000000) < 1  # min(a0,a_c)=a_c

# Algebraic norm in Q(sqrt(2),sqrt(3)), not a sampled speed test.
c, u, v = s.symbols('c u v')
norm = s.prod(c + i*u*s.sqrt(2) + j*v*s.sqrt(3)
              for i in (-1, 1) for j in (-1, 1))
assert s.expand(norm - ((c*c+2*u*u-3*v*v)**2-8*c*c*u*u)) == 0
assert 2 < 2**2 and 3 < 2**2  # both square roots are less than 2
# For Q>=1, 4Q+10<=14Q and 14Q+4Q=18Q.
q = s.symbols('Q', integer=True, positive=True)
assert s.expand(14*q-(4*q+10)) == 10*(q-1)
assert s.expand(14*q+4*q) == 18*q

# Exact sin(18 degrees)=(sqrt(5)-1)/4 < .31.
assert F(5) < (1 + 4*F(31, 100))**2
tilt = F(31, 100)
w = F(95, 100)
nlo, nhi = F(13, 10), F(14, 10)
incoming = F(1, 1000)
blo = F(129, 100)
assert 1-tilt**2 > w**2
assert nlo**2-incoming**2 > blo**2
q1 = incoming+nhi*tilt
assert q1 == F(435, 1000)
assert 1-q1**2 > F(9, 10)**2
assert blo*w-1 > 0
assert nhi-F(9, 10) == F(1, 2)
outgoing1 = incoming+tilt*F(1, 2)
assert outgoing1 == F(156, 1000) < F(16, 100)
assert nlo**2-F(16, 100)**2 > blo**2
assert F(16, 100)+nhi*tilt == F(594, 1000) < F(6, 10)
assert 1-F(6, 10)**2 == F(8, 10)**2
assert F(9, 10)*w-q1*tilt > F(72, 100)
assert F(8, 10)*w-F(6, 10)*tilt > F(57, 100)
assert blo*w-incoming*tilt > F(122, 100)
assert blo*w-F(16, 100)*tilt > F(117, 100)

# Face-guard identity used in P3; reduce modulo w^2+s^2=1.
rr, ww, qq, ss = s.symbols('R w q s')
vertical = rr*ww+qq*ss
horizontal = qq*ww-rr*ss
assert s.expand(vertical*ww-horizontal*ss-rr*(ww**2+ss**2)) == 0

# P5's continuum derivative and allowance inequalities.
assert 500*4+7*(38*250+200*64) < 1000000
assert 38*200+200*40 < 1000000
assert F(1, 2000) < F(1, 1000)
assert F(2000000, 4000000) == F(1, 2)
print('Wedge-scale, algebraic norm, and full-angle continuum bounds verified exactly.')
