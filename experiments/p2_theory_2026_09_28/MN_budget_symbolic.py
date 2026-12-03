"""Exact checks of finite-record budgets and shape constants; no optical data."""
from fractions import Fraction as Q
import sympy as s

# Three degrees spend separate error budgets. The noise threshold has
# a further factor 1/2, so the older non-strict budget is conservative.
assert Q(1, 4)+Q(1, 8)+Q(1, 8)+Q(1, 4)+Q(1, 4)==1
assert 3*Q(1, 18)+2*Q(1, 6)+Q(1, 3) < 1
assert 8*3*Q(1, 384) < Q(1, 8)
assert 8*2*Q(1, 128)==Q(1, 8)
assert 8*16*Q(1, 512)==Q(1, 4)
assert 8*Q(1, 32)==Q(1, 4)
assert Q(2, 3)*Q(3, 4)==Q(1, 2)
assert Q(1, 2)+Q(22, 7)<4

# N's four-value interpolation, not a finite difference on physical data.
assert 4*400*6**4==2073600
assert 12**2*2073600==17280**2
assert Q(1, 2073600)<Q(1, 12)**4
nmin,nmax,tmax=Q(13,10),Q(9,5),Q(1,2)
assert nmax**2/nmin**3==Q(3240,2197)
assert nmax*tmax*(1+tmax**2)/nmin**3==Q(1125,2197)
assert nmax**2+(nmax**2-1)*tmax**2==Q(19,5)<4
assert Q(5)+21*tmax+3*tmax/nmin < 17

# Native analytic envelopes used for the upstream interpolation.
assert Q(423,1000)*Q(1013,1000)+Q(9,5)*Q(155,1000) < Q(71,100)
assert 1-Q(71,100)**2>Q(7,10)**2
assert Q(7,10)*Q(987,1000)-Q(71,100)*Q(155,1000)>Q(58,100)
assert Q(122,100)*Q(987,1000)-Q(423,1000)*Q(155,1000)>Q(113,100)
assert Q(71,100)*Q(1013,1000)+Q(123,100)*Q(155,1000)<Q(92,100)
assert Q(9,5)*Q(123,100)/(Q(58,100)*Q(113,100))<Q(34,10)
assert Q(34,10)*Q(181,20)+15*Q(16,10)<100
assert Q(432,1000)*Q(1013,1000)+Q(9,5)*Q(155,1000)<Q(72,100)
assert Q(69,100)*Q(987,1000)-Q(72,100)*Q(155,1000)>Q(56,100)
assert Q(122,100)*Q(987,1000)-Q(432,1000)*Q(155,1000)>Q(113,100)

# Difference vectors used by the integer-generator bootstrap.
q=s.symbols('q',positive=True)
assert s.expand(2*q*q/(8*q*q)+8*q*q/(32*q*q))==Q(1,2)
assert 1+4*2**2<=8*2**2
print('Window, three-cutoff, interpolation, and native constant inequalities verified exactly.')
