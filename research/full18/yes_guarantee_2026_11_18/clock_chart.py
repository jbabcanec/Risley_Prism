"""Three variables per moving slot on an arbitrary finite rational clock.

A signed wedge r, anchor-phase chart p, and tick chart z encode the slot.
The row rotations below are rational functions of p,z with positive
denominators and degree O(K). This builds the clock part of the reduced
semialgebraic problem; it does not implement the sign-condition sampler.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from math import lcm
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"total_decision_2026_11_18"))
import decision_backend as algebra
from optical_graph import exact


@dataclass(frozen=True)
class Clock:
    anchor: Q
    D: int       # ticks per second; m = D/20
    indices: tuple[int,...]
    K: int       # degree scale
    B: int       # largest bit length among clock inputs and clock integers

    @property
    def m(self):
        return self.D//20


def clock_description(times, *, anchor=0):
    """Default native origin is zero. Pass an exact epoch for an anchored scanner."""
    a = exact(anchor)
    ts = tuple(map(exact,times))
    offsets = tuple(t-a for t in ts)
    D = lcm(20,*(d.denominator for d in offsets))
    indices = tuple(int(d*D) for d in offsets)
    K = max((D,*(abs(h) for h in indices)))
    input_bits = max(max(abs(x.numerator).bit_length(),x.denominator.bit_length()) for x in (a,*ts))
    return Clock(a,D,indices,K,max(input_bits,K.bit_length()))


def _times(z,w):
    return z[0]*w[0]-z[1]*w[1], z[0]*w[1]+z[1]*w[0]


def _power(z,n):
    out = (1,0)
    while n:
        if n & 1:
            out = _times(out,z)
        n >>= 1
        if n:
            z = _times(z,z)
    return out


def _m(m):
    if type(m) is not int or m < 1:
        raise ValueError("expected a positive integral root degree")


def _point(x):
    if isinstance(x,(int,str,Q)):
        return exact(x)
    # Isolated real algebraic numbers from the exact backend.
    _,zn = algebra._arithmetic()
    if not isinstance(x,zn.Numeral):
        raise TypeError("expected an exact rational or an isolated real root")
    return x.as_fraction() if x.is_rational() else x


def speed_fraction(z,m):
    """Return B_m,A_m where A_m+iB_m=(1+iz)^m. Allows polynomial indeterminates."""
    _m(m)
    a,b = _power((1,z),m)
    return b,a


def native_speed(z,m):
    """Recover v=tan(m atan(z)) on the branch |z|<=1/m where A_m>0."""
    _m(m)
    z = _point(z)
    if z < Q(-1,m) or z > Q(1,m):
        raise ValueError("tick chart outside the principal branch")
    b,a = speed_fraction(z,m)
    return b/a


def speed_admits(z,m,cap):
    """Closed native-speed cap test by polynomial signs on the principal branch."""
    _m(m)
    z,cap = _point(z),_point(cap)
    if cap < 0 or cap > 1:
        raise ValueError("expected a stock speed cap in [0,1]")
    if z < Q(-1,m) or z > Q(1,m):
        return False
    b,a = speed_fraction(z,m)
    return -1*cap*a <= b <= cap*a


def tick_from_native(v,m):
    """Find the unique z with B_m(z)=v A_m(z), |z|<=1/m for |v|<=1.

    Isolation handles algebraic native speeds as well as rationals. The
    degree is m, so a large clock denominator can make this conversion costly.
    """
    _m(m)
    v = _point(v)
    if v < -1 or v > 1:
        raise ValueError("native speed outside the covered branch")
    if m == 1 or v == 0:
        return v
    z3,zn = algebra._arithmetic()
    x = z3.RealVar(1)
    b,a = speed_fraction(x,m)
    parameter = zn.Numeral(v) if isinstance(v,Q) else v
    roots = zn.isolate_roots(b-z3.RealVar(0)*a,[parameter])
    inside = [r for r in roots if Q(-1,m) <= r <= Q(1,m)]
    if len(inside) != 1:
        raise ArithmeticError("principal tick root isolation failed")
    return _point(inside[0])


def rotation_fraction(p,z,h):
    """Common-denominator real and imaginary parts at signed tick index h.

    The triple (X,Y,H) works for point values or polynomial indeterminates;
    H=(1+p²)(1+z²)^|h| is positive at every real input.
    """
    if type(h) is not int:
        raise TypeError("expected an integer tick index")
    u = _power((1, z if h>=0 else (-1)*z),abs(h))
    x,y = _times((1-p*p,2*p),_times(u,u))
    return x,y,(1+p*p)*(u[0]*u[0]+u[1]*u[1])


def rotation_at(p,z,h):
    """Exact rotation at h for a tick and signed-wedge anchor chart."""
    p,z = _point(p),_point(z)
    if p < -1 or p > 1:
        raise ValueError("anchor phase outside [-1,1]")
    x,y,d = rotation_fraction(p,z,h)
    return x/d,y/d


def rephase(slope,p,v,source_anchor,target_anchor):
    """Translate phase epochs exactly; crossing a half turn flips the signed wedge.

    Translating an explicit scanner back to time zero may require root
    degrees or powers much larger than the relative acquisition clock.
    """
    slope = _point(slope)
    if slope == 0:
        return Q(0),Q(0)
    clock = clock_description([target_anchor],anchor=source_anchor)
    c,s = rotation_at(p,tick_from_native(v,clock.m),clock.indices[0])
    if c < 0:
        slope,c,s = (-1)*slope,(-1)*c,(-1)*s
    return slope,s/(1+c)
