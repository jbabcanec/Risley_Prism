"""December traversal repair and a rational proof of its constants.

Run python -B -S guard_bounds.py to verify the inequalities. Production
repair needs only rational arithmetic. The proof is in guard_bounds.md.
"""
from fractions import Fraction as Q
from itertools import product

if __package__:
    from .bounds import I, arithmetic
else:
    from bounds import I, arithmetic


COST = 145000
MAX_H2 = Q(1, 3200)
_SPLIT = Q(15, 4)
_GAP_RATE = 800
_LOW = 264
_HIGH = (149, 540)
_BITS = 128


def repair(scanner, h2):
    """Transform one December scanner at retained times into a full-clock one.

    h2 bounds the squared bracketing width, in seconds squared. Nonretained
    times must be bracketed by retained times within that width. Positive
    h2 repairs even weak traversal. Zero requires strict retained traversal.
    The caller must check the prior and retained rows before using the lemma.
    """
    x = list(map(Q, scanner))
    h2 = Q(h2)
    if len(x) != 18 or not 0 <= h2 <= MAX_H2:
        raise ValueError("expected 18 coordinates and a valid squared width")
    if x[13] < _SPLIT:
        x[13] += _GAP_RATE*h2
        x[5] *= 1-_LOW*h2
    else:
        x[4] *= 1-_HIGH[0]*h2
        x[5] *= 1-_HIGH[1]*h2
    return tuple(x)


def _check(condition, name):
    if not condition:
        raise ArithmeticError("failed guard inequality: "+name)


def _iv(x):
    return x if isinstance(x,I) else arithmetic(_BITS).iv(Q(x))


class _Jet:
    """Dyadic intervals enclosing the value, first and second derivatives."""
    def __init__(self, value, first=0, second=0):
        self.v, self.d, self.dd = map(_iv,(value,first,second))

    def __add__(self, b):
        b = _jet(b)
        return _Jet(self.v+b.v, self.d+b.d, self.dd+b.dd)

    __radd__ = __add__

    def __neg__(self):
        return _Jet(-self.v,-self.d,-self.dd)

    def __sub__(self, b):
        return self + (-b)

    def __rsub__(self, b):
        return -self + b

    def __mul__(self, b):
        b = _jet(b)
        return _Jet(self.v*b.v, self.v*b.d+self.d*b.v,
                    self.v*b.dd+2*self.d*b.d+self.dd*b.v)

    __rmul__ = __mul__

    def __truediv__(self, b):
        b = _jet(b)
        v = self.v/b.v
        d = (self.d-v*b.d)/b.v
        return _Jet(v, d, (self.dd-v*b.dd-2*d*b.d)/b.v)

    def __rtruediv__(self, b):
        return _jet(b)/self

    def root(self):
        _check(self.v.l>0, "strict positive radical")
        v = self.v.root()
        d = self.d/(2*v)
        return _Jet(v, d, (self.dd-2*d*d)/(2*v))


def _jet(x):
    return x if isinstance(x,_Jet) else _Jet(x)


def _majorant(g, signs=(0,0,0), radial=None, gap=False):
    """Positive Laurent series, evaluated on one exponential line at zero.

    The radial derivative scales one face in the actual scanner by s.
    U is the majorizing face radius. Both outer occurrences must scale.
    """
    U, N, q0 = Q(".325"), Q("1.55"), Q(".05")
    p = r = _Jet(q0)
    x = y = Q("7.08") + 6*p/(1-p*r).root()
    gap_jet = _Jet(g,int(gap))
    result = {}
    for j, (sigma, length) in enumerate(zip(signs,(gap_jet,gap_jet,_Jet(200))),1):
        scale = _Jet(1,int(j==radial))
        u = U*scale*_Jet(1, sigma, sigma**2)
        v = U*scale*_Jet(1,-sigma, sigma**2)
        a, c = p*r,(v*p+u*r)/2
        h = (N*N-a).root()
        inc = h-c
        disc = inc*inc - (1+U*U*scale*scale)*(N*N-1)
        k = (N*N-1)/(inc+disc.root())
        _check(min(inc.v.l,(h-k).v.l)>0, "transmission")
        pp, rr = p+k*u,r+k*v
        z, base = (1-pp*rr).root(),(1-a).root()
        dot = (v*x+u*y)/2
        result["A"+str(j)] = dot/3
        result["B"+str(j)] = dot+(length+3)*c/base
        px, py = x+3*p/base,y+3*r/base
        tilt = (v*px+u*py)*k/(2*z*(1-c/base))
        x,y = (px+length*pp/z+tilt*(u+p/base),
               py+length*rr/z+tilt*(v+r/base))
        p,r = pp,rr
    result["spot"] = x
    return result


def _upper(value):
    return Q(value.h, 1 << _BITS)


def _derivatives(g):
    jets = [_majorant(g, signs) for signs in product((-1,1),repeat=3)]
    return {name: 22**2*max(_upper(j[name].dd) for j in jets)
            for name in jets[0]}


def verify():
    """Verify the rational constants with explicit interval arithmetic."""
    # The incoming momenta, entry radii and kick inequalities are those
    # proved in ../check_transfer.py. These guard bounds need no clearance.
    u, q0, q1, q2 = Q(".325"),Q(".05"),Q(".238"),Q(".445")
    b0, b1, b2 = q0/Q(".998"),q1/Q(".971"),q2/Q(".895")
    a0 = Q("7.4")
    a1, a2 = a0+18*b1, a0+18*b1+18*b2
    _check(3>u*a0, "A1")
    _check(20>u*(a2+23*b2) and 1>u*b2, "B3")
    _check(_SPLIT+_GAP_RATE*MAX_H2<=4, "small gap increase")
    _check(3>u*(a0+7*b1), "A2 for small gap")
    _check(_SPLIT>u*(a0+(_SPLIT+3)*b0), "B1 at gap split")
    _check(_SPLIT>u*(a0+2*(_SPLIT+3)*b1), "B2 at gap split")
    _check(min(1-u*b0,1-2*u*b1)>Q(".84"), "gap derivative")
    _check(max(_LOW,*_HIGH)*MAX_H2<1, "positive scale factors")

    small, large = _derivatives(4),_derivatives(15)
    for row,limit in (("B1",1343),("B2",5120),("A3",1567)):
        _check(small[row]<limit,"small gap curvature "+row)
    for row,limit in (("A2",1184),("A3",3191)):
        _check(large[row]<limit,"large gap curvature "+row)
    _check(large["spot"]<269017,"screen curvature")
    _check(_upper(_majorant(15)["spot"].v)*large["spot"]<7747**2,
           "screen speed by Cauchy-Schwarz")

    dgap = _majorant(4,gap=True)
    ds2 = _majorant(15,radial=2)
    ds3 = _majorant(15,radial=3)
    _check(_upper(dgap["A3"].d)<Q(".085"), "gap to A3")
    _check(_upper(ds2["A3"].d)<Q(".941"), "second slope to A3")
    _check(_upper(dgap["spot"].d)<Q("1.04"), "gap to screen")
    _check(_upper(ds2["spot"].d)<196, "second slope to screen")
    _check(_upper(ds3["spot"].d)<213, "third slope to screen")

    _check(_GAP_RATE*Q(".84")*8>5120, "small gap B1 and B2 slack")
    _check((_LOW-_GAP_RATE*Q(".085"))*8>1567, "small gap A3 slack")
    _check(_HIGH[0]*8>1184, "large gap A2 slack")
    _check((_HIGH[1]-_HIGH[0]*Q(".941"))*8>3191, "large gap A3 slack")
    _check(_GAP_RATE*Q("1.04")+_LOW*213<COST, "small gap spot cost")
    _check(_HIGH[0]*196+_HIGH[1]*213<COST, "large gap spot cost")
    return True


if __name__ == "__main__":
    verify()
    print("All December guard inequalities passed. Cost <",COST,"times the squared mesh.")
