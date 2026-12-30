"""Directed interval certificate for one interior 18 by 18 observation chart.

The Jacobian has alternating x,y rows at the nine indicated times. Columns
are Hz, wedge tangents, initial turns, glass indices, d, g, launch slopes
and source offsets, in engine order. No measured record, symbolic genericity
claim, solver output or floating-point rank test is used.
"""
from fractions import Fraction as Q

if __package__ and "." in __package__:
    from ..engine.bounds import arithmetic, domain
else:
    if not __package__:
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from engine.bounds import arithmetic, domain


CHART = tuple(map(Q, (
    "1.12","-.45","2.09", ".125",".098",".061", ".02","-.035",".044",
    "1.47","1.51","1.40", "117","7", ".014","-.011","1","-.3")))
TIMES = tuple(Q(i,20) for i in range(9))
BITS = 256


def _require(condition,reason):
    if not condition:
        raise ArithmeticError(reason)


class Dual:
    """An interval value with a row of interval first derivatives."""
    def __init__(self,value,grad):
        self.v,self.d = value,tuple(grad)

    def __neg__(self):
        return Dual(-self.v,(-u for u in self.d))

    def __add__(self,y):
        if type(y) is int:
            return Dual(self.v+y,self.d)
        return Dual(self.v+y.v,(a+b for a,b in zip(self.d,y.d,strict=True)))

    __radd__ = __add__

    def __sub__(self,y):
        return self+(-y)

    def __mul__(self,y):
        if type(y) is int:
            return Dual(self.v*y,(a*y for a in self.d))
        return Dual(self.v*y.v,(a*y.v+self.v*b for a,b in zip(self.d,y.d,strict=True)))

    __rmul__ = __mul__

    def __truediv__(self,y):
        _require(y.v.l>0,"denominator not strictly positive")
        reciprocal = y.v.inv()
        value = self.v*reciprocal
        return Dual(value,((a-value*b)*reciprocal for a,b in zip(self.d,y.d,strict=True)))

    def root(self):
        _require(self.v.l>0,"radicand not strictly positive")
        value = self.v.root()
        slope = (2*value).inv()
        return Dual(value,(a*slope for a in self.d))


def matrix(ctx):
    """Differentiate the transmitted Snell branch and actual plane intersections."""
    prior = domain("december",ctx)
    _require(all(l<v<h for v,(l,h) in zip(CHART,prior,strict=True))
             and max(CHART[3:6])*ctx.S<ctx.rad.l
             and max(map(abs,CHART[14:16]))*ctx.S<ctx.beam["december"].l,
             "chart outside strict December interior")
    e = [tuple(ctx.iv(int(i==j)) for j in range(18)) for i in range(18)]
    p = [Dual(ctx.iv(v),e[i]) for i,v in enumerate(CHART)]
    tx,ty,bx,by = p[14:]
    norm = (1+tx*tx+ty*ty).root()
    rows = []
    for t in TIMES:
        q,w = tx/norm,ty/norm
        x,y = bx+6*tx,by+6*ty
        for j in range(3):
            c,s = ctx.rotation(CHART[6+j]+t*CHART[j])
            grad = [2*ctx.pi*(a*ctx.iv(t)+b) for a,b in zip(e[j],e[6+j],strict=True)]
            r,n = p[3+j],p[9+j]
            u = r*Dual(c,(-s*d for d in grad))
            v = r*Dual(s,(c*d for d in grad))
            h = (n*n-q*q-w*w).root()
            inc = h-u*q-v*w
            contrast = n*n-1
            radical = (inc*inc-(1+r*r)*contrast).root()
            kick = contrast/(inc+radical)
            height = 3+u*x+v*y
            glass = height/inc
            x,y = x+glass*q,y+glass*w
            air = p[12 if j==2 else 13]-u*x-v*y
            _require(min(height.v.l,air.v.l)>0,"traversal not strict")
            q,w = q+kick*u,w+kick*v
            flight = air/(h-kick)
            x,y = x+flight*q,y+flight*w
        rows.extend((list(x.d),list(y.d)))
    return rows


def verify():
    """Return rational bounds on the determinant and the least absolute pivot."""
    ctx = arithmetic(BITS)
    a = matrix(ctx)
    det = ctx.one
    margins = []
    for j in range(18):
        def separation(i):
            v = a[i][j]
            return max(v.l,-v.h)
        pivot = max(range(j,18),key=separation)
        margins.append(separation(pivot))
        _require(margins[-1]>0,f"pivot {j} contains zero")
        if pivot!=j:
            a[j],a[pivot] = a[pivot],a[j]
            det = -det
        v = a[j][j]
        det = det*v
        reciprocal = v.inv() if v.l>0 else -(-v).inv()
        for i in range(j+1,18):
            factor = a[i][j]*reciprocal
            for h in range(j+1,18):
                a[i][h] = a[i][h]-factor*a[j][h]
    _require(det.l>0 or det.h<0,"determinant enclosure contains zero")
    return Q(det.l,ctx.S),Q(det.h,ctx.S),Q(min(margins),ctx.S)


if __name__=="__main__":
    low,high,pivot = verify()
    print("18 nonzero pivots. Bounds on determinant:",low,high)
    print("Absolute pivot lower bound:",pivot)
