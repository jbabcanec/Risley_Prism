"""Continuum audit of the rational optical design. No floating-point decisions."""
from fractions import Fraction as F
from math import isqrt
from optics import spot, B

S = 1 << 64

class Interval:
    __slots__ = ('l', 'h')
    def __init__(self, l, h):
        assert l <= h
        self.l, self.h = l, h

    @staticmethod
    def box(a, b=None):
        if b is None:
            b = a
        return Interval((a*S)//1, -((-b*S)//1))

    def __neg__(a):
        return Interval(-a.h, -a.l)

    def __add__(a,b):
        if type(b) is int:
            return Interval(a.l + b*S, a.h + b*S)
        return Interval(a.l+b.l, a.h+b.h)

    __radd__ = __add__

    def __sub__(a,b):
        return a+(-b)

    def __rsub__(a,b):
        return (-a)+b

    def __mul__(a,b):
        if type(b) is int:
            return Interval(a.l*b,a.h*b) if b>=0 else - (a*(-b))
        p = a.l*b.l, a.l*b.h, a.h*b.l, a.h*b.h
        return Interval(min(p)//S,-(-max(p)//S))

    __rmul__ = __mul__

    def __truediv__(a,b):
        assert b.l > 0
        return a*Interval(S*S//b.h, -(-S*S//b.l))

    def sqrt(a):
        assert a.l>0
        return Interval(isqrt(a.l*S), isqrt(a.h*S)+1)

    def maximum(a):
        return max(abs(a.l),abs(a.h))

    def minimum(a):
        return max(a.l,-a.h,0)

I = Interval.box
class Jet:
    __slots__ = ('v','x','y')
    def __init__(self,v,x,y):
        self.v,self.x,self.y = v,x,y

    @staticmethod
    def c(t):
        return Jet(I(t), I(0), I(0))

    def __neg__(a):
        return Jet(-a.v,-a.x,-a.y)

    def __add__(a,b):
        if type(b) is int:
            return Jet(a.v+b,a.x,a.y)
        return Jet(a.v+b.v,a.x+b.x,a.y+b.y)

    __radd__ = __add__

    def __sub__(a,b):
        return a+(-b)

    def __rsub__(a,b):
        return (-a)+b

    def __mul__(a,b):
        if type(b) is int:
            return Jet(a.v*b, a.x*b, a.y*b)
        return Jet(a.v*b.v, a.v*b.x+a.x*b.v, a.v*b.y+a.y*b.v)

    __rmul__ = __mul__

    def __truediv__(a,b):
        q = a.v/b.v
        return Jet(q,(a.x-q*b.x)/b.v,(a.y-q*b.y)/b.v)

    def sqrt(a):
        r = a.v.sqrt()
        return Jet(r, a.x/(2*r), a.y/(2*r))

def norm(a,b):
    return isqrt(a.maximum()**2+b.maximum()**2)+1

class Line:
    """First and second derivatives in any fixed direction."""
    __slots__ = ('v','d','e')
    def __init__(self,v,d,e):
        self.v,self.d,self.e = v,d,e

    @staticmethod
    def c(t):
        return Line(I(t), I(0), I(0))

    def __neg__(a):
        return Line(-a.v,-a.d,-a.e)

    def __add__(a,b):
        if type(b) is int:
            return Line(a.v+b,a.d,a.e)
        return Line(a.v+b.v,a.d+b.d,a.e+b.e)

    __radd__ = __add__

    def __sub__(a,b):
        return a+(-b)

    def __rsub__(a,b):
        return (-a)+b

    def __mul__(a,b):
        if type(b) is int:
            return Line(a.v*b, a.d*b, a.e*b)
        return Line(a.v*b.v, a.v*b.d+a.d*b.v, a.v*b.e+2*a.d*b.d+a.e*b.v)

    __rmul__ = __mul__

    def __truediv__(a,b):
        q = a.v/b.v
        p = (a.d-q*b.d)/b.v
        return Line(q,p,(a.e-q*b.e-2*p*b.d)/b.v)

    def sqrt(a):
        r = a.v.sqrt()
        p = a.d/(2*r)
        return Line(r, p, (a.e-2*p*p)/(2*r))

def curvature(x,y):
    u,v = spot(Line(x,I(-1,1),I(0)), Line(y,I(-1,1),I(0)), Line.sqrt, Line.c, lambda *_:None)
    return norm(u.e,v.e)

def bounds(x,y):
    guards=[]
    def guard(i,*args):
        guards.append(min(z.v.l for z in args))
    u,v = spot(Jet(x,I(1),I(0)), Jet(y,I(0),I(1)), Jet.sqrt, Jet.c, guard)
    a,b,c,d = u.x,u.y,v.x,v.y
    det = a*d-b*c
    assert det.l > 0
    inv = 2*max(norm(d,b),norm(c,a),norm(d-c,a-b))*S//det.l+1
    slope = norm(a,c)+norm(b,d)
    contract = max((int(i==0)-I(z)*a-I(w)*c).maximum()+
                   (int(i==1)-I(z)*b-I(w)*d).maximum()
                   for i,(z,w) in enumerate(B))
    return min(guards),contract,inv,slope,u.v.minimum()**2+v.v.minimum()**2


from functools import lru_cache

@lru_cache(None)
def check():
    if not __debug__:
        raise RuntimeError("Run without -O. Assertions are proof obligations.")
    u,v = spot(I(0), I(0), Interval.sqrt, I, lambda *_:None)
    assert norm(u,v)*100000 < S
    assert B[0][0]*B[1][1] != B[0][1]*B[1][0]
    n = 32
    boxes = [I(F(2*i-n,10*n), F(2*i+2-n,10*n)) for i in range(n)]
    guard,q,k,L,w = 10*S,0,0,0,10000*S*S
    for i,x in enumerate(boxes):
        for j,y in enumerate(boxes):
            a,b,c,d,e = bounds(x,y)
            guard,q,L = min(guard,a),max(q,b),max(L,d)
            if e <= 64*S*S:
                k = max(k,c)
            if i in (0,n-1) or j in (0,n-1):
                w = min(w,e)
    assert 100*guard > 85*S and 100*q < 34*S
    assert k*10000 < 222*S and L < 270*S and w > 64*S*S
    domain = I(F(-1,10),F(1,10))
    M = curvature(domain,domain)
    assert M < 2800*S
    # Display only. No rounded console value is used for acceptance.
    return dict(boxes=n*n, center_mm=norm(u,v)/S, guard=guard/S, contraction=q/S,
                twice_inverse=k/S, forward=L/S, boundary_squared_mm=w/(S*S),
                curvature=M/S)


if __name__ == "__main__":
    print(check())
