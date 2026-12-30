"""Check the entire coupled trajectory against an ordered polyline.

Each edge has a positive, freely specified duration. Its comparison point
moves linearly from one endpoint to the next. Motion is continuous in both
directions along this correspondence. All lengths are mm, times are s,
and motor rates are turns/s. See pathproof.md for the proof.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt

from research.full18.realizability_2026_12_22.engine.bounds import (
    arithmetic, in_prior, Impossible, Wide, Rays,
)
from research.full18.realizability_2026_12_22.engine.problem import encode
from research.full18.realizability_2026_12_22.engine.proof import rational


class _Norm:
    """Upper bounds on norm, speed and acceleration for one scalar or vector.

    Addition includes either sum or difference by the triangle inequality.
    Multiplication includes dot products by Cauchy-Schwarz.
    """
    __slots__ = ("m", "d", "dd")

    def __init__(self, m, d, dd):
        self.m, self.d, self.dd = m, d, dd

    def __add__(self, a):
        return _Norm(self.m+a.m, self.d+a.d, self.dd+a.dd)

    def __mul__(self, a):
        return _Norm(self.m*a.m, self.d*a.m+self.m*a.d,
                     self.dd*a.m+2*self.d*a.d+self.m*a.dd)


def _reciprocal(lower, d, dd):
    """Positive denominator bounded below, with absolute derivative bounds."""
    v = lower.inv()
    return _Norm(v, d*v*v, (dd+2*d*d*v)*v*v)


def _global(ray, rates):
    """Uniform analytic acceleration bound and optional all-phase travel test.

    Requires no positive-series or precomputed prior-wide derivative bound.
    Interval hi endpoints of nonnegative majorants are used throughout.
    """
    ctx = ray.ctx
    zero = ctx.iv(0)

    def static(m):
        return _Norm(m, zero, zero)

    x,y,a,b = ray.initial
    p = static((x.sq()+y.sq()).root())
    q = static((a.sq()+b.sq()).root())
    physical = True
    for rate, (r,n2,contrast,critical,gap,_) in zip(rates,ray.stages,strict=True):
        omega = 2*ctx.pi*ctx.iv(abs(rate))
        u = _Norm(r,r*omega,r*omega*omega)
        h = (n2-q.m.sq()).root()
        dh = q.m*q.d/h
        ddh = (q.d.sq()+q.m*q.dd+dh.sq())/h
        c = u*q
        inc = h-c.m
        di, ddi = dh+c.d, ddh+c.dd
        if inc.l<=0:
            raise Wide
        rad = (inc.sq()-critical).root()
        # k_I = -k/sqrt(D), k_II = k*(1+I/sqrt(D))/D.
        # I/sqrt(D) decreases with I, since critical >= 0.
        k = contrast/(inc+rad)
        dk = k*di/rad
        ddk = k*(ddi+(1+inc/rad)*di.sq()/rad)/rad
        zinv = _reciprocal(h-k,dh+dk,ddh+ddk)
        dot = u*p
        glass = (static(ctx.iv(3))+dot)*_reciprocal(inc,di,ddi)
        exit_point = p+glass*q
        term = u*exit_point
        physical &= (3-dot.m).l>0 and (gap-term.m).l>0
        q = q+_Norm(k,dk,ddk)*u
        air = (static(gap)+term)*zinv
        p = exit_point+air*q
    return p.dd.h,physical


def _distance(xy,point,S,metric):
    """Ceil upper bound on the requested displacement in dyadic units."""
    d2 = 0
    for v,c in zip(xy,point,strict=True):
        n,d = c.numerator*S,c.denominator
        z = max(v.h*d-n,n-v.l*d)
        square = ((z+d-1)//d)**2
        d2 = max(d2,square) if metric=="axis" else d2+square
    return isqrt(d2-1)+1 if d2 else 0


def _interpolation(a,b,M,dt):
    """Maximize a*(1-s)+b*s+(M*dt**2/2)*s*(1-s), 0<=s<=1."""
    d = 2*dt.denominator**2
    c = (M*dt.numerator**2+d-1)//d
    if abs(b-a)>=c:
        return max(a,b)
    return a+((b-a+c)**2+4*c-1)//(4*c)


def _bound_direct(xy,pa,pb,S,metric):
    """Interval rectangle upper bound against every point of one edge."""
    d2 = 0
    for v,a,b in zip(xy,pa,pb,strict=True):
        lo,hi = min(a,b)*S,max(a,b)*S
        square = max(v.h-lo.__floor__(),hi.__ceil__()-v.l)**2
        d2 = max(d2,square) if metric=="axis" else d2+square
    return isqrt(d2-1)+1 if d2 else 0


def _scan(x,times,points,eps,bits,max_depth,max_nodes,metric):
    ctx = arithmetic(bits)
    if not in_prior(x,"december",ctx):
        return None
    ray = Rays([(v,v) for v in x],"december",ctx)
    try:
        M,universal = _global(ray,x[:3])
    except (Impossible,Wide):
        M,universal = None,False

    def endpoint(t,point):
        xy = ray.trace(ray.orientations(t,t),strict=True)
        return _distance(xy,point,ctx.S,metric)

    cap = eps*ctx.S
    nodes = depth = leaves = worst = 0
    prev = endpoint(times[0],points[0])
    limit = cap.numerator//cap.denominator
    if prev>limit:
        return None
    worst = prev
    for i in range(1,len(times)):
        ta,tb = times[i-1],times[i]
        pa,pb = points[i-1],points[i]
        nxt = endpoint(tb,pb)
        if nxt>limit:
            return None
        stack = [(ta,tb,pa,pb,prev,nxt,0)]
        prev = nxt
        while stack:
            a,b,ya,yb,da,db,h = stack.pop()
            nodes += 1
            if nodes>max_nodes:
                return None
            depth = max(depth,h)
            bound = _interpolation(da,db,M,b-a) if M is not None else None
            if not universal and (bound is None or bound<=limit):
                try:
                    xy = ray.trace(ray.orientations(a,b),strict=True)
                    if bound is None:
                        bound = _bound_direct(xy,ya,yb,ctx.S,metric)
                except Wide:
                    bound = None
            if bound is not None and bound<=limit:
                leaves += 1
                worst = max(worst,bound)
                continue
            if h>=max_depth:
                return None
            mid = (a+b)/2
            ym = tuple((u+v)/2 for u,v in zip(ya,yb))
            dm = endpoint(mid,ym)
            if dm>limit:
                return None
            stack.append((mid,b,ym,yb,dm,db,h+1))
            stack.append((a,mid,ya,ym,da,dm,h+1))

    data = [list(map(str,x)),list(map(str,times)),
            [list(map(str,pt)) for pt in points],str(eps),metric]
    return dict(kind="continuous_snell_polyline_v1",metric=metric,
                input_sha256=sha256(encode(data).encode()).hexdigest(),
                bits=bits,upper_mm=str(Q(worst,ctx.S)),
                acceleration_upper_mm_s2=None if M is None else str(Q(M,ctx.S)),
                global_travel=universal,nodes=nodes,leaves=leaves,depth=depth)


def certify(x,times,points,eps,*,bits=96,max_depth=16,max_nodes=100000,metric="euclidean"):
    """Return a replayable full-path proof, or None if no proof was obtained.

    Valid input has 18 scanner parameters and one strictly increasing time
    per planar point. Decimal text is exact. A failed test is inconclusive.
    """
    if metric not in ("euclidean","axis"):
        raise ValueError("expected euclidean or axis")
    if (type(bits) is not int or bits<64 or type(max_depth) is not int or max_depth<0
            or type(max_nodes) is not int or max_nodes<0):
        raise ValueError("invalid proof limits")
    x = tuple(map(rational,x))
    times = tuple(map(rational,times))
    points = tuple(tuple(map(rational,row)) for row in points)
    eps = rational(eps)
    if (len(x)!=18 or eps<0 or not points or len(times)!=len(points)
            or any(len(row)!=2 for row in points)
            or any(b<=a for a,b in zip(times,times[1:]))):
        raise ValueError("expected 18 settings, nonnegative error and increasing timed pairs")
    if len(times)-1>max_nodes:
        return None
    try:
        return _scan(x,times,points,eps,bits,max_depth,max_nodes,metric)
    except (Wide,Impossible):
        return None


def verify(x,times,points,eps,cert,*,metric="euclidean"):
    """Regenerate every proof step. No fitted values or telemetry are trusted."""
    try:
        if cert["kind"]!="continuous_snell_polyline_v1":
            return False
        proof = certify(x,times,points,eps,bits=cert["bits"],metric=metric,
                        max_depth=cert["depth"],max_nodes=cert["nodes"])
        return proof is not None and encode(proof)==encode(cert)
    except (TypeError,KeyError,ValueError,OverflowError,ArithmeticError,IndexError):
        return False
