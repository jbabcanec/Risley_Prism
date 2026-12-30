"""Rational construction for the wider disk. Only called on explicit request.

The phase search uses integer interval enclosures and Fraction arithmetic.
A final independent strict replay is mandatory. See wide_proof.md.
"""
from collections import deque
from fractions import Fraction as Q
from math import ceil

from .bounds import arithmetic, Rays
from .proof import witness

V = Q(7,2)
START = Q("-.35910205"),Q(".30333505")
WIDTH = Q(1,10**7)


def _scanner():
    return [Q(0)]*3+[Q(".324")]*3+[Q(0)]*3+[Q("1.55")]*3+[Q(200),Q(15)]+[Q(0)]*4


def _close(ctx,x,y,e):
    r = x.sq()+y.sq()
    return r.h*e.denominator**2 < ctx.S*e.numerator**2


def _origin(ctx,rays,eps):
    """Accelerate with a fixed approximate inverse, then subdivide if needed."""
    z = ctx.one,ctx.iv(0)
    a,d = START
    for _ in range(ctx.bits):
        x,y = rays.trace(iter((rays.rot(a),z,rays.rot(d))),strict=True)
        if _close(ctx,x,y,eps):
            return (a+d)/2,(d-a)/2
        h,k = (x.l+x.h)//2,(y.l+y.h)//2
        a -= Q((1381*h-3881*k)//10**6,ctx.S)
        d -= Q((-3298*h-4136*k)//10**6,ctx.S)
        if max(abs(a-START[0]),abs(d-START[1]))>WIDTH:
            break
    queue = deque([(*START,WIDTH)])
    # At least one child containing an exact zero survives at every depth.
    for _ in range(ctx.bits**2):
        if not queue:
            break
        a,d,w = queue.popleft()
        x,y = rays.trace(iter((ctx.rotation(a,w),z,ctx.rotation(d,w))),strict=True)
        if not (x.l<=0<=x.h and y.l<=0<=y.h):
            continue
        if _close(ctx,x,y,eps):
            return (a+d)/2,(d-a)/2
        h = w/2
        queue.extend((a+i,d+j,h) for i in (-h,h) for j in (-h,h))
    return None


def _angle(ctx,u,v,depth):
    """Direction of (u,v) in turns, by quarter-circle bisection."""
    if not u and not v:
        return Q(0)
    quadrant = (0 if u>=0 else 1) if v>=0 else (3 if u>=0 else 2)
    lo,hi = Q(quadrant,4),Q(quadrant+1,4)
    for _ in range(depth):
        m = (lo+hi)/2
        c,s = ctx.rotation(m)
        if v*(c.l+c.h)>=u*(s.l+s.h):
            lo = m
        else:
            hi = m
    return (lo+hi)/2


def _phase(ctx,rays,point,c,edge,depth):
    """Bracket the requested radius, then solve the common rotation."""
    x,y = point
    r2 = (x*x+y*y)*ctx.S
    one = ctx.one,ctx.iv(0)
    lo,hi = Q(0),edge
    for _ in range(depth):
        b = (lo+hi)/2
        u,v = rays.trace(iter((rays.rot(c-b),one,rays.rot(c+b))),strict=True)
        r = u.sq()+v.sq()
        if r.l>r2:
            lo = b
        elif r.h<r2:
            hi = b
        else:
            break
    X,Y = u.l+u.h,v.l+v.h
    return _angle(ctx,x*X+y*Y,y*X-x*Y,depth),b


def construct(p):
    if (p.mode!="free" or p.prior!="december" or p.epsilon<=0 or not p.points
            or any(a*a+b*b>162**2 for a,b in p.points)):
        return None
    d = ceil(400/p.epsilon)
    period = Q(d+1)/V
    if p.deadline is not None and (len(p.points)-1)*period>p.deadline:
        return None
    x = _scanner()
    x[:3] = [V*k/(d+1) for k in (d-1,d,d+1)]
    depth = max(32,22+p.epsilon.denominator.bit_length()-p.epsilon.numerator.bit_length())
    while True:
        ctx = arithmetic(depth+64)
        rays = Rays([(v,v) for v in x],p.prior,ctx)
        center = _origin(ctx,rays,min(p.epsilon,Q(1))/32)
        if center is not None:
            c,edge = center
            times = []
            for point in p.points:
                a,b = _phase(ctx,rays,point,c,edge,depth)
                residue = (a+round(d*b-a)%d)*period/d
                if times:
                    residue = times[-1]+((residue-times[-1])%period or period)
                times.append(residue)
            start = times[0]
            x[6:9] = [(z+start*v+Q(1,2))%1-Q(1,2) for z,v in zip((c,0,c),x[:3])]
            # The older builder also replays here. Nothing leaves without
            # passing the exact caller's schedule, guards and tolerance.
            pair = x,tuple(t-start for t in times)
            if witness(p,*pair,ctx.bits):
                return pair
        depth *= 2
