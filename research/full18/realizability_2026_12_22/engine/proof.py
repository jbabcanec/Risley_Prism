"""Exact conversion and verification of a full physical witness."""
from fractions import Fraction as Q

from .bounds import Impossible, Wide, Rays, arithmetic, in_prior
from .problem import number
from .rotations import rotations

FIELDS = ("v1_hz","v2_hz","v3_hz","r1","r2","r3",
          "phase1_turns","phase2_turns","phase3_turns","n1","n2","n3",
          "screen_mm","gap_mm","tx","ty","bx_mm","by_mm")


def rational(x):
    # Preserve exact integers and fractions. Convert NumPy scalars explicitly.
    return number(x.item() if hasattr(x,"item") else x)


def replay(p, x, times, bits):
    """Maximum certified coordinate error, or None. No numerical fit is trusted."""
    if not p.legal_times(times):
        return None
    ctx = arithmetic(bits)
    if not in_prior(x,p.prior,ctx):
        return None
    if not times:
        return Q(0)
    if not any(x[3:6]+x[14:16]):
        # A normal ray in parallel slabs. All guards strict for these priors.
        err = max(abs(a-b) for row in p.points for a,b in zip(row,x[-2:]))
        return err if err <= p.epsilon else None
    rays = Rays(tuple((v,v) for v in x),p.prior,ctx)
    err = Q(0)
    cached = {} if p.mode=="timed" and len(set(times))<len(times) else None
    try:
        for t, point, orient in zip(times,p.points,rotations(rays,times),strict=True):
            if cached is not None and t in cached:
                pos = cached[t]
            else:
                pos = rays.trace(orient,strict=True)
                if cached is not None:
                    cached[t] = pos
            for a,band in zip(point,pos):
                # One rational division per coordinate. Take both endpoints.
                mid = a.numerator*ctx.S
                d = a.denominator
                num = max(mid-d*band.l,d*band.h-mid)
                if num*err.denominator > err.numerator*ctx.S*d:
                    err = Q(num,ctx.S*d)
                    if err > p.epsilon:
                        return None
    except (Wide,Impossible):
        return None
    return err


def witness(p,x,times,bits=80):
    x = tuple(map(rational,x))
    times = tuple(map(rational,times))
    err = replay(p,x,times,bits)
    if err is None:
        return None
    return dict(kind="scanner",bits=bits,scanner=dict(zip(FIELDS,map(str,x))),
                timestamps=list(map(str,times)),max_error_upper_mm=str(err))


def flat(p):
    """Solve the centered parallel-slab subproblem, including equality."""
    offset = [] if p.points else [0,0]
    for column in zip(*p.points):
        lo = max(Q(-5), max(column)-p.epsilon)
        hi = min(Q(5), min(column)+p.epsilon)
        if lo > hi:
            return None
        offset.append((lo+hi)/2)
    times = p.slots
    if times is None:
        step = Q(1) if p.deadline is None else p.deadline/max(1,len(p.points)-1)
        times = [i*step for i in range(len(p.points))]
    return witness(p,[0]*9+[Q(3,2)]*3+[100,5,0,0]+offset,times)
