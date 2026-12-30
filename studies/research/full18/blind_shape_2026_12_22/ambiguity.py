"""Exactly the same radius-3 mm circle using one, two or three active wedges."""
from fractions import Fraction as Q
from research.full18.realizability_2026_12_22.engine.bounds import (
    arithmetic,in_prior,Rays,
)


def enclose(n):
    if type(n) is not int or n not in (1,2,3):
        raise ValueError("expected one, two or three")
    # Every active wedge aligns, so every transverse position and direction
    # at phase zero points along +x. The scan is a rigid rotation thereof.
    pad=[Q(0)]*(3-n)
    x=([Q(1,8)]*n+pad+[Q(2,25*n)]*n+pad+[Q(0)]*3+
       [Q(3,2)]*n+[Q(1)]*(3-n)+[Q(20),Q(4)]+[Q(0)]*4)
    ctx=arithmetic(104)
    def spot(d):
        x[12]=Q(d)
        if not in_prior(x,"december",ctx):
            raise ValueError("outside December prior")
        ray=Rays([(v,v) for v in x],"december",ctx)
        a,b=ray.trace(ray.orientations(Q(0),Q(0)),strict=True)
        # Exact y=0 follows algebraically, including interval trig rounding.
        if not b.l<=0<=b.h:
            raise ArithmeticError("axis inconsistency")
        return a
    left,right=spot(20),spot(200)
    if not 0<left.l<=left.h<3*ctx.S<right.l:
        raise ArithmeticError("failed to bracket target radius")
    # The last air flight is affine in d with a strictly positive slope.
    d=20+180*(3-left)/(right-left)
    if not 20*ctx.S<d.l<=d.h<200*ctx.S:
        raise ArithmeticError("unexpected interpolation enclosure")
    return Q(d.l,ctx.S),Q(d.h,ctx.S)


if __name__=="__main__":
    for count in (1,2,3):
        a,b=enclose(count)
        print(count,"active, screen distance approx",float((a+b)/2),"mm")
