"""Exact low-dimensional cover certifying interior refraction from screen radius."""

from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt

SCALE = 1 << 28
U, K, N = Q(13,40), Q(93,200), Q(9,5)
TRIGGER = Q(47,50)


def sqrt_interval(x):
    k = isqrt((x.numerator*SCALE*SCALE)//x.denominator)
    return Q(k,SCALE), Q(k+1,SCALE)


@lru_cache(maxsize=2048)
def transverse(z):
    return sqrt_interval(1-z[1]**2)[0], sqrt_interval(1-z[0]**2)[1]


def projection(start, end, chord):
    # Along the initial transverse direction. The numerator may be negative
    # in a very coarse box, so divide using the matching signed endpoint.
    num = start[0]**2 + end[0]**2-chord**2
    return max(start[0]-chord, num/(2*(start[1] if num>=0 else start[0])))


def disjoint(a,b,d):
    return a[0] > b[1]+d or b[0] > a[1]+d


def excluded(stage,box):
    initial, z = box[:2]
    s = initial[0]
    h = sqrt_interval(N*N-s*s)[1]
    after = transverse(z)
    chord = min(K,U*(h-z[0]))
    if disjoint(initial,after,chord):
        return True
    next_projection = projection(initial,after,chord)
    if next_projection <= 0:
        return False
    if stage == 1:
        last_z = box[2]
        last = transverse(last_z)
        glass = sqrt_interval(N*N-1+z[1]**2)[1]
        last_chord = min(K,U*(glass-last_z[0]))
        if disjoint(after,last,last_chord) or disjoint(initial,last,chord+last_chord):
            return True
        last_projection = max(next_projection-last_chord, projection(initial,last,chord+last_chord))
        # Launch before the trigger and the two early glass/air blocks.
        prefix = -Q(283,40) + 6*(s-K) + 5*(s-K)/N + 5*min(s/h,next_projection/z[1])
        before_last, radius = next_projection/glass, 24
    else:
        last_z, last_projection = z, next_projection
        # TRIGGER > 2K. Each term in this prefix points forward along e.
        prefix = -Q(283,40) + 6*(s-2*K) + 5*(s-2*K)/N + 5*(s-K)/N
        before_last, radius = s/h, 34
    if last_projection <= 0:
        return False
    base = min(before_last,last_projection/last_z[1])
    air = (50-U*radius)/Q(263,250)
    return prefix + 53*base + air*(last_projection-last_z[1]*base) > radius


@lru_cache(maxsize=2)
def cover(stage):
    if stage not in (1,2):
        raise ValueError("expected first or second tilted exit")
    initial = ((TRIGGER,Q(1)),) + ((Q(0),Q(1)),)*(3-stage)
    pending = [initial]
    leaves = 0
    while pending:
        box = pending.pop()
        if excluded(stage,box):
            leaves += 1
            continue
        k = max(range(len(box)),key=lambda j:box[j][1]-box[j][0])
        lo,hi = box[k]
        if hi-lo < Q(1,2**16):
            raise ArithmeticError("radius proof did not cover the parameter interval")
        mid = (lo+hi)/2
        pending.extend(box[:k]+(b,)+box[k+1:] for b in ((lo,mid),(mid,hi)))
    if not (1-TRIGGER**2 > Q(17,50)**2 and
            1-TRIGGER**2 > (Q(7,200)+U*TRIGGER)**2):
        raise ArithmeticError("invalid axial or normal floor")
    return leaves


if __name__ == "__main__":
    for i in (1,2):
        print("Exit", i, "certified boxes", cover(i))
