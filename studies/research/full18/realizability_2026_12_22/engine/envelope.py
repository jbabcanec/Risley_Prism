"""Compress December coordinate inequalities on an assigned clock.

If S = compression(p, delta), then for every common scanner and each
signed coordinate, max_all(s*(F-y)) <= max_S(s*(F-y)) + delta, using
the analytic continuation of the optical map on the original p.slots.
The zero-loss choice is exact. No transmission or travel guard is deleted
by this lemma. The caller still needs the original timing and guard tests.

Use the uniform derivative bounds from exclude.py and exclusion.md.
Only rational arithmetic enters the envelope construction.
"""
from math import isqrt

from .exclude import DERIVATIVE
from .problem import number


L, M = DERIVATIVE[1:3]


def _upper(lines):
    """Upper envelope of x*p+b in ascending x. Break ties to the right."""
    hull = []
    for x,b,i in lines:
        if hull and hull[-1][0] == x:
            if hull[-1][1] >= b:
                continue
            hull.pop()
        while hull:
            prev,offset,_,start = hull[-1]
            cross = (offset-b)/(x-prev)
            if start is None or cross > start:
                break
            hull.pop()
        hull.append((x,b,i,cross if hull else None))
    return hull


def _active(hull,lower,upper):
    """Report each winner and its first winning slope in the closed range."""
    for j,(x,_,i,start) in enumerate(hull):
        if start is not None and start > upper:
            break
        if j+1 < len(hull) and hull[j+1][3] <= lower:
            continue
        yield x,i,lower if start is None or start < lower else start


def _select(lines,span,width,q):
    winners = _active(_upper(lines),-L,width-L)
    if q is None or not span:
        yield from (i for _,i,_ in winners)
        return
    # Each first-win event lies in one time by slope cell. Both bin
    # indices are nondecreasing, so at most 2*q-1 cells are visited.
    # Keep the LAST event per cell. A discarded winner stops winning
    # before this representative begins, within that same slope bin.
    last = index = None
    for x,i,start in winners:
        cell = (min(q-1,x*q//span),min(q-1,(start+L)*q//width))
        if last is not None and cell != last:
            yield index
        last,index = cell,i
    if last is not None:
        yield index


def compression(p,delta=0):
    """Return sorted original row indices, with no reassignment of clocks.

    For delta>0 and span T, q=max(1,ceil(sqrt((2*L+M*T)*T/delta)))
    gives at most 4*(2*q-1) rows. The algorithm never enumerates the grid.
    Cost O(m log m) rational operations, O(m) storage for m observations.

    For sign s, G(x)=s*F(t_min+x)+M*x*x/2 is convex with derivative
    in [-L,L+M*T]. A tangent at row i with slope a gives an upper bound
    on its residual via row j plus the support difference of the lines
    x*a-s*y-M*x*x/2. Keeping all envelope winners makes that difference
    nonpositive. Thinning loses at most one cell width times one cell
    height, from comparing a winner at a to the retained winner at the
    latter's first winning slope.
    """
    delta = number(delta)
    if delta < 0:
        raise ValueError("delta must be nonnegative")
    if p.prior != "december" or p.mode not in ("timed","grid") or not p.ordered:
        raise ValueError("coordinate compression requires an assigned December clock")
    slots = p.slots
    if not slots:
        return ()
    first = min(slots)
    span = max(slots)-first
    width = 2*L+M*span
    q = None
    if delta and span:
        area = width*span/delta
        q = 1+isqrt((area.numerator-1)//area.denominator)
    centers = [t-first for t in slots]
    offsets = [M*x*x/2 for x in centers]
    order = sorted(range(len(slots)),key=centers.__getitem__)
    selected = set()
    for axis in (0,1):
        for sign in (-1,1):
            lines = ((centers[i],-sign*p.points[i][axis]-offsets[i],i) for i in order)
            selected.update(_select(lines,span,width,q))
    return tuple(sorted(selected))
