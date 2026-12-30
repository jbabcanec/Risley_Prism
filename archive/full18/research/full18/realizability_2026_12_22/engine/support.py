"""Observation support for assigned December times. Preserve the original clock."""
from fractions import Fraction as Q
from math import isqrt

from .envelope import compression
from .guard_bounds import COST, MAX_H2, repair
from .problem import number, Problem
from .proof import FIELDS, witness


def select(p,margin=0):
    """Choose original row indices, bracketing bound (s²) and inner allowance.

    At zero margin the support preserves every coordinate maximum for the
    analytic extension. Omitted traversal guards must still be checked.
    At positive margin reserve one third for each of the reduced search,
    the coordinate envelope and the common traversal repair.
    """
    eta = number(margin)
    keep = set(compression(p,eta/3))
    if not keep or not eta:
        return tuple(sorted(keep)),Q(0),Q(0)
    h2 = min(MAX_H2,eta/(3*COST))
    ts = p.slots
    left = min(ts)
    span = max(ts)-left
    ratio = span**2/h2
    bins = 1+isqrt((ratio.numerator-1)//ratio.denominator) if span else 1
    ends = {}
    for i,t in enumerate(ts):
        k = min(bins-1,(t-left)*bins//span) if span else 0
        a,b = ends.get(k,(i,i))
        ends[k] = (i if t<ts[a] else a, i if t>ts[b] else b)
    for a,b in ends.values():
        keep.update((a,b))
    return tuple(sorted(keep)),h2,eta/3


def restrict(p,ids):
    if p.prior!="december" or not p.ordered or p.mode not in ("grid","timed"):
        raise ValueError("support reduction needs an assigned December clock")
    ts = p.slots
    if p.mode=="grid" and not p.legal_times(ts):
        raise ValueError("invalid grid duration")
    if not ids or any(type(i) is not int or not 0<=i<len(ts) for i in ids):
        raise ValueError("invalid support row")
    if any(a>=b for a,b in zip(ids,ids[1:])):
        raise ValueError("expected increasing original row indices")
    # Rebuilding a shorter grid would change its normalized clock.
    return Problem([p.points[i] for i in ids],p.epsilon,times=[ts[i] for i in ids])


def extend(target,cert,h2,*,uncapped=False):
    """Require a standalone proof on all original rows, even after repair."""
    x = tuple(number(cert["scanner"][k]) for k in FIELDS)
    clock = target.slots
    bits = cert["bits"]
    candidate = witness(target,x,clock,bits)
    if candidate or not h2:
        return candidate
    y = repair(x,h2)
    while True:
        candidate = witness(target,y,clock,bits)
        if candidate or not uncapped:
            return candidate
        bits *= 2
