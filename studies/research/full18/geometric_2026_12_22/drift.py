"""Sharp bound for recurrence of a continuous path near an ordered target."""
from fractions import Fraction as Q
from . import repeat
from research.full18.realizability_2026_12_22.engine.proof import rational


def possible(points,epsilon,drift,*,metric="axis"):
    """Is some continuous path within epsilon and some long shift within drift?

    A long shift h lies in [D/2,D] for total duration D>0. At every t in
    [0,D-h] we require distance(C(t),C(t+h)) <= drift. This geometric
    decision has no optical or motor constraints. All lengths are in mm.
    """
    e,d = rational(epsilon), rational(drift)
    if min(e,d)<0:
        raise ValueError("allowances must be nonnegative")
    return repeat.fits(points,e+d/2,metric=metric)


def necessary_drift(points,epsilon,proof,*,metric="axis"):
    """Replay a periodic exclusion and return a strict lower bound in mm.

    For every long shift of any fitting scanner the maximum separation
    on its overlap is strictly greater than this value.
    """
    e = rational(epsilon)
    if e<0:
        raise ValueError("expected nonnegative allowance")
    floor = Q(proof["epsilon_mm"])
    if floor<e or not repeat.verify(points,floor,proof,metric=metric):
        raise ValueError("expected a valid exclusion at least as large as epsilon")
    return 2*(floor-e)
