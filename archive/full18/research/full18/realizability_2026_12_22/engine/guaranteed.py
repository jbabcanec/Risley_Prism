"""Exact free-time disk fallbacks, independent of floating-point proposals.

guaranteed(p) returns rational (scanner, times) for a December Problem with
free exposure times, positive tolerance, radii <= 162 mm and sufficient
duration. Either row ordering is accepted. None means outside that guarantee.
The reference construction refines its arithmetic until replay succeeds.
No wall-clock budget is enforced inside this fallback.
"""
from fractions import Fraction as Q
from math import ceil


def guaranteed(p):
    """Use the two-active-wedge bound through 78 mm, three beyond."""
    if p.prior != "december" or p.mode != "free" or p.epsilon <= 0 or not p.points:
        return None
    if any(x*x + y*y > 78**2 for x, y in p.points):
        from .wide_exact import construct
        return construct(p)
    period = Q(2, 7)*ceil(200/p.epsilon)
    if p.deadline is not None and p.deadline < (len(p.points)-1)*period:
        return None
    # Allow both the repository package and top-level engine entry point.
    if __package__ and "." in __package__:
        from ..disk import build
    else:
        from disk import build

    program = build(p.points, p.epsilon)
    # Pick up at the first accepted exposure. Adding or removing an entire
    # period rotates every element an integer number of turns. Take the
    # smallest strictly positive lift after the preceding point.
    start = program.times[0]
    phases = tuple((v*start + Q(1, 2)) % 1 - Q(1, 2) for v in program.speeds)
    x = (*program.speeds, *program.slopes, *phases, *(Q(31, 20),)*3,
         Q(200), Q(1, 2), *(Q(0),)*4)
    times = [Q(0)]
    for a, b in zip(program.times, program.times[1:]):
        times.append(times[-1] + ((b-a) % period or period))
    return x, tuple(times)
