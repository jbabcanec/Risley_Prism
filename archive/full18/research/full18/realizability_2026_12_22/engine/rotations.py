"""Interval rotor recurrence for exact rational replay, in input order."""

from fractions import Fraction


def _advance(pair, step, scale):
    # Angle addition, with outward rounding in I. Discarding correlations
    # only widens the enclosure. Each actual component belongs to [-1, 1].
    c, s = pair
    a, b = step
    return (c*a - s*b).clip(-scale, scale), (s*a + c*b).clip(-scale, scale)


def rotations(rays, times):
    """Yield one iterator of three (cos, sin) intervals per input row.

    Repeated adjacent times share an orientation. Nonzero differences
    must be exactly equal, including the sign, for the recurrence to run.
    A direct enclosure every twelfth advance limits interval growth.
    Nonuniform clocks and nonsingleton motor boxes use direct evaluation.
    Times and motor coordinates must already be integers or Fractions.
    """
    times = tuple(times)
    if not times:
        return
    if (any(type(t) not in (int, Fraction) for t in times) or
            any(type(x) not in (int, Fraction) for row in rays.motors for x in row)):
        raise TypeError("interval replay requires rational times and motors")
    uniform = all(v == w and p == q for v,w,p,q in rays.motors)
    dt, last = 0, times[0]
    for t in times:
        if t != last:
            if not dt:
                dt = t-last
            elif t-last != dt:
                uniform = False
                break
            last = t
    if not uniform:
        for t in times:
            yield rays.orientations(t, t)
        return

    step = tuple(rays.rot(v*dt) if v and dt else None for v,_,_,_ in rays.motors)
    scale, last, count = rays.ctx.S, None, 0
    for t in times:
        if t != last:
            if count % 12 == 0:
                state = tuple(rays.orientations(t, t))
            else:
                state = tuple(_advance(pair, delta, scale) if delta else pair
                              for pair, delta in zip(state, step))
            last = t
            count += 1
        yield iter(state)
