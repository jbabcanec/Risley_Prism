"""Conservative arithmetic for continuous tracking and finite feedback certificates.

Distances are Euclidean unless explicitly identified as coordinate tolerances.
Rotor caps are in radians/s and radians/s^2. Planar equal-kick constructions
assume every intermediate phase is optically and aperture admissible.
"""

from fractions import Fraction as Q
from math import isqrt

PI_LOW = Q(103993, 33102)
PI_HIGH = Q(355, 113)


def sqrt_bounds(x, bits=64):
    x = Q(x)
    if x < 0 or bits < 1:
        raise ValueError("nonnegative radicand and positive precision required")
    unit = 1 << bits
    root = isqrt(x.numerator * unit**2 // x.denominator)
    lower = Q(root, unit)
    return lower, lower if lower**2 == x else Q(root + 1, unit)


def slew_time_upper(angle, omega, beta):
    """Rest-to-rest time upper bound for a single monotone angular displacement."""
    angle, omega = Q(angle), Q(omega)
    if angle < 0 or omega <= 0:
        raise ValueError("require nonnegative displacement and positive speed cap")
    if beta is None:
        return angle / omega
    beta = Q(beta)
    if beta <= 0:
        raise ValueError("the acceleration cap must be positive")
    if angle * beta <= omega**2:
        return 2 * sqrt_bounds(angle / beta)[1]
    return angle / omega + omega / beta


def planar_pair_speed_lower(epsilon, omega, beta):
    """Guaranteed speed on every disk of radius at most twice the kick amplitude."""
    epsilon = Q(epsilon)
    if epsilon < 0:
        raise ValueError("negative tolerance")
    period = slew_time_upper(PI_HIGH, omega, beta) + slew_time_upper(PI_HIGH / 2, omega, beta)
    return epsilon / (2 * period)


def circle_obstruction(epsilon, radius, omega, target_speed, target_accel, optical_radius,
                       field_radius, *, coordinate_error=False):
    """Certify a separating periodic path for any axially equivariant two-rotor optic.

    optical_radius is a certified LOWER bound on the largest output radius.
    Strict inequalities leave room for a smooth target start from rest.
    """
    err, r, w, v, a, exterior, field = map(
        Q, (epsilon, radius, omega, target_speed, target_accel, optical_radius, field_radius))
    if err < 0 or min(w, v, a, exterior, field) < 0 or r <= 0:
        raise ValueError("invalid radii, tolerance or motion budgets")
    et = err * sqrt_bounds(2)[1] if coordinate_error else err
    return et < r <= field and r + et < exterior and w * r < v and w**2 * r < a


def square_loop_obstruction(epsilon, corner_radius, omega, speed, target_accel,
                            optical_radius, field_radius):
    """Axis-aligned coordinate tolerance, Euclidean target speed and acceleration."""
    e, b, w, s, a, exterior, field = map(
        Q, (epsilon, corner_radius, omega, speed, target_accel, optical_radius, field_radius))
    if e < 0 or b <= 0 or min(w, s, a, exterior, field) < 0:
        raise ValueError("invalid radii, tolerance or motion budgets")
    diagonal = sqrt_bounds(2)[1] * e
    return (diagonal + b <= field and 2 * diagonal + b < exterior and
            s**2 < a * b and s > w * (4 * e / PI_LOW + b))


def invariant_anchors(candidates, neighbors, transitions):
    """Greatest fixed point on a finite, certified cell-and-motion library.

    candidates[cell] lists admissible acquired anchor IDs. neighbors[cell]
    overapproximates target cells reachable at the next clock tick. A directed
    transition record (cell, anchor, next_cell, next_anchor) has a separately
    checked continuous motor command and tube certificate. The return value
    is (surviving anchors, causal response table).
    """
    live = {cell: frozenset(ids) for cell, ids in candidates.items()}
    neighbors = {cell: frozenset(ids) for cell, ids in neighbors.items()}
    if set(neighbors) != set(live) or any(not group or not group.issubset(live)
                                          for group in neighbors.values()):
        raise ValueError("every cell needs a nonempty set of declared successor cells")
    successors = {}
    for cell, anchor, nxt, new_anchor in transitions:
        if (cell not in live or anchor not in live[cell] or nxt not in neighbors[cell] or
                new_anchor not in live[nxt]):
            raise ValueError("invalid transition endpoint")
        successors.setdefault((cell, anchor, nxt), set()).add(new_anchor)
    while True:
        response = {}
        updated = {}
        for cell, ids in live.items():
            keep = set()
            for anchor in ids:
                choices = {}
                for nxt in neighbors[cell]:
                    feasible = successors.get((cell, anchor, nxt), set()) & live[nxt]
                    if not feasible:
                        break
                    choices[cell, anchor, nxt] = next(iter(feasible))
                else:
                    keep.add(anchor)
                    response.update(choices)
            updated[cell] = frozenset(keep)
        if updated == live:
            return live, response
        live = updated
