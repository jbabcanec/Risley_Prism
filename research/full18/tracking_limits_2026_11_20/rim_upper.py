"""A finite-tolerance speed obstruction at the triple's native field rim."""
from fractions import Fraction as Q
import json

from game import sqrt_bounds
from optical_tracking import CTX, ZERO, Jet, magnitude, outward, trace
from radial_optics import full_triple_field


def projection_curvature():
    """Enclose |d²x(q+tv)/dt²| for all q and all max-absolute v <= 1."""
    signed_unit = CTX.interval(-1, 1)
    # Along a straight phase line each rotor coordinate, its first derivative
    # and its second derivative belongs to [-1,1]. Their independent hulls
    # include every physical jet for every choice of the three phase rates.
    coordinate = Jet(signed_unit, (signed_unit, ZERO), (signed_unit, ZERO, ZERO))
    (screen_x, _), _ = trace([(coordinate, coordinate)] * 3, (0, 1, 2))
    return magnitude(screen_x.h[0])


def rim_obstruction(epsilon, initial_x_slack, horizon, target_accel, shaft_accel):
    """Upper bound from an inward start at maximum reach; None if inconclusive.

    initial_x_slack=0 requires exact acquisition. Setting it to epsilon also
    permits any initial pointing offset consistent with the coordinate tube.
    """
    eps, slack, t, A, gamma = map(Q, (epsilon, initial_x_slack, horizon,
                                       target_accel, shaft_accel))
    if not (0 <= slack <= eps and min(t, A, gamma) > 0):
        raise ValueError("requires a valid acquisition allowance and positive motion budgets")
    curv = projection_curvature()
    xloss = (sqrt_bounds(slack)[1] + sqrt_bounds(curv/2)[1]*gamma*t**2/2)**2
    # Accelerate to s from rest, cruise until t, then brake. The inward
    # displacement at t is s*t-s²/(2A), strictly increasing up to s=A*t.
    disc = (A*t)**2-2*A*(eps+xloss)
    if disc <= 0:
        return None
    speed = A*t-sqrt_bounds(disc)[0]
    (radius_lower, _), _ = full_triple_field()
    if speed >= A*t or speed*t >= 2*radius_lower:
        return None
    return dict(speed_upper=speed, max_projection_curvature=curv, time=t,
                projection_deficit_upper=xloss)


if __name__ == "__main__":
    proof = rim_obstruction(Q(1,100), 0, Q(11,50), 1, 1)
    if proof is None or proof["speed_upper"] >= Q(819,10000):
        raise ArithmeticError("inward departure did not establish its speed ceiling")
    print(json.dumps({k: outward(v, "up", 8) for k, v in proof.items()},indent=2))
