"""Construct feasible catalog records that defeat a fixed-output-precision YES certificate.

Run with python -S -B obstruction.py. The proof works for every candidate
scanner, including candidates different from the known generating witness.
"""

from fractions import Fraction as Q
from pathlib import Path
import sys

FULL18 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FULL18 / folder) for folder in (
    "realistic_yes_2026_11_18", "practical_2026_11_18", "total_decision_2026_11_18",
    "global_2026_11_18",
)]
from aperture import centerline_bound
from positive_radius import U, check_prior_inequalities, return_constant
from study import hardware_check
from timed_trace import trace, timed_result


def scanner(center=Q(1, 3)):
    """Two co-rotating stock wedges and a plane-parallel glass third slot."""
    chart = {"d": 100, "g": 8, "bx": 0, "by": center, "tx": 0, "ty": 0}
    for j in (1, 2, 3):
        chart.update({f"n{j}": Q(151509, 100000), f"p{j}": 0,
                      f"r{j}": Q(679, 10000) if j < 3 else 0,
                      f"v{j}": Q(1, 128) if j < 3 else 0})
    return chart


def postulated_motion_bound():
    """Full-prior two-endpoint bound per second, when both hits have norm <=9."""
    check_prior_inequalities()
    return 2 * Q(22, 7) * Q(7, 2) * U * return_constant()


def family(bits=256, *, distinct=False, contact=False, epsilon=Q(1, 100),
           center=Q(1, 3), extra_times=(1, 2, 3, 4, 5, 6, 7, 8, 9)):
    """Return the rational instance, its scanner, and a proven lower bound on source slack.

    The tested class of receipts must enclose each predicted screen coordinate
    in an interval with endpoints multiples of 2**(-bits). Per-coordinate
    data enclosures and perturbations below are exact rationals.
    """
    if type(bits) is not int or bits < 8:
        raise ValueError("use an integer precision of at least eight fractional bits")
    epsilon, center = Q(epsilon), Q(center)
    if not Q(1, 4) <= center <= Q(1, 2) or not 0 < epsilon <= Q(1, 10):
        raise ValueError("center or tolerance outside this construction")
    if distinct and contact:
        raise ValueError("the contact construction uses two readings at the same time")
    scale = 2**bits
    floor = Q((scale * center).__floor__(), scale)
    ceiling = floor + Q(1, scale)
    distance = min(center - floor, ceiling - center)
    if distance == 0:
        raise ValueError("choose a center outside the proposed dyadic grid")
    delta = Q(0) if contact else min(distance / 4, epsilon / 4)
    rate = postulated_motion_bound()
    step = delta / (4 * rate) if distinct else Q(0)
    times = [Q(0), step, *(Q(t) for t in extra_times), Q(10)]
    if distinct and len(times) != len(set(times)):
        raise ValueError("additional times must be distinct from one another and the anchors")
    chart = scanner(center)
    parts = hardware_check(chart, {"limit_hz": "5/72"})
    assert parts["all_active_wedges_within_30_arcsec"]
    assert parts["glass_matches_nominal_index"] and parts["rotors_within_selected_speed_limit"]
    assert parts["active_wedge_count"] == 2
    assert centerline_bound(chart) is not None

    # The ordinary 0.01 mm case uses observations rounded to 0.001 mm.
    # The executable tracer must resolve the free coordinates to better than
    # the tighter requested allowance when epsilon is small.
    for precision in (80, 128, 192, 256):
        result = trace(times, chart, precision)
        if result is None:
            continue
        outputs, _ = result
        widths = [v.upper - v.lower for hit in outputs for v in hit]
        if max(widths) <= epsilon / 2:
            break
    else:
        raise ArithmeticError("supplied tracer could not resolve the requested interior readings")
    quantum = min(Q(1, 1000), epsilon / 2)
    data = [tuple(quantum * round(v.midpoint / quantum) for v in row) for row in outputs]
    data[0] = (data[0][0], center - epsilon + delta)
    data[1] = (data[1][0], center + epsilon - delta)

    # F_y(0)=center exactly: zero launch y tilt and zero y-normal at every
    # face at t=0 preserve zero transverse y momentum and the launch y.
    assert chart["ty"] == 0 and all(chart[f"p{j}"] == 0 for j in (1, 2, 3))
    assert all(sum((max(abs(v.lower), abs(v.upper)))**2 for v in row) < 81
               for row in outputs[:2])
    assert all(sum((abs(a) + epsilon)**2 for a in row) < 81 for row in data[:2])
    assert 2 * Q(22, 7) * Q(7, 2) * U * step <= Q(1, 100)
    assert rate * step <= delta / 4
    assert abs(data[0][0] - data[-1][0]) > 2 * epsilon  # no constant hit
    # First measurement requires y <= center+delta < ceiling. The second
    # requires y >= center-delta > floor. Outward grid intervals that pass
    # therefore force y_1-y_0 >= ceiling-floor. The optical motion is smaller.
    assert floor < center - delta <= center + delta < ceiling
    assert rate * step < ceiling - floor
    minimum_slack = min(epsilon - (max(widths) + quantum) / 2, delta - rate * step)
    return times, data, epsilon, chart, minimum_slack


def check():
    for bits in (8, 80, 256):
        for distinct, contact in ((False, True), (False, False), (True, False)):
            times, pairs, eps, chart, slack = family(bits, distinct=distinct, contact=contact)
            assert (slack == 0) == contact
            if bits == 256:
                # This checks the old rectangle certificate even for an
                # oracle supplying the true hardware without any search.
                assert timed_result(times, pairs, eps, chart) is None
    times, pairs, eps, chart, slack = family(contact=True, center=Q(3, 10))
    assert slack == 0 and all((v*1000).denominator == 1 for row in pairs for v in row)
    assert timed_result(times, pairs, eps, chart) is None
    print("Stock membership, all-phase physicality, source feasibility, flat exclusion, "
          "and precision obstructions passed for three parametric families.")


if __name__ == "__main__":
    check()
