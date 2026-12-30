"""A certified speed ceiling for the stock triple from a timed break-away.

Target path.  Ramp from rest onto a circle of radius rc about the axis and keep the
constant speed s there, with s/rc above the shaft rate cap.  At a time T leave on an
arc of radius s^2/A curving away from the axis through the angle psi, then run straight
for the length ell, then brake to rest.  Speed never exceeds s and acceleration never
exceeds A.

Why no controller survives.  Write phi for the target bearing minus the angle of
shaft 1.  On the circle phi increases at a rate of at least s/rc - Omega > 0, and the
shaft history there does not depend on T.  Over the break-away, of duration tau, shaft 1
can end anywhere in an interval whose half length is at most Omega*tau - Omega^2/(2 Gamma)
and whose centre depends continuously on its rate at T.  By the intermediate value
theorem some T puts the centre of the resulting interval for phi exactly at pi.  At the
end of the break-away the spot is then within mu = half length + iota of the direction
opposite shaft 1 in the frame of shaft 1, where iota is the angle the tolerance subtends.
The interval cover below proves that every spot the instrument can produce in that
sector has radius below r2 - sqrt(2)*eps, so no admissible configuration is within
tolerance of the target.

All arithmetic is rational or outward dyadic.  Run from the repository root:
    python -B research/full18/tracking_boundary_2026_11_22/escape_upper.py
"""
from fractions import Fraction as Q
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tracking_limits_2026_11_20"))
import game                                      # noqa: E402
import optical_tracking as opt                   # noqa: E402
from optical_tracking import CTX, ONE, ZERO, Jet, magnitude   # noqa: E402
from radial_optics import full_triple_field      # noqa: E402

CARDINALS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _turn(pair, card):
    c, s = pair
    cx, cy = CARDINALS[card]
    return c * cx - s * cy, s * cx + c * cy


def enclose(cell):
    """Mean-value enclosure of the spot in the frame of shaft 1 over one angular cell.

    cell = ((card2, mid2, half2), (card3, mid3, half3)); shaft j has angle
    card_j * pi/2 + mid_j +- half_j.  Returns (xlo, xhi, ylo, yhi, r2hi).
    """
    (c2, m2, w2), (c3, m3, w3) = cell
    p2 = _turn(opt.control_angle(Q(0), m2, w2, 0), c2)
    p3 = _turn(opt.control_angle(Q(0), m3, w3, 1), c3)
    (x, y), _ = opt.trace(((Jet(ONE), Jet(ZERO)), p2, p3), (0, 1, 2))
    z2 = _turn(opt.rotate(Q(0), m2, Q(0)), c2)
    z3 = _turn(opt.rotate(Q(0), m3, Q(0)), c3)
    (xc, yc), _ = opt.trace(((ONE, ZERO), z2, z3), (0, 1, 2))
    d2, d3 = CTX.interval(-w2, w2), CTX.interval(-w3, w3)
    X = xc + x.d[0] * d2 + x.d[1] * d3
    Y = yc + y.d[0] * d2 + y.d[1] * d3
    xlo, xhi = max(X.lower, x.v.lower), min(X.upper, x.v.upper)
    ylo, yhi = max(Y.lower, y.v.lower), min(Y.upper, y.v.upper)
    rsq = x * x + y * y
    centre = (xc * xc + yc * yc).upper
    r2_mean = centre + magnitude(rsq.d[0]) * w2 + magnitude(rsq.d[1]) * w3
    r2_box = max(xlo * xlo, xhi * xhi) + max(ylo * ylo, yhi * yhi)
    return xlo, xhi, ylo, yhi, min(r2_mean, r2_box, rsq.v.upper)


def sector_reach_below(tangent, radius2, *, start=4, max_depth=16):
    """Prove: every spot with x < 0 and |y| <= tangent*|x| (frame of shaft 1) has
    squared radius below radius2.  Raises if a cell stays undecided at max_depth."""
    half = Q(4, 5) / start
    mids = [-Q(4, 5) + (2 * i + 1) * half for i in range(start)]
    stack = [(((c2, a, half), (c3, b, half)), 0)
             for c2 in range(4) for a in mids for c3 in range(4) for b in mids]
    cells, deepest = 0, 0
    while stack:
        cell, depth = stack.pop()
        cells += 1
        deepest = max(deepest, depth)
        xlo, xhi, ylo, yhi, r2hi = enclose(cell)
        if r2hi < radius2 or xlo >= 0:
            continue
        ymin = max(Q(0), ylo, -yhi)
        if ymin > tangent * (-xlo):
            continue
        if depth >= max_depth:
            raise ArithmeticError("a cell near the sector edge stayed undecided")
        (c2, m2, w2), (c3, m3, w3) = cell
        for a in (-1, 1):
            for b in (-1, 1):
                stack.append((((c2, m2 + a * w2 / 2, w2 / 2), (c3, m3 + b * w3 / 2, w3 / 2)), depth + 1))
    return dict(cells=cells, deepest=deepest)


def atan_bounds(m, terms=48):
    """Rational bounds for atan(m), 0 < m < 1, from the alternating series."""
    m = Q(m)
    if not 0 < m < 1:
        raise ValueError("expected 0 < m < 1")
    total, power = Q(0), m
    sums = []
    for k in range(terms):
        total += (-1) ** k * power / (2 * k + 1)
        sums.append(total)
        power *= m * m
    a, b = sums[-2], sums[-1]
    return min(a, b), max(a, b)


def breakaway(speed, circle_radius, half_tangent, straight, *, epsilon=Q(1, 100), omega=Q(2, 5),
              gamma=Q(1), target_accel=Q(1), replay_optics=True):
    """Certify that no controller tracks every target of speed at most `speed`."""
    s, rc, m, ell, eps, om, ga, A = map(Q, (speed, circle_radius, half_tangent, straight,
                                             epsilon, omega, gamma, target_accel))
    if not (s / rc > om and s * s / rc < A):
        raise ValueError("the circle must out-turn a shaft and stay inside the acceleration cap")
    rho = s * s / A
    cosp, sinp = (1 - m * m) / (1 + m * m), 2 * m / (1 + m * m)
    psi_lo, psi_hi = (2 * v for v in atan_bounds(m))
    xe = rc + rho * (1 - cosp) + ell * sinp
    ye = rho * sinp + ell * cosp
    r2_lo, r2_hi = game.sqrt_bounds(xe * xe + ye * ye)
    tau_hi = (rho * psi_hi + ell) / s
    if (rho * psi_lo + ell) / s < om / ga:
        raise ValueError("break-away shorter than the shaft reversal time; use the short-time formula")
    half_length = om * tau_hi - om * om / (2 * ga)
    root2 = game.sqrt_bounds(2)[1]
    u = root2 * eps / r2_lo
    iota = u / (1 - u * u)
    mu = half_length + iota
    if mu >= 1:
        raise ValueError("sector half angle outside the one-radian trigonometric chart")
    c, sn = opt.small_rotor(CTX, CTX.interval(mu))
    tangent = sn.upper / c.lower
    needed = r2_lo - root2 * eps
    (field_lo, _), _ = full_triple_field()
    if r2_hi + s * s / (2 * A) >= field_lo:
        raise ValueError("the braking run would leave the native field")
    report = dict(speed_mm_s=s, circle_radius_mm=rc, circle_rate_over_shaft_cap=s / rc / om,
                  circle_acceleration_mm_s2=s * s / rc, arc_radius_mm=rho, arc_angle_rad_upper=psi_hi,
                  straight_mm=ell, breakaway_seconds_upper=tau_hi, end_radius_mm_lower=r2_lo,
                  shaft_half_interval_rad_upper=half_length, tolerance_angle_rad_upper=iota,
                  sector_half_angle_rad_upper=mu, sector_tangent_upper=tangent,
                  spot_radius_needed_mm_lower=needed, field_radius_mm_lower=field_lo)
    if replay_optics:
        t0 = time.time()
        report.update(sector_reach_below(tangent, needed * needed))
        report["optics_seconds"] = round(time.time() - t0, 1)
    return report


CERTIFIED = dict(speed=Q(1073, 1000), circle_radius=Q(67049, 25000), half_tangent=Q(1467, 2000), straight=Q(1749, 1250))


if __name__ == "__main__":
    proof = breakaway(**CERTIFIED)
    out = {k: (opt.outward(v, "down" if k.endswith("_lower") else "up", 9) if isinstance(v, Q) else v)
           for k, v in proof.items()}
    print(json.dumps(out, indent=2))
