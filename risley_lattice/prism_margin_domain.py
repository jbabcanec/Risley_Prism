"""Outward conditional face intervals for a declared transmission margin.

This is a scalar domain contractor, not a record or inverse evaluator.
All indices and incoming directions remain variable over the supplied box.
See paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md for the chain theorem.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext


def common_margin_face_intervals(air_interval, index_interval,
        face_sine_cap, exit_margin_squared, *, bits=160):
    """Enclose exact allowed-face endpoints over a whole (air,index) box.

    Let Q=sqrt(1-delta). The hypothesis |air|<=Q is essential. Every
    exact incoming/index pair has a nonempty face interval containing 0.
    The universal interval is safe for every pair in the supplied box;
    the outer interval contains every face allowed by any such pair.
    Rounded endpoint uncertainty is kept explicit. The known feasible
    face value 0 is retained even at a common-margin boundary.
    """
    alo, ahi = map(F, air_interval)
    nlo, nhi = map(F, index_interval)
    h, delta = F(face_sine_cap), F(exit_margin_squared)
    if not -1 < alo <= ahi < 1:
        raise ValueError('Incoming air interval must lie strictly inside (-1,1)')
    if not F(13, 10) <= nlo <= nhi:
        raise ValueError('This branch proof requires index >= 13/10')
    if not 0 <= h <= F(1, 3):
        raise ValueError('This branch proof requires face sine cap <= 1/3')
    if not 0 < delta < 1:
        raise ValueError('The squared transmission margin must lie in (0,1)')
    if max(alo*alo, ahi*ahi) > 1-delta:
        raise ValueError('Incoming direction does not satisfy the common margin')
    ctx = DyadicContext(bits)
    I = ctx.interval
    Q = I(1-delta).sqrt()

    def endpoint(a, n, sign):
        # Exact formula s=(q*sqrt(n^2-a^2)-a*sqrt(n^2-q^2))/n^2.
        # Formal arcsine differences can exceed +/-pi/2; the small-face
        # branch theorem justifies intersection with [-h,h] even there.
        B = I(n*n-a*a).sqrt()
        D = I(n*n-(1-delta)).sqrt()
        raw = (sign*Q*B-I(a)*D)/I(n*n)
        if sign < 0:
            pair = (max(-h, raw.lower), min(F(0), max(-h, raw.upper)))
        else:
            pair = (max(F(0), min(h, raw.lower)), min(h, raw.upper))
        if pair[0] > pair[1]:
            raise ArithmeticError('Endpoint enclosure conflicts with its proved sign')
        return pair

    # In angle coordinates both endpoints decrease with a. The lower
    # endpoint increases with n; the upper decreases with n. Clipping
    # preserves these monotonicities. These four corners give exact
    # range extrema, up to the displayed outward arithmetic enclosure.
    lower_min = endpoint(ahi, nlo, -1)
    lower_max = endpoint(alo, nhi, -1)
    upper_min = endpoint(ahi, nhi, 1)
    upper_max = endpoint(alo, nlo, 1)
    universal = (lower_max[1], upper_min[0])
    outer = (lower_min[0], upper_max[1])
    return dict(
        air_interval=(alo, ahi), index_interval=(nlo, nhi),
        face_sine_cap=h, exit_margin_squared=delta,
        lower_endpoint_minimum_enclosure=lower_min,
        lower_endpoint_maximum_enclosure=lower_max,
        upper_endpoint_minimum_enclosure=upper_min,
        upper_endpoint_maximum_enclosure=upper_max,
        universal_safe_face_interval=universal,
        universal_interval_certified=universal[0] <= universal[1],
        possible_face_outer_interval=outer,
        every_exact_point_interval_contains_zero=True,
        common_outgoing_vertical_squared_margin_at_least=delta,
        outgoing_margin_applies_only_to_pairwise_admissible_or_universal_faces=True,
        outer_interval_is_not_a_universal_feasibility_guarantee=True,
        exact_endpoint_monotonicity_used=True,
        endpoint_enclosures_are_outward_rounded=True,
        universal_safe_interval_is_rounded_inward=True,
        scan_recovery_or_convergence_claim=False,
        optical_observation_evaluations=0, bits=bits)


def amplitude_interval_from_face_interval(face_interval, rotor_component,
        amplitude_cap):
    """Exact rational pullback s=A*u, including zero and negative u.

    This low-level operation accepts a certified face interval. It does
    not form rotor times or evaluate a scan. An empty pullback is None.
    """
    lo, hi = map(F, face_interval)
    u, cap = F(rotor_component), F(amplitude_cap)
    if lo > hi or not -1 <= u <= 1 or cap < 0:
        raise ValueError('Invalid face interval, rotor component, or amplitude cap')
    if not u:
        return (-cap, cap) if lo <= 0 <= hi else None
    first, second = lo/u, hi/u
    bounds = (max(-cap, min(first, second)), min(cap, max(first, second)))
    return bounds if bounds[0] <= bounds[1] else None
