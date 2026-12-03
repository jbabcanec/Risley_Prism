"""Exact inverse of one transmitted prism's direction relation.

This is a direction-pair enclosure, not a scan inverse. Input/output ray
directions must already be supplied; a screen record does not supply the
three intermediate directions. No optical records are evaluated here.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext


def inverse_direction_box(index_interval, incoming_sine_interval,
                          outgoing_sine_interval, *, bits=160):
    """Enclose the unique face sine on a complete forward-branch box.

    A failure of an interval margin is inconclusive; it is not a proof
    that every direction pair in the box is physically inadmissible.
    The refractive index remains a continuous input, with no glass lookup.
    """
    ctx = DyadicContext(bits)
    I = ctx.interval

    def box(pair):
        lo, hi = map(F, pair)
        if lo > hi:
            raise ValueError('Unordered input interval')
        return I(lo, hi)

    def square(x):
        lo, hi = x.lower, x.upper
        return I(0 if lo <= 0 <= hi else min(lo*lo, hi*hi),
                 max(lo*lo, hi*hi))

    margins = {}

    def positive(x, name):
        margins[name] = x.lower
        if x.lower <= 0:
            raise ValueError('Unresolved inverse branch margin: '+name)
        return x

    n, a, u = map(box, (index_interval, incoming_sine_interval,
                        outgoing_sine_interval))
    positive(n-1, 'index_contrast')
    Vin = positive(1-square(a), 'incoming_vertical_squared').sqrt()
    V = positive(1-square(u), 'outgoing_vertical_squared').sqrt()
    B = positive(square(n)-square(a), 'glass_vertical_squared').sqrt()
    d = u-a
    e = positive(B-V, 'face_cosine_numerator')
    L = positive(square(d)+square(e), 'direction_chord_squared').sqrt()
    H = positive(B*V+a*u-1, 'exit_normal_numerator')
    s, c = d/L, e/L
    R = H/L
    # T=(n²-a*u-B*V)/L = R+L. Use the latter exact identity so a
    # broad continuous index interval does not lose the n²−n dependency.
    T = R+L
    q = (B*u-a*V)/L
    # The proven expressions avoid any division by the exit normal R.
    angular_out = R/L
    angular_in = -(Vin*T)/(B*L)
    angle_index = -(n*s)/(B*L)
    angle_out_sine = R/(V*L)
    angle_in_sine = -T/(B*L)
    source_multiplier = B*R/(V*T)

    def endpoints(x):
        return x.lower, x.upper

    return dict(status='CERTIFIED_DIRECTION_BOX',
        index_interval=tuple(map(F, index_interval)),
        incoming_sine_interval=tuple(map(F, incoming_sine_interval)),
        outgoing_sine_interval=tuple(map(F, outgoing_sine_interval)),
        face_sine_interval=endpoints(s), face_cosine_interval=endpoints(c),
        chord_interval=endpoints(L),
        internal_face_tangential_interval=endpoints(q),
        internal_face_normal_interval=endpoints(T),
        exit_face_normal_interval=endpoints(R),
        face_angle_derivative_outgoing_angle=endpoints(angular_out),
        face_angle_derivative_incoming_angle=endpoints(angular_in),
        face_angle_derivative_index=endpoints(angle_index),
        face_angle_derivative_outgoing_sine=endpoints(angle_out_sine),
        face_angle_derivative_incoming_sine=endpoints(angle_in_sine),
        source_multiplier_interval=endpoints(source_multiplier),
        universal_each_angular_partial_upper=1/(F(index_interval[0])-1),
        branch_margins=margins,
        independent_direction_pairs_required=True,
        full_scan_recovery_supplied=False,
        optical_record_evaluations=0, bits=bits)
