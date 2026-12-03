"""Optional intersections for a previously certified atan source window.

The frozen broad_wedge_inverse kernel is not changed. The helper recomputes
only optical DIRECTION BOXES, never a record, and retains the supplied
certificate's angle denominator. All new bounds are intersected with the
old source window. No positional or wedge-gain bound is modified.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext


def sharpen_angle_source_window(certificate, *, monotone_directions=False):
    """Intersect equivalent final-source expressions on the same state box.

    The input must be a valid distance-normalized direct_wedge_gain_box
    certificate. Its physical/position denominator remains an external
    proved obligation. The returned source units are p/d, unchanged.
    """
    if (not certificate['gain_is_divided_by_distance']
            or certificate['angle_flattening_denominator_interval'] is None):
        raise ValueError('A normalized angle-transform certificate is required')
    ctx = DyadicContext(certificate['bits'])
    I = ctx.interval
    def interval(pair):
        return I(*map(F, pair))
    def positive(value, name):
        if value.lower <= 0:
            raise ValueError('Unresolved source-refinement margin: '+name)
        return value
    def square(value):
        lo, hi = value.lower, value.upper
        return I(0 if lo <= 0 <= hi else min(lo*lo, hi*hi), max(lo*lo, hi*hi))
    def intersect(*values):
        lo, hi = max(v.lower for v in values), min(v.upper for v in values)
        if lo > hi:
            raise ValueError('Inconsistent certified enclosures')
        return I(lo, hi)
    def corner(a, n, s):
        aa, nn, ss = I(a), I(n), I(s)
        cc, BB = (1-square(ss)).sqrt(), (nn*nn-square(aa)).sqrt()
        qq, TT = aa*cc+BB*ss, BB*cc-aa*ss
        RR = positive(1-square(qq), 'corner_exit').sqrt()
        return qq, aa+ss*(nn*nn-1)/(TT+RR)
    air = interval(certificate['beam_sine_interval'])
    prefix = I(1)
    ray_rows = []
    for index, (nbox, sbox) in enumerate(zip(certificate['glass_intervals'],
                                             certificate['effective_wedge_intervals'])):
        n, s = interval(nbox), interval(sbox)
        c = positive(1-square(s), 'face_vertical').sqrt()
        B = positive(n*n-square(air), 'glass_vertical').sqrt()
        T = positive(B*c-air*s, 'internal_normal')
        q = air*c+B*s
        endpoint_q = endpoint_u = None
        if monotone_directions:
            # q_a=T/B>0 and q_s=T/c>0. q_n has sign(s), so
            # these two corners enclose its entire rectangular domain.
            nlower = n.upper if s.lower < 0 else n.lower
            nupper = n.upper if s.upper > 0 else n.lower
            qlo, ulo = corner(air.lower, nlower, s.lower)
            qhi, uhi = corner(air.upper, nupper, s.upper)
            endpoint_q, endpoint_u = I(qlo.lower, qhi.upper), I(ulo.lower, uhi.upper)
            q = intersect(q, endpoint_q)
        R = positive(1-square(q), 'exit_TIR').sqrt()
        # This check precedes use of the outgoing derivative signs. It
        # proves the outgoing cosine positive on the ENTIRE input box.
        positive(q*s+R*c, 'forward_exit_vertical')
        Delta = (n*n-1)/(T+R)
        outgoing = air+s*Delta
        if monotone_directions:
            # U_a=VT/(BR)>0, U_s=V*Delta/(cR)>0,
            # U_n=n*s*V/(BR): same signed-index corner selection.
            outgoing = intersect(outgoing, endpoint_u)
        V = positive(1-square(outgoing), 'outgoing_vertical').sqrt()
        M = positive(1-s*q*Delta/(V*T), 'source_multiplier')
        prefix_before = prefix
        prefix = prefix*M
        ray_rows.append(dict(incoming=(air.lower, air.upper), q=(q.lower, q.upper),
            outgoing=(outgoing.lower, outgoing.upper), M=(M.lower, M.upper),
            monotone_corners_used=bool(monotone_directions)))
        air = outgoing
    V2 = square(V)
    candidates = (
        V2*prefix,
        V*R*B/T*prefix_before,
        (V2-s*q*Delta*V/T)*prefix_before,
    )
    numerator = positive(intersect(*candidates), 'intersected_source_numerator')
    denominator = positive(interval(certificate['angle_flattening_denominator_interval']),
                           'supplied_angle_denominator')
    old = interval(certificate['angle_flattened_source_gain_interval'])
    refined = positive(intersect(old, numerator/denominator), 'refined_source_gain')
    return dict(original_source_window=(old.lower, old.upper),
        refined_source_window=(refined.lower, refined.upper),
        equivalent_numerator_windows=tuple((v.lower, v.upper) for v in candidates),
        numerator_intersection=(numerator.lower, numerator.upper),
        unchanged_angle_denominator=(denominator.lower, denominator.upper),
        monotone_direction_envelopes=bool(monotone_directions), ray_boxes=tuple(ray_rows),
        source_window_never_widened=True, wedge_gain_windows_unchanged=True,
        original_positional_certificate_required=True,
        input_certificate_truth_not_reestablished_by_this_helper=True,
        source_coordinate='p/d', optical_record_evaluations=0)
