"""Monotone direction envelopes for exact broad-angle positional gains.

Separate proposal copy: the original broad_wedge_inverse kernel is unchanged.

This module evaluates derivative BOXES, never sampled optical records. Each
effective face sine ranges independently over the supplied interval. A
positive branch margin is required throughout the box. Failure is an
inconclusive enclosure, not physical impossibility or non-identifiability.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext


def monotone_wedge_gain_box(glass_intervals, distance_interval, gap_interval,
        beam_sine_interval, wedge_sine_upper, source_interval=(-5, 5), *,
        bits=128, distance_normalized=True, effective_wedge_intervals=None,
        glass_gain_normalized=False):
    """Enclose exact dF/dXi and dF/dp for three independent face sines Xi.

    With distance_normalized=True the first outputs are (dF/dXi)/d.
    Position is propagated as F/d, and its source coordinate is p/d, so
    the returned source gain is STILL dF/dp. No actual distance is replaced
    by the middle of its box. Geometry/beam boxes can be subdivided outside
    this kernel; this function makes no contraction or recovery claim.
    If glass_gain_normalized is true, wedge column i is also divided by
    its own n_i^2-1 algebraically at creation, before interval propagation.
    The corresponding physical feature scale must multiply that factor
    back using the actual fixed glass index, not its interval midpoint.
    """
    if len(glass_intervals) != 3:
        raise ValueError('Expected three glass intervals')
    amax = F(wedge_sine_upper)
    if not 0 <= amax < 1:
        raise ValueError('Expected effective wedge sine bound in [0,1)')
    ctx = DyadicContext(bits)
    I = ctx.interval
    def interval(pair):
        if len(pair) != 2 or F(pair[0]) > F(pair[1]):
            raise ValueError('Expected ordered interval endpoints')
        return I(F(pair[0]), F(pair[1]))
    glass = tuple(interval(pair) for pair in glass_intervals)
    distance, gap = interval(distance_interval), interval(gap_interval)
    air, source = interval(beam_sine_interval), interval(source_interval)
    if min(value.lower for value in glass) <= 1 or distance.lower <= 0 or gap.lower < 0:
        raise ValueError('Invalid physical glass or geometry box')
    margins = {}
    def positive(value, name):
        margins[name] = min(margins.get(name, value.lower), value.lower)
        if value.lower <= 0:
            raise ValueError('Unresolved physical margin: '+name)
        return value
    def square(value):
        lo, hi = value.lower, value.upper
        return I(0 if lo <= 0 <= hi else min(lo*lo, hi*hi), max(lo*lo, hi*hi))
    def intersect(*values):
        lo, hi = max(v.lower for v in values), min(v.upper for v in values)
        if lo > hi:
            raise ValueError('Inconsistent exact direction enclosures')
        return I(lo, hi)
    def ray_corner(aa, nn, ss):
        ai, ni, si = I(aa), I(nn), I(ss)
        ci, Bi = (1-square(si)).sqrt(), (ni*ni-square(ai)).sqrt()
        qi, Ti = ai*ci+Bi*si, Bi*ci-ai*si
        Ri = positive(1-square(qi), 'corner_exit_TIR').sqrt()
        Ui, Vi = qi*ci-Ri*si, qi*si+Ri*ci
        return qi, Ui, Vi
    def delta_corner(nn, qq):
        ni, qi = I(nn), I(qq)
        denom = (ni*ni-square(qi)).sqrt()+(1-square(qi)).sqrt()
        return (ni*ni-1)/denom, 1/denom
    incoming_vertical = positive(1-square(air), 'incoming_vertical_squared').sqrt()
    scale = 1/distance if distance_normalized else I(1)
    thickness = 3*scale
    position = source*scale+6*scale*air/incoming_vertical
    original_air, original_vertical = air, incoming_vertical
    air_difference = I(0)
    flat_position = 6*scale*air/incoming_vertical
    centered_position = source*scale
    angle_sensitivities, position_sensitivities = [I(0)]*3, [I(0)]*3
    angle_numerators = None
    lengths = (gap*scale, gap*scale, I(1) if distance_normalized else distance)
    if effective_wedge_intervals is None:
        wedge_pairs = ((-amax, amax),)*3
    else:
        wedge_pairs = tuple(tuple(map(F, pair)) for pair in effective_wedge_intervals)
        if len(wedge_pairs) != 3 or any(len(pair) != 2 or not -amax <= pair[0] <= pair[1] <= amax for pair in wedge_pairs):
            raise ValueError('Effective wedge subboxes must lie inside the declared wedge box')
    transfers = []
    all_forward_branches_from_endpoints = True
    for index, (n, length) in enumerate(zip(glass, lengths)):
        label = str(index+1)+'/'
        s = interval(wedge_pairs[index])
        c = positive(1-square(s), label+'face_cosine_squared').sqrt()
        Vin = positive(1-square(air), label+'incoming_vertical_squared').sqrt()
        B = positive(n*n-square(air), label+'glass_vertical_squared').sqrt()
        q = air*c+B*s
        T = positive(B*c-air*s, label+'internal_normal')
        # T>0 establishes q_a,q_s>0 across this complete rectangle.
        # The n derivative has sign(s), so only these two corners are
        # needed. The same extrema apply to outgoing angle theta.
        n_at_lower = n.upper if s.lower < 0 else n.lower
        n_at_upper = n.upper if s.upper > 0 else n.lower
        qlo, ulo, vlo = ray_corner(air.lower, n_at_lower, s.lower)
        qhi, uhi, vhi = ray_corner(air.upper, n_at_upper, s.upper)
        q = intersect(q, I(qlo.lower, qhi.upper))
        R = positive(1-square(q), label+'exit_TIR_margin').sqrt()
        T = intersect(T, positive(n*n-square(q), label+'internal_normal_squared').sqrt())
        # Delta increases with n and |q|, whereas 1/(T+R) decreases
        # with n and increases with |q|. Intersect before propagation.
        qabslo = F(0) if q.lower <= 0 <= q.upper else min(abs(q.lower), abs(q.upper))
        qabshi = max(abs(q.lower), abs(q.upper))
        dlow, _ = delta_corner(n.lower, qabslo)
        dhigh, _ = delta_corner(n.upper, qabshi)
        _, unitlow = delta_corner(n.upper, qabslo)
        _, unithigh = delta_corner(n.lower, qabshi)
        inverse_TR = intersect(1/(T+R), I(unitlow.lower, unithigh.upper))
        Delta = intersect((n*n-1)*inverse_TR, I(dlow.lower, dhigh.upper))
        outgoing = air+s*Delta
        # theta=asin(q)-asin(s) lies in(-pi,pi). Positive cosine at
        # BOTH angle extrema puts the entire interval inside(-pi/2,pi/2),
        # so sin(theta) is increasing and its endpoint range is valid.
        endpoint_vertical_lower = min(vlo.lower, vhi.lower)
        if endpoint_vertical_lower > 0:
            forward_vertical = I(endpoint_vertical_lower, 1)
        else:
            all_forward_branches_from_endpoints = False
            forward_vertical = positive(q*s+R*c, label+'fallback_forward_exit_vertical')
        outgoing = intersect(outgoing, I(ulo.lower, uhi.upper))
        vertical = intersect(positive(1-square(outgoing), label+'outgoing_vertical_squared').sqrt(),
                             forward_vertical, q*s+R*c)
        # The positive-branch identities also prove source positivity.
        positive(vertical, label+'forward_exit_vertical')
        positive(T/(B*c), label+'propagation_denominator')
        M_minus_one = -s*q*Delta/(vertical*T)
        M = 1+M_minus_one
        positive(M, label+'source_multiplier')
        B0 = positive(n*n-square(original_air), label+'flat_glass_vertical_squared').sqrt()
        flat_Q = flat_position+thickness*original_air/B0
        glass_tangent_difference = air_difference*(1/B+original_air*(air+original_air)/(B*B0*(B+B0)))
        Q = flat_Q+centered_position+thickness*glass_tangent_difference
        centered_exit = (M*centered_position+M_minus_one*flat_Q
                         +M*thickness*glass_tangent_difference)
        # dM/da has an explicit factor s: no cancellation of order-one
        # logarithmic derivatives is entrusted to interval subtraction.
        Ma = -s*Delta/(B*vertical*T)*(T+q*q/R
                +q*outgoing*T/(R*vertical)+q*q/T)
        Ua = 1+s*q*Delta/(B*R)
        vertical_ratio = 1+s*Delta*(outgoing+air)/(vertical*(Vin+vertical))
        tangent_transfer = Ua*vertical_ratio*vertical_ratio*vertical_ratio
        derivative_Delta = inverse_TR if glass_gain_normalized else Delta
        tangent_wedge_derivative = derivative_Delta*(1+s*q/(c*R))/(vertical*vertical*vertical)
        contact = B/T*(s+q*R*vertical/T)
        angle_transfer = Ua*vertical_ratio
        angle_wedge_derivative = derivative_Delta/(c*R)
        vertical_square = square(vertical)
        small_air_term = (M*thickness*n*n/(B*B*B)+Q*Ma)*Vin
        next_angles, next_positions, numerators = [], [], []
        for which in range(3):
            own = I(1 if which == index else 0)
            angle_next = angle_transfer*angle_sensitivities[which]+own*angle_wedge_derivative
            exit_derivative_small = M*position_sensitivities[which]+small_air_term*angle_sensitivities[which]
            next_angles.append(angle_next)
            next_positions.append(exit_derivative_small+(
                length*angle_next-own*Q*contact*angle_wedge_derivative)/vertical_square)
            # At the final unit-length screen propagation, this equals
            # V_final^2 d(F/d)/dXi without ever forming its secant square.
            numerators.append(angle_next+vertical_square*exit_derivative_small
                              -own*Q*contact*angle_wedge_derivative)
        angle_sensitivities, position_sensitivities = next_angles, next_positions
        if index == 2:
            angle_numerators = numerators
        transfers.append(dict(n=n, B=B, q=q, T=T, R=R, Delta=Delta, s=s, c=c,
            outgoing=outgoing, vertical=vertical, M=M, Ma=Ma, Ua=Ua,
            Vin=Vin, tangent_transfer=tangent_transfer,
            tangent_wedge_derivative=tangent_wedge_derivative,
            Q=Q, length=length, contact=contact))
        position = Q*M+length*outgoing/vertical
        outgoing_difference = air_difference+s*Delta
        tangent_difference = outgoing_difference*(1/vertical+original_air*(
            outgoing+original_air)/(vertical*original_vertical*(vertical+original_vertical)))
        centered_position = centered_exit+length*tangent_difference
        flat_position = flat_Q+length*original_air/original_vertical
        air_difference = outgoing_difference
        air = outgoing
    # Z=dF_downstream/dposition, J=dF_downstream/dair_tangent. Tangent
    # coordinates make flat-prism propagation exactly one and avoid
    # interval cancellation between repeated vertical cubes.
    Z, J = I(1), I(0)
    gains = [None]*3
    for index in (2, 1, 0):
        tr = transfers[index]
        n, B, Vin = (tr[key] for key in ('n', 'B', 'Vin'))
        M, Ma, Q, length = (tr[key] for key in ('M', 'Ma', 'Q', 'length'))
        gains[index] = (Z*(length-Q*tr['contact'])+J)*tr['tangent_wedge_derivative']
        ratio = Vin/B
        J = (Z*length+J)*tr['tangent_transfer']+Z*(
            M*thickness*n*n*ratio*ratio*ratio+Q*Ma*Vin*Vin*Vin)
        Z = Z*M
    angle_gains = angle_source = angle_denominator = None
    if distance_normalized:
        last = transfers[-1]
        V, U = last['vertical'], last['outgoing']
        V2 = square(V)
        # F/d-flat_offset = outgoing_tangent + centered_exit. The
        # cancellation V^2+U^2=1 is performed BEFORE interval evaluation.
        denominator = positive(1+2*U*V*centered_exit+V2*square(centered_exit),
                               'angle_flattening_denominator')
        angle_gains = tuple((value.lower, value.upper) for value in (v/denominator for v in angle_numerators))
        transformed_source = V2*Z/denominator
        angle_source = (transformed_source.lower, transformed_source.upper)
        angle_denominator = (denominator.lower, denominator.upper)
    return dict(
        effective_wedge_sine_upper=amax,
        effective_wedge_gain_intervals=tuple((v.lower, v.upper) for v in gains),
        source_gain_interval=(Z.lower, Z.upper),
        angle_flattened_wedge_gain_intervals=angle_gains,
        angle_flattened_source_gain_interval=angle_source,
        angle_flattening_denominator_interval=angle_denominator,
        angle_transform='atan(F/d - zero_source_flat_upstream_offset/d)',
        angle_source_coordinate='p/d',
        angle_common_final_vertical_square_cancelled=True,
        gain_is_divided_by_distance=bool(distance_normalized),
        monotone_q_and_outgoing_endpoints_used=True,
        exact_Delta_and_normalized_Delta_range_intersections_used=True,
        positive_forward_branch_proved_at_angle_extrema=all_forward_branches_from_endpoints,
        natural_forward_branch_fallback_used=not all_forward_branches_from_endpoints,
        gain_is_divided_by_own_glass_squared_minus_one=bool(glass_gain_normalized),
        glass_normalization_must_use_actual_fixed_hardware=True,
        source_gain_is_raw_dF_dp=True,
        effective_wedge_intervals=wedge_pairs,
        entire_effective_wedge_cube_enclosed=effective_wedge_intervals is None,
        caller_must_prove_subbox_cover=effective_wedge_intervals is not None,
        source_interval=tuple(map(F, source_interval)),
        glass_intervals=tuple(tuple(map(F, pair)) for pair in glass_intervals),
        distance_interval=tuple(map(F, distance_interval)),
        gap_interval=tuple(map(F, gap_interval)),
        beam_sine_interval=tuple(map(F, beam_sine_interval)),
        physical_margins=margins, minimum_physical_margin=min(margins.values()),
        strictly_positive_wedge_gains=all(value.lower > 0 for value in gains),
        strictly_positive_source_gain=Z.lower > 0,
        bits=bits, small_wedge_Taylor_truncation_used=False,
        uniform_contraction_or_recovery_proved=False,
        optical_record_evaluations=0)
