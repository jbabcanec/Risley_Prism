"""Whole-box obstruction to nonexpansive prefix clipping at fifteen degrees.

Only continuum effective-state/parameter envelopes and symbolic identities
are evaluated. No rotor-time sequence, observation record, screen coordinate,
physical inverse iteration, or optical case search is evaluated.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext


def encoded(value):
    if isinstance(value, F):
        return {'exact': str(value), 'approx': float(value)}
    if isinstance(value, dict):
        return {k: encoded(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encoded(v) for v in value]
    return value


def symbolic_controls():
    import sympy as S
    a, B, s, c, q, T, R, V, n = S.symbols('a B s c q T R V n')
    # Direct chain rule gives q_a=T/B and q_s=T/c. A constant-q
    # boundary therefore obeys ds/da=-c/B without a critical reciprocal.
    checks = {
        'q_a': S.cancel(c-a*s/B-(B*c-a*s)/B) == 0,
        'q_s': S.cancel(B-a*s/c-(B*c-a*s)/c) == 0,
        'constant_q_boundary_derivative': S.cancel(-(T/B)/(T/c)+c/B) == 0,
    }
    # b=q*c-R*s, q_s=T/c, R_s=-q*T/(c*R), c_s=-s/c.
    b_s = T-q*s/c+q*T*s/(c*R)-R
    checks['outgoing_face_sine_derivative'] = (
        S.cancel(b_s-(q*s+R*c)*(T-R)/(c*R)) == 0)
    # b_a=q_a*c-R_a*s and R_a=-q*T/(B*R).
    checks['outgoing_input_sine_derivative'] = (
        S.cancel(T*c/B+q*T*s/(B*R)-(q*s+R*c)*T/(B*R)) == 0)
    k, d = S.symbols('k d', positive=True)
    checks['clipping_expansion_identity'] = (
        S.expand(d*d+(k*d)**2-(1+k*k)*d*d) == 0)
    # The common-margin face endpoints have signed curvature regardless
    # of the input-air sign. This yields a convex local (a,s) domain.
    Q = S.symbols('Q', positive=True)
    root = S.sqrt(n*n-a*a)
    D = S.sqrt(n*n-Q*Q)
    plus = (Q*root-a*D)/(n*n)
    minus = (-Q*root-a*D)/(n*n)
    checks['upper_endpoint_concave'] = S.simplify(S.diff(plus,a,2)+Q/root**3) == 0
    checks['lower_endpoint_convex'] = S.simplify(S.diff(minus,a,2)-Q/root**3) == 0
    assert all(checks.values())
    return checks


def global_nonexpansive_metric_control():
    ctx = DyadicContext(160)
    I = ctx.interval
    h = ctx.sincos_turns(F(15,360))[0]
    nlo,nhi = F(13,10),F(1.8)
    Q2 = F(99,100)
    # b_a <= 10*n/sqrt(n^2-Q^2), decreasing in n.
    assert 100*nlo*nlo/(nlo*nlo-Q2) < 16**2
    # b_s <= (n-.1)/(.1*c); c>24/25 over the actual 15-degree cap.
    assert h.upper < F(13,50)
    assert 1-F(13,50)**2 > F(24,25)**2
    assert nhi < F(181,100)
    assert (F(181,100)-F(1,10))/(F(1,10)*F(24,25)) < 18
    # |d s_endpoint/da|=|c_endpoint|/B < 5/4.
    assert nlo*nlo-1 > F(4,5)**2
    widths = (F(9,50),F(9,1000),F(9,20000))
    # A rotor with |u|*h <= width has both native endpoints inactive.
    # All remaining rotor denominators have h/width as an upper reciprocal.
    C2 = F(5,4)*F(13,50)/widths[1]
    C3 = F(5,4)*F(13,50)/widths[2]
    L21,L31,L32 = C2*18,C3*16*18,C3*18
    assert (L21,L31,L32) == (650,208000,13000)
    weights = (F(1),L21,L31+L32*L21)
    assert weights == (1,650,8658000)
    assert weights[1] >= L21*weights[0]
    assert weights[2] >= L31*weights[0]+L32*weights[1]
    return dict(common_margin_squared=F(1,100),
        native_glass_interval=(nlo,nhi), native_wedge_cap_degrees=15,
        native_beam_cap_degrees=25,
        direction_input_global_Lipschitz_bound=16,
        direction_face_global_Lipschitz_bound=18,
        incoming_sine_endpoint_derivative_bound=F(5,4),
        uniform_safe_face_halfwidths=widths,
        endpoint_Lipschitz_constants=dict(L21=L21,L31=L31,L32=L32),
        weighted_max_norm_coordinate_scales=weights,
        prefix_retraction_global_Lipschitz_bound=1,
        all_candidate_rotor_speeds_phases_allowed=True,
        no_time_sampling_condition_required=True,
        weighted_data_operator_contraction_unproved=True)


def general_native_metric_control():
    import sympy as S
    d = S.symbols('d', positive=True)
    incoming_gain,face_gain = 5/(2*d),20/(9*d)
    width2,width3 = 9*d/100,9*d*d/200
    C2,C3 = S.Rational(5,12)/width2,S.Rational(5,12)/width3
    L21,L32,L31 = C2*face_gain,C3*face_gain,C3*incoming_gain*face_gain
    assert S.simplify(L21-2500/(243*d*d)) == 0
    assert S.simplify(L32-5000/(243*d**3)) == 0
    assert S.simplify(L31-12500/(243*d**4)) == 0
    ctx = DyadicContext(160)
    I = ctx.interval
    sine18 = ctx.sincos_turns(F(18,360))[0]
    assert sine18.upper < F(1,3)
    assert F(1)-F(1,3)**2 > F(9,10)**2
    # Any formal arcsine boundary folded beyond pi/2 has sine magnitude
    # at least sin(2*asin(10/13)), so cannot activate a cap <=1/3.
    folded_sine_floor = I(20)*I(69).sqrt()/169
    assert folded_sine_floor.lower > F(9,10) > F(1,3)
    return dict(
        margin_parameter='delta=d^2, 0<d<=1/10',
        face_sine_cap='0<h<=1/3, including native |ax_i|<=18 degrees',
        direction_input_bound='5/(2*d)', direction_face_bound='20/(9*d)',
        conditional_safe_face_halfwidths=['9/50','9*d/100','9*d^2/200'],
        L21='2500/(243*d^2)', L32='5000/(243*d^3)', L31='12500/(243*d^4)',
        coordinate_scales=['1','L21','L31+L32*L21'],
        formal_fold_sine_floor=(folded_sine_floor.lower,folded_sine_floor.upper),
        sine18_interval=(sine18.lower,sine18.upper),
        every_strict_finite_native_record_has_a_suitable_margin_class=True,
        no_uniform_margin_or_conditioning_claim_as_d_tends_to_zero=True)


def whole_box_control():
    ctx = DyadicContext(160)
    I = ctx.interval
    nn = I(F(1799,1000), F(9,5))
    aa = I(F(399,1000), F(401,1000))
    ss = I(F(199,1000), F(201,1000))
    cc = (1-ss*ss).sqrt()
    Q = I(F(99,100)).sqrt()
    sine15 = ctx.sincos_turns(F(15,360))[0]
    sine25 = ctx.sincos_turns(F(25,360))[0]
    assert sine25.lower > aa.upper
    assert sine15.lower > ss.upper
    stages = []
    # Each nn and ss occurrence encloses an independently variable index
    # and amplitude; no identification between different prisms is used.
    for _ in range(2):
        BB = (nn*nn-aa*aa).sqrt()
        qq = aa*cc+BB*ss
        TT = BB*cc-aa*ss
        RR = (1-qq*qq).sqrt()
        bb = qq*cc-RR*ss
        VV = qq*ss+RR*cc
        face_derivative = VV*(TT-RR)/(cc*RR)
        input_derivative = VV*TT/(BB*RR)
        assert 0 < qq.lower < qq.upper < Q.lower
        assert TT.lower > 0 and RR.lower > 0 and VV.lower > 0
        stages.append(dict(q=qq, air=bb, face_derivative=face_derivative,
                           input_derivative=input_derivative))
        aa = bb
    BB3 = (nn*nn-aa*aa).sqrt()
    DD3 = (nn*nn-F(99,100)).sqrt()
    boundary = (Q*BB3-aa*DD3)/(nn*nn)
    boundary_cosine = (1-boundary*boundary).sqrt()
    slope_magnitude = (boundary_cosine/BB3
                       *stages[1]['input_derivative']
                       *stages[0]['face_derivative'])
    # These exact rational outward inequalities apply throughout the
    # complete box, not just at its central parameter tuple.
    assert F(1,10) < boundary.lower < boundary.upper < F(3,25)
    assert boundary.upper+F(1,100) < sine15.lower
    assert slope_magnitude.lower > F(89,100)
    assert 1+F(89,100)**2 > F(4,3)**2
    pair = lambda z: (z.lower,z.upper)
    return dict(
        independent_index_intervals=((F(1799,1000),F(9,5)),)*3,
        incoming_sine_interval=(F(399,1000),F(401,1000)),
        independent_first_two_amplitude_intervals=((F(199,1000),F(201,1000)),)*2,
        third_face_squared_margin=F(1,100),
        first_face_quantity=pair(stages[0]['q']),
        second_face_quantity=pair(stages[1]['q']),
        third_amplitude_upper_boundary=pair(boundary),
        boundary_A1_derivative_magnitude=pair(slope_magnitude),
        certified_boundary_slope_magnitude_lower=F(89,100),
        certified_clipping_Euclidean_expansion_lower=F(4,3),
        native_wedge_sine_cap=pair(sine15),
        native_beam_sine_cap=pair(sine25),
        all_independent_rotor_components_covered_by_monotonicity=True,
        actual_native_rotors_can_be_distinct_separated_speeds=True,
        indices_are_continuous_independent_unknowns=True)


def main():
    report = dict(status='PASS', symbolic=symbolic_controls(),
                  whole_box=whole_box_control(),
                  global_nonexpansive_metric=global_nonexpansive_metric_control(),
                  full_native_arbitrary_positive_margin=general_native_metric_control(),
                  claims=dict(prefix_clipping_Euclidean_nonexpansiveness_disproved=True,
                              weighted_max_norm_nonexpansiveness_proved=True,
                              other_feasible_retractions_ruled_out=False,
                              full_data_operator_contraction_disproved=False,
                              fifteen_degree_inverse_proved=False),
                  optical_observation_evaluations=0,
                  rotor_time_sequence_evaluations=0)
    source_paths = (Path(__file__), ROOT/'risley_lattice/validated_arithmetic.py')
    report['source_sha256'] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_paths}
    target = ROOT/'experiments/results/constructive_turbo_2026_09_27/wide_angle_operator.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(encoded(report), indent=2)+'\n', encoding='utf-8')
    print('PASS: prefix clipping is nonexpansive in a certified weighted maximum norm.')
    print('PASS: the same clipping expands Euclidean distances by more than 4/3 on a native subbox.')
    print('No optical record, sampled rotor state sequence, or inverse iteration was evaluated.')
    print(target)


if __name__ == '__main__':
    main()
