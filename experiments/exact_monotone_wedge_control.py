"""Independent exact slope-factor and joint-source contraction algebra.

These are symbolic identities and rational certificate-window controls.
No optical observation array, physical point trial, or recovery is used.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from pathlib import Path
import sys, json, hashlib
import sympy as S
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.constructive_rotor_tolerances import _sqrt_upper
from risley_lattice.native_feature_chart import native_feature_sampling_certificate


def main():
    q, T, R, s, c = S.symbols('q T R s c')
    air, glass_vertical = q*c-T*s, q*s+T*c
    outgoing, vertical = q*c-R*s, q*s+R*c
    tangent = outgoing/vertical
    glass_tangent = air/glass_vertical
    basis = S.groebner((q*q+R*R-1, c*c+s*s-1), q, R, s, c, T, domain='EX')
    def zero_on_circles(value):
        numerator = S.cancel(value).as_numer_denom()[0]
        return basis.reduce(S.expand(numerator))[1] == 0
    def alpha_derivative(value):
        return (T*S.diff(value,q)-q*S.diff(value,T)-q*T/R*S.diff(value,R)
                +c*S.diff(value,s)-s*S.diff(value,c))
    angular_gain = T/R-1
    tangent_gain = angular_gain/vertical**2
    multiplier = R*glass_vertical/(vertical*T)
    D = 1-(s/c)*glass_tangent
    assert zero_on_circles(alpha_derivative(air))
    assert zero_on_circles(alpha_derivative(glass_vertical))
    assert zero_on_circles(alpha_derivative(tangent)-tangent_gain)
    assert zero_on_circles((1-(s/c)*tangent)/D-multiplier)
    assert zero_on_circles((tangent-glass_tangent)/tangent_gain-q*R*vertical/glass_vertical)
    contact = glass_vertical*(s/T+q*R*vertical/T**2)
    assert zero_on_circles(alpha_derivative(multiplier)/tangent_gain+contact)
    # Independently audit the stable incoming-air derivative used by the
    # larger-angle kernel. This is an identity, not a pointwise fixture.
    def air_derivative(value):
        return (T/glass_vertical*S.diff(value,q)-q/glass_vertical*S.diff(value,T)
                -q*T/(glass_vertical*R)*S.diff(value,R))
    Delta = T-R
    Ma = -s*Delta/(glass_vertical*vertical*T)*(T+q*q/R
          +q*outgoing*T/(R*vertical)+q*q/T)
    Ua = 1+s*q*Delta/(glass_vertical*R)
    assert zero_on_circles(air_derivative(multiplier)-Ma)
    assert zero_on_circles(air_derivative(outgoing)-Ua)
    Q, ell, U, V = S.symbols('Q ell U V')
    position = Q*multiplier+ell*tangent
    downstream_gain = U*alpha_derivative(position)+V*alpha_derivative(tangent)
    factored_gain = U*tangent_gain*(ell+V/U-Q*contact)
    assert zero_on_circles(downstream_gain-factored_gain)
    # Homogeneous position removes the outgoing tangent division before
    # differentiating the proposed nonlinear record transform.
    x, vin, win = S.symbols('x vin win')
    Qx = x+3*air/glass_vertical
    xout = Qx*multiplier+ell*tangent
    wout = win*R*glass_vertical/(vin*T)+3*air*R/T+ell*outgoing
    assert S.cancel((xout*vertical-wout).subs(win,x*vin)) == 0
    w, v, distance, beta, dw, dv = S.symbols('w v distance beta dw dv')
    denominator = v*v+(w/distance-v*beta)**2
    quotient_derivative = (dw*v-w*dv)/v**2
    atan_derivative = quotient_derivative/distance/(1+(w/(distance*v)-beta)**2)
    assert S.cancel(atan_derivative-(dw*v-w*dv)/(distance*denominator)) == 0
    z = S.symbols('z')
    assert zero_on_circles(vertical**2+(outgoing+z)**2-(1+2*outgoing*z+z*z))
    # The source-elimination operator bound keeps the shared normalized
    # DC/linear coefficient ball. Its entire optimization is one square.
    c0, b, z = S.symbols('c0 b z')
    assert S.expand(b*b*(c0+z)**2-(b*b-z*z)*(c0*c0-b*b)-(c0*z+b*b)**2) == 0
    optimizer = -b*b/c0
    maximum_ratio = S.cancel(2*(b*b-optimizer**2)/(c0+optimizer)**2)
    assert S.cancel(maximum_ratio-2*b*b/(c0*c0-b*b)) == 0
    gamma = native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']
    assert gamma == F(18,25)
    moment = F(211,400)
    source_relative_radius = F(1,4)
    K2 = 2/(gamma-source_relative_radius**2)
    windows = []
    for ratio in (F(2), F(5,2), F(3)):
        r = (ratio-1)/(ratio+1)
        R2 = 3*moment*r*r
        q2 = K2*R2
        windows.append(dict(effective_slope_max_to_min_ratio=ratio,
            each_effective_slope_relative_radius=r,
            source_multiplier_relative_radius=source_relative_radius,
            native_rotor_second_moment_upper=moment,
            correction_contraction_squared_upper=q2,
            correction_contraction_upper=_sqrt_upper(q2),
            contraction_certified=q2<1,
            physical_angle_range_not_inferred_from_abstract_window=True))
    assert windows[0]['contraction_certified'] and windows[1]['contraction_certified']
    assert not windows[2]['contraction_certified']
    report = dict(status='PASS',
        exact_transfer_identities=12,
        downstream_effective_wedge_gain='U*(T/R-1)/(c*v^2) * [ell+V/U-Q*B*(s/T+q*R*v/T^2)]',
        source_multiplier='R*B/(v*T)>0 on forward transmitted branch',
        homogeneous_position_recurrence='wout=w*R*B/(vin*T)+3*a*R/T+ell*b',
        normalized_atan_gauge_derivative='(w_xi*v-w*v_xi)/(d*(v^2+(w/d-v*beta)^2))',
        normalized_source_coordinate='z=p/d; its transformed source slope is v^2*Fp/D',
        positive_slope_requires_positive_effective_lever_bracket=True,
        source_oblique_ratio_square_identity=True,
        uniform_native_gram_lower=gamma,
        uniform_native_rotor_second_moment_upper=moment,
        source_window_relative_radius=source_relative_radius,
        common_data_gain_squared_upper=K2,
        common_data_gain_upper=_sqrt_upper(K2),
        contraction_formula='q^2 <= 2*sum_i(r_i^2*RMS(u_i)^2)/(gamma-(s/c0)^2)',
        abstract_gain_window_controls=windows,
        all_original_hardware_five_degree_cover_proved=False,
        special_rotor_schedule_required=False,
        optical_record_evaluations=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/exact_monotone_wedge.json'
    output.write_text(json.dumps(report, indent=2, default=lambda x:str(x) if isinstance(x,F) else x)+'\n')
    print(json.dumps(dict(status='PASS', exact_transfer_identities=12,
        abstract_window_q=[float(row['correction_contraction_upper']) for row in windows],
        shared_data_gain=float(report['common_data_gain_upper']), optical_record_evaluations=0),indent=2))


if __name__ == '__main__':
    main()
