"""Exact algebra/all-state envelopes for a feasible two-sided saddle step.

No optical observations, rotor sample values, forward model or inverse
iteration are formed. The record appears only as bounded formal symbols.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def enc(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: enc(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [enc(v) for v in value]
    return value


def main():
    # Scalar identities only: no substitution of an optical state.
    x, q = S.symbols('x q', real=True)
    root = S.sqrt(1-q*x*x)
    derivatives = (
        -q*x/root,
        -q/root**3,
        -3*q*q*x/root**5,
        -3*q*q*(1+4*q*x*x)/root**7,
    )
    for order, expected in enumerate(derivatives, 1):
        assert S.simplify(S.diff(root, x, order)-expected) == 0
    slope = x/S.sqrt(1-x*x)
    slope_derivatives = (
        (1-x*x)**(-S.Rational(3, 2)),
        3*x*(1-x*x)**(-S.Rational(5, 2)),
        3*(1+4*x*x)*(1-x*x)**(-S.Rational(7, 2)),
        15*x*(3+4*x*x)*(1-x*x)**(-S.Rational(9, 2)),
    )
    for order, expected in enumerate(slope_derivatives, 1):
        assert S.simplify(S.diff(slope, x, order)-expected) == 0

    # Extend the existing all-state target envelope to screen coordinates.
    face, nbar, cbar = F(13, 50), F(1801, 1000), F(483, 500)
    assert F(1.8) < nbar
    assert nbar*face < F(469, 1000)
    assert 1-F(469, 1000)**2 > F(22, 25)**2
    assert F(469, 1000)*cbar-F(22, 25)*face < F(9, 40)
    assert F(9, 40)*cbar+nbar*face < F(343, 500)
    assert 1-F(343, 500)**2 > F(727, 1000)**2
    assert F(343, 500)*cbar-F(727, 1000)*face < F(237, 500)
    assert F(237, 500)*cbar+nbar*face < F(927, 1000)
    assert 1-F(927, 1000)**2 > F(3, 8)**2
    assert F(927, 1000)*cbar-F(3, 8)*face < F(4, 5)
    assert 1-F(4, 5)**2 == F(3, 5)**2
    assert 1-face*face > F(24, 25)**2
    assert F(13, 10)**2-F(237, 500)**2 > F(6, 5)**2
    assert F(237, 500)/F(6, 5) < F(2, 5)
    assert 1-F(13, 48)*F(2, 5) > F(7, 8)
    assert 1+F(13, 48)*F(4, 3) < F(3, 2)
    # Entry -> exit -> next flat plane: p_next <= 12p/7+772/35 < 2p+23.
    assert F(12, 7) < 2 and F(772, 35) < 23
    entry3_upper = F(2*23+23)
    exit3_upper = F(8, 7)*(entry3_upper+F(6, 5))
    target_coordinate_upper = F(3, 2)*exit3_upper+F(200)*F(4, 3)
    assert target_coordinate_upper == F(40636, 105) < 400

    # All native glass values obey n<2; |s|<=.01 in the candidate radius.
    face_small, inv_root = F(1, 100), F(100, 99)
    assert 1-4*face_small**2 > F(99, 100)**2
    g = (F(3), F(1, 16), F(7), F(1), F(60))
    assert 6*face_small*inv_root < g[1]
    assert 6*inv_root**3 < g[2]
    assert 54*face_small*inv_root**5 < g[3]
    assert 54*(1+16*face_small**2)*inv_root**7 < g[4]
    b = (F(3, 100), F(4), F(1, 5), F(22), F(5))
    assert g[0]+face_small*g[1] < b[1]
    assert 2*g[1]+face_small*g[2] < b[2]
    assert 3*g[2]+face_small*g[3] < b[3]
    assert 4*g[3]+face_small*g[4] < b[4]
    assert 1-b[0]**2 > F(99, 100)**2
    k = (F(1, 33), F(2), F(1, 10), F(4), F(2))
    assert b[0]*inv_root <= k[0]
    assert inv_root**3 < k[1]
    assert 3*b[0]*inv_root**5 < k[2]
    assert 3*(1+4*b[0]**2)*inv_root**7 < k[3]
    assert 15*b[0]*(3+4*b[0]**2)*inv_root**9 < k[4]
    f = (F(7), F(1600), F(400), F(61000), F(130000))
    assert 200*k[0] < f[0]
    assert 200*k[1]*b[1] <= f[1]
    assert 200*(k[2]*b[1]**2+k[1]*b[2]) <= f[2]
    assert 200*(k[3]*b[1]**3+3*k[2]*b[1]*b[2]+k[1]*b[3]) < f[3]
    f4 = 200*(k[4]*b[1]**4+6*k[3]*b[1]**2*b[2]
              +3*k[2]*b[2]**2+4*k[2]*b[1]*b[3]+k[1]*b[4])
    assert f4 < f[4]

    # Along any degree/Hz direction with each coordinate magnitude <=1.
    pi_hi, angular_rate, tau = F(22, 7), F(1, 50), F(63)
    radius = F(1, 2)
    assert pi_hi/180 < angular_rate
    assert 2*pi_hi*F(199, 20) < tau
    assert angular_rate*radius == face_small
    sd = (face_small, F(13, 20), F(43), F(2740), F(178000))
    for j in range(1, 5):
        expression = sum(F(S.binomial(j, i))*angular_rate**i*tau**(j-i)
                         for i in range(1, j+1))+face_small*tau**j
        assert expression <= sd[j]
    fd = (f[0], F(1040), F(69000), F(4500000), F(300000000))
    assert f[1]*sd[1] <= fd[1]
    assert f[2]*sd[1]**2+f[1]*sd[2] < fd[2]
    assert f[3]*sd[1]**3+3*f[2]*sd[1]*sd[2]+f[1]*sd[3] < fd[3]
    chain4 = (f[4]*sd[1]**4+6*f[3]*sd[1]**2*sd[2]+3*f[2]*sd[2]**2
              +4*f[2]*sd[1]*sd[3]+f[1]*sd[4])
    assert chain4 < fd[4]
    residual_upper = F(408)  # |Y_obs|<401 and |F|<7.
    objective3 = 400*(3*fd[1]*fd[2]+residual_upper*fd[3])
    objective4 = 400*(3*fd[2]**2+4*fd[1]*fd[3]+residual_upper*fd[4])
    assert objective3 < 10**12 and objective4 < 10**14

    # The noise proof uses only sums of sampling times, no rotor values.
    time_sum = sum(F(j, 20) for j in range(200))
    assert time_sum == 995
    time_square_sum = sum(F(j, 20)**2 for j in range(200))
    assert time_square_sum == F(26467, 4)
    assert 400*time_square_sum == 2646700 < 1990**2
    noise_factor = (pi_hi/180)*2*pi_hi*2*time_sum
    assert noise_factor == F(96316, 441) < 219
    eta = F(1, 100000)
    assert 200*eta**2 < 1  # Each coordinate is also bounded under per-axis RMS noise.
    assert F(9, 32)-219*eta > F(27, 100)
    assert pi_hi**2/162 < F(61, 1000)
    assert (F(27, 100)**2-F(61, 1000))*15**2 == F(1071, 400) > 1
    assert (nbar-1)*200 < 162
    assert F(61, 1000)*162**2 < 1700
    assert 219*162*401 < 15000000

    # Rational direction and dyadic rounding preserve strict curvature.
    aa, uu, beta = S.symbols('a u beta', positive=True)
    denominator = aa+1+uu
    vv = (uu/denominator, (aa+1)/denominator)
    form = aa*vv[0]**2-2*uu*vv[0]*vv[1]
    assert S.simplify(form+vv[0]**2+vv[1]**2
                      -(aa+1)*(aa+1-uu**2)/denominator**2) == 0
    assert S.expand(beta**2+(1-beta)**2-S.Rational(1, 2)
                    -2*(beta-S.Rational(1, 2))**2) == 0
    q_beta = aa*beta**2-2*uu*beta*(1-beta)
    assert S.expand(S.diff(q_beta, beta)-(2*(aa+2*uu)*beta-2*uu)) == 0
    curvature_change = F(31000000, 2**30)
    assert 2*(1700+15000000) < 31000000
    assert curvature_change < F(1, 16)
    assert -F(1, 2)+curvature_change < -F(7, 16)
    step, fourth_bound = F(1, 10000000), F(10**14)
    decrease = step**2/F(12)
    assert step < radius
    assert F(1, 8)*step**2-fourth_bound*step**4/24 == decrease
    raw_decrease = F(7, 32)*step**2-fourth_bound*step**4/24
    assert raw_decrease == F(17, 8)*decrease
    assert raw_decrease-decrease/4 > decrease
    assert decrease == F(1, 1200000000000000)
    assert step*F(1, 2**30) == F(1, 10737418240000000)

    report = dict(status='PASS',
        target_coordinate_upper=target_coordinate_upper,
        observed_coordinate_absolute_bound=401, deterministic_sup_noise=eta,
        deterministic_per_axis_RMS_noise_also_allowed=eta,
        native_time_square_sum=time_square_sum,
        candidate_radius_native_degree_Hz=radius,
        scalar_screen_derivative_bounds=f,
        path_effective_sine_derivative_bounds=sd,
        path_screen_derivative_bounds=fd,
        objective_third_derivative_upper=objective3,
        objective_fourth_derivative_upper=objective4,
        rounded_objective_fourth_bound=fourth_bound,
        noise_mixed_curvature_factor_per_K=noise_factor,
        observed_phase_pair_b_squared_minus_a_lower=F(1071, 400),
        dyadic_direction_bits=30, dyadic_direction_curvature_upper=-F(7, 16),
        rational_two_sided_step=step,
        best_sign_exact_objective_decrease_lower=raw_decrease,
        best_sign_objective_decrease_lower=decrease,
        finite_objective_difference_interval_width_sufficient=decrease/4,
        exact_scalar_derivative_identities=8,
        observed_data_phase_selection_rule='certify b^2>a+1 for either phase +/-9 degrees',
        optical_forward_evaluations=0, optical_inverse_iterations=0,
        optical_observation_evaluations=0, rotor_trigonometric_value_evaluations=0,
        full18_recovery_supplied=False)
    files = (Path(__file__), ROOT/'experiments/wide_angle_research_control_2026_09_27.py')
    report['source_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in files}
    output = ROOT/'experiments/results/constructive_turbo_2026_09_27/finite_saddle_escape.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(enc(report), indent=2)+'\n', encoding='utf-8')
    print('PASS: finite feasible two-sided descent bounds, deterministic sup noise 1e-5.')
    print('Step:', step, 'guaranteed objective decrease:', decrease)
    print('Fourth-derivative upper:', objective4, '<', fourth_bound)
    print(output)


if __name__ == '__main__':
    main()
