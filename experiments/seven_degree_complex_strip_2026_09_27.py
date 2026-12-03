"""Uniform complex-strip envelope arithmetic and free symbolic identities only.

No optical model, graph, expression evaluator or derivative API is imported.
The numbers below are whole-domain error/size bounds, never optical states.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def zero(name, expression):
        check(name, sp.cancel(sp.expand(expression)) == 0)

    rho = F(1, 128)
    S, C, N, U = F(1, 8), F(99, 100), F(29, 16), F(11, 8)
    e, f = F(1, 1000), F(13, 50000)
    A = (F(7, 16), F(7, 12), F(3, 4))
    B = (F(6, 5), F(8, 7), F(21, 20))
    Q = (F(2, 3), F(13, 16), F(125, 128))
    R = (F(11, 15), F(9, 16), F(1, 5))
    V = (F(13, 16), F(2, 3), F(2, 5))
    x = (F(0), F(9, 2500), F(1, 100))
    next_caps = (F(9, 2500), F(1, 100), F(1, 30))
    vertical_errors = (F(1, 200), F(1, 50), F(7, 50))
    gain_errors = (F(1, 40), F(9, 40), F(21, 8))
    complex_gains = (F(7, 5), F(8, 5), F(4))
    complex_B = (F(6, 5), F(9, 8), F(1))
    complex_V = (F(4, 5), F(16, 25), F(13, 50))
    real_out = (F(7, 12), F(3, 4), F(29, 32))
    complex_out = (F(3, 5), F(4, 5), F(47, 50))

    check('binary native glass endpoints retained by rational outer bounds', F(13, 10) <= F(1.3) <= F(1.8) < N)
    check('upper binary glass endpoint is not exact decimal nine fifths', F(1.8) > F(9, 5))
    check('native seven-degree sine upper below one eighth', F(7, 180)*F(22, 7) < S)
    check('native beam sine upper below seven sixteenths', F(25, 180)*F(22, 7) < A[0])
    beam = F(55, 126)
    check('beam tangent outer cap by alternating Taylor cross multiplication',
          beam-beam**3/6+beam**5/120 < F(15, 32)*(1-beam**2/2))
    check('initial position includes source and six-unit propagation', 5+6*F(15, 32) == F(125, 16))
    check('real face cosine floor', 1-S*S > C*C)
    check('complex phase perturbation closes rational sine radius', S*rho/(1-rho) == F(1, 1016) < e)
    c_radicand_error = (2*S+e)*e
    check('complex face radicand lies in positive-real neighborhood', c_radicand_error < C*C)
    check('complex face root perturbation cap', c_radicand_error/C < f)
    check('sharper first outgoing sine proves first vertical floor', 1-F(1099, 1920)**2 > V[0]**2)
    check('sharper second outgoing sine proves second vertical floor', 1-F(71, 96)**2 > V[1]**2)
    check('final outgoing sine proves final vertical floor', 1-F(29, 32)**2 > V[2]**2)

    # Free primitive identities. No physical parameter point is substituted.
    aa, bb, cc, ss, qq, rr, vv, tt = sp.symbols('a B c s q R v T')
    zero('first rotation squared norm identity', (aa*cc+bb*ss)**2+(bb*cc-aa*ss)**2-(aa**2+bb**2)*(cc**2+ss**2))
    zero('exit rotation squared norm identity', (qq*cc-rr*ss)**2+(qq*ss+rr*cc)**2-(qq**2+rr**2)*(cc**2+ss**2))
    w, r0 = sp.symbols('w r0')
    zero('root difference factorization', (w-r0)*(w+r0)-(w*w-r0*r0))
    re, im, rpos = sp.symbols('re im rpos', nonnegative=True)
    zero('principal root denominator positive decomposition', (re+rpos)**2+im**2-rpos**2-(re**2+2*re*rpos+im**2))
    B0, R0, v0, T0, m0 = sp.symbols('B0 R0 v0 T0 m0')
    zero('gain difference retains common denominator correlation',
         bb*rr/(vv*tt)-B0*R0/(v0*T0)
         -((bb*rr-B0*R0)-(B0*R0/(v0*T0))*(vv*tt-v0*T0))/(vv*tt))
    da, dc, dB, ds = sp.symbols('da dc dB ds')
    zero('q product difference contains every mixed term',
         (aa+da)*(cc+dc)+(bb+dB)*(ss+ds)-(aa*cc+bb*ss)
         -(da*cc+aa*dc+da*dc+bb*ds+ss*dB+dB*ds))
    zero('T product difference contains every mixed term',
         (bb+dB)*(cc+dc)-(aa+da)*(ss+ds)-(bb*cc-aa*ss)
         -(dB*cc+bb*dc+dB*dc-da*ss-aa*ds-da*ds))

    rows = []
    for i in range(3):
        suffix = f' stage {i+1}'
        check('real glass root floor'+suffix, F(13, 10)**2-A[i]**2 > B[i]**2)
        check('real exit root floor'+suffix, 1-Q[i]**2 > R[i]**2)
        L = C*B[i]-A[i]*S
        b_rad = (2*A[i]+x[i])*x[i]
        b = b_rad/B[i]
        q = x[i]*(1+f)+A[i]*f+N*e+(S+e)*b
        t = b*(1+f)+N*f+S*x[i]+(A[i]+x[i])*e
        r_rad = (2*Q[i]+q)*q
        r = r_rad/R[i]
        y = q*(1+f)+Q[i]*f+S*r+e*(1+r)
        z = Q[i]*e+(S+e)*q+f+r*(1+f)
        check('glass radicand perturbation smaller than real margin'+suffix, b_rad < B[i]**2)
        check('exit radicand perturbation smaller than real margin'+suffix, r_rad < R[i]**2)
        check('outgoing sine difference closes induction'+suffix, y < next_caps[i])
        check('vertical difference cap'+suffix, z < vertical_errors[i])
        check('T denominator remains nonzero'+suffix, 0 <= t < L)
        check('vertical denominator remains nonzero'+suffix, 0 <= z < V[i])
        m = (N*r+b+b*r+U*(N*z+t+z*t))/((V[i]-z)*(L-t))
        check('correlated gain error cap'+suffix, m < gain_errors[i])
        check('complex gain modulus cap'+suffix, U+gain_errors[i] == complex_gains[i])
        check('complex glass root modulus floor'+suffix, B[i]-b >= complex_B[i])
        check('complex vertical modulus floor'+suffix, V[i]-z > complex_V[i])
        check('complex outgoing sine modulus cap'+suffix, real_out[i]+next_caps[i] < complex_out[i])
        rows.append({key: str(value) for key, value in {
            'incoming_error': x[i], 'B_error': b, 'q_error': q, 'T_error': t,
            'R_error': r, 'outgoing_error': y, 'vertical_error': z, 'gain_error': m,
            'glass_radicand_slack': B[i]**2-b_rad,
            'exit_radicand_slack': R[i]**2-r_rad,
            'outgoing_error_slack': next_caps[i]-y,
            'gain_error_slack': gain_errors[i]-m,
            'T_denominator_lower': L-t, 'vertical_lower': V[i]-z,
        }.items()})

    slopes = tuple(u/v for u, v in zip(complex_out, complex_V))
    check('three complex slope bounds', slopes == (F(3, 4), F(5, 4), F(47, 13)))
    check('first glass increment bound', 3*A[0]/B[0] == F(35, 32))
    p1 = complex_gains[0]*(F(125, 16)+F(35, 32))+15*slopes[0]
    check('first complex position below twenty four', p1 < 24)
    check('second glass increment bound', 3*(A[1]+x[1])/complex_B[1] < F(8, 5))
    p2 = complex_gains[1]*(24+F(8, 5))+15*slopes[1]
    check('second complex position below sixty', p2 < 60)
    check('third complex incoming sine cap', A[2]+x[2] == F(19, 25))
    p3 = complex_gains[2]*(60+F(57, 25))+200*slopes[2]
    check('third complex position exact rational envelope', p3 == F(315964, 325))
    check('per-axis complex output norm below one thousand', p3 < 1000)
    check('complex two-axis signal norm below two thousand', 2*p3 < 2000)

    # Generic shell algebra and scalar majorants, never optical coefficients.
    t = sp.symbols('t')
    full_series = ((1+t)/(1-t))**3
    series = sp.series(full_series, t, 0, 8).removeO().expand()
    check('zero shell has one lattice point', series.coeff(t, 0) == 1)
    for j in range(1, 8):
        check(f'free three-torus shell count order {j}', series.coeff(t, j) == 4*j*j+2)
    tail = full_series-1-6*t-18*t**2-38*t**3
    saved = t**4*(4*(16/(1-t)+8*t/(1-t)**2+t*(1+t)/(1-t)**3)+2/(1-t))
    zero('order three majorant equals saved analytic tail formula', tail-saved)
    low_r, high_r = 1-rho, 1/(1+rho)
    check('rational exponential interval has correct ordering', 0 < low_r < high_r < 1)
    def tail_scalar(r):
        return 2000*((1+r)**3/(1-r)**3-1-6*r-18*r*r-38*r**3)
    low_tail, high_tail = tail_scalar(low_r), tail_scalar(high_r)
    check('scalar Cauchy majorant exceeds thirty three billion', low_tail > 33000000000)
    check('scalar Cauchy majorant below thirty four billion', high_tail < 34000000000)
    check('third order support count remains sixty three', 1+6+18+38 == 63)
    check('declared scalar majorant does not certify a useful small remainder', low_tail > 1)

    paths = [
        'paper/SEVEN_DEGREE_COMPLEX_STRIP_2026_09_27.md',
        'experiments/seven_degree_complex_strip_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md',
        'paper/GLOBAL_HARDWARE_TAIL_2026_09_22.md',
        'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md',
        'reverse_problem_v2/core.py',
        'risley_lattice/reduced_transfer_graph.py',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Free symbolic identities and exact whole-domain scalar envelopes only; original optical numerical APIs unexecuted.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'rho_radians': str(rho), 'axis_norm_cap': 1000, 'complex_signal_norm_cap': 2000,
        'physical_wedge_degrees': [-7, 7], 'full_native_hardware_source_retained': True,
        'complex_hardware_domain_claimed': False, 'original_unclipped_response': True,
        'strict_complex_branch_margins_proved': True,
        'stage_error_envelopes': rows, 'complex_position_majorants': [str(p1), str(p2), str(p3)],
        'order_three_tail_majorant_range': [str(low_tail), str(high_tail)],
        'actual_optical_tail_evaluated': False, 'actual_tail_lower_bound_claimed': False,
        'useful_order_three_accuracy_proved': False, 'full18_identifiability_proved': False,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    path = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_complex_strip.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks': report['checks'], 'report': str(path)}))


if __name__ == '__main__':
    main()
