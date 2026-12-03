"""Free identities and rational whole-domain upper bounds; no optical APIs.

The one formal increment is not an optical state, record or sampled rotor.
"""
from fractions import Fraction as F
from itertools import product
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
        check(name, sp.cancel(expression) == 0)

    def rat(value):
        return sp.Rational(value.numerator, value.denominator)

    # Only native constant comparisons; no physical configuration is evaluated.
    check('native binary64 glass prior contained in rational proof interval',
          F(1.3) > F(13, 10) and F(1.8) < F(29, 16))
    m = (F(3072, 3577), F(55296, 69445), F(57344, 100589))
    V = (F(13, 16), F(2, 3), F(2, 5))
    A = (F(7, 16), F(7, 12), F(3, 4))
    Bmin = (F(6, 5), F(8, 7), F(21, 20))
    Qmax = (F(2, 3), F(13, 16), F(125, 128))
    Rmin = (F(11, 15), F(9, 16), F(1, 5))
    delta = (F(1), F(17, 16), F(4, 3))
    U, C0, D0 = F(11, 8), F(3, 5), F(37, 256)
    g0 = m[0]*m[1]*m[2]
    check('exact retained source gain floor', g0 == F(1391569403904, 3569540986655) > F(3, 8))
    check('face cosine lower comparison', F(63, 64) > F(99, 100)**2)
    for i in range(3):
        check(f'stage {i+1} Delta upper bound', 2*Rmin[i]*delta[i]+delta[i]**2 > F(585, 256))
        check(f'stage {i+1} eta denominator positive', F(63, 64)-A[i]/(8*Bmin[i]) > 0)
    fbar = tuple(delta[i]*(1+Qmax[i]/(8*F(99, 100)*Rmin[i])) for i in range(3))
    ebar = tuple(delta[i]/(F(63, 64)-A[i]/(8*Bmin[i])) for i in range(3))
    jbar = tuple(3/Bmin[i]*(1+(A[i]/Bmin[i])**2) for i in range(3))

    # Exact identities among free primitive quantities.
    a, B, n, q, R, c, s, T = sp.symbols('a B n q R c s T', nonzero=True)
    vv = q*s+R*c
    zero('wedge derivative uses correlated v over R',
         (T-R)*vv/(c*R)-(T-R)*(1+q*s/(c*R)))
    zero('plate derivative keeps index/root identity before bounds',
         (3*n*n/B**3-3/B*(1+a*a/B**2)).subs(n*n, B*B+a*a))

    mm, v, ell, Q, cc, dd, Z, adj, fs, JJ = sp.symbols('M v ell Q C D Z adj fs J', nonzero=True)
    Ma, Ms = -dd/(mm*v**3), -cc*fs/v**3
    P_a = Ma*Q+mm*JJ+ell/(mm*v**3)
    zero('unsquared backward angular adjoint identity',
         Z*P_a+adj/mm-(Z*mm*JJ+Z*(ell-Q*dd)/(mm*v**3)+adj/mm))
    zero('full position wedge response identity',
         Z*(Ms*Q+ell*fs/v**3)+adj*fs-fs*(Z*(ell-Q*cc)/v**3+adj))

    d, g = sp.symbols('d g', positive=True)
    q1 = sp.Rational(285, 32)
    q2 = sp.Rational(3527, 256)+sp.Rational(7, 9)*g
    q3 = sp.Rational(302299, 14336)+sp.Rational(1115, 504)*g
    E2 = rat(U*jbar[2])+(d+rat(D0)*q3)/rat(m[2]*V[2]**3)
    E1 = rat(U**2*jbar[1])+rat(U)*(g+rat(D0)*q2)/rat(m[1]*V[1]**3)+E2/rat(m[1])
    upper = (
        rat(fbar[0])*(rat(U**2)*(g+rat(C0)*q1)/rat(V[0]**3)+E1),
        rat(fbar[1])*(rat(U)*(g+rat(C0)*q2)/rat(V[1]**3)+E2),
        rat(fbar[2])*(d+rat(C0)*q3)/rat(V[2]**3),
    )
    raw_caps, ratio_caps = (49, 44, 56), (125, 112, 143)
    actual_raw_caps = []
    for i, expression in enumerate(upper):
        poly = sp.Poly(expression, d, g)
        check(f'raw bound {i+1} affine with positive geometry coefficients',
              poly.total_degree() == 1 and all(value > 0 for value in poly.coeffs()))
        endpoint = sp.cancel(expression/d).subs({d: 50, g: 15})
        actual_raw_caps.append(endpoint)
        all_corners = [sp.cancel(expression/d).subs({d: dd, g: gg})
                       for dd, gg in product((50, 200), (2, 15))]
        check(f'raw bound {i+1} complete geometry rectangle maximum', endpoint == max(all_corners))
        check(f'raw response {i+1} strict rounded upper bound', endpoint < raw_caps[i])
        check(f'source-relative response {i+1} strict rounded upper bound', endpoint/rat(g0) < ratio_caps[i])

    # Exact common-final-distance factor, with all contact signs retained.
    ms = sp.symbols('m1:4', positive=True)
    vs = sp.symbols('v1:4', positive=True)
    etas = sp.symbols('eta1:4', positive=True)
    Cs = sp.symbols('C1:4')
    Ds = sp.symbols('D1:4')
    Qs = sp.symbols('Q1:4')
    J2, J3 = sp.symbols('J2 J3', positive=True)
    gains = (ms[0], ms[0]*ms[1], sp.prod(ms))
    h = ms[2]**2*vs[2]**3
    lam2 = J3+(d-Qs[2]*Ds[2])/h
    lam1 = J2+(g-Qs[1]*Ds[1])/(ms[1]**2*vs[1]**3)+lam2/ms[1]**2
    levers = (g+vs[0]**3*lam1-Qs[0]*Cs[0], g+vs[1]**3*lam2-Qs[1]*Cs[1], d-Qs[2]*Cs[2])
    chi3 = 1-Qs[2]*Cs[2]/d
    chi2 = 1-Qs[2]*Ds[2]/d+J3*h/d+(g-Qs[1]*Cs[1])*h/(d*vs[1]**3)
    chi1 = (1-Qs[2]*Ds[2]/d+J3*h/d+(g-Qs[1]*Ds[1])*h/(d*vs[1]**3)
            +J2*ms[1]**2*h/d+(g-Qs[0]*Cs[0])*ms[1]**2*h/(d*vs[0]**3))
    Phi = 1/(gains[2]*vs[2]**3)
    for i, chi in enumerate((chi1, chi2, chi3)):
        prefix = sp.prod(ms[:i])
        raw = gains[2]*etas[i]*levers[i]/(d*prefix*ms[i]**2*vs[i]**3)
        zero(f'exact common factor response {i+1}', raw-Phi*etas[i]*prefix*chi)

    alpha1, alpha2 = U**2/V[0]**3, 1/V[1]**3
    check('first negative-term coefficient', alpha1 == F(7744, 2197))
    check('second negative-term coefficient', alpha2 == F(27, 8))
    # The positive-part functions are convex. Breakpoints provide an
    # additional exact audit of all linear pieces on the same full interval.
    breaks = {sp.Rational(2), sp.Rational(15)}
    hinges = (rat(D0)*q2-g, rat(C0)*q1-g, rat(C0)*q2-g)
    for hinge in hinges:
        root = sp.solve(hinge, g)[0]
        if 2 <= root <= 15:
            breaks.add(root)

    def lower_deficits(gvalue):
        qv1, qv2, qv3 = q1, q2.subs(g, gvalue), q3.subs(g, gvalue)
        return (
            rat(D0)*qv3+rat(alpha2)*max(rat(D0)*qv2-gvalue, 0)+rat(alpha1)*max(rat(C0)*qv1-gvalue, 0),
            rat(D0)*qv3+rat(alpha2)*max(rat(C0)*qv2-gvalue, 0),
            rat(C0)*qv3,
        )

    endpoint_deficits = tuple(max(lower_deficits(gg)[i] for gg in (2, 15)) for i in range(3))
    expected_chi_lower = (sp.Rational(1226294196781, 1814180659200), sp.Rational(3635578021, 8257536000), sp.Rational(1249903, 3584000))
    lower_chi, upper_chi = (F(2, 3), F(2, 5), F(1, 3)), (F(33, 8), F(10, 3), F(5, 3))
    upper_numerators = (
        rat(D0)*q3+rat(jbar[2])+rat(alpha2)*(g+rat(D0)*q2)+rat(U**2*jbar[1])+rat(alpha1)*(g+rat(C0)*q1),
        rat(D0)*q3+rat(jbar[2])+rat(alpha2)*(g+rat(C0)*q2),
        rat(C0)*q3,
    )
    actual_chi_upper = []
    for i in range(3):
        check(f'chi{i+1} deficit nonnegative at all piece endpoints', all(lower_deficits(gg)[i] >= 0 for gg in breaks))
        check(f'chi{i+1} convex deficit endpoint maximum', max(lower_deficits(gg)[i] for gg in breaks) == endpoint_deficits[i])
        check(f'chi{i+1} exact lower envelope', 1-endpoint_deficits[i]/50 == expected_chi_lower[i] > rat(lower_chi[i]))
        check(f'chi{i+1} upper numerator affine increasing',
              sp.Poly(upper_numerators[i], g).degree() == 1 and sp.diff(upper_numerators[i], g) > 0)
        hi = 1+upper_numerators[i].subs(g, 15)/50
        actual_chi_upper.append(hi)
        check(f'chi{i+1} rounded upper envelope', hi < rat(upper_chi[i]))

    # Generic sign controls: h<=1 cannot lower-bound positive h*x by x.
    check('naive positive-numerator substitution would be false', F(1, 10)*1 < 1)
    for hvalue, xvalue in product((F(1, 10), F(1)), (F(-3), F(0), F(2))):
        check(f'generic signed numerator lower rule h={hvalue} x={xvalue}', hvalue*xvalue >= -max(-xvalue, 0))

    prefix_low = (F(1), m[0], m[0]*m[1])
    wlower = tuple(F(48, 175)*prefix_low[i]*lower_chi[i] for i in range(3))
    wupper = tuple(ebar[i]*U**i*upper_chi[i] for i in range(3))
    expected_low = (F(32, 175), F(294912, 3129875), F(2717908992, 43470833875))
    expected_upper = (F(3168, 721), F(3740, 707), F(16940, 3609))
    for i in range(3):
        check(f'common weight {i+1} lower exact fraction', wlower[i] == expected_low[i])
        check(f'common weight {i+1} upper exact fraction', wupper[i] == expected_upper[i])
        check(f'common weight {i+1} positive ordered interval', 0 < wlower[i] < wupper[i])
    philow, phiupper = 1/U**3, 1/(g0*V[2]**3)
    check('shared positive factor interval', philow == F(512, 1331) and 0 < philow < phiupper)

    # Formal increments only: no samples, rotor states or observations.
    increment = (F(1, 100), F(-1, 4000), F(0))
    cone = sum((wlower[i] if increment[i] >= 0 else wupper[i])*increment[i] for i in range(3))
    old_r_lower = (F(96, 4375), F(1152, 48125), F(26112, 529375))
    independent = sum((old_r_lower[i] if increment[i] >= 0 else ratio_caps[i])*increment[i] for i in range(3))
    check('formal mixed-sign increment belongs to effective-sine difference range', max(abs(x) for x in increment) < F(1, 4))
    check('common-factor mixed-sign cone certifies positive margin', cone > 0)
    check('independent response windows do not certify same formal increment', independent < 0)
    check('common-factor lower secant margin is positive', philow*cone > 0)
    # Shared positive averaging preserves each interval, even with varying H.
    weights = (F(2), F(5), F(3))
    for i in range(3):
        abstract_values = (wlower[i], (wlower[i]+wupper[i])/2, wupper[i])
        average = sum(hh*ww for hh, ww in zip(weights, abstract_values))/sum(weights)
        check(f'generic common positive averaging retains coordinate {i+1}', wlower[i] <= average <= wupper[i])

    paths = [
        'paper/SEVEN_DEGREE_RESPONSE_ENVELOPES_2026_09_27.md',
        'experiments/seven_degree_response_envelopes_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SEVEN_DEGREE_GAIN_REFINEMENT_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/T5_ROTOR_ORDERING_VERDICT_2026_09_18.md',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Free algebra and whole-domain scalar bounds only; the increment fixture is nonoptical.',
        'optical_states': 0, 'optical_records': 0, 'optical_expression_evaluations': 0,
        'optical_derivative_boxes': 0, 'optical_forward_calls': 0,
        'raw_response_upper': raw_caps, 'source_relative_upper': ratio_caps,
        'exact_raw_upper': [str(x) for x in actual_raw_caps],
        'common_factor': 'Phi=1/(G3*v3^3)',
        'common_factor_bounds': [str(philow), str(phiupper)],
        'common_weight_lower': [str(x) for x in wlower],
        'common_weight_upper': [str(x) for x in wupper],
        'chi_lower': [str(x) for x in lower_chi], 'chi_upper': [str(x) for x in upper_chi],
        'exact_chi_lower_envelope': [str(x) for x in expected_chi_lower],
        'exact_chi_upper_envelope': [str(x) for x in actual_chi_upper],
        'formal_increment': [str(x) for x in increment], 'formal_cone_margin': str(cone),
        'independent_window_margin': str(independent),
        'joint_covariance_proved': False, 'general_seven_degree_inverse_proved': False,
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    path = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_response_envelopes.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'report': str(path)}))


if __name__ == '__main__':
    main()
