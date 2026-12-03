"""Free algebra / whole-domain rational envelopes; NO optical evaluation.

No forward, source graph, optical DAG or numerical derivative API is imported.
The native binary64 glass endpoints are used only in rational comparisons.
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

    q, T, R, c, s = sp.symbols('q T R c s', nonzero=True)
    a, B = q*c-T*s, q*s+T*c
    b, v = q*c-R*s, q*s+R*c
    delta, M = T-R, B*R/(v*T)
    circles = sp.groebner([c*c+s*s-1, q*q+R*R-1], c, q, s, R, T)

    def circle_zero(name, expression):
        numerator = sp.cancel(expression).as_numer_denom()[0]
        check(name, circles.reduce(sp.expand(numerator))[1] == 0)

    circle_zero('rotation gives incoming sine q*c-T*s', a*c+B*s-q)
    circle_zero('rotation gives glass face-normal T', B*c-a*s-T)
    circle_zero('outgoing ray is unit', b*b+v*v-1)
    circle_zero('R*v+q*b equals face cosine', R*v+q*b-c)
    circle_zero('q*v-R*b equals face sine', q*v-R*b-s)
    circle_zero('outgoing sine differs by s*Delta', b-a-s*delta)
    fa = (c+s*q/R)*T/B
    fs_direct = T-s*q/c+s*q*T/(c*R)-R
    fs = v*delta/(c*R)
    circle_zero('source/angular reciprocity', M*fa-1)
    circle_zero('wedge direction derivative', fs_direct-fs)
    zero('root-free wedge/source factor eta', M*fs-B*delta/(c*T))

    # Derivatives of log M from B_a=-a/B, T_a=-q/B,
    # R_a=-q*T/(B*R), v_a=-b*T/(B*R); similarly for s.
    Ma = M*(-a/B**2-q*T/(B*R**2)+b*T/(B*R*v)+q/(B*T))
    Ms = M*(-q*T/(c*R**2)+b*delta/(c*R*v)+q/(c*T))
    contact_c = B/T*(s+q*R*v/T)
    contact_d = s*delta*(c/T+q*q*v*(T+R)/T**3)
    circle_zero('exact wedge contact identity', -Ms*v**3/fs-contact_c)
    circle_zero('exact incoming contact identity', -M*Ma*v**3-contact_d)
    zero('correlated denominator H', M*M*v**3-B*B*R*R*v/(T*T))
    aa, nn, qq = sp.symbols('a n q')
    zero('SOS proving T squared >= B squared R squared',
         nn**2-qq**2-(nn**2-aa**2)*(1-qq**2)
         -((nn**2-1)*qq**2+aa**2*(1-qq**2)))

    # Exact cubic Bernstein coefficients on a complete closed partition.
    x, t = sp.symbols('x t')
    p1 = sp.Rational(121, 1024)*(sp.Rational(69, 100)+x)-(1-x)*x*x
    p2 = sp.Rational(4, 25)*(sp.Rational(69, 100)+x)-x*(1-x)**2
    bernstein = {}
    for label, poly in [('p1', p1), ('p2', p2)]:
        rows = []
        for j in range(4):
            transformed = sp.Poly(sp.expand(poly.subs(x, (j+t)/4)), t)
            coeff = [sp.expand(sum(transformed.nth(k)*sp.binomial(i, k)/sp.binomial(3, k)
                                  for k in range(i+1))) for i in range(4)]
            rebuilt = sum(coeff[i]*sp.binomial(3, i)*t**i*(1-t)**(3-i) for i in range(4))
            zero(f'{label} Bernstein reconstruction quarter {j}', rebuilt-transformed.as_expr())
            check(f'{label} all Bernstein coefficients positive quarter {j}', min(coeff) > 0)
            rows.append(coeff)
        bernstein[label] = rows
    check('first global Bernstein coefficient floor', min(sum(bernstein['p1'], [])) == sp.Rational(1247, 307200))
    check('second global Bernstein coefficient floor', min(sum(bernstein['p2'], [])) == sp.Rational(449, 60000))
    check('glass-normal uniform lower comparison', F(69, 100) > F(4, 5)**2)
    check('wedge contact strict uniform cap', F(37, 32)*(F(1, 8)+F(11, 32)+F(1, 20)) == F(3071, 5120) < F(3, 5))
    check('incoming contact strict uniform cap', F(1, 8)*(1+F(2, 5)+F(5, 32)) == F(249, 1280) < F(1, 5))

    # The following are prior-wide scalar inequalities, not optical states.
    check('native lower binary64 endpoint exceeds rational proof floor', F(1.3) > F(13, 10))
    check('native upper binary64 endpoint below rational proof cap', F(1.8) < F(29, 16))
    incoming = (F(7, 16), F(7, 12), F(3, 4))
    glass = (F(6, 5), F(8, 7), F(21, 20))
    for i, (cap, floor) in enumerate(zip(incoming, glass)):
        check(f'stage {i+1} glass-root comparison', F(13, 10)**2-cap**2 > floor**2)
    check('stage one outgoing sine coarsening', F(1099, 1920) < F(7, 12))
    check('stage two outgoing sine coarsening', F(71, 96) < F(3, 4))
    check('stage one vertical lower comparison', 1-F(1099, 1920)**2 > F(13, 16)**2)
    check('stage two vertical lower comparison', 1-F(71, 96)**2 > F(2, 3)**2)
    check('stage one slope upper comparison', F(7, 12)/F(13, 16) < F(7, 9))
    check('stage two slope upper comparison', F(3, 4)/F(2, 3) < F(8, 7))
    check('initial signed source-position envelope', 5+6*F(15, 32) == F(125, 16))

    d, g = sp.symbols('d g')
    q1 = sp.Rational(285, 32)
    q2 = sp.Rational(3527, 256)+sp.Rational(7, 9)*g
    q3 = sp.Rational(302299, 14336)+sp.Rational(1115, 504)*g
    zero('first contact-position majorant', q1-sp.Rational(125, 16)-3*sp.Rational(7, 16)/sp.Rational(6, 5))
    zero('second contact-position majorant', q2-sp.Rational(11, 8)*q1-3*sp.Rational(7, 12)/sp.Rational(8, 7)-sp.Rational(7, 9)*g)
    zero('third contact-position majorant', q3-sp.Rational(11, 8)*q2-3*sp.Rational(3, 4)/sp.Rational(21, 20)-sp.Rational(8, 7)*g)
    A2 = sp.Rational(48, 29)+d-q3/5
    B2 = g+sp.Rational(8, 27)*A2-q2/5
    A1 = sp.Rational(48, 29)+B2
    l1 = g+sp.Rational(2197, 4096)*A1-3*q1/5
    l2 = g+sp.Rational(8, 27)*A2-3*q2/5
    l3 = d-3*q3/5
    expressions = {'A2': A2, 'B2': B2, 'l1': l1, 'l2': l2, 'l3': l3}
    minima = {}
    for label, expression in expressions.items():
        check(f'{label} is affine on the complete native geometry rectangle', sp.Poly(expression, d, g).total_degree() <= 1)
        minima[label] = min(expression.subs({d: dd, g: gg}) for dd, gg in product((50, 200), (2, 15)))
    expected = {'A2': sp.Rational(254441107, 6236160), 'B2': sp.Rational(401794577, 31570560),
                'l1': sp.Rational(565155915749, 129313013760), 'l2': sp.Rational(20816729, 3157056),
                'l3': sp.Rational(1249903, 71680)}
    for label, floor in [('A2', 40), ('B2', 12), ('l1', 4), ('l2', 6), ('l3', 17)]:
        check(f'{label} exact minimum and strict positive margin', minima[label] == expected[label] and minima[label] > floor)
    normalized = (sp.Rational(2, 25), sp.Rational(3, 25), sp.Rational(17, 50))
    for i, (expression, floor) in enumerate(zip((l1, l2, l3), normalized)):
        check(f'normalized lever {i+1} uniform bound on all geometry corners',
              min((expression-floor*d).subs({d: dd, g: gg}) for dd, gg in product((50, 200), (2, 15))) > 0)
    check('eta denominator cap', 1+F(3, 4)*F(1, 8) == F(35, 32))
    check('eta uniform lower floor', F(3, 10)/F(35, 32) == F(48, 175))
    ratios = [sp.Rational(48, 175)*normalized[i]*sp.Rational(8, 11)**i for i in range(3)]
    for i, ratio in enumerate(ratios):
        check(f'actual response ratio {i+1} exceeds one fiftieth', ratio > sp.Rational(1, 50))

    # Free local chain rule: no physical values have been substituted.
    mm, vv, ell, Q, D, C, lam, gp, eta, plate = sp.symbols('M v ell Q D C lam Gprev eta plate', nonzero=True)
    H = mm**2*vv**3
    M_a, M_s, f_s = -D/(mm*vv**3), -C*eta/(mm*vv**3), eta/mm
    P_a = M_a*Q+mm*plate+ell/(mm*vv**3)
    zero('exact backward angular lever recurrence', (P_a+lam/mm)/mm-(plate+(ell-Q*D+vv**3*lam)/H))
    P_s = M_s*Q+ell*f_s/vv**3
    zero('exact wedge response with canceled downstream source gain',
         (P_s+lam*f_s)/(gp*mm)-eta*(ell+vv**3*lam-Q*C)/(gp*H))
    ms = sp.symbols('m1:4', nonzero=True)
    etas = sp.symbols('eta1:4')
    cs = sp.symbols('C1:4')
    ds = sp.symbols('D1:4')
    hs = sp.symbols('H1:4', nonzero=True)
    for j in range(3):
        angular = etas[j]/ms[j]/sp.prod(ms[j+1:]) * sp.prod(ms)
        zero(f'angular ratio cancellation prism {j+1}', angular-sp.prod(ms[:j])*etas[j])
        direct = -etas[j]*cs[j]/hs[j]
        for i in range(j+1, 3):
            direct += -ds[i]/hs[i] * etas[j]/sp.prod(ms[j:i])
        formula = -etas[j]*(cs[j]/hs[j]+sum(ds[i]/(hs[i]*sp.prod(ms[j:i])) for i in range(j+1, 3)))
        zero(f'log source-gain chain prism {j+1}', direct-formula)

    paths = [
        'paper/SEVEN_DEGREE_RESPONSE_RATIOS_2026_09_27.md',
        'experiments/seven_degree_response_ratios_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md',
        'paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md',
        'paper/ATTACK_STATE_CONTRACTION_2026_09_17.md',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/SOURCE_NORMALIZED_RESPONSE_2026_09_27.md',
    ]
    report = {
        'status': 'PASS', 'checks': len(checks), 'check_names': checks,
        'scope': 'Free identities and rational prior-wide inequalities only; no optical numerical evaluation.',
        'optical_states': 0, 'optical_records': 0,
        'optical_expression_evaluations': 0, 'optical_derivative_boxes': 0,
        'optical_forward_calls': 0,
        'new_result': 'Each actual effective-sine response F_sj/(d F_p) exceeds 1/50 on the seven-degree domain.',
        'joint_covariance_proved': False, 'seven_degree_inverse_proved': False,
        'bernstein_coefficients': {key: [[str(v) for v in row] for row in rows] for key, rows in bernstein.items()},
        'affine_envelope_minima': {key: str(value) for key, value in minima.items()},
        'response_ratio_floors': [str(value) for value in ratios],
        'sources': {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
    }
    destination = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_response_ratios.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': report['status'], 'checks': len(checks), 'report': str(destination)}))


if __name__ == '__main__':
    main()
