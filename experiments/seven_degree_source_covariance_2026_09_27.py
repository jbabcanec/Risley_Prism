"""Free algebra and generic rational responses only; no optical evaluation.

This script does not import a forward model, optical graph, or derivative
enclosure kernel. The rational position recurrence is an all-domain scalar
majorant, not a trajectory. Generic response examples are deliberately not
claimed to be realizable by the native three-prism model.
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
        check(name, sp.simplify(expression) == 0)

    s, z, c = sp.symbols('s z c', real=True, nonzero=True)
    beta, gain = sp.Function('beta')(s), sp.Function('gain')(s)
    W = sp.atan(beta + z*gain)
    S = sp.diff(W, z)
    zero('exact atan source derivative', S-gain/(1+(beta+z*gain)**2))
    ratio = sp.diff(W, s)/(c*S)
    zero('atan denominator cancels in source-relative wedge column',
         ratio-(sp.diff(beta, s)+z*sp.diff(gain, s))/(c*gain))
    zero('source dependence of the ratio is exactly affine',
         sp.diff(ratio, z)-sp.diff(gain, s)/(c*gain))
    zero('source-relative ratio has zero second source derivative', sp.diff(ratio, z, 2))

    a, B, cs, sn, R, T, q, vv = sp.symbols('a B cs sn R T q vv', nonzero=True)
    q_a = cs-a*sn/B
    b_a = cs*q_a+sn*q*q_a/R
    zero('old source/angular reciprocity from the actual scalar identities',
         (B*R/(vv*T)*b_a-1).subs(vv, q*sn+R*cs).subs(T, B*cs-a*sn))

    A = sp.Matrix(3, 3, sp.symbols('a0:9'))
    p = sp.Matrix(sp.symbols('p0:3'))
    row = sp.Matrix(1, 3, sp.symbols('r0:3'))
    sigma = sp.symbols('sigma', nonzero=True)
    J4 = A.row_join(p).col_join(row.row_join(sp.Matrix([[sigma]])))
    schur = A-p*row/sigma
    zero('exact three-wedge/source Schur determinant', J4.det()-sigma*schur.det())
    yrow = sp.Matrix(1, 4, sp.symbols('y0:4'))
    sy = sp.symbols('sy')
    J5 = J4.row_join(sp.zeros(4, 1)).col_join(yrow.row_join(sp.Matrix([[sy]])))
    zero('old five-feature Y row has no determinant feedback', J5.det()-sy*J4.det())

    mx, eps, ky, X, Y = sp.symbols('mx eps ky X Y', positive=True)
    residual = mx*X**2+eps*sy*Y**2-eps*ky*X*Y-(mx*X**2/2+eps*sy*Y**2/2)
    square = mx*(X-eps*ky*Y/mx)**2/2+eps*(sy-eps*ky**2/mx)*Y**2/2
    zero('fixed small Y metric absorbs the one-way cross block', residual-square)

    # Symbolic covariance identities for arbitrary rows and positive weights.
    w = sp.symbols('w0:3', positive=True)
    uu = [sp.Matrix([sp.Symbol(f'u{k}_{j}') for j in range(2)]) for k in range(3)]
    ee = [sp.Matrix([sp.Symbol(f'e{k}_{j}') for j in range(2)]) for k in range(3)]
    mu = sum(w)
    mean_u = sum((w[k]*uu[k] for k in range(3)), sp.zeros(2, 1))/mu
    mean_e = sum((w[k]*ee[k] for k in range(3)), sp.zeros(2, 1))/mu
    cross = sum((w[k]*uu[k]*ee[k].T for k in range(3)), sp.zeros(2))-mu*mean_u*mean_e.T
    centered = sum((w[k]*(uu[k]-mean_u)*(ee[k]-mean_e).T
                    for k in range(3)), sp.zeros(2))
    check('centered error matrix equals exact weighted Schur cross block',
          all(sp.cancel((cross-centered)[i, j]) == 0 for i in range(2) for j in range(2)))
    Kmat = sum((w[k]*uu[k]*uu[k].T for k in range(3)), sp.zeros(2))-mu*mean_u*mean_u.T
    Gcenter = sum((w[k]*(uu[k]-mean_u)*(uu[k]-mean_u).T
                    for k in range(3)), sp.zeros(2))
    check('baseline Schur block is a weighted covariance',
          all(sp.cancel((Kmat-Gcenter)[i, j]) == 0 for i in range(2) for j in range(2)))
    cc = sp.symbols('cc')
    hv = sp.Matrix(sp.symbols('h0:2'))
    scalar_values = [(hv.T*uu[k])[0] for k in range(3)]
    mean_scalar = sum(w[k]*scalar_values[k] for k in range(3))/mu
    zero('source elimination minimizes a weighted square',
         sum(w[k]*(cc+scalar_values[k])**2 for k in range(3))
         -sum(w[k]*(scalar_values[k]-mean_scalar)**2 for k in range(3))
         -mu*(cc+mean_scalar)**2)

    check('seven-degree positive transfer lower envelope', F(1, 5)/F(29, 16) == F(16, 145))
    check('retained all-prism gain product below three', F(11, 8)**3 == F(1331, 512) < 3)
    check('normalized source and initial beam position cap', (5+6*F(15, 32))/50 == F(5, 32))
    check('normalized glass increment cap', F(3, 50)*F(3, 4) == F(9, 200))
    check('two air-gap normalized shift caps', F(15, 50)*20 == 6)
    P = F(5, 32)
    majorants = []
    for air_cap in (F(6), F(6), F(20)):
        P = F(11, 8)*(P+F(9, 200))+air_cap
        majorants.append(P)
    check('three-stage scalar position majorant constants', majorants == [F(40171, 6400), F(752249, 51200), F(16492083, 409600)])
    flat = F(36, 50)*F(15, 32)+F(9, 50)*F(7, 16)
    check('flat offset cap excludes the final distance term', flat == F(333, 800))
    check('uniform normalized atan argument envelope', P+flat == F(16662579, 409600) < 41)
    source_floor = F(16, 145)**3/(1+41**2)
    check('new uniform mean-source derivative floor', source_floor == F(2048, 2563893625) > F(1, 2**21))
    gamma, h = F(18, 25), F(211, 400)
    check('ratio-window coefficient using the existing sampling constants', 2*h/gamma == F(211, 144))
    threshold = F(1, 3*2**21)/(2*h/gamma)
    check('crude source-floor covariance threshold is correctly quantified', threshold == F(48, 211*2**21))

    # All following examples are abstract, exactly rational response families.
    radius = sp.Rational(7, 10)
    signs = list(product((-1, 1), repeat=3))
    U = [radius*sp.Matrix(t) for t in signs]
    design = [u.col_join(sp.ones(1, 1)) for u in U]
    Q = sum((d*d.T for d in design), sp.zeros(4))/8
    check('generic design exact raw Gram', Q == sp.diag(*([radius**2]*3+[1])))
    check('generic design meets the broad normalized Gram floor', 2*radius**2 > sp.Rational(18, 25))
    check('generic rotor moments meet the existing RMS cap', radius**2 < sp.Rational(211, 400))

    def covariance(weights, columns):
        mass = sum(weights)/8
        left = sum((weights[k]*U[k] for k in range(8)), sp.zeros(3, 1))/8
        right = sum((weights[k]*columns[k] for k in range(8)), sp.zeros(3, 1))/8
        block = sum((weights[k]*U[k]*columns[k].T for k in range(8)), sp.zeros(3))/8
        return sp.simplify(block-left*right.T/mass)

    rescue_weights = [sp.Rational(9 if t == (1, 1, 1) else 1) for t in signs]
    rescue = covariance(rescue_weights, U)
    check('shared-ratio example remains positive despite large source spread',
          rescue == sp.Rational(49, 100)*sp.eye(3)+sp.Rational(49, 200)*sp.ones(3))
    check('old separated response-window test fails the shared-ratio example',
          2*h*(3*F(4, 5)**2)/(gamma-F(4, 5)**2) == F(633, 25) > 1)

    t = sp.symbols('t', real=True)
    zero('global positive generic effective-wedge slope certificate',
         (1-t*t)/(1+t*t)**2+sp.Rational(1, 8)
         -(t*t-3)**2/(8*(1+t*t)**2))
    preferred = [(1, 1, 1), (1, 1, -1), (1, -1, 1)]
    indicators = [[int(sign == preferred[j] or sign == tuple(-v for v in preferred[j]))
                   for j in range(3)] for sign in signs]
    L = sp.Rational(1, 100)
    variables = sp.Matrix(sp.symbols('v0:3'))
    beta_rows = []
    for k in range(8):
        terms = [U[k][j]*variables[j] for j in range(3)]
        beta_rows.append(sum(terms[j]+7*indicators[k][j]*terms[j]/(1+(terms[j]/L)**2)
                             for j in range(3)))
    check('generic opposite rows keep exact mean zero at z zero',
          all(sp.simplify(beta_rows[k]+beta_rows[signs.index(tuple(-a for a in signs[k]))]) == 0
              for k in range(8)))
    cols0 = [sp.Matrix([U[k][j]*(1+7*indicators[k][j]) for j in range(3)]) for k in range(8)]
    J0 = covariance([sp.Integer(1)]*8, cols0)
    Amat = sp.Matrix([[1, 1, 1], [1, 1, -1], [1, -1, 1]])
    check('generic zero-point covariance has the claimed exact form', J0 == radius**2*(sp.eye(3)+sp.Rational(7, 4)*Amat))
    check('generic covariance has a negative direction', J0*sp.Matrix([-1, 1, 1]) == -sp.Rational(3, 4)*radius**2*sp.Matrix([-1, 1, 1]))
    check('generic zero-point determinant is strictly negative', J0.det() == -sp.Rational(243, 16)*radius**6 < 0)
    endpoint = {v: L/radius for v in variables}
    endpoint_beta = [sp.factor(b.subs(endpoint)) for b in beta_rows]
    endpoint_weights = [1/(1+b*b) for b in endpoint_beta]
    endpoint_columns = [sp.Matrix([sp.factor(sp.diff(beta_rows[k], variables[j]).subs(endpoint))
                                    for j in range(3)]) for k in range(8)]
    check('generic small endpoint has every response ratio equal one', endpoint_columns == U)
    check('generic small endpoint stays within one-seventieth', L/radius == sp.Rational(1, 70))
    J1 = covariance(endpoint_weights, endpoint_columns)
    check('generic endpoint covariance is symmetric', J1 == J1.T)
    check('generic endpoint covariance is positive definite by all principal minors',
          J1[0, 0] > 0 and J1[:2, :2].det() > 0 and J1.det() > 0)
    check('generic endpoint weights are strictly positive exact rationals',
          all(w.is_Rational and w > 0 for w in endpoint_weights))
    check('generic determinant orientation changes across the small box', J0.det()*J1.det() < 0)

    paths = [
        'paper/SEVEN_DEGREE_SOURCE_COVARIANCE_2026_09_27.md',
        'experiments/seven_degree_source_covariance_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
        'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/EXACT_MONOTONE_WEDGE_2026_09_22.md',
        'paper/BROAD_WEDGE_INVERSE_2026_09_22.md',
        'paper/BROAD_WEDGE_RELEASE_2026_09_22.md',
        'paper/UNIVERSAL_TRANSFER_GAIN_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/OUTSIDE_OPTICAL_STRUCTURE_2026_09_17.md',
        'risley_lattice/native_feature_chart.py',
    ]
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        seven_degree_raw_mean_source_derivative_lower='1/2097152',
        sharper_rational_source_derivative_lower=str(source_floor),
        source_derivative_upper='3', source_bounds_strict=True,
        normalized_position_majorants=[str(p) for p in majorants],
        normalized_atan_argument_upper='41',
        separate_ratio_radius_squared_threshold=str(threshold),
        generic_shared_ratio_covariance=[[str(a) for a in row] for row in rescue.tolist()],
        generic_bad_endpoint_determinant=str(J0.det()),
        generic_positive_endpoint_determinant=str(J1.det()),
        old_five_feature_Y_DC_automatically_positive=False,
        proposed_fifth_feature='raw Y mean, replacing fitted Y DC',
        generic_countermodel_is_a_native_optical_counterexample=False,
        actual_canonical_covariance_positive_proved=False,
        seven_degree_inverse_proved=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_expression_evaluations=0,
        optical_derivative_boxes=0, optical_inverse_iterations=0,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_source_covariance.json'
    out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'free-algebra/rational checks; no optical numerical calls')


if __name__ == '__main__':
    main()
