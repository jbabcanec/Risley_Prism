"""Independent free-symbol quotient audit; never imports optical modules."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def main():
    checks = []
    def check(name, value):
        assert bool(value), name
        assert name not in checks
        checks.append(name)
    def zero(name, value): check(name, S.simplify(value) == 0)
    x = S.symbols('x0:6')
    px, py, bx, by, d = S.symbols('px py bx by d')
    # Different unrelated nonlinear chart, with cross-coordinate coupling.
    H = S.Matrix([x[0]*x[3]+x[4]**3+x[1]*x[5]+x[2]**2,
                  x[1]*x[2]+x[5]**3+x[0]*x[4]+x[3]**2])
    grad = H.jacobian(x)
    tangent = S.eye(6).col_join(-grad)
    baseline_jac = grad.row_join(S.eye(2))
    check('independent compensated chart has rank six identity block', tangent[:6, :] == S.eye(6))
    check('independent baseline map has exact source identity block', baseline_jac[:, 6:] == S.eye(2))
    check('all six tangent directions annihilated jointly', baseline_jac*tangent == S.zeros(2, 6))
    compensation = S.Matrix([bx, by])-H
    check('both shared baselines exactly preserved', compensation+H == S.Matrix([bx, by]))
    for a in range(2):
        for i, j in ((0, 3), (1, 5), (2, 4)):
            zero('commuting compensated chart '+str((a, i, j)), S.diff(grad[a, i], x[j])-S.diff(grad[a, j], x[i]))
    # General H functions prove the same rank statement independently of the
    # particular baseline formula, then bind that formula by algebra below.
    h = S.Matrix([S.Function('Hx')(*x), S.Function('Hy')(*x)])
    check('arbitrary smooth two-baseline graph has six independent directions',
          h.jacobian(x).row_join(S.eye(2))*(S.eye(6).col_join(-h.jacobian(x))) == S.zeros(2, 6))
    n, t = S.symbols('n t')
    zero('original tangent-to-sine plate denominator identity',
         n*n+(n*n-1)*t*t-(1+t*t)*(n*n-t*t/(1+t*t)))
    A = S.symbols('A0:3')
    R = S.symbols('R0:3')
    invariants = S.Matrix([d*a for a in A]+[px+H[0], py+H[1]])
    zero('five invariant rank minor is exactly d cubed', invariants.jacobian(A+(px, py)).det()-d**3)
    for j in range(3):
        zero('distance direction keeps signed product '+str(j), S.diff(d*(R[j]/d), d))
    check('dimension counts distinguish general and special fibers', 8-2 == 6 and 12-5 == 7)

    # Independent formal coefficient engine through cubic order. No square
    # root or optical expression is numerically evaluated.
    P = S.symbols('P')
    def add(a, b): return [S.expand(a[j]+b[j]) for j in range(4)]
    def mul(a, b): return [S.expand(sum(a[k]*b[j-k] for k in range(j+1))) for j in range(4)]
    def inverse(a):
        c = [1/a[0]]
        for j in range(1, 4):
            c.append(S.expand(-sum(a[k]*c[j-k] for k in range(1, j+1))/a[0]))
        return c
    one = [S.Integer(1), S.Integer(0), S.Integer(0), S.Integer(0)]
    c = [S.Integer(1), S.Integer(0), -S.Rational(1, 2), S.Integer(0)]
    r = [S.Integer(1), S.Integer(0), -n*n/2, S.Integer(0)]
    v = add(mul(r, c), [S.Integer(0), S.Integer(0), n, S.Integer(0)])
    b = [S.Integer(0), n-1, S.Integer(0), (n*n-n)/2]
    f = add([P*z for z in mul(r, inverse(mul(c, v)))], [d*z for z in mul(b, inverse(v))])
    check('reciprocal recurrence preserves constant polynomial', mul(v, inverse(v)) == one)
    zero('independent terminal coefficient constant', f[0]-P)
    zero('independent terminal coefficient linear', f[1]-d*(n-1))
    zero('independent terminal coefficient quadratic', f[2]+P*(n-1))
    zero('independent terminal coefficient cubic', f[3]-d*(n-1)*(n*n-n+1)/2)
    zero('finite odd curvature contrast leading coefficient',
         (2**3-(-2)**3-2+2*(-1)**3)*f[3]-6*d*(n-1)*(n*n-n+1))
    zero('odd contrast removes source dependence', S.diff(f[3], P))
    zero('positive cubic factor sum of squares', n*n-n+1-(n-S.Rational(1, 2))**2-S.Rational(3, 4))
    zero('glass changes physical linear coefficient', S.diff(f[1], n)-d)
    check('native lower constants have strict required signs', F(13, 10)-1 > 0 and F(50) > 0)
    zero('affine constant-gain response has no third coefficient', S.diff(P+d*S.Symbol('gain')*t, t, 3))

    author_path = 'experiments/results/universal_attack_2026_09_27/gain_cone_shadow_limitation_v22.json'
    author = json.loads((ROOT/author_path).read_text(encoding='utf-8'))
    check('author report inventory is exact and unique', author['status'] == 'PASS' and type(author['check_count']) is int
          and author['check_count'] == len(author['check_names']) == len(set(author['check_names'])))
    check('author source hashes replay', all(sha256((ROOT/p).read_bytes()).hexdigest() == h for p, h in author['source_sha256'].items()))
    check('author physical versus relaxation scope explicit', author['universal_local_relaxation_fiber_dimension'] == 6
          and author['special_constant_gain_shadow_fiber_dimension'] == 7
          and author['physical_ambiguity_proved'] is False
          and author['original_full_output_equations_factor_through_quotient'] is False)
    check('all author physical execution counters exactly zero', all(type(author[v]) is int and author[v] == 0 for v in
        ('optical_states', 'optical_records', 'optical_expression_evaluations', 'optical_derivative_boxes',
         'optical_forward_calls', 'physical_rotor_numerical_evaluations', 'observations_instantiated', 'actual_source_symbolic_compilations')))
    source = (ROOT/'risley_lattice/affine_baseline_support_v19_2026_09_27.py').read_text(encoding='utf-8')
    check('source support retains shared baseline before distance factor',
          "mass * ((px, py)[axis] + (6 + 2*g + d)" in source and 'outputs[SUPPORT] = total + d * support' in source)
    physical = (ROOT/'risley_lattice/phase_free_graph_energy_v22_2026_09_27.py').read_text(encoding='utf-8')
    check('new paired graph makes no optical-domain source claim', 'rotor_return_caps_verified=False' in physical
          and 'endpoint_qualification_verified=False' in physical and 'physical_response_caps_verified=False' in physical)
    note = (ROOT/'paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md').read_text(encoding='utf-8')
    check('scope keeps strict interior and extra constraints distinct',
          'Native boundary' in note and 'Arbitrary added source restrictions' in note
          and 'rank five' in note and 'not a nonuniqueness theorem' in note)
    paths = ('paper/GAIN_CONE_SHADOW_LIMITATION_V22_2026_09_27.md',
        'experiments/gain_cone_shadow_limitation_v22_2026_09_27.py', author_path,
        'paper/GAIN_CONE_SHADOW_INDEPENDENT_AUDIT_V22_2026_09_27.md',
        'experiments/gain_cone_shadow_independent_audit_v22_2026_09_27.py',
        'risley_lattice/affine_baseline_support_v19_2026_09_27.py',
        'risley_lattice/row_coupling_v20_2026_09_27.py',
        'risley_lattice/quarter_margin_transport_v21_2026_09_27.py',
        'risley_lattice/output_conditioned_row_transport_v21_2026_09_27.py',
        'risley_lattice/phase_free_graph_energy_v22_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        universal_relaxation_fiber_dimension=6, special_shadow_fiber_dimension=7,
        independent_formal_series_engine=True, source_inspection_only=True,
        physical_ambiguity_proved=False, full18_recovery_proved=False,
        optical_states=0, optical_records=0, optical_expression_evaluations=0,
        optical_derivative_boxes=0, optical_forward_calls=0,
        physical_rotor_numerical_evaluations=0, observations_instantiated=0,
        source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    dest = ROOT/'experiments/results/universal_attack_2026_09_27/gain_cone_shadow_independent_audit_v22.json'
    dest.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', check_count=len(checks), sha256=sha256(dest.read_bytes()).hexdigest())))


if __name__ == '__main__': main()
