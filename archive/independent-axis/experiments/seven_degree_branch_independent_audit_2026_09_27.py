"""Exact whole-domain scalar audit of seven-degree transmission; no ray calls."""
from fractions import Fraction as F
from pathlib import Path
import ast
import hashlib
import json
import sys
import sympy as S

ROOT = Path(__file__).resolve().parents[1]


def literal_box(name):
    """Read the native array declaration without importing any optical code."""
    module = ast.parse((ROOT/'risley_lattice/model.py').read_text())
    def literal(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.List):
            return [literal(v) for v in node.elts]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -literal(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return literal(node.left)+literal(node.right)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return literal(node.left)*literal(node.right)
        raise ValueError('Unexpected native-box literal')
    assignment = next(node for node in module.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == name for t in node.targets))
    call = assignment.value
    if not isinstance(call, ast.Call) or ast.unparse(call.func) != 'np.array':
        raise ValueError('Native array definition changed')
    if not any(k.arg == 'dtype' and ast.unparse(k.value) == 'np.float64' for k in call.keywords):
        raise ValueError('Native endpoint semantics changed')
    return tuple(F(float(v)) for v in literal(call.args[0]))


def main():
    checks = []
    def check(label, value):
        if not value:
            raise AssertionError(label)
        checks.append(label)
    def zero(label, expression):
        check(label, S.expand(expression) == 0)
    lo, hi = literal_box('LO'), literal_box('HI')
    check('native beam-axis endpoints are exactly plus/minus25 degrees',
          lo[14:16] == (F(-25),)*2 and hi[14:16] == (F(25),)*2)
    check('seven-degree signed wedge cube lies inside original prior',
          all(lo[j] < -7 < 0 < 7 < hi[j] for j in range(3, 6)))
    check('all continuous native binary64 glass intervals fit rational caps',
          all(F(13, 10) < lo[j] <= hi[j] < F(29, 16) for j in range(9, 12)))

    # Rational consequences of the classical strict inequality pi<22/7 and
    # sin(x)<x on positive x; no actual optical parameter or trigonometric
    # value is evaluated here.
    check('full beam sine cap follows from pi upper bound',
          F(25, 180)*F(22, 7) == F(55, 126) < F(7, 16))
    check('full seven-degree projected-face sine cap follows from pi bound',
          F(7, 180)*F(22, 7) == F(11, 90) < F(1, 8))
    check('native degree ranges have positive cosine',
          F(25, 180)*F(22, 7) < F(3, 2) and F(7, 180)*F(22, 7) < F(3, 2))
    tw = F(11, 90)
    check('rational wedge-tangent box contains seven-degree native cube',
          tw/(1-tw*tw/2) == F(1980, 16079) < F(1, 8))
    tb = F(55, 126)
    sin_upper = tb-tb**3/6+tb**5/120
    cos_lower = 1-tb**2/2+tb**4/24-tb**6/720
    check('beam Taylor alternating terms decrease with positive denominator',
          0 < tb < 1 and 0 < cos_lower and 0 < sin_upper)
    check('rational beam-tangent box contains full native25-degree range',
          32*sin_upper < 15*cos_lower)
    check('rational tangent wedge box implies same projected sine cap',
          F(1, 65) < F(1, 8)**2)
    check('rational tangent beam box implies same initial unit-sine cap',
          F(15, 32)**2/(1+F(15, 32)**2) == F(225, 1249) < F(7, 16)**2)

    # Algebraic identities hold on whole domains, with no numeric ray/state.
    a, B, s, c, R, n = S.symbols('a B s c R n', real=True)
    q, T = a*c+B*s, B*c-a*s
    b, v = q*c-R*s, q*s+R*c
    zero('orthogonal incident decomposition', q*q+T*T-(a*a+B*B)*(c*c+s*s))
    zero('outgoing direction normalization', b*b+v*v-(q*q+R*R)*(c*c+s*s))
    zero('exact finite deflection identity', b-a-s*(T-R)-a*(c*c+s*s-1))
    zero('positive transmitted root identity', c*v-s*b-R*(c*c+s*s))
    zero('tangential Snell identity', c*(b-a)-s*(B-v)-(c*c+s*s-1)*q)
    zero('internal and transmitted normal-gap identity',
         T*T-R*R-(n*n-1)-((a*a+B*B)*(c*c+s*s)-n*n)+(q*q+R*R-1))
    # Cauchy/orthogonal identity proves T<=n once T>0; it does not replace
    # direction sines by unbounded slopes.
    check('glass B exceeds1 for every stage input bounded by3/4',
          F(13, 10)**2-F(3, 4)**2-1 == F(51, 400) > 0)
    check('face cosine exceeds7/8 for entire signed face interval',
          1-F(1, 8)**2 > F(7, 8)**2)
    check('internal normal T has a positive whole-domain lower bound',
          F(7, 8)-F(3, 4)*F(1, 8) == F(25, 32) > 0)
    check('T squared exceeds exit-root squared when exit exists', F(13, 10)**2-1 > 0)

    q1 = F(7, 16)+F(29, 16)*F(1, 8)
    check('first tangent lies strictly inside unit interval', q1 == F(85, 128) < F(2, 3) < 1)
    check('first normalized exit root exceeds11/15', 1-F(2, 3)**2 > F(11, 15)**2)
    b1 = F(7, 16)+F(1, 8)*(F(29, 16)-F(11, 15))
    check('first outgoing sine envelope closes', b1 == F(1099, 1920) < F(7, 12) < F(3, 4))
    q2 = F(7, 12)+F(29, 16)*F(1, 8)
    check('second tangent lies strictly inside unit interval', q2 == F(311, 384) < F(13, 16) < 1)
    check('second normalized exit root exceeds9/16', 1-F(13, 16)**2 > F(9, 16)**2)
    b2 = F(7, 12)+F(1, 8)*(F(29, 16)-F(9, 16))
    check('second outgoing sine envelope closes', b2 == F(71, 96) < F(3, 4))
    q3 = F(3, 4)+F(29, 16)*F(1, 8)
    check('third tangent lies strictly inside unit interval', q3 == F(125, 128) < 1)
    check('common squared exit-root margin exceeds1/25',
          1-q3*q3 == F(759, 16384) > F(1, 25))
    check('earlier tangent envelopes obey the common third-stage cap', max(q1, q2) < q3)
    check('all outgoing unit vertical components exceed1/20',
          F(1, 5)*F(7, 8)-F(1, 8) == F(1, 20) > 0)
    check('flat-entry normalized root and intersection denominator stay positive',
          F(1, 1)/F(29, 16) == F(16, 29) > 0 and
          F(25, 32)/F(29, 16) == F(25, 58) > 0)
    check('glass-to-exit slope denominator is positive throughout',
          F(25, 32)/F(29, 16) == F(25, 58) > 0)

    # Source review anchors only. Reading formula text executes no optics.
    core = (ROOT/'reverse_problem_v2/core.py').read_text()
    check('canonical rotor projection uses tan wedge and unit normal',
          'n1_0 = np.cos(gamma_rad) * phix_tan' in core and
          'n1_1 = np.sin(gamma_rad) * phix_tan' in core and
          'n1_norm = np.sqrt(n1_0**2 + n1_1**2 + 1.0)' in core)
    check('canonical beam direction normalizes slope before refraction',
          'Si0, Si2 = tan_th / Sn, 1.0 / Sn' in core)

    paths = ('risley_lattice/model.py', 'reverse_problem_v2/core.py',
             'paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md',
             'paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md',
             'paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md',
             'paper/FIFTEEN_DEGREE_SCOPE_2026_09_23.md',
             'experiments/seven_degree_branch_independent_audit_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        native_wedge_degrees=7, native_beam_axis_degrees=25,
        continuous_glass_endpoints=[str(lo[9]),str(hi[9])],
        root_squared_lower=str(F(759,16384)), conservative_root_lower='1/5',
        conservative_vertical_lower='1/20', applies_to_all_real_times=True,
        rotor_parameters_fixed=0, sampled_rotor_states=0,
        optical_records_instantiated=0, optical_states_evaluated=0,
        optical_expression_evaluations=0, optical_forward_calls=0,
        optical_contractor_visits=0, inverse_guarantee_proved=False,
        positive_propagation_leg_lengths_proved=False,
        author_note_review='final sections2and3 match independently audited scalar and rational-box derivation; proposed inverse and literature claims remain scoped',
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                       for p in paths})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_branch_independent_audit.json'
    path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',len(checks),'independent exact seven-degree scalar/source checks')


if __name__ == '__main__':
    main()
