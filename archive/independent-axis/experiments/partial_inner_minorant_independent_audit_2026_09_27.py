"""Independent rational tests of generic Taylor minorants, never optical DAGs."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic
from risley_lattice import partial_inner_minorant_v13_2026_09_27 as partial


def main():
    checks, probes = [], 0

    def check(name, condition):
        assert condition, name
        checks.append(name)

    def certify(dag, box, anchor, coefficients=None, **settings):
        return partial.certify_partial_minorant(dag, box, output_name='f',
            inner_names=tuple(anchor), anchor=anchor, coefficients=coefficients, **settings)

    def replay(dag, box, anchor, certificate, coefficients=None, **settings):
        return partial.verify_partial_minorant(dag, box, certificate, output_name='f',
            inner_names=tuple(anchor), anchor=anchor, coefficients=coefficients, **settings)

    def probe(certificate, values, exact):
        nonlocal probes
        m = certificate['minorant']
        lower = m['constant'] + sum(a*values[name] for name, a in m['coefficients'].items())
        assert lower <= exact, (lower, exact, values)
        probes += 1

    b = arithmetic.ExpressionBuilder()
    h, x = b.input('h'), b.input('x')
    concave = b.freeze({'f': h-x.square()})
    box, anchor = {'h': (1,2), 'x': (-2,1)}, {'x': 0}
    c = certify(concave, box, anchor)
    m = c['minorant']
    check('asymmetric concave interval ready', c['status'] == 'ready')
    check('base retains whole outer value range', m['base_value_interval'] == (1,2))
    check('negative half-second coefficient used exactly once',
          m['half_second_remainder_interval'] == (-4,0) and m['constant'] == -3)
    check('concave lower bound attained at original product corner',
          m['whole_box_lower'] == 1-(-2)**2)
    check('fresh full-context replay', replay(concave, box, anchor, c))
    for H, X in product((F(1),F(3,2),F(2)), (F(-2),F(-1),F(0),F(1))):
        probe(c, {'x': X}, H-X*X)

    b = arithmetic.ExpressionBuilder()
    h, x = b.input('h'), b.input('x')
    bilinear = b.freeze({'f': h*x})
    box2, anchor2 = {'h': (-2,3), 'x': (-1,1)}, {'x': 0}
    c2 = certify(bilinear, box2, anchor2, {'x': 7})
    m2 = c2['minorant']
    check('whole-H base gradient is not frozen at an outer midpoint',
          m2['base_gradient_intervals']['x'] == (-2,3))
    check('arbitrary requested slope error keeps its signed product',
          m2['slope_error_intervals']['x'] == (-9,9))
    check('outer-inner mixed derivative is not an inner Hessian term',
          m2['half_second_remainder_interval'] == (0,0))
    check('forced-slope minorant attains a true corner',
          m2['constant'] == -9 and -9+7 == -2)
    check('requested slopes bind replay', replay(bilinear, box2, anchor2, c2, {'x': 7})
          and not replay(bilinear, box2, anchor2, c2))
    for H, X in product((F(-2),F(0),F(3)), (F(-1),F(0),F(1))):
        probe(c2, {'x': X}, H*X)

    b = arithmetic.ExpressionBuilder()
    h, x, z = b.input('h'), b.input('x'), b.input('z')
    mixed = b.freeze({'f': 5+h*x*z+x.square()-3*z.square()})
    box3 = {'h': (-1,2), 'x': (-1,2), 'z': (-2,1)}
    anchor3 = {'x': F(1,2), 'z': -F(1,2)}
    c3 = certify(mixed, box3, anchor3)
    check('two-inner mixed Hessian with nonzero anchor ready', c3['status'] == 'ready')
    check('only the two inner coordinates become base singletons',
          c3['base_inputs'] == {'h': (-1,2), 'x': (F(1,2),F(1,2)), 'z': (-F(1,2),-F(1,2))})
    before = probes
    for H, X, Z in product((F(-1)+F(3*j,8) for j in range(9)),
                           (F(-1)+F(3*j,8) for j in range(9)),
                           (F(-2)+F(3*j,8) for j in range(9))):
        probe(c3, {'x': X, 'z': Z}, 5+H*X*Z+X*X-3*Z*Z)
    check('729 independently evaluated exact mixed-polynomial comparisons', probes-before == 729)
    check('nonzero inner anchor binds replay', replay(mixed, box3, anchor3, c3)
          and not replay(mixed, box3, {'x': 0, 'z': 0}, c3))

    b = arithmetic.ExpressionBuilder()
    h, x = b.input('h'), b.input('x')
    reciprocal = b.freeze({'f': (2+x).reciprocal()+h*x})
    box4 = {'h': (-1,1), 'x': (-F(1,2),F(1,2))}
    c4 = certify(reciprocal, box4, {'x': 0})
    check('generic reciprocal has a strict whole-domain denominator', c4['status'] == 'ready')
    before = probes
    for H, X in product((F(-1),F(0),F(1)), (F(j,8) for j in range(-4,5))):
        probe(c4, {'x': X}, 1/(2+X)+H*X)
    check('27 exact rational reciprocal comparisons', probes-before == 27)

    b = arithmetic.ExpressionBuilder()
    h, x = b.input('h'), b.input('x')
    root = b.freeze({'f': (4+x).sqrt()+h*x})
    c5 = certify(root, box4, {'x': 0})
    check('generic root derivative guards hold over original box', c5['status'] == 'ready')
    before = probes
    for H, Q in product((F(-1),F(0),F(1)), (F(31,16),F(2),F(33,16))):
        X = Q*Q-4
        assert box4['x'][0] <= X <= box4['x'][1]
        probe(c5, {'x': X}, Q+H*X)
    check('nine exact perfect-square-root comparisons', probes-before == 9)

    for name, cap in (('max_nodes',0), ('max_operations',0), ('max_jet_entries',0)):
        refused = certify(mixed, box3, anchor3, **{name: cap})
        check('resource refusal has no minorant '+name,
              refused['status'] == 'unresolved' and refused['minorant'] is None)
    for op in ('sqrt', 'reciprocal'):
        b = arithmetic.ExpressionBuilder()
        x = b.input('x')
        getattr(b.constant(-1 if op == 'sqrt' else 0), op)()
        bad = b.freeze({'f': x+1})
        refused = certify(bad, {'x': (-1,1)}, {'x': 0})
        check('unused original domain violation retained '+op,
              refused['status'] == 'unresolved' and refused['minorant'] is None)

    attacks = [
        ('constant', lambda d: d['minorant'].__setitem__('constant', F(100))),
        ('outer interval', lambda d: d['inputs'].__setitem__('h', (F(0),F(0)))),
        ('base outer interval', lambda d: d['base_inputs'].__setitem__('h', (F(0),F(0)))),
        ('direction', lambda d: d['displacement'].__setitem__('x', (F(0),F(0)))),
        ('Boolean alias', lambda d: d.__setitem__('all_outer_intervals_retained', 1)),
    ]
    for name, change in attacks:
        corrupt = deepcopy(c3)
        change(corrupt)
        check('replay refuses forged '+name, not replay(mixed, box3, anchor3, corrupt))
    check('replay refuses changed original outer box',
          not replay(mixed, dict(box3,h=(-1,1)), anchor3, c3))
    check('replay refuses caller precision mismatch',
          not replay(mixed, box3, anchor3, c3, bits=64))
    check('ready generic certificate claims no optical provenance',
          c3['source_binding_verified'] is False and c3['profile_exclusion_proved'] is False)
    check('total independent exact function comparisons', probes == 786)

    paths = (
        'paper/PARTIAL_INNER_MINORANT_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/partial_inner_minorant_independent_audit_2026_09_27.py',
        'risley_lattice/partial_inner_minorant_v13_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/smooth_dag_taylor_2026_09_27.py',
        'paper/SEVEN_DEGREE_RESIDUAL_MINORANT_V13_2026_09_27.md',
        'paper/SEVEN_DEGREE_RESIDUAL_MINORANT_SOURCE_AUDIT_V13_2026_09_27.md',
        'risley_lattice/seven_degree_residual_minorant_v13_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/seven_degree_residual_minorant_v13_control.json',
    )
    report = dict(status='PASS',check_count=len(checks),checks=checks,
        independent_exact_function_comparisons=probes,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
        generic_nonoptical_arithmetic_only=True,optical_numerical_evaluations=0,
        observations_instantiated=0,actual_optical_exclusions_proved=0,
        full18_recovery_proved=False)
    target = ROOT/'experiments/results/universal_attack_2026_09_27/partial_inner_minorant_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),exact_comparisons=probes)))


if __name__ == '__main__':
    main()
