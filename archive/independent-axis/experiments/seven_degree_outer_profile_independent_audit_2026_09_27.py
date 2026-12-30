"""Independent exact polytope audit on generic nonoptical inputs only."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
import importlib.util
from itertools import product
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
KERNEL = 'risley_lattice/seven_degree_outer_profile_v12_2026_09_27.py'


def main():
    package = types.ModuleType('generic_profile_audit')
    package.__path__ = [str(ROOT/'risley_lattice')]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        'generic_profile_audit.seven_degree_outer_profile_v12_2026_09_27', ROOT/KERNEL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    feedback_path = 'risley_lattice/seven_degree_profile_feedback_v12_2026_09_27.py'
    feedback_spec = importlib.util.spec_from_file_location('generic_profile_audit.feedback', ROOT/feedback_path)
    feedback_module = importlib.util.module_from_spec(feedback_spec)
    feedback_spec.loader.exec_module(feedback_module)
    checks = []
    support_cases = 0

    def check(name, value):
        assert value, name
        checks.append(name)

    def context(weight, radius):
        # Deliberately generic domains; no optical record or ray is instantiated.
        return dict(outer_box=((F(-1), F(1)),)*13,
                    inner_box=((F(-100), F(100)),)*5,
                    anchor_outer=(F(3),)*13, anchor_inner=(F(0),)*5,
                    anchor_distance=50*weight, sign_margin=F(1),
                    anchor_residual=F(0), allowance=F(0),
                    outer_variation=3*radius/8,
                    source_tag='generic nonoptical norm and affine functional')

    for w, r in ((F(1, 7), F(9, 7)), (F(1), F(1)), (F(5), F(3))):
        c = context(w, r)
        certificate = module.localize_profile_cell(c)
        check(f'generic localization replays {w}', module.verify_profile_cell(c, certificate))
        check(f'anchor outside outer cell retained {w}', certificate['outer_box'] == c['outer_box'])
        check(f'coupled ball parameters {w}', certificate['weight'] == w and certificate['radius'] == r)
        check(f'all18 coordinates retained {w}', certificate['retained_coordinate_count'] == 18)
        check(f'32 halfspaces {w}', len(certificate['halfspaces']) == 32)
        # The ball is the convex hull of six wedge-axis points and four
        # source-square points. Enumerating these gives an independent support.
        vertices = []
        for j in range(3):
            for sign in (-1, 1):
                x = [F(0)]*5
                x[j] = sign*r/w
                vertices.append(tuple(x))
        vertices += [(F(0), F(0), F(0), sx*r, sy*r)
                     for sx, sy in product((-1, 1), repeat=2)]
        check(f'all exact vertices satisfy 32 inequalities {w}', all(
            sum(a*v for a, v in zip(row, x)) <= rhs
            for x in vertices for row, rhs in certificate['halfspaces']))
        for coefficients in product((-2, 0, 3), repeat=5):
            exact_min = min(sum(a*x for a, x in zip(coefficients, vertex)) for vertex in vertices)
            gate = module.linear_residual_gate(c, certificate, coefficients, 0)
            assert gate['weighted_ball_lower'] == exact_min
            assert module.verify_linear_residual_gate(c, certificate, coefficients, 0, gate)
            support_cases += 1
        check(f'independent vertex support agrees all243 directions {w}', True)
        for point in product((F(-2), F(0), F(1)), repeat=5):
            actual = max(abs(point[3]), abs(point[4])) + w*sum(abs(x) for x in point[:3]) <= r
            halfspaces = all(sum(a*x for a, x in zip(row, point)) <= rhs
                             for row, rhs in certificate['halfspaces'])
            assert actual == halfspaces
        check(f'halfspace membership agrees direct norm all243 points {w}', True)

    c = context(F(1), F(1))
    cert = module.localize_profile_cell(c)
    gate = module.linear_residual_gate(c, cert, (1, 1, 1, 0, 0), 2)
    check('coupled support excludes where coordinate hull fails',
          gate['weighted_ball_lower'] == 1 and gate['coordinate_box_lower'] == -1
          and gate['status'] == 'conditional_exclusion')
    equal = module.linear_residual_gate(c, cert, (1, 1, 1, 0, 0), 2, model_error=1)
    check('exact strict boundary is retained', equal['strict_margin'] == 0 and equal['status'] == 'unresolved')
    check('no source or existence claims', not gate['source_binding_verified']
          and not gate['physical_existence_proved'] and not gate['outer_identifiability_proved'])
    for coordinate in range(13):
        modified = deepcopy(c)
        box = list(modified['outer_box'])
        box[coordinate] = (F(-2), F(1))
        modified['outer_box'] = tuple(box)
        check(f'replay binds outer coordinate {coordinate}', not module.verify_profile_cell(modified, cert))
    for key in ('anchor_residual', 'allowance', 'outer_variation', 'anchor_distance', 'sign_margin'):
        modified = deepcopy(c)
        modified[key] += F(1, 10)
        check(f'replay binds scalar {key}', not module.verify_profile_cell(modified, cert))
    bad = deepcopy(cert)
    bad['physical_existence_proved'] = 0
    check('boolean integer alias rejected', not module.verify_profile_cell(c, bad))
    bad = deepcopy(cert)
    bad['radius'] = 1
    check('rational integer alias rejected', not module.verify_profile_cell(c, bad))
    check('changed gate model error rejected', not module.verify_linear_residual_gate(
        c, cert, (1, 1, 1, 0, 0), 2, gate, model_error=F(1, 100)))
    check('changed gate row allowance rejected', not module.verify_linear_residual_gate(
        c, cert, (1, 1, 1, 0, 0), 2, gate, row_allowance=F(1, 100)))
    for key, value in (('allowance', -1), ('outer_variation', 0.5), ('anchor_residual', True),
                       ('anchor_distance', 0), ('sign_margin', F(3, 2))):
        modified = deepcopy(c)
        modified[key] = value
        try:
            module.localize_profile_cell(modified)
        except ValueError:
            rejected = True
        else:
            rejected = False
        check(f'invalid context rejected {key}', rejected)

    # Independent Farkas check: multiply t >= b-k*(rho+E+t) by 1/(1+k).
    # It cancels the coefficient of t to one without a k<1 assumption.
    feedback_cases = 0
    for coefficients in ((1, 0, 0, 0, 0), (-2, 3, 0, 1, -2), (0, 0, 0, 0, 0)):
        for constant in (F(-2), F(0), F(7, 3)):
            for error in (F(0), F(1, 7)):
                out = feedback_module.global_minorant_profile_bound(c, coefficients, constant, model_error=error)
                k = out['feedback_denominator']-1
                multiplier = 1/(1+k)
                assert multiplier > 0 and multiplier*(1+k) == 1
                assert out['feedback_lower'] == multiplier*(constant-error-k*(c['anchor_residual']+c['outer_variation']))
                for t in (F(0), F(1, 7), F(1), F(20)):
                    if t >= constant-error-k*(c['anchor_residual']+c['outer_variation']+t):
                        assert t >= out['feedback_lower']
                assert feedback_module.verify_global_minorant_profile_bound(c, coefficients, constant, out, model_error=error)
                feedback_cases += 1
    check('eighteen exact positive-multiplier feedback cases', feedback_cases == 18)
    out = feedback_module.global_minorant_profile_bound(c, (0,)*5, F(2, 3))
    check('constant global minorant survives with no loss', out['profile_lower'] == F(2, 3))
    negative = feedback_module.global_minorant_profile_bound(c, (0,)*5, -1)
    check('negative global minorant clamps to zero', negative['profile_lower'] == 0)
    equal_context = deepcopy(c)
    equal_context['allowance'] = out['profile_lower']
    equal_feedback = feedback_module.global_minorant_profile_bound(equal_context, (0,)*5, F(2, 3))
    check('global feedback retains equality', equal_feedback['status'] == 'unresolved')
    forged = deepcopy(out)
    forged['minorant_domain'] = 'localized subset only'
    check('global feedback domain cannot be relabeled', not feedback_module.verify_global_minorant_profile_bound(
        c, (0,)*5, F(2, 3), forged))
    check('global feedback binds model error', not feedback_module.verify_global_minorant_profile_bound(
        c, (0,)*5, F(2, 3), out, model_error=F(1, 100)))
    check('global feedback keeps source provenance unverified', out['source_binding_verified'] is False)

    paths = [KERNEL, 'experiments/seven_degree_outer_profile_independent_audit_2026_09_27.py',
             'paper/SEVEN_DEGREE_OUTER_PROFILE_INDEPENDENT_AUDIT_2026_09_27.md', feedback_path,
             'paper/SEVEN_DEGREE_OUTER_PROFILE_V12_2026_09_27.md',
             'experiments/seven_degree_outer_profile_v12_control_2026_09_27.py',
             'experiments/results/universal_attack_2026_09_27/seven_degree_outer_profile_v12_control.json']
    report = dict(status='PASS', check_count=len(checks), checks=checks,
                  independent_vertex_support_cases=support_cases,
                  exact_feedback_multiplier_cases=feedback_cases,
                  optical_numerical_evaluations=0, observations_instantiated=0,
                  source_sha256={p: sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    target = BASE/'seven_degree_outer_profile_independent_audit.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'status': 'PASS', 'checks': len(checks), 'vertex_support_cases': support_cases}))


if __name__ == '__main__':
    main()
