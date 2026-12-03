"""Free affine/DAG controls only; never instantiate or evaluate optical states."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import affine_fiber_profile_2026_09_27 as fiber
from risley_lattice import profile_accuracy_bridge_2026_09_27 as bridge
from risley_lattice import center_expression_arithmetic_2026_09_27 as arith


def main():
    checks = []
    def check(name, condition):
        assert condition, name
        checks.append(name)
    def rejects(call):
        try:
            call()
        except (ValueError, TypeError, KeyError):
            return True
        return False
    Z = ((50, 200), (2, 15), (-5, 5), (-5, 5))
    zero = ((0, 0),)*4
    def problem(beta, matrix, targets, allowances=None):
        return fiber.interval_affine_problem(beta, matrix, targets, Z, allowances)
    def solve(p, **kw):
        return fiber.profile_interval_fiber(p, max_total_pivots=512, **kw)

    p = problem(((1, 2),), (zero,), (0,))
    certificate = solve(p)
    accuracy = bridge.coefficient_accuracy(p)
    proof = bridge.certify_profile_accuracy(p, certificate, spatial_error=F(1, 4),
        profile_threshold=F(3, 4), requested_gap=1)
    check('native affine coordinates remain fully free', proof['affine_bounds'] == Z)
    check('native hardware magnitude weights exact', accuracy['affine_magnitude_bounds'] == (200, 15, 5, 5))
    check('row radius and diameter exact', accuracy['coefficient_row_radii'] == (F(1, 2),)
          and accuracy['coefficient_diameter'] == 1)
    check('interval profile already includes coefficient uncertainty',
          (certificate['lower_bound'], certificate['upper_bound']) == (1, 2))
    check('no duplicate coefficient subtraction or addition',
          (proof['cell_profile_lower'], proof['cell_profile_upper']) == (F(3, 4), F(9, 4))
          and proof['additional_coefficient_error_charged'] == 0)
    check('exact requested gap equality is accepted', proof['actual_verified_gap'] == 1
          and proof['requested_gap_certified'] is True)
    check('exclusion threshold equality retained', proof['verdict'] == 'unresolved')
    check('fresh actual LP and scalar replay', bridge.verify_profile_accuracy(p, certificate, proof,
          spatial_error=F(1, 4), profile_threshold=F(3, 4), requested_gap=1))
    excluded = bridge.certify_profile_accuracy(p, certificate, spatial_error=F(1, 4), profile_threshold=F(7, 10))
    check('strict lower gate excludes', excluded['verdict'] == 'excluded_at_declared_row_tolerances')
    fit = bridge.certify_profile_accuracy(p, certificate, profile_threshold=2)
    check('upper equality is only a formula fit', fit['verdict'] == 'uniform_formula_fit'
          and fit['physical_existence_proved'] is False)
    check('negative spatial budget rejected', rejects(lambda: bridge.certify_profile_accuracy(p, certificate, spatial_error=-1)))
    check('negative requested precision rejected', rejects(lambda: bridge.certify_profile_accuracy(p, certificate, requested_gap=-1)))
    forged = deepcopy(certificate); forged['upper_bound'] = F(1)
    check('corrupt LP upper rejected', rejects(lambda: bridge.certify_profile_accuracy(p, forged)))
    forged = deepcopy(proof); forged['cell_profile_lower'] += 1
    check('corrupt derived gate rejected', not bridge.verify_profile_accuracy(p, certificate, forged,
          spatial_error=F(1, 4), profile_threshold=F(3, 4), requested_gap=1))
    check('caller-owned spatial scope cannot be replaced', not bridge.verify_profile_accuracy(p, certificate, proof,
          spatial_error=0, profile_threshold=F(3, 4), requested_gap=1))
    foreign = problem(((2, 3),), (zero,), (0,))
    check('foreign actual affine problem rejected', rejects(lambda: bridge.certify_profile_accuracy(foreign, certificate)))

    allowed = problem(((1, 2),), (zero,), (0,), (F(1, 4),))
    allowed_certificate = solve(allowed)
    allowed_proof = bridge.certify_profile_accuracy(allowed, allowed_certificate,
        profile_threshold=F(1, 4))
    check('allowances are included exactly once',
          (allowed_proof['interval_profile_lower'], allowed_proof['interval_profile_upper']) == (F(3, 4), F(7, 4)))
    check('combined row tolerance explicitly reported', allowed_proof['effective_row_tolerances'] == (F(1, 2),))

    row_d = ((1, 1), (0, 0), (0, 0), (0, 0))
    base = problem(((0, 0),)*3, (row_d, row_d, zero), (125, 127, 0))
    base_certificate = solve(base)
    scalar = bridge.certify_profile_accuracy(base, base_certificate,
        spatial_error=1, profile_threshold=F(1, 2))
    transported = bridge.transport_affine_rows(base, (0, 0, 1))
    transport_certificate = solve(transported['problem'])
    transport_proof = bridge.certify_transported_profile(base, (0, 0, 1),
        transport_certificate, profile_threshold=F(1, 2), requested_gap=0)
    check('rank-one center minimax value exact',
          base_certificate['lower_bound'] == base_certificate['upper_bound'] == 1)
    check('scalar spatial transport cannot exclude fixture', scalar['cell_profile_lower'] == 0
          and scalar['verdict'] == 'unresolved')
    check('row transport expands only the specified intercept',
          transported['problem']['beta'] == ((0, 0), (0, 0), (-1, 1))
          and transported['problem']['matrix'] == base['matrix'])
    check('rowwise transport retains decisive rows and exact profile',
          transport_certificate['lower_bound'] == transport_certificate['upper_bound'] == 1)
    check('rowwise bound strictly improves scalar exclusion',
          transport_proof['accuracy']['verdict'] == 'excluded_at_declared_row_tolerances')
    check('transported bounds charge no second Omega',
          transport_proof['accuracy']['spatial_error'] == 0
          and transport_proof['accuracy']['cell_profile_lower'] == 1)
    check('transported witness remains in whole native box',
          transport_proof['accuracy']['affine_bounds'] == Z
          and transport_proof['accuracy']['upper_affine_witness'][0] == 126)
    check('z-dependent error may be enclosed without fixing source',
          max(abs(F(a, 5)) for a in (-5, 5)) == 1
          and transported['row_errors_may_depend_on_affine_hardware'] is True)
    check('exact transported replay', bridge.verify_transported_profile(base, (0, 0, 1),
          transport_certificate, transport_proof, profile_threshold=F(1, 2), requested_gap=0))
    check('caller-owned row transport errors cannot change', not bridge.verify_transported_profile(base, (0, 0, 2),
          transport_certificate, transport_proof, profile_threshold=F(1, 2), requested_gap=0))
    check('unaligned row errors rejected', rejects(lambda: bridge.transport_affine_rows(base, (0, 1))))
    check('negative row error rejected', rejects(lambda: bridge.transport_affine_rows(base, (0, 0, -1))))

    matrix = [tuple((int(i == j),)*2 for j in range(4)) for i in range(4)] + [((1, 1),)*4]
    capped_problem = fiber.interval_affine_problem(((0, 0),)*5, matrix, (0, 0, 0, 0, 5), ((-2, 2),)*4)
    capped = fiber.profile_interval_fiber(capped_problem, max_total_pivots=0)
    capped_proof = bridge.certify_profile_accuracy(capped_problem, capped, requested_gap=F(1, 10))
    check('zero diameter does not certify capped LP accuracy',
          capped_proof['coefficient_accuracy']['coefficient_diameter'] == 0
          and capped_proof['actual_verified_gap'] == 5
          and capped_proof['requested_gap_certified'] is False)
    check('capped LP remains unresolved without false exclusion', capped_proof['verdict'] == 'unresolved')

    # A generic square-root/arithmetic DAG, with no optical expressions.
    b = arith.ExpressionBuilder(); x = b.input('x')
    root = b.maximum(0, x).sqrt()
    dag = b.freeze({'beta': root, 'a0': F(1, 3), 'zero': 0})
    rows = (('beta', ('a0', 'zero', 'zero', 'zero')),)
    evaluation = arith.evaluate_dag(dag, {'x': 0}, bits=32)
    extracted = bridge.problem_from_evaluation(dag, {'x': 0}, evaluation,
        rows, (0,), Z, row_ids=('abstract-row',), bits=32)
    check('generic verified DAG rows extracted',
          extracted['arithmetic_evaluation_verified'] is True
          and extracted['optical_source_binding_verified'] is False)
    check('zero radical endpoint enclosed exactly', extracted['problem']['beta'] == ((0, 0),))
    check('one-third rounding enclosure is sound',
          extracted['problem']['matrix'][0][0][0] <= F(1, 3)
          <= extracted['problem']['matrix'][0][0][1])
    check('all affine variables remain in extracted problem', extracted['problem']['affine_bounds'] == Z)
    check('DAG row extraction replays actual inputs', bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          rows, (0,), Z, row_ids=('abstract-row',), bits=32))
    certificate32 = solve(extracted['problem'])
    proof32 = bridge.certify_profile_accuracy(extracted['problem'], certificate32, requested_gap=F(1, 10**6))
    check('arithmetic-to-LP requested precision certified', proof32['requested_gap_certified'] is True)
    check('actual gap bounded by diameter after exact abstract solve',
          proof32['actual_verified_gap'] <= proof32['coefficient_accuracy']['coefficient_diameter'])
    evaluation64 = arith.evaluate_dag(dag, {'x': 0}, bits=64)
    extracted64 = bridge.problem_from_evaluation(dag, {'x': 0}, evaluation64, rows, (0,), Z)
    check('higher exact arithmetic precision shrinks coefficient diameter',
          bridge.coefficient_accuracy(extracted64['problem'])['coefficient_diameter']
          < bridge.coefficient_accuracy(extracted['problem'])['coefficient_diameter'])
    check('changed actual DAG inputs rejected', not bridge.verify_problem_from_evaluation(dag, {'x': F(1, 4)}, extracted,
          rows, (0,), Z, row_ids=('abstract-row',), bits=32))
    check('changed expected bits rejected', not bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          rows, (0,), Z, row_ids=('abstract-row',), bits=64))
    check('changed caller output mapping rejected', not bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          (('a0', ('beta', 'zero', 'zero', 'zero')),), (0,), Z, row_ids=('abstract-row',), bits=32))
    check('changed caller targets rejected', not bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          rows, (1,), Z, row_ids=('abstract-row',), bits=32))
    check('changed caller affine prior rejected', not bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          rows, (0,), ((49, 200),)+Z[1:], row_ids=('abstract-row',), bits=32))
    check('changed caller row identifiers rejected', not bridge.verify_problem_from_evaluation(dag, {'x': 0}, extracted,
          rows, (0,), Z, row_ids=('different-row',), bits=32))
    broken = deepcopy(evaluation); broken['output_intervals']['beta'] = (F(1), F(1))
    check('corrupted arithmetic output rejected before LP construction',
          rejects(lambda: bridge.problem_from_evaluation(dag, {'x': 0}, broken, rows, (0,), Z)))
    unresolved = arith.evaluate_dag(dag, {'x': 0}, bits=32, max_nodes=0)
    check('unresolved arithmetic cannot produce LP rows',
          rejects(lambda: bridge.problem_from_evaluation(dag, {'x': 0}, unresolved, rows, (0,), Z)))
    whole = arith.evaluate_dag(dag, {'x': (0, F(1, 2**20))}, bits=32)
    whole_rows = bridge.problem_from_evaluation(dag, {'x': (0, F(1, 2**20))}, whole, rows, (0,), Z)
    whole_certificate = solve(whole_rows['problem'])
    whole_proof = bridge.certify_profile_accuracy(whole_rows['problem'], whole_certificate)
    check('generic whole-input-cell enclosure includes radical variation',
          whole_rows['problem']['beta'][0][0] == 0
          and whole_rows['problem']['beta'][0][1] >= F(1, 1024))
    check('direct whole-cell mode adds no spatial modulus', whole_proof['spatial_error'] == 0
          and whole_proof['cell_profile_lower'] == whole_certificate['lower_bound'])

    sources = (
        'risley_lattice/profile_accuracy_bridge_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py',
        'paper/CENTER_PROFILE_ACCURACY_BRIDGE_2026_09_27.md',
        'experiments/profile_accuracy_bridge_control_2026_09_27.py',
    )
    report = dict(status='PASS', checks=len(checks), check_names=checks,
        native_affine_box_preserved=True, generic_arithmetic_DAGs_only=True,
        optical_records=0, optical_states=0, optical_forward_calls=0,
        optical_extension_evaluations=0, actual_optical_graph_contractions=0,
        rowwise_fixture_center_profile='1', scalar_transport_lower='0',
        rowwise_transport_lower='1', capped_zero_diameter_reported_gap='5',
        physical_existence_claimed=False, full18_recovery_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    target = ROOT/'experiments/results/universal_attack_2026_09_27/profile_accuracy_bridge_control.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'profile accuracy checks; abstract matrices and generic DAGs only')


if __name__ == '__main__':
    main()
