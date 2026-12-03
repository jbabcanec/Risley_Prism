"""Independent generic composition controls; every optical path remains unused."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as ar
from risley_lattice import cofactor_cell_pipeline_2026_09_27 as pipeline
from risley_lattice import reduced_transfer_graph as optical_source
from risley_lattice import optical_cofactor_2026_09_27 as optical

NATIVE = ((50, 200), (2, 15), (-5, 5), (-5, 5))


def rows(builder, beta, matrix):
    outputs, bindings = {}, []
    for i, (b, A) in enumerate(zip(beta, matrix)):
        bn, an = f'beta:{i}', tuple(f'A:{i}:{j}' for j in range(4))
        outputs[bn] = b
        outputs.update(zip(an, A))
        bindings.append((bn, an))
    return builder.freeze(outputs), tuple(bindings)


def old_fixture():
    b = ar.ExpressionBuilder(); q = b.input('q')
    return rows(b, (-125, -125*q-F(17, 2), 0, -F(17, 2), 0),
        ((1, 0, 1, 0), (q, 1, 1, 0), (0, 0, 1, 0),
         (0, 1, 0, 1), (0, 0, 0, 1)))


def run_checks():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    dag, binding = old_fixture()
    targets, eta, box = (0, 1, 0, 0, 0), (F(1, 8),)*5, {'q': (-1, 1)}
    args = (dag, box, binding, targets, eta, NATIVE)
    result = pipeline.cofactor_cell_attempt(*args)
    compression = result['proposal']['compression']
    whole = result['whole_cell_evaluation']
    check('degenerate proposal has a four-row elementary circuit',
          len(compression['circuit_support']) == 4)
    check('unused observational row pads to the useful five-row support',
          compression['separator']['support'] == (0, 1, 2, 3, 4))
    check('padding improvement is certified over the original entire interval',
          result['whole_cell_exclusion_proved'] and
          max(whole['positive_surplus'][0], whole['negative_surplus'][0]) == F(1, 4))
    check('whole-expression constant identity is reconstructed from actual source',
          whole['compiled']['polynomials']['center'] == (((), F(1)),))
    prior = pipeline.cofactor_cell_attempt(*args, prefer_optical_padding=False)
    check('prior-only padding remains a point proposal without a cell exclusion',
          prior['proposal']['status'] == 'support_found' and
          not prior['whole_cell_exclusion_proved'])
    check('original result replays without feasibility or optical-source claims',
          pipeline.verify_cofactor_cell_attempt(*args, result) and
          not result['physical_existence_proved'] and
          not result['optical_source_binding_verified'] and
          not result['selected_support_completeness_claimed'])

    # A real pointwise inconsistency is still not a whole-interval certificate.
    b = ar.ExpressionBuilder(); q = b.input('q')
    point_dag, point_rows = rows(b, (q,), ((0, 0, 0, 0),))
    point = pipeline.cofactor_cell_attempt(point_dag, {'q': (0, 1)}, point_rows,
        (1,), (0,), NATIVE, proposal_inputs={'q': 0})
    check('an inconsistent proposal point produces a positive separator',
          point['proposal']['status'] == 'support_found' and
          point['proposal']['compression']['separator']['violation_margin'] > 0)
    check('the exact whole-box fit at q=1 prevents exclusion from that point',
          not point['whole_cell_exclusion_proved'] and
          point['whole_cell_evaluation']['positive_surplus'][0] == 0)

    # Equal irrational functions can acquire unequal rational midpoint surrogates.
    # sqrt(18)/3 = sqrt(2) exactly; z0=-1 is an exact fit at allowance zero.
    b = ar.ExpressionBuilder()
    rounded_dag, rounded_rows = rows(b, (b.constant(2).sqrt(),),
        ((b.constant(18).sqrt()*F(1, 3), 0, 0, 0),))
    singleton = ((-1, -1), (0, 0), (0, 0), (0, 0))
    rounded = pipeline.cofactor_cell_attempt(rounded_dag, {}, rounded_rows,
        (0,), (0,), singleton, bits=32)
    check('rounded surrogate can separate an exactly feasible singleton fiber',
          rounded['proposal']['status'] == 'support_found' and
          rounded['proposal']['verified_lp_lower'] > 0)
    check('fresh original-expression enclosure refuses the false surrogate exclusion',
          not rounded['whole_cell_exclusion_proved'] and
          rounded['whole_cell_evaluation']['verdict'] == 'unresolved')
    check('rounded-surrogate nonexclusion replays against actual source and precision',
          pipeline.verify_cofactor_cell_attempt(rounded_dag, {}, rounded_rows,
              (0,), (0,), singleton, rounded, bits=32))

    # Even an injected unsupported claim is consumed only as five row indices.
    b = ar.ExpressionBuilder(); q = b.input('q')
    feasible_dag, feasible_rows = rows(b, (0,), ((q, 0, 0, 0),))
    feasible_box, affine_box = {'q': (-2, 2)}, ((-1, 1),)*4
    forged_proposal = dict(status='support_found', reason=None,
        claimed_cell_exclusion=True, violation_margin=F(10**9),
        compression=dict(separator=dict(support=(0, 1, 2, 3, 4))))
    with patch.object(pipeline, 'propose_support', return_value=forged_proposal):
        injected = pipeline.cofactor_cell_attempt(feasible_dag, feasible_box,
            feasible_rows, (0,), (0,), affine_box)
    check('untrusted proposal metadata cannot authorize a feasible family exclusion',
          injected['proposal'] == forged_proposal and
          not injected['whole_cell_exclusion_proved'] and
          injected['whole_cell_evaluation']['verdict'] == 'unresolved')
    check('whole-cell replay uses actual original rows despite injected proposal claims',
          injected['whole_cell_evaluation']['compiled']['context']['targets'] == (F(0),)
          and injected['whole_cell_evaluation']['compiled']['context']['affine_box']
              == tuple((F(-1), F(1)) for _ in range(4)))

    changed_contexts = (
        ('target', (dag, box, binding, (0, 2, 0, 0, 0), eta, NATIVE)),
        ('allowance', (dag, box, binding, targets, (F(1, 9),)*5, NATIVE)),
        ('nonlinear box', (dag, {'q': (-2, 2)}, binding, targets, eta, NATIVE)),
        ('affine box', (dag, box, binding, targets, eta, ((51, 200),)+NATIVE[1:])),
        ('row association', (dag, box, tuple(reversed(binding)), targets, eta, NATIVE)),
    )
    for label, changed in changed_contexts:
        check('caller '+label+' is rebound by replay',
              not pipeline.verify_cofactor_cell_attempt(*changed, result))
    check('caller profile threshold is rebound',
          not pipeline.verify_cofactor_cell_attempt(*args, result, profile_threshold=F(1, 16)))
    check('requested arithmetic precision is rebound',
          not pipeline.verify_cofactor_cell_attempt(*args, result, bits=64))
    shifted = pipeline.cofactor_cell_attempt(*args, proposal_inputs={'q': F(1, 2)})
    check('caller proposal point is rebound even if both supports exclude',
          shifted['whole_cell_exclusion_proved'] and
          not pipeline.verify_cofactor_cell_attempt(*args, shifted) and
          pipeline.verify_cofactor_cell_attempt(*args, shifted, proposal_inputs={'q': F(1, 2)}))
    for label, point in (('outside', {'q': 2}), ('nonpoint', {'q': (-1, 1)}),
                         ('missing', {}), ('extra', {'q': 0, 'foreign': 0})):
        try:
            pipeline.cofactor_cell_attempt(*args, proposal_inputs=point)
        except (ValueError, TypeError):
            check('invalid '+label+' proposal input rejected', True)
        else:
            raise AssertionError('Invalid proposal input accepted: '+label)
    forged = deepcopy(result)
    forged['whole_cell_evaluation'] = None
    check('claimed final exclusion without its actual whole-cell certificate is rejected',
          not pipeline.verify_cofactor_cell_attempt(*args, forged))
    capped = pipeline.cofactor_cell_attempt(*args, max_polynomial_operations=0)
    check('successful proposal followed by exhausted final compiler is unresolved',
          capped['proposal']['status'] == 'support_found' and
          capped['status'] == 'unresolved' and not capped['whole_cell_exclusion_proved'])
    return checks, rounded['proposal']['verified_lp_lower']


def main():
    forbidden = AssertionError('No optical source construction or evaluation in generic audit')
    with patch.object(optical_source, 'build_reduced_transfer_graph', side_effect=forbidden), \
         patch.object(optical, 'compile_optical_cofactor', side_effect=forbidden), \
         patch.object(optical, 'enclose_optical_cofactor', side_effect=forbidden):
        checks, surrogate_gap = run_checks()
    paths = ('risley_lattice/cofactor_cell_pipeline_2026_09_27.py',
        'risley_lattice/cofactor_support_2026_09_27.py',
        'risley_lattice/cofactor_expression_2026_09_27.py',
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'paper/COFACTOR_CELL_PIPELINE_2026_09_27.md',
        'paper/COFACTOR_CELL_PIPELINE_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/cofactor_cell_pipeline_independent_audit_2026_09_27.py')
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        false_surrogate_positive_lower=str(surrogate_gap),
        actual_optical_programs_constructed=0, actual_optical_programs_evaluated=0,
        optical_records=0, optical_states=0, optical_contractions=0,
        generic_nonoptical_controls_only=True, whole_cell_soundness_issue_found=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    path = ROOT/'experiments/results/universal_attack_2026_09_27/cofactor_cell_pipeline_independent_audit.json'
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'independent generic pipeline checks; surrogate gap', surrogate_gap)


if __name__ == '__main__':
    main()
