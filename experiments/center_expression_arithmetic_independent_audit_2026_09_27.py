"""Independent rational interval proof checks for generic DAGs, never optics."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice import center_expression_arithmetic_2026_09_27 as arithmetic


def main():
    checks = []
    def check(name, value):
        assert value, name
        checks.append(name)
    def resign(proof):
        proof['evaluation_fingerprint'] = arithmetic._digest(
            {k: v for k, v in proof.items() if k != 'evaluation_fingerprint'})
        return proof

    # Rational endpoint proofs independently reconstruct all primitive ranges.
    # Square roots are checked by inequalities of rational squares; neither
    # the engine's Dyadic class nor its integer-sqrt routine is reused here.
    def audit_trace(dag, inputs, certificate, label):
        trace = certificate['node_intervals']
        quantum = F(1, 2**certificate['settings']['bits'])
        for index, node in enumerate(dag.nodes):
            lo, hi = trace[index]
            args = [trace[j] for j in node.args]
            if node.op == 'constant':
                target = (F(node.value),)*2
            elif node.op == 'input':
                raw = inputs[node.value]
                target = tuple(map(F, raw)) if isinstance(raw, tuple) else (F(raw),)*2
            elif node.op == 'add':
                target = (args[0][0]+args[1][0], args[0][1]+args[1][1])
            elif node.op == 'neg':
                target = (-args[0][1], -args[0][0])
            elif node.op == 'mul':
                endpoints = [a*b for a in args[0] for b in args[1]]
                target = (min(endpoints), max(endpoints))
            elif node.op == 'reciprocal':
                assert args[0][0]*args[0][1] > 0
                target = (1/args[0][1], 1/args[0][0])
            elif node.op == 'square':
                a, b = args[0]
                target = (F(0) if a <= 0 <= b else min(a*a, b*b), max(a*a, b*b))
            elif node.op == 'sqrt':
                a, b = args[0]
                check(f'{label} node {index}: exact root endpoint proof',
                    0 <= lo <= hi and lo*lo <= a < (lo+quantum)**2
                    and (hi == 0 if b == 0 else (hi-quantum)**2 < b <= hi*hi))
                continue
            elif node.op == 'minimum':
                target = (min(p[0] for p in args), min(p[1] for p in args))
            elif node.op == 'maximum':
                target = (max(p[0] for p in args), max(p[1] for p in args))
            else:
                raise AssertionError(node.op)
            check(f'{label} node {index}: independent rational range inclusion',
                lo <= target[0] <= target[1] <= hi
                and 0 <= target[0]-lo < quantum and 0 <= hi-target[1] < quantum)
        check(label+' output node association exact', all(
            certificate['output_intervals'][name] == trace[index] for name, index in dag.outputs))

    b = arithmetic.ExpressionBuilder()
    x, y = b.input('x'), b.input('y')
    cutoff = b.constant(2).sqrt()
    expr = b.maximum(0, 1-x.square()).sqrt()
    dag = b.freeze({'mixed': (x+y)*(x-y), 'root': expr,
        'positive_reciprocal': 1/b.maximum(F(1, 3), y),
        'negative_reciprocal': 1/(-y),
        'algebraic_clip': b.clip(x, -cutoff/2, cutoff/3),
        'minimum': b.minimum(x, y), 'maximum': b.maximum(x, y)})
    inputs = {'x': (F(-3, 2), F(5, 4)), 'y': (F(7, 5), F(11, 7))}
    cert = arithmetic.evaluate_dag(dag, inputs, bits=64)
    check('mixed whole-box arithmetic is ready', cert['status'] == 'ready')
    check('whole-box mode is retained', cert['point_inputs'] is False)
    audit_trace(dag, inputs, cert, 'whole box')
    point_inputs = {'x': F(3, 5), 'y': F(10, 7)}
    point = arithmetic.evaluate_dag(dag, point_inputs, bits=96)
    check('point arithmetic is ready and scoped as point', point['status'] == 'ready' and point['point_inputs'] is True)
    audit_trace(dag, point_inputs, point, 'rational point')
    check('exact rational sqrt target lies inside point enclosure',
        point['output_intervals']['root'][0] <= F(4, 5) <= point['output_intervals']['root'][1])

    # Structural nonnegative operands are essential for readiness at a zero root.
    critical = arithmetic.ExpressionBuilder()
    r = critical.constant(2).sqrt()
    difference = r-r
    bare = critical.freeze({'root': difference.sqrt()})
    protected = arithmetic.ExpressionBuilder()
    r2 = protected.constant(2).sqrt()
    safe = protected.freeze({'root': protected.maximum(0, r2-r2).sqrt().sqrt()})
    widths = []
    for bits in (32, 64, 128):
        bad = arithmetic.evaluate_dag(bare, {}, bits=bits)
        good = arithmetic.evaluate_dag(safe, {}, bits=bits)
        check('bare exact-zero cancellation remains unresolved '+str(bits),
            bad['status'] == 'unresolved' and bad['reason'] == 'sqrt_interval_not_nonnegative'
            and bad['output_intervals'] is None)
        check('protected double-critical radical is ready '+str(bits),
            good['status'] == 'ready' and good['output_intervals']['root'][0] == 0
            and good['output_intervals']['root'][1] == F(1, 2**(bits//4)))
        widths.append(good['output_intervals']['root'][1])
    check('protected critical widths converge with quarter rate', widths[0] > widths[1] > widths[2])
    zero = arithmetic.ExpressionBuilder()
    zero_dag = zero.freeze({'root': zero.constant(0).sqrt()})
    zero_cert = arithmetic.evaluate_dag(zero_dag, {}, bits=32)
    check('literal sqrt zero is exact', zero_cert['output_intervals']['root'] == (0, 0))

    tiny = arithmetic.ExpressionBuilder(); t = tiny.input('t')
    tiny_dag = tiny.freeze({'reciprocal': 1/tiny.maximum(F(1, 2**45), t)})
    too_coarse = arithmetic.evaluate_dag(tiny_dag, {'t': (-1, 0)}, bits=32)
    enough = arithmetic.evaluate_dag(tiny_dag, {'t': (-1, 0)}, bits=64)
    check('positive exact floor can remain unresolved at low precision',
        too_coarse['status'] == 'unresolved'
        and too_coarse['reason'] == 'denominator_interval_contains_zero')
    check('enough precision proves protected reciprocal on whole box',
        enough['status'] == 'ready' and enough['output_intervals']['reciprocal'] == (2**45, 2**45))

    # All mutations are re-signed: rejection rests on actual replay, not merely
    # trusting a stale checksum. Exact point, interval scope and settings differ.
    for label, mutate in (
        ('point mode', lambda p: p.update(point_inputs=True)),
        ('input enclosure', lambda p: p['actual_input_intervals'].update(x=(F(0), F(0)))),
        ('output scope', lambda p: p.update(output_names=('replacement',))),
        ('physical existence', lambda p: p.update(physical_existence_proved=True)),
        ('root output', lambda p: p['output_intervals'].update(root=(F(7), F(7)))),
        ('missing trace', lambda p: p.update(node_intervals=None)),
        ('accepted operations', lambda p: p.update(completed_nodes=0)),
    ):
        forged = deepcopy(cert); mutate(forged); resign(forged)
        check('self-signed corruption rejected: '+label,
            not arithmetic.verify_evaluation(dag, inputs, forged, bits=64))
    check('actual input narrowing cannot reuse full-box certificate',
        not arithmetic.verify_evaluation(dag, point_inputs, cert))
    check('actual input broadening cannot reuse certificate',
        not arithmetic.verify_evaluation(dag, dict(inputs, x=(-2, 2)), cert))
    renamed = replace(dag, outputs=(('renamed', dag.outputs[0][1]),)+dag.outputs[1:])
    check('same values with different actual output mapping rejected',
        not arithmetic.verify_evaluation(renamed, inputs, cert))
    check('caller requested precision bound respected',
        not arithmetic.verify_evaluation(dag, inputs, cert, bits=128))
    check('serialized exact rational certificate replays',
        arithmetic.verify_evaluation(dag, inputs, json.loads(json.dumps(cert, default=str)), bits=64))
    omitted = arithmetic.evaluate_dag(dag, inputs, bits=64, include_trace=False)
    check('deliberately omitted trace still requires fresh arithmetic replay',
        omitted['node_intervals'] is None and arithmetic.verify_evaluation(dag, inputs, omitted, bits=64))

    # Canonical replay must not hide a raw consumer's different string lookup
    # behind an integer key whose string representation collides with it.
    numeric_name = arithmetic.ExpressionBuilder()
    numeric_dag = numeric_name.freeze({'0': numeric_name.constant(1)})
    numeric_certificate = arithmetic.evaluate_dag(numeric_dag, {}, bits=64)
    duplicate = deepcopy(numeric_certificate)
    duplicate['output_intervals']['0'] = (F(999), F(999))
    duplicate['output_intervals'][0] = (F(1), F(1))
    check('duplicate string/integer output keys cannot hide a forged raw lookup',
        not arithmetic.verify_evaluation(numeric_dag, {}, duplicate, bits=64))
    only_integer = deepcopy(numeric_certificate)
    only_integer['output_intervals'] = {0: (F(1), F(1))}
    check('numeric output names still require string mapping keys',
        not arithmetic.verify_evaluation(numeric_dag, {}, only_integer, bits=64))

    for name, options in (
        ('node', {'max_nodes': 1}), ('work before output', {'max_operations': 0}),
        ('partial work', {'max_operations': 8}), ('bits', {'max_rational_bits': 32}),
    ):
        failed = arithmetic.evaluate_dag(dag, inputs, bits=64, **options)
        check(name+' resource failure clears all usable output data',
            failed['status'] == 'unresolved' and all(failed[k] is None for k in
            ('output_intervals', 'output_midpoints', 'output_radii', 'node_intervals')))
        check(name+' failure is replayable without exclusion',
            arithmetic.verify_evaluation(dag, inputs, failed)
            and failed['physical_existence_proved'] is False)
    overflow = arithmetic.ExpressionBuilder(); v = overflow.input('v')
    overflow_dag = overflow.freeze({'value': v.square()})
    failed = arithmetic.evaluate_dag(overflow_dag, {'v': 2**80}, bits=64, max_rational_bits=200)
    check('oversized intermediate is not committed', failed['completed_nodes'] == 1
        and failed['status'] == 'unresolved' and failed['output_intervals'] is None)

    sources = (
        'risley_lattice/center_expression_arithmetic_2026_09_27.py',
        'risley_lattice/validated_arithmetic.py',
        'paper/CENTER_EXPRESSION_ARITHMETIC_2026_09_27.md',
        'paper/CENTER_EXPRESSION_ARITHMETIC_INDEPENDENT_AUDIT_2026_09_27.md',
        'experiments/center_expression_arithmetic_independent_audit_2026_09_27.py',
    )
    report = dict(status='PASS', check_count=len(checks), checks=checks,
        method='Independent exact rational primitive ranges and rational-square root bounds',
        protected_critical_widths=list(map(str, widths)),
        bare_zero_root_convergence_requires_structural_nonnegativity=True,
        optical_observations=0, optical_states=0, optical_forward_calls=0,
        compiled_optical_DAG_evaluations=0, actual_optical_graph_contractions=0,
        physical_existence_claimed=False,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
            for p in sources if (ROOT/p).exists()})
    output = ROOT/'experiments/results/universal_attack_2026_09_27/center_expression_arithmetic_independent_audit.json'
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'independent generic arithmetic checks; no optical DAG')


if __name__ == '__main__':
    main()
