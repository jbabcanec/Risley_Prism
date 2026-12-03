"""Replay only the exact scalar proof controls in the weak-phase note.

No optical model, simulation, archived record, or inverse solver is loaded.
"""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[1]
NOTE = ROOT / 'paper/OUTSIDE_OBSERVABILITY_2026_09_17.md'
OUTPUT = ROOT / 'experiments/results/outside_2026_09_17/weak_phase_control.json'


def main():
    if OUTPUT.exists():
        raise FileExistsError('Preserve the existing exact scalar report')
    started = time.monotonic()
    content = NOTE.read_bytes()
    blocks = re.findall(r'```python\n(.*?)\n```', content.decode('utf-8'), re.S)
    if len(blocks) != 1:
        raise ValueError('Expected exactly the reviewed scalar control block')
    tree = ast.parse(blocks[0])
    imports = [n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not (len(imports) == 1 and isinstance(imports[0], ast.ImportFrom)
            and imports[0].module == 'fractions'
            and [n.name for n in imports[0].names] == ['Fraction']):
        raise ValueError('Only the scalar Fraction import is permitted by this control')
    namespace = {}
    captured = io.StringIO()
    error = None
    try:
        with contextlib.redirect_stdout(captured):
            exec(compile(tree, str(NOTE), 'exec'), namespace)
    except Exception as exc:
        error = f'{type(exc).__name__}: {exc}'
    if NOTE.read_bytes() != content:
        raise RuntimeError('The proof note changed during its control')
    def rational(value):
        return [value.numerator, value.denominator]
    report = dict(passed=error is None, error=error,
        source_hashes={str(p.relative_to(ROOT)).replace('\\', '/'):
            hashlib.sha256(p.read_bytes()).hexdigest() for p in (NOTE, Path(__file__))},
        scalar_code_sha256=hashlib.sha256(blocks[0].encode()).hexdigest(),
        assertion_statements=sum(isinstance(n, ast.Assert) for n in ast.walk(tree)),
        output=captured.getvalue(), elapsed_seconds=time.monotonic()-started,
        optical_forward_evaluations=0, optical_inverse_decisions=0,
        archive_records_read=0, arithmetic='fractions.Fraction',
        proof_scope='Scalar inequalities and recurrence arithmetic; analytic model-to-bound derivation remains in note')
    if error is None:
        report.update(normal_response_bounds=namespace['M'],
            exact_response_bounds=[rational(x) for x in namespace['expected']],
            output_bound_wedge_008_degrees=rational(namespace['gap008']),
            output_bound_wedge_005_degrees=rational(namespace['gap005']))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report))
    if error:
        raise AssertionError(error)


if __name__ == '__main__':
    main()
