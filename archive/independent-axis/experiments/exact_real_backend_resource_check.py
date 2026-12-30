"""Exact status regression controls after the backend resource-status fix."""
import hashlib
import importlib.util
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/exact_backend_2026_09_16'


def main():
    start = time.monotonic()
    sources = ('risley_lattice/exact_real_backend.py', 'experiments/exact_real_backend_resource_check.py')
    source_hashes = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    spec = importlib.util.spec_from_file_location('exact_real_backend', ROOT/sources[0])
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    statuses = [('validation', MemoryError('allocation failed'), 'unknown'),
                ('validation', RuntimeError('out of memory'), 'unknown'),
                ('validation', RuntimeError('canceled'), 'unknown'),
                ('validation', RuntimeError('timeout'), 'unknown'),
                ('validation', ValueError('Variable division is unsupported'), 'invalid'),
                ('solver', RuntimeError('resource limit'), 'unknown'),
                ('solver', ValueError('Model missing exact value'), 'unknown')]
    for phase, exception, expected in statuses:
        assert backend._exception_status(phase, exception) == expected
    synthetic = [
        ('QF_NRA', '(declare-const x Real)(assert (= (* x x) 2))(assert (> x 0))', 'sat', ('x',)),
        ('NRA', '(declare-const z Real)(assert (= (* z z z) 0))(assert (forall ((q Real)) (=> (= (* q q q) 0) (= q z))))', 'sat', ('z',)),
        ('QF_NRA', '(declare-const x Real)(assert (< (* x x) 0))', 'unsat', ('x',)),
        ('QF_NRA', '(declare-const x Real)(assert (= (/ 1 x) 1))', 'invalid', ('x',)),
    ]
    results = []
    for logic, text, expected, names in synthetic:
        answer = backend.solve_smt2(text, logic=logic, model_names=names,
                                    timeout_ms=1000, memory_mb=256, hard_wall_seconds=3)
        assert answer['status'] == expected, answer
        results.append(dict(expected=expected, input_smt2=text, result=answer))
    old = FOLDER/'backend_check.json'
    assert json.loads(old.read_text(encoding='utf-8'))['passed']
    assert source_hashes == {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources}
    report = dict(passed=True, resource_classification_controls=len(statuses), synthetic_regressions=results,
                  source_hashes=source_hashes, original21control_report_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
                  seconds=time.monotonic()-start, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    output = FOLDER/'backend_resource_check.json'
    if output.exists():
        raise FileExistsError('Preserve previous exact resource controls')
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'synthetic_regressions'}), flush=True)


if __name__ == '__main__':
    main()
