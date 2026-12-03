"""Materialize a simplified full18 symbolic record with a hard resource cap."""
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/simplification_2026_09_16'
ORIGINAL = ROOT/'experiments/results/universal_symbolic_2026_09_16'


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module); return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_json(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def worker(stem):
    output = FOLDER/f'{stem}_full18_1.json'
    target = FOLDER/f'{stem}_full18_1.polynomial.json.gz'
    if output.exists() or target.exists():
        raise FileExistsError('Preserve previous full18 symbolic result')
    load('exact_rotor_binding'); binding = load('exact_rotor_simplify')
    template_path = FOLDER/f'{stem}.polynomial.json.gz'
    prior_path = ORIGINAL/'transformed_prior.json'
    template = json.loads(gzip.decompress(template_path.read_bytes()))
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    inputs = {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
              for path in (template_path, prior_path)}
    sources = {name: digest(ROOT/name) for name in
               ('risley_lattice/exact_rotor_binding.py', 'risley_lattice/exact_rotor_simplify.py',
                'experiments/bind_simplified_predicate.py')}
    start = time.monotonic()
    try:
        result = binding.bind_records(template, prior, [1], max_nodes=1200000, seconds=40)
        result.update(source_hashes=sources, input_hashes=inputs)
        data = gzip.compress(json.dumps(result, default=exact_json, separators=(',', ':')).encode(), mtime=0)
        target.write_bytes(data)
        report = dict(complete=True, **result['stats'], sample_indices=[1],
                      output_file=target.name, output_sha256=digest(target), compressed_bytes=len(data))
    except RuntimeError as exc:
        report = dict(complete=False, reason=str(exc))
    report.update(seconds=time.monotonic()-start, source_hashes=sources, input_hashes=inputs,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  observation_data_used=False, inverse_decision_performed=False)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


def main():
    stem = sys.argv[1] if len(sys.argv) > 1 else 'prior_structural'
    if not stem or any(character not in 'abcdefghijklmnopqrstuvwxyz_0123456789' for character in stem):
        raise ValueError('Expected a simple saved template name')
    if '--worker' in sys.argv:
        worker(stem); return
    output = FOLDER/f'{stem}_full18_1.supervisor.json'
    if output.exists() or (FOLDER/f'{stem}_full18_1.json').exists():
        raise FileExistsError('Preserve previous supervised result')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), stem, '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=55)
    except subprocess.TimeoutExpired:
        timed_out = True; child.kill(); stdout, stderr = child.communicate()
    (FOLDER/f'{stem}_full18_1.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/f'{stem}_full18_1.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode, seconds=time.monotonic()-start,
                  wall_clock_limit_seconds=55, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stdout, end=''); print(stderr, end='', file=sys.stderr); print(json.dumps(report))
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
