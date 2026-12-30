"""Bind one symbolic sample of the saved predicate to all18 physical unknowns.

This is a symbolic construction, not a forward evaluation or an inverse run.
The hidden child has a hard 55-second wall-clock cap. Prior artifacts are never
overwritten. k=1 exercises every physical coordinate; it does not imply that a
single observation identifies those coordinates.
"""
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
FOLDER = ROOT/'experiments/results/universal_symbolic_2026_09_16'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_json(value):
    if isinstance(value, Fraction):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def worker():
    report_path = FOLDER/'full18_binding.json'
    artifact_path = FOLDER/'full18_sample_1.polynomial.json.gz'
    if report_path.exists() or artifact_path.exists():
        raise FileExistsError('Preserve previous symbolic binding result')
    spec = importlib.util.spec_from_file_location('exact_rotor_binding', ROOT/'risley_lattice/exact_rotor_binding.py')
    binding = importlib.util.module_from_spec(spec); spec.loader.exec_module(binding)
    template_path = FOLDER/'optical_axis.polynomial.json.gz'
    prior_path = FOLDER/'transformed_prior.json'
    template = json.loads(gzip.decompress(template_path.read_bytes()))
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    inputs = {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
              for path in (template_path, prior_path)}
    sources = {path: digest(ROOT/path) for path in
               ('risley_lattice/exact_rotor_binding.py', 'experiments/compile_full18_predicate.py')}
    start = time.monotonic()
    try:
        result = binding.bind_records(template, prior, [1], max_nodes=1200000, seconds=40)
        result.update(source_hashes=sources, input_hashes=inputs)
        data = gzip.compress(json.dumps(result, default=exact_json, separators=(',', ':')).encode(), mtime=0)
        artifact_path.write_bytes(data)
        report = dict(complete=True, **result['stats'], sample_indices=[1],
                      output_file=artifact_path.name, output_sha256=digest(artifact_path),
                      compressed_bytes=len(data))
    except RuntimeError as exc:
        report = dict(complete=False, reason=str(exc))
    report.update(seconds=time.monotonic()-start, source_hashes=sources, input_hashes=inputs,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  observation_data_used=False, inverse_decision_performed=False)
    report_path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


def main():
    if '--worker' in sys.argv:
        worker(); return
    output = FOLDER/'full18_binding_supervisor.json'
    if output.exists() or (FOLDER/'full18_binding.json').exists():
        raise FileExistsError('Preserve previous supervised result')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=55)
    except subprocess.TimeoutExpired:
        timed_out = True; child.kill(); stdout, stderr = child.communicate()
    (FOLDER/'full18_binding.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/'full18_binding.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode, seconds=time.monotonic()-start,
                  wall_clock_limit_seconds=55, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stdout, end=''); print(stderr, end='', file=sys.stderr); print(json.dumps(report))
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
