"""Bounded exact symbolic simplification; no optical/data/inverse evaluations."""
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/simplification_2026_09_16'


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    spec.loader.exec_module(module); return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker(kind):
    output = FOLDER/f'{kind}.json'; target = FOLDER/f'{kind}.polynomial.json.gz'
    if output.exists() or target.exists():
        raise FileExistsError('Preserve prior symbolic construction')
    base = load('exact_optical_predicate'); axis = load('exact_optical_prior_axis')
    generic = load('exact_optical_axis')
    source_names = ['risley_lattice/exact_optical_predicate.py',
                    'risley_lattice/exact_optical_prior_axis.py',
                    'risley_lattice/exact_optical_axis.py', 'experiments/compile_simplified_predicate.py']
    Compiler = base.SignCompiler
    if kind == 'prior_structural':
        Compiler = load('exact_sign_simplify').SimplifyingSignCompiler
        source_names.append('risley_lattice/exact_sign_simplify.py')
    sources = {name: digest(ROOT/name) for name in source_names}
    start = time.monotonic(); c = base.Circuit(max_nodes=500000, seconds=42)
    relation = axis.axis_relation(c); compiler = Compiler(c)
    guards = relation['guards']+[('threshold-comparison', relation['comparison'], (-1, 0, 1))]
    try:
        result = compiler.export(guards)
        result.update(source_hashes=sources, template_contract=generic.full_record_template_contract(),
                      comparison_sign_node=compiler.sign(relation['comparison']), radical_count=9,
                      full18_prior_required=True, prior_specialized=True,
                      required_domain=relation['required_domain'],
                      radial_nodes=relation['radial_nodes'],
                      nontrivial_physical_guards=relation['nontrivial_physical_guards'],
                      guard_reduction_proof='paper/EXACT_SIMPLIFICATION_LEMMAS.md')
        data = gzip.compress(json.dumps(result, default=base.exact_json, separators=(',', ':')).encode(), mtime=0)
        target.write_bytes(data)
        report = dict(complete=True, **result['stats'], compressed_bytes=len(data),
                      output_file=target.name, output_sha256=digest(target))
    except base.ConstructionLimit as exc:
        report = dict(complete=False, reason=str(exc))
    report.update(seconds=time.monotonic()-start, source_hashes=sources,
                  constructed_arithmetic_nodes=len(c.nodes), constructed_sign_nodes=len(compiler.nodes),
                  original_full18_prior_required=True, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0, observation_data_used=False)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


def main():
    kind = sys.argv[1] if len(sys.argv) > 1 else 'prior_structural'
    if kind not in ('prior_only', 'prior_structural'):
        raise ValueError('Unknown declared symbolic variant')
    FOLDER.mkdir(parents=True, exist_ok=True)
    if '--worker' in sys.argv:
        worker(kind); return
    output = FOLDER/f'{kind}.supervisor.json'
    if output.exists() or (FOLDER/f'{kind}.json').exists():
        raise FileExistsError('Preserve previous supervised result')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), kind, '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=55)
    except subprocess.TimeoutExpired:
        timed_out = True; child.kill(); stdout, stderr = child.communicate()
    (FOLDER/f'{kind}.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/f'{kind}.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode,
                  seconds=time.monotonic()-start, hard_wall_seconds=55,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(stdout, end=''); print(stderr, end='', file=sys.stderr); print(json.dumps(report))
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
