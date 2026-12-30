"""One capped symbolic prior-axis construction with exact square expansion."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'experiments/results/simplification_2026_09_16'
STEM = 'distributive_variant'
SOURCES = ('risley_lattice/exact_optical_predicate.py',
           'risley_lattice/exact_sign_simplify.py',
           'risley_lattice/exact_distributive.py',
           'risley_lattice/exact_optical_axis.py',
           'risley_lattice/exact_optical_prior_axis.py',
           'experiments/compile_distributive_variant.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'risley_lattice'/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def worker():
    output = FOLDER/f'{STEM}.json'
    target = FOLDER/f'{STEM}.polynomial.json.gz'
    if output.exists() or target.exists():
        raise FileExistsError('Preserve previous symbolic construction')
    base = load('exact_optical_predicate')
    generic = load('exact_optical_axis')
    axis = load('exact_optical_prior_axis')
    simplified = load('exact_sign_simplify')
    distributive = load('exact_distributive')
    sources = {name: digest(ROOT/name) for name in SOURCES}
    start = time.monotonic()
    c = distributive.DistributiveCircuit(max_nodes=500000, seconds=42, max_square_terms=4)
    compiler = simplified.SimplifyingSignCompiler(c)
    current = 'constructing_prior_relation'
    completed = []
    try:
        relation = axis.axis_relation(c)
        guards = relation['guards']+[('threshold-comparison', relation['comparison'], (-1, 0, 1))]
        for name, expression, allowed in guards:
            current = name
            print(json.dumps(dict(guard=name, nodes=len(c.nodes), seconds=time.monotonic()-start)), flush=True)
            compiler.sign(expression)
            completed.append(name)
        result = compiler.export(guards)
        result.update(source_hashes=sources, template_contract=generic.full_record_template_contract(),
                      comparison_sign_node=compiler.sign(relation['comparison']), radical_count=9,
                      full18_prior_required=True, prior_specialized=True,
                      required_domain=relation['required_domain'],
                      radial_nodes=relation['radial_nodes'],
                      nontrivial_physical_guards=relation['nontrivial_physical_guards'],
                      guard_reduction_proof='paper/EXACT_SIMPLIFICATION_LEMMAS.md',
                      square_expansion_max_terms=4,
                      square_expansion_stats=dict(c.distributive_stats))
        data = gzip.compress(json.dumps(result, default=base.exact_json, separators=(',', ':')).encode(), mtime=0)
        target.write_bytes(data)
        report = dict(complete=True, **result['stats'], compressed_bytes=len(data),
                      output_file=target.name, output_sha256=digest(target))
    except base.ConstructionLimit as exc:
        report = dict(complete=False, reason=str(exc), stopped_at_guard=current)
    except Exception as exc:
        report = dict(complete=False, reason=type(exc).__name__+': '+str(exc), stopped_at_guard=current)
    unchanged = sources == {name: digest(ROOT/name) for name in SOURCES}
    report.update(seconds=time.monotonic()-start, source_hashes=sources,
                  all_source_hashes_unchanged=unchanged,
                  constructed_arithmetic_nodes=len(c.nodes), constructed_sign_nodes=len(compiler.nodes),
                  square_expansion_max_terms=4, square_expansion_stats=dict(c.distributive_stats),
                  completed_guards=completed, original_full18_prior_required=True,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  observation_data_used=False)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    if '--worker' in sys.argv:
        worker()
        return
    output = FOLDER/f'{STEM}.supervisor.json'
    if output.exists() or (FOLDER/f'{STEM}.json').exists():
        raise FileExistsError('Preserve previous supervised result')
    start = time.monotonic()
    child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker'], cwd=ROOT,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                             creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    timed_out = False
    try:
        stdout, stderr = child.communicate(timeout=55)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.kill()
        stdout, stderr = child.communicate()
    (FOLDER/f'{STEM}.stdout.log').write_text(stdout, encoding='utf-8')
    (FOLDER/f'{STEM}.stderr.log').write_text(stderr, encoding='utf-8')
    report = dict(timed_out=timed_out, exit_code=child.returncode, seconds=time.monotonic()-start,
                  hard_wall_seconds=55, optical_forward_evaluations=0,
                  inverse_optimizer_calls=0, archive_records_read=0)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    if timed_out and not (FOLDER/f'{STEM}.json').exists():
        (FOLDER/f'{STEM}.json').write_text(json.dumps(dict(complete=False,
            reason='External55secondwatchdog', **report), indent=2)+'\n', encoding='utf-8')
    print(stdout, end='')
    print(stderr, end='', file=sys.stderr)
    print(json.dumps(report), flush=True)
    if timed_out or child.returncode:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
