"""One capped comparison using the frozen original rotor binder unchanged.

Only accepted literal-constant conjunction entries and unreachable circuit
nodes are removed afterward. No optical points, data or inverse runs occur.
"""
from fractions import Fraction as F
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
ORIGINAL = ROOT/'experiments/results/universal_symbolic_2026_09_16'
STEM = 'prior_structural_plain_full18_1'
SOURCES = ('risley_lattice/exact_rotor_binding.py',
           'experiments/bind_prior_structural_plain.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_json(value):
    if isinstance(value, F):
        return [value.numerator, value.denominator]
    raise TypeError(type(value).__name__)


def remove_accepted_constants_and_prune(result):
    """Exact conjunction/reachability cleanup; preserve rejected constants."""
    signs = result['signs']
    removed = []
    retained = []
    for entry in result['conjunction']:
        name, node, allowed = entry
        data = signs[str(node)]
        if data[0] == 'constant' and data[1] in allowed:
            removed.append(name)
        else:
            retained.append(entry)
    live_s = set()
    poly_roots = set()
    pending = [node for _, node, _ in retained]
    while pending:
        node = pending.pop()
        if node in live_s:
            continue
        live_s.add(node)
        data = signs[str(node)]
        if data[0] == 'constant':
            pass
        elif data[0] == 'polynomial':
            poly_roots.add(data[1])
        elif data[0] == 'nonzero':
            pending.append(data[1])
        elif data[0] == 'product':
            pending.extend(data[2])
        elif data[0] == 'quadratic_sign':
            pending.extend(data[1:])
        else:
            raise ValueError('Unknown sign node in pruning')
    arithmetic = result['arithmetic']
    pending = list(poly_roots)+[node for record in result['records']
                               for node in record['rotor_denominators']]
    live_a = set()
    while pending:
        node = pending.pop()
        if node in live_a:
            continue
        live_a.add(node)
        data = arithmetic[str(node)]
        if data[0] in ('sum', 'product'):
            pending.extend(child for child, _ in data[2])
        elif data[0] not in ('const', 'var'):
            raise ValueError('Non-polynomial arithmetic in pruning')
    degrees = {}
    for node in sorted(live_a):
        data = arithmetic[str(node)]
        if data[0] == 'const':
            degrees[node] = 0
        elif data[0] == 'var':
            degrees[node] = 1
        elif data[0] == 'sum':
            degrees[node] = max([0]+[degrees[child] for child, _ in data[2]])
        else:
            degrees[node] = sum(degrees[child]*power for child, power in data[2])
    cleaned = dict(result)
    cleaned['conjunction'] = retained
    cleaned['arithmetic'] = {str(node): arithmetic[str(node)] for node in sorted(live_a)}
    cleaned['signs'] = {str(node): signs[str(node)] for node in sorted(live_s)}
    cleaned['removed_constant_guards'] = removed
    cleaned['post_binding_cleanup'] = 'Remove accepted literal-constant conjunction entries; prune unreachable nodes, preserving metadata denominators.'
    cleaned['stats'] = dict(result['stats'], arithmetic_nodes=len(live_a), sign_nodes=len(live_s),
                            polynomial_atoms=sum(signs[str(node)][0] == 'polynomial' for node in live_s),
                            conjunction_entries=len(retained),
                            removed_constant_guard_count=len(removed),
                            max_degree_upper=max([0]+[degrees[node] for node in poly_roots]))
    return cleaned


def synthetic_pruning_control():
    fixture = dict(signs={'0': ('constant', 1), '1': ('constant', 0),
                          '2': ('polynomial', 1), '3': ('polynomial', 2)},
                   arithmetic={'0': ('const', F(1)), '1': ('var', 'x'),
                               '2': ('var', 'unused')},
                   conjunction=[('true', 0, (1,)), ('false', 1, (1,)), ('variable', 2, (0, 1))],
                   records=[dict(rotor_denominators=[0])], stats={})
    result = remove_accepted_constants_and_prune(fixture)
    assert result['removed_constant_guards'] == ['true']
    assert result['conjunction'] == fixture['conjunction'][1:]
    assert set(result['signs']) == {'1', '2'}
    assert set(result['arithmetic']) == {'0', '1'}
    assert fixture['conjunction'][0][0] == 'true', 'Pruning mutated the input'


def worker():
    output = FOLDER/f'{STEM}.json'
    target = FOLDER/f'{STEM}.polynomial.json.gz'
    if output.exists() or target.exists():
        raise FileExistsError('Preserve previous symbolic comparison')
    synthetic_pruning_control()
    spec = importlib.util.spec_from_file_location('exact_rotor_binding', ROOT/SOURCES[0])
    binding = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binding)
    template_path = FOLDER/'prior_structural.polynomial.json.gz'
    prior_path = ORIGINAL/'transformed_prior.json'
    template = json.loads(gzip.decompress(template_path.read_bytes()))
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    inputs = {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
              for path in (template_path, prior_path)}
    sources = {name: digest(ROOT/name) for name in SOURCES}
    start = time.monotonic()
    try:
        bound = binding.bind_records(template, prior, [1], max_nodes=1200000, seconds=40)
        before_stats = dict(bound['stats'])
        result = remove_accepted_constants_and_prune(bound)
        assert result['stats']['removed_constant_guard_count'] == 34
        assert result['stats']['conjunction_entries'] == 9
        assert result['physical_unknowns'] == list(binding.PHYSICAL_NAMES)
        result.update(source_hashes=sources, input_hashes=inputs, prior_specialized=True,
                      rotor_norm_shortcut_used=False, unchanged_original_binder=True,
                      guard_reduction_proof=template['guard_reduction_proof'],
                      required_domain=template['required_domain'])
        data = gzip.compress(json.dumps(result, default=exact_json, separators=(',', ':')).encode(), mtime=0)
        target.write_bytes(data)
        report = dict(complete=True, **result['stats'], sample_indices=[1],
                      before_cleanup_stats=before_stats, output_file=target.name,
                      output_sha256=digest(target), compressed_bytes=len(data))
    except Exception as exc:
        report = dict(complete=False, reason=type(exc).__name__+': '+str(exc))
    unchanged = (sources == {name: digest(ROOT/name) for name in SOURCES}
                 and inputs == {str(path.relative_to(ROOT)).replace('\\', '/'): digest(path)
                                for path in (template_path, prior_path)})
    assert not any(name in sys.modules for name in ('numpy', 'scipy', 'risley_lattice.model',
                                                    'risley_lattice.fmodel', 'risley_lattice.solve'))
    report.update(seconds=time.monotonic()-start, source_hashes=sources, input_hashes=inputs,
                  source_and_input_hashes_unchanged=unchanged, synthetic_pruning_control_passed=True,
                  rotor_norm_shortcut_used=False, unchanged_original_binder=True,
                  optical_forward_evaluations=0, inverse_optimizer_calls=0, archive_records_read=0,
                  observation_data_used=False, inverse_decision_performed=False)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


def main():
    if '--worker' in sys.argv:
        worker()
        return
    output = FOLDER/f'{STEM}.supervisor.json'
    if output.exists() or (FOLDER/f'{STEM}.json').exists():
        raise FileExistsError('Preserve previous supervised comparison')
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
                  wall_clock_limit_seconds=55, optical_forward_evaluations=0,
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
