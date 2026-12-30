"""Read-only evidence checks followed by one exclusive audit report write."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'
OUT = RESULTS / 't5_pruning_2026_09_17/audit.json'
REPORTS = [
    't5_speed_degree_2026_09_17/controls.json',
    't5_constraint_compression_2026_09_17/controls_corrected.json',
    't5_support_pruning_2026_09_17/controls.json',
    't5_optical_degree_2026_09_17/optical_degree_controls.json',
    't5_pruning_composition_2026_09_17/controls.json',
]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(path):
    return str(path.resolve()).casefold()


bindings = []
primary_sources = set()
total = 0
for name in REPORTS:
    report = read(RESULTS / name)
    count = len(report['checks'])
    assert (report.get('status') == 'PASS' or report.get('passed') is True
            or (type(report.get('passed')) is int and report['passed'] == count)), name
    assert count == report.get('check_count', count), name
    assert all(c.get('pass', c.get('passed')) is True for c in report['checks']), name
    assert not report.get('error') and not report.get('failure_count', 0) and not report.get('failed', 0), name
    total += count
    for source, expected in report['source_sha256'].items():
        path = ROOT / source
        assert sha(path) == expected, (name, source)
        bindings.append({'report': name, 'source': str(path), 'sha256': expected})
        primary_sources.add(path)

manifest = read(OUT.parent / 'prior_status/manifest.json')
snapshots = {}
for entry in manifest:
    path = Path(entry['snapshot'])
    assert sha(path) == entry['sha256']
    snapshots[norm(Path(entry['source']))] = path
assert len(snapshots) == 4
old_path = RESULTS / 't5_full_power_2026_09_17/audit.json'
old = read(old_path)
assert old['passed'] is True and old['T5_closed'] is False
for source, expected in old['source_sha256'].items():
    path = Path(source)
    assert sha(snapshots.get(norm(path), path)) == expected, source
for source, expected in old['report_sha256'].items():
    assert sha(RESULTS / source) == expected, source

# The first compression run is preserved even though review found an API bug.
initial_dir = RESULTS / 't5_constraint_compression_2026_09_17'
initial_report = read(initial_dir / 'controls.json')
initial_replacements = {
    'experiments/t5_constraint_compression_controls.py': initial_dir / 'initial_source.py',
    'paper/T5_CONSTRAINT_COMPRESSION_2026_09_17.md': initial_dir / 'initial_proof.md',
}
for source, expected in initial_report['source_sha256'].items():
    assert sha(initial_replacements.get(source, ROOT/source)) == expected, source

notes = [ROOT / ('paper/'+stem+'_2026_09_17.md') for stem in (
    'T5_SPEED_DEGREE', 'T5_CONSTRAINT_COMPRESSION', 'T5_SUPPORT_PRUNING',
    'T5_OPTICAL_DEGREE_REDUCTION', 'T5_PRUNING_VERDICT')]
scripts = [ROOT / ('experiments/'+stem+'.py') for stem in (
    't5_speed_degree_controls', 't5_constraint_compression_controls',
    't5_support_pruning_controls', 't5_optical_degree_controls',
    't5_pruning_composition_controls', 't5_pruning_audit')]
for path in scripts:
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append((node.module or '').split('.')[0])
    assert not set(modules) & {'core', 'risley_lattice', 'reverse_problem_v2', 'fmodel'}

canvas = Path(next(e['source'] for e in manifest if e['source'].endswith('.canvas.tsx')))
living = [ROOT/'HANDOFF.md', ROOT/'DIARY.md', ROOT/'paper/FINISH_LINE.md', canvas]
text = canvas.read_text(encoding='utf-8-sig')
previous = snapshots[norm(canvas)].read_text(encoding='utf-8-sig')
assert re.findall(r'id: "(T\d+)"', text) == [f'T{i}' for i in range(1, 11)]
assert re.findall(r'done: "([^"]*)"', text) == re.findall(r'done: "([^"]*)"', previous)
assert 'Deferred until T1–T9' in text and 'OPEN' in text
assert re.findall(r'from "([^"]+)"', text) == ['cursor/canvas'] and 'fetch(' not in text
for target in re.findall(r'proof: "([^"]+)"', text):
    assert (ROOT/target).is_file(), target
finish = living[2].read_text(encoding='utf-8-sig')
previous_finish = snapshots[norm(living[2])].read_text(encoding='utf-8-sig')
criteria = r'(?m)^(?:Acceptance:|Done when|Still needed:)[\s\S]*?(?=\n\s*\n|\Z)'
assert re.findall(criteria, finish) == re.findall(criteria, previous_finish)
assert re.findall(r'^### T[^\n]+', finish, re.M) == re.findall(r'^### T[^\n]+', previous_finish, re.M)
verdict = notes[-1].read_text(encoding='utf-8-sig')
assert '**T5 remains open. No major target was crossed off.**' in verdict
assert str(total)+' exact controls' in verdict

links = []
for path in notes + [living[0], living[2]]:
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', path.read_text(encoding='utf-8-sig')):
        link = link.strip('<>').split('#')[0]
        if not link or re.match(r'^[a-z]+://', link, re.I):
            continue
        target = (path.parent/link).resolve()
        assert target == OUT.resolve() or target.exists(), (str(path), link)
        links.append(str(target))

initial_audit_files = [OUT.parent/'initial_audit_source.py', OUT.parent/'initial_audit_failure.json']
for source, expected in read(initial_audit_files[1])['source_sha256'].items():
    assert sha(ROOT/source) == expected, source
report = {'passed': True, 'T5_closed': False, 'major_targets_crossed_off': 0,
          'primary_exact_controls': total, 'primary_reports_verified': len(REPORTS),
          'bindings': bindings, 'historical_status_snapshots': len(snapshots),
          'prior_audit_sources_verified': len(old['source_sha256']),
          'prior_reports_verified': len(old['report_sha256']),
          'fixed_acceptance_criteria_preserved': True, 'python_files_parsed': len(scripts),
          'local_links_verified': len(links), 'canvas_content_checks_passed': True,
          'canvas_host_render_or_typescript_check_performed': False,
          'optical_evaluations': 0, 'optical_inverse_decisions': 0, 'archive_inputs': 0,
          'existing_control_reruns': 0,
          'combined_certificate_replays': 1,
          'initial_compression_report_bindings_preserved': True,
          'initial_audit_schema_failure_preserved': True,
          'scope': 'Frozen report/source bindings, syntax and unchanged target criteria; not automated mathematical proof verification.',
          'source_sha256': {str(p): sha(p) for p in notes+scripts+living+initial_audit_files+[old_path, OUT.parent/'prior_status/manifest.json']},
          'report_sha256': {p: sha(RESULTS/p) for p in REPORTS}}
with OUT.open('x', encoding='utf-8') as handle:
    json.dump(report, handle, indent=2)
    handle.write('\n')
print(json.dumps({k: report[k] for k in ('passed', 'primary_exact_controls', 'T5_closed', 'local_links_verified')}))
