"""Frozen provenance/status audit; no optical imports, data or computations."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'experiments/results'
OUT = RESULTS / 't5_full_power_2026_09_17/audit.json'
REPORTS = [
    ('t5_global_feasibility_2026_09_17/controls.json', 156),
    ('t5_minimax_attack_2026_09_17/controls.json', 223),
    ('t5_optical_closure_2026_09_17/optical_closure_controls_corrected.json', 72),
    ('t5_domain_topology_2026_09_17/controls_corrected.json', 21),
]
NOTES = [ROOT / ('paper/' + name + '_2026_09_17.md') for name in (
    'T5_GLOBAL_FEASIBILITY_ATTACK', 'T5_MINIMAX_ATTACK',
    'T5_OPTICAL_CLOSURE_ATTACK', 'T5_DOMAIN_TOPOLOGY', 'T5_FULL_POWER_VERDICT')]
SCRIPTS = [ROOT / ('experiments/' + name + '.py') for name in (
    't5_global_feasibility_controls', 't5_minimax_attack_controls',
    't5_optical_closure_controls', 't5_domain_topology_controls', 't5_full_power_audit')]


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def norm(path):
    return str(path.resolve()).casefold()


bindings = []


def verify_sources(label, mapping, replacements=None):
    replacements = replacements or {}
    for name, expected in mapping.items():
        logical = ROOT / name
        actual = replacements.get(norm(logical), logical)
        assert sha(actual) == expected, (label, name, str(actual))
        bindings.append({'report': label, 'logical_path': str(logical),
                         'verified_path': str(actual), 'sha256': expected})


total = 0
for name, expected in REPORTS:
    report = read(RESULTS / name)
    assert report.get('passed', report.get('status') == 'PASS') is True, name
    assert report.get('error') is None, name
    assert len(report['checks']) == report['check_count'] == expected, name
    assert all(c.get('passed', c.get('pass')) is True for c in report['checks']), name
    for key in ('optical_evaluations', 'optical_forward_evaluations',
                'optical_inverse_decisions', 'archive_reads', 'archive_inputs',
                'observation_or_archive_inputs'):
        if key in report:
            assert report[key] == 0, (name, key)
    verify_sources(name, report['source_sha256'])
    total += expected
assert total == 472
primary_bindings = len(bindings)

# Verify the old reports and their frozen source versions after living files move.
manifest = read(OUT.parent / 'prior_status/manifest.json')
snapshots = {}
for entry in manifest:
    snapshot = Path(entry['snapshot'])
    assert sha(snapshot) == entry['sha256']
    snapshots[norm(Path(entry['source']))] = snapshot
assert len(snapshots) == 4
old_name = 't5_sprint_2026_09_17/audit.json'
old = read(RESULTS / old_name)
assert old['passed'] is True and old['T5_closed'] is False
verify_sources(old_name, old['source_sha256'], snapshots)
for name, expected in old['report_sha256'].items():
    assert sha(RESULTS / name) == expected, name
for entry in old['preceding_artifacts_verified']:
    assert sha(Path(entry['verified_path'])) == entry['sha256']

# Preserve the unsuccessful initial checks and their exact generating sources.
initial_reports = []
for folder, report_name, replacements in (
    ('t5_domain_topology_2026_09_17', 'controls.json', {
        'experiments/t5_domain_topology_controls.py': 'initial_control_source.py',
        'paper/T5_DOMAIN_TOPOLOGY_2026_09_17.md': 'initial_note.md'}),
    ('t5_optical_closure_2026_09_17', 'optical_closure_controls.json', {
        'experiments/t5_optical_closure_controls.py': 'optical_closure_controls_initial.py',
        'paper/T5_OPTICAL_CLOSURE_ATTACK_2026_09_17.md': 'optical_closure_initial.md'}),
):
    path = RESULTS / folder / report_name
    report = read(path)
    assert report['passed'] is False
    assert sum(not c['passed'] for c in report['checks']) == 1
    replace = {norm(ROOT / k): RESULTS / folder / v for k, v in replacements.items()}
    verify_sources(str(path), report['source_sha256'], replace)
    initial_reports.append(path)
initial = RESULTS / 't5_minimax_attack_2026_09_17/initial_import_failure.json'
assert read(initial)['status'] == 'failed_before_controls'
verify_sources(str(initial), read(initial)['source_sha256'])
initial_reports.append(initial)

imports = {}
for path in SCRIPTS:
    tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            modules.append(node.module or '')
    assert not any(m.split('.')[0] in (
        'risley_lattice', 'reverse_problem_v2', 'core', 'fmodel') for m in modules)
    imports[str(path)] = modules

canvas = Path(next(e['source'] for e in manifest if e['source'].endswith('.canvas.tsx')))
ct = canvas.read_text(encoding='utf-8-sig')
assert re.findall(r'id: "(T\d+)"', ct) == [f'T{i}' for i in range(1, 11)]
assert 'OPEN · finite construction proved' in ct
assert 'Deferred until T1–T9' in ct and 'No major target was crossed off.' in ct
assert re.findall(r'from "([^"]+)"', ct) == ['cursor/canvas']
assert 'fetch(' not in ct
for path in re.findall(r'proof: "([^"]+)"', ct):
    assert (ROOT / path).is_file(), path
prior_canvas = snapshots[norm(canvas)].read_text(encoding='utf-8-sig')
assert re.findall(r'done: "([^"]*)"', ct) == re.findall(r'done: "([^"]*)"', prior_canvas)

living = [ROOT / 'HANDOFF.md', ROOT / 'DIARY.md', ROOT / 'paper/FINISH_LINE.md', canvas]
verdict = NOTES[-1].read_text(encoding='utf-8-sig')
assert '**Verdict: T5 remains open. No remaining major target was crossed off.**' in verdict
assert '472 passing exact controls' in verdict
finish = living[2].read_text(encoding='utf-8-sig')
prior_finish = snapshots[norm(living[2])].read_text(encoding='utf-8-sig')
# All ten target headings and all acceptance/done paragraphs retain their text.
assert re.findall(r'^### T[^\n]+', finish, re.M) == re.findall(r'^### T[^\n]+', prior_finish, re.M)
criteria = r'(?m)^(?:Acceptance:|Done when|Still needed:)[\s\S]*?(?=\n\s*\n|\Z)'
assert re.findall(criteria, finish) == re.findall(criteria, prior_finish)

local_links = []
for path in NOTES + [living[0], living[2]]:
    content = path.read_text(encoding='utf-8-sig')
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)', content):
        link = link.strip('<>').split('#')[0]
        if not link or re.match(r'^[a-z]+://', link, re.I):
            continue
        target = path.parent / link
        if target.resolve() != OUT.resolve():
            assert target.exists(), (str(path), link)
        local_links.append({'from': str(path), 'to': str(target.resolve())})

sources = NOTES + SCRIPTS + living + initial_reports + [
    OUT.parent / 'prior_status/manifest.json', RESULTS / old_name]
report = {
    'passed': True, 'T5_closed': False, 'major_targets_crossed_off': 0,
    'primary_exact_controls': total, 'primary_reports_verified': len(REPORTS),
    'primary_source_binding_count': primary_bindings, 'bindings': bindings,
    'historical_status_snapshots': len(snapshots), 'initial_unsuccessful_reports_preserved': 3,
    'old_report_hashes_verified': len(old['report_sha256']),
    'older_artifact_hashes_verified': len(old['preceding_artifacts_verified']),
    'source_files_parsed': len(SCRIPTS), 'imports': imports,
    'local_links_verified': len(local_links), 'local_links': local_links,
    'fixed_acceptance_criteria_preserved': True,
    'canvas_content_checks_passed': True,
    'canvas_host_render_or_typescript_check_performed': False,
    'optical_evaluations': 0, 'optical_inverse_decisions': 0, 'archive_inputs': 0,
    'existing_control_reruns': 0, 'new_Lean_formalization': False,
    'scope': 'Evidence provenance, syntax and status consistency; not automated proof verification or optical inverse validation.',
    'proof_review_record': {
        'global_construction': 'Root, observability and optical_structure independently reviewed; no unresolved findings.',
        'native_minimax': 'Root and global_geometry independently reviewed; no unresolved findings.',
        'domain_topology': 'Observability and optical_structure independently reviewed; no unresolved findings.',
        'optical_ambiguity': 'Root and observability independently reviewed; no unresolved findings.',
        'synthesis': 'Observability and global_geometry independently reviewed; no unresolved findings.'},
    'source_sha256': {str(p): sha(p) for p in sources},
    'report_sha256': {name: sha(RESULTS / name) for name, _ in REPORTS},
}
with OUT.open('x', encoding='utf-8') as handle:
    json.dump(report, handle, indent=2)
    handle.write('\n')
print(json.dumps({k: report[k] for k in (
    'passed', 'T5_closed', 'primary_exact_controls', 'primary_source_binding_count',
    'local_links_verified', 'fixed_acceptance_criteria_preserved')}))
print(OUT)
