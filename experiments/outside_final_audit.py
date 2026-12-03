"""Read-only provenance, syntax, and local-link audit of this research pass."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / 'experiments/results/outside_2026_09_17'
OUTPUT = FOLDER / 'final_audit.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if OUTPUT.exists():
        raise FileExistsError('Preserve the previous final audit')
    notes = sorted((ROOT/'paper').glob('OUTSIDE_*_2026_09_17.md'))
    scripts = sorted((ROOT/'experiments').glob('outside_*.py'))
    scripts += [ROOT/'experiments/center_projection_control.py']
    snapshots = list(FOLDER.glob('*.py')) + list(FOLDER.glob('*.md'))
    snapshot_by_hash = {digest(p): p for p in snapshots}
    bindings = []
    reports = []
    errors = []
    for report in sorted(FOLDER.glob('*.json')):
        if report == OUTPUT:
            continue
        data = json.loads(report.read_text(encoding='utf-8'))
        reports.append(dict(path=report.relative_to(ROOT).as_posix(), sha256=digest(report),
            recorded_status=data.get('status'), recorded_passed=data.get('passed')))
        for key in ('source_hashes', 'source_sha256'):
            hashes = data.get(key, {})
            if isinstance(hashes, str) and report.name.startswith('phase_envelopes'):
                hashes = {'experiments/outside_phase_envelopes.py': hashes}
            if not isinstance(hashes, dict):
                errors.append(f'Unsupported hash field: {report.name}: {key}')
                continue
            if key == 'source_sha256' and isinstance(data.get('proof_sha256'), str):
                hashes = dict(hashes, **{'paper/OUTSIDE_PHASE_ENVELOPES_2026_09_17.md': data['proof_sha256']})
            for name, expected in hashes.items():
                current = ROOT/name
                historical = False
                if current.is_file() and digest(current) == expected:
                    matched = current
                elif expected in snapshot_by_hash:
                    matched = snapshot_by_hash[expected]
                    historical = True
                else:
                    errors.append(f'Unmatched binding: {report.name}: {name}')
                    continue
                bindings.append(dict(report=report.name, declared_source=name,
                    matched_source=matched.relative_to(ROOT).as_posix(),
                    historical_snapshot=historical, sha256=expected))
    for script in scripts + list(FOLDER.glob('*.py')):
        try:
            ast.parse(script.read_text(encoding='utf-8-sig'))
        except SyntaxError as exc:
            errors.append(f'Syntax: {script}: {exc}')
    checked_links = []
    for note in notes:
        for target in re.findall(r'\]\(([^)]+)\)', note.read_text(encoding='utf-8')):
            if '://' in target or target.startswith('#'):
                continue
            clean = target.strip('<>').split('#', 1)[0]
            resolved = (note.parent/clean).resolve()
            checked_links.append(dict(note=note.name, target=target, exists=resolved.exists()))
            if not resolved.exists():
                errors.append(f'Broken link: {note.name}: {target}')
    result = dict(passed=not errors, errors=errors, source_bindings=bindings,
        source_binding_count=len(bindings), reports=reports,
        syntax_files=[p.relative_to(ROOT).as_posix() for p in scripts+list(FOLDER.glob('*.py'))],
        local_links=checked_links,
        final_source_hashes={p.relative_to(ROOT).as_posix(): digest(p) for p in notes+scripts},
        optical_forward_evaluations=0, optical_inverse_decisions=0,
        control_reruns=0,
        scope='Read-only source/output provenance, syntax and links; not a mathematical proof checker.')
    OUTPUT.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'], errors=errors,
        source_binding_count=len(bindings), reports=len(reports),
        syntax_files=len(result['syntax_files']), local_links=len(checked_links))))
    if errors:
        raise AssertionError('Read-only final audit failed; inspect preserved result')


if __name__ == '__main__':
    main()
