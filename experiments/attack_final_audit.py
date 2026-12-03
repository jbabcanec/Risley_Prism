"""Read-only audit of attack evidence, syntax and local proof links."""
import ast
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folders = sorted((ROOT/'experiments/results').glob('attack*2026_09_17'))
    snapshots = {}
    for folder in folders:
        for path in folder.rglob('*'):
            if path.is_file() and path.suffix in ('.py', '.md', '.json'):
                snapshots.setdefault(digest(path), []).append(path)
    errors, bindings, reports = [], [], []

    def bind(report, requested, expected):
        path = ROOT / requested
        matched = path if path.is_file() and digest(path) == expected else None
        if matched is None:
            matched = next(iter(snapshots.get(expected, [])), None)
        if matched is None:
            errors.append(f'{report}: no current or preserved source for {requested} ({expected})')
        else:
            bindings.append({'report': report, 'requested': requested,
                             'matched': matched.relative_to(ROOT).as_posix(),
                             'sha256': expected, 'current': matched == path})

    for folder in folders:
        for path in sorted(folder.glob('*.json')):
            if path.name.startswith('final_audit'):
                continue
            data = json.loads(path.read_text(encoding='utf-8'))
            relative = path.relative_to(ROOT).as_posix()
            reports.append({'path': relative, 'sha256': digest(path),
                            'recorded_status': data.get('status', data.get('passed'))})
            for key in ('sources', 'source_hashes', 'source_sha256'):
                values = data.get(key)
                if isinstance(values, dict):
                    for requested, expected in values.items():
                        bind(relative, requested, expected)
                elif key == 'source_sha256' and isinstance(values, str):
                    bind(relative, data['source_snapshot'], values)
            custom_pairs = (
                ('original_note_preserved_path', 'original_note_sha256'),
                ('previous_note_preserved_path', 'previous_note_sha256'),
                ('current_note_path', 'current_note_sha256'),
            )
            for path_key, hash_key in custom_pairs:
                if path_key in data:
                    bind(relative, data[path_key], data[hash_key])
            if 'original_report_sha256' in data:
                bind(relative, (folder/'exclusion_control.json').relative_to(ROOT).as_posix(), data['original_report_sha256'])
            if 'previous_review_sha256' in data:
                bind(relative, (folder/'exclusion_review_v2.json').relative_to(ROOT).as_posix(), data['previous_review_sha256'])
            if 'unchanged_control_source_sha256' in data:
                bind(relative, 'experiments/attack_global_exclusion_control.py', data['unchanged_control_source_sha256'])

    sources = sorted((ROOT/'experiments').glob('attack*.py'))
    for folder in folders:
        sources.extend(folder.rglob('*.py'))
    for path in sources:
        try:
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        except Exception as exc:
            errors.append(f'{path}: syntax: {exc}')
    notes = sorted((ROOT/'paper').glob('ATTACK_*_2026_09_17.md'))
    links = []
    for note in notes:
        for target in re.findall(r'\[[^\]]*\]\(([^)]+)\)', note.read_text(encoding='utf-8')):
            if re.match(r'^[a-z]+://', target):
                continue
            target = target.split('#')[0].strip('<>')
            path = (note.parent/target).resolve()
            if not path.is_file():
                errors.append(f'{note.name}: missing local link {target}')
            links.append({'note': note.name, 'target': target, 'exists': path.is_file()})

    primary = {
        'prior_margins': ('attack_2026_09_17/prior_margins_control.json', 'checks'),
        'ray_coordinates': ('attack_2026_09_17/ray_coordinates_control.json', 'checks'),
        'state_contraction': ('attack_state_2026_09_17/state_contraction_control.json', 'scalar_check_count'),
        'stationary_prefix': ('attack_ambiguity_2026_09_17/stationary_prefix_controls.json', ('exact_polynomial_checks', 'exact_rational_checks')),
        'branch_visibility': ('attack_ambiguity_2026_09_17/final_exit_branch_controls.json', ('exact_polynomial_checks', 'exact_rational_checks')),
        'global_exclusion': ('attack_global_2026_09_17/exclusion_control.json', ('zero_aware_projection_checks', 'threshold_first_cancellation_checks', 'exact_dyadic_grid_checks')),
    }
    counts = {}
    for name, (relative, keys) in primary.items():
        data = json.loads((ROOT/'experiments/results'/relative).read_text(encoding='utf-8'))
        status = data.get('passed', data.get('status'))
        if status not in (True, 'PASS', 'passed'):
            errors.append(f'{name}: current control report is not passing: {status}')
        if isinstance(keys, tuple):
            counts[name] = sum(data[k] for k in keys)
        else:
            value = data[keys]
            counts[name] = len(value) if isinstance(value, list) else value
    result = {'passed': not errors, 'errors': errors, 'bindings': bindings,
              'reports': reports, 'primary_reported_control_counts': counts,
              'primary_reported_control_total': sum(counts.values()),
              'syntax_files': [p.relative_to(ROOT).as_posix() for p in sources],
              'local_links': links,
              'final_source_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in notes+sources},
              'scope': 'Read-only provenance, syntax and local-link audit. Controls not rerun. Historical failures retained; no optical evaluations.'}
    out = ROOT/'experiments/results/attack_2026_09_17/final_audit.json'
    with out.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({'passed': not errors, 'errors': errors, 'bindings': len(bindings),
                      'reports': len(reports), 'syntax_files': len(sources), 'local_links': len(links),
                      'primary_reported_control_total': sum(counts.values())}))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
