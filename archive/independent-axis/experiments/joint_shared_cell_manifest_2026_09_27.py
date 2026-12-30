"""Freeze the joint-cell follow-through without replacing the previous snapshot."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes_in(value):
    if isinstance(value, dict):
        return set().union(*(hashes_in(v) for v in value.values())) if value else set()
    if isinstance(value, list):
        return set().union(*(hashes_in(v) for v in value)) if value else set()
    if isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value):
        return {value}
    return set()


def main():
    previous = BASE/'parallel_attack_manifest.json'
    expected_previous = 'ef64800e9c4d92838de63f1f0fc79bd51d89482b884e9b73d7817fde1dc657c5'
    assert digest(previous) == expected_previous, 'The previous snapshot must not be overwritten'
    earlier = json.loads(previous.read_text(encoding='utf-8'))
    mutable_logs = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
    # This note was last written at01:08:55, after the old01:04:04 snapshot
    # and before the new Bernstein module. Do not disguise that mismatch.
    # A new scalar-audit replay binds the current note without rewriting old
    # reports. No claim about the exact textual delta or its author is made.
    revised_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revisions = {revised_note: dict(
        previous_sha256='6db2750568c677d885eb7ea333e695452bc98bfc4fc2fc0dfa30e27a042512ff',
        current_sha256='b9c9626dc9a9e002a377a25afa83d0fcf85efe8e7a9f03e66bed338ec11f2622',
        reason='Prior note differs from historical snapshot; preserved and separately rechecked',
        current_scalar_audit='experiments/results/universal_attack_2026_09_27/finite_saddle_snapshot_recheck.json')}
    unchanged = []
    for name, sha in earlier['files'].items():
        if name in mutable_logs:
            continue
        if name in revisions:
            assert sha == revisions[name]['previous_sha256']
            assert digest(ROOT/name) == revisions[name]['current_sha256']
            continue
        assert digest(ROOT/name) == sha, name
        unchanged.append(name)
    # Old reports and every source binding remain checked; new work lives in
    # new files, with only the living status logs intentionally advanced.
    stale_historical_bindings = []
    for entry in earlier['reports']:
        assert digest(ROOT/entry['path']) == entry['sha256'], entry['path']
        report = json.loads((ROOT/entry['path']).read_text(encoding='utf-8'))
        declared = hashes_in(report)
        bindings = report.get('source_sha256')
        for name in entry['verified_source_bindings']:
            current = digest(ROOT/name)
            expected = bindings.get(name) if isinstance(bindings, dict) else None
            if name in revisions and current not in declared:
                assert revisions[name]['previous_sha256'] in declared, name
                stale_historical_bindings.append(dict(report=entry['path'], source=name,
                    historical_sha256=revisions[name]['previous_sha256'], current_sha256=current))
            else:
                assert current in declared, name
                if expected is not None:
                    assert current == expected, name

    report_names = [
        'experiments/results/universal_attack_2026_09_27/rotor_bernstein_control.json',
        'experiments/results/universal_attack_2026_09_27/shared_rotor_lp_integration.json',
        'experiments/results/universal_attack_2026_09_27/joint_cell_control.json',
        'experiments/results/constructive_turbo_2026_09_27/verified_lp_contractor_2026_09_27.json',
        'experiments/results/constructive_turbo_2026_09_27/joint_cell_independent_audit.json',
        'experiments/results/constructive_turbo_2026_09_27/joint_cell_lp_budget_review.json',
        'experiments/results/universal_attack_2026_09_27/finite_saddle_snapshot_recheck.json',
    ]
    reports, sources = [], set()
    for name in report_names:
        path = ROOT/name
        report = json.loads(path.read_text(encoding='utf-8'))
        assert report['status'] == 'PASS', name
        bindings = report.get('source_sha256', {})
        assert bindings, name
        for source, sha in bindings.items():
            assert digest(ROOT/source) == sha, (name, source)
            sources.add(source)
        reports.append(dict(path=name, sha256=digest(path),
                            verified_source_bindings=sorted(bindings),
                            passed_within_stated_nonoptical_scope=True))
    sources.update(mutable_logs)
    sources.update([
        'paper/ROTOR_BERNSTEIN_BOUND_2026_09_27.md',
        'paper/VERIFIED_LP_CONTRACTOR_2026_09_27.md',
        'paper/JOINT_CELL_PIPELINE_2026_09_27.md',
        'paper/JOINT_CELL_INDEPENDENT_AUDIT_2026_09_27.md',
        'paper/JOINT_CELL_LP_BUDGET_REVIEW_2026_09_27.md',
        'experiments/results/universal_attack_2026_09_27/research/bernstein_rational_crossref.json',
        'experiments/results/universal_attack_2026_09_27/rotor_bernstein_full_span_observation.json',
        str(Path(__file__).relative_to(ROOT)).replace('\\', '/'),
    ])
    cover = earlier['frozen_five_degree_cover']
    assert digest(ROOT/cover['path']) == cover['sha256']
    manifest = dict(date='2026-09-27', phase='joint_shared_cell_followthrough',
        prior_snapshot=dict(path=str(previous.relative_to(ROOT)).replace('\\', '/'),
                            sha256=expected_previous, preserved=True),
        previous_immutable_sources_unchanged=unchanged,
        explicitly_recorded_earlier_note_revision=revisions,
        historical_bindings_superseded_by_new_recheck=stale_historical_bindings,
        previous_reports_unchanged=len(earlier['reports']),
        team_slots_used=4, specialist_subagents=3,
        full18_reconstruction='OPEN', fifteen_degree_general_inverse='OPEN',
        new_optical_records_evaluated=0, new_physical_recovery_trials=0,
        reports=reports, files={name:digest(ROOT/name) for name in sorted(sources)},
        frozen_five_degree_cover=dict(cover, unchanged=True),
        limits=[
            'All executed new contraction controls are nonoptical algebraic networks.',
            'No physical existence, full18 recovery, or wider-angle inverse guarantee follows.',
            'Short-support improvement factors are fixture-specific, not optical-population bounds.',
            'Full-index-span timing is one two-row observation, not a full-graph benchmark.',
            'Living logs were advanced; previous manifest and all old reports/code remain unchanged.',
            'One earlier proof note differs from its historical snapshot; the delta is explicit and a new scalar audit binds its current hash.',
        ])
    output = BASE/'joint_shared_cell_manifest_v2.json'
    output.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', new_reports=len(reports), source_bindings=len(sources),
                         earlier_reports_preserved=len(earlier['reports']),
                         immutable_earlier_files_preserved=len(unchanged),
                         output=str(output))))


if __name__ == '__main__':
    main()
