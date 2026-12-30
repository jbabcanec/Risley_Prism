"""Freeze the source-bound extension oracle without evaluating optical states."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/results/universal_attack_2026_09_27'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
SNAPSHOTS = [
    ('parallel_attack_manifest.json',
     'ef64800e9c4d92838de63f1f0fc79bd51d89482b884e9b73d7817fde1dc657c5'),
    ('joint_shared_cell_manifest_v2.json',
     'ec6afaa0d28eef40c304d86ce1b294e607c20a552718351f22367be3648fc1f3'),
    ('optical_symbolic_manifest_v3.json',
     '012f658feddaad8b9750493bbca402dff32585f3571ac9a6398d07a515a84723'),
    ('data_physics_bridge_manifest_v4.json',
     '703e04f085d6ce2c37c6f57051c753b87d2b9ef7ebb6e3bf98fc050010d73d49'),
]
REPORTS = [
    ('center_expression_arithmetic_control.json', 103),
    ('center_expression_arithmetic_independent_audit.json', 102),
    ('center_extension_source_spec.json', 62),
    ('center_extension_compiler_control.json', 34),
    ('center_extension_compiler_independent_audit.json', 104),
    ('profile_accuracy_bridge_control.json', 50),
    ('center_affine_binding_control.json', 16),
    ('center_profile_binding_independent_audit.json', 78),
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    output = BASE / 'center_oracle_manifest_v5.json'
    if output.exists():
        raise FileExistsError('Snapshot exists; use a new version')

    old = []
    for name, sha in SNAPSHOTS:
        assert digest(BASE / name) == sha, name
        old.append(json.loads((BASE / name).read_text(encoding='utf-8')))
    prior_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = old[1]['explicitly_recorded_earlier_note_revision'][prior_note]
    immutable, old_reports = set(), set()
    for previous in old:
        for name, sha in previous['files'].items():
            if name in LIVING:
                continue
            if name == prior_note:
                sha = revision['current_sha256']
            assert digest(ROOT / name) == sha, name
            immutable.add(name)
        for report in previous['reports']:
            assert digest(ROOT / report['path']) == report['sha256'], report['path']
            old_reports.add(report['path'])
    cover = old[-1]['frozen_five_degree_cover']
    assert digest(ROOT / cover['path']) == cover['sha256']

    sources = set(LIVING)
    sources.add(relative(Path(__file__)))
    reports = []
    compiler_shape = dict(expression_nodes=94750, coefficient_rows=400,
                          named_outputs=8000, diagnostic_stages=1200)
    for name, expected_count in REPORTS:
        path = BASE / name
        report = json.loads(path.read_text(encoding='utf-8'))
        assert report['status'] == 'PASS', name
        count = report.get('check_count', report.get('checks'))
        if isinstance(count, list):
            count = len(count)
        assert count == expected_count, (name, count)
        if name == 'center_extension_compiler_control.json':
            for field, value in compiler_shape.items():
                assert report['full200_' + field] == value, field
        bindings = report['source_sha256']
        assert isinstance(bindings, dict) and bindings, name
        for source, sha in bindings.items():
            assert digest(ROOT / source) == sha, (name, source)
            sources.add(source)
        reports.append(dict(path=relative(path), sha256=digest(path),
                            check_count=count, verified_source_bindings=sorted(bindings)))

    manifest = dict(
        date='2026-09-27', status='PASS', phase='source_bound_validated_extension_oracle',
        prior_snapshots=[dict(path=relative(BASE / name), sha256=sha, preserved=True)
                         for name, sha in SNAPSHOTS],
        previous_immutable_sources_unchanged=sorted(immutable),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        living_log_updates={p: dict(previous_sha256=old[-1]['files'][p],
                                    current_sha256=digest(ROOT / p)) for p in sorted(LIVING)},
        reports=reports, files={p: digest(ROOT / p) for p in sorted(sources)},
        frozen_five_degree_cover=dict(cover, unchanged=True),
        team_slots_used=4, specialist_subagents=3,
        research_carried_forward=dict(
            note='paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md',
            sha256=digest(ROOT / 'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md'),
            primary_source_evidence='experiments/results/universal_attack_2026_09_27/'
                                    'research_affine_fiber/primary_sources_manifest.json',
            frozen_in='data_physics_bridge_manifest_v4.json'),
        full200_symbolic_program=compiler_shape,
        nonlinear_unknowns=14, affine_unknowns=4,
        full18_reconstruction='OPEN', general_seven_degree_inverse='OPEN',
        general_fifteen_degree_inverse='OPEN',
        optical_records_instantiated=0, optical_states_numerically_evaluated=0,
        optical_forward_calls=0, optical_graph_contractor_visits=0,
        optical_extension_enclosure_calls=0,
        new_results=[
            'Immutable generic expression DAG and outward dyadic arithmetic support guarded zero square roots, exact rational inputs, source replay and resource-limited unresolved results.',
            'The actual full200 source compiles into the clipped-extension coefficient program, preserving14 nonlinear and4 native affine unknowns, physical prism order, speed collisions and zero wedges.',
            'Callable source-bound optical coefficient enclosure and replay interfaces are implemented but not numerically executed.',
            'Verified LP accuracy uses the actual reported gap; coefficient widths alone do not certify unfinished optimization accuracy.',
            'Direct whole-cell coefficient enclosures need no additional global spatial modulus; rowwise transport can sharpen scalar allowances in abstract controls.',
            'The final adapter binds actual source, input box, row mapping, targets, allowances and one common threshold for the amplitude premise and strict LP exclusion.',
        ],
        corrected_review_findings=[
            'Nonstring metadata keys are rejected to prevent canonicalization collisions.',
            'Interval-nonnegative operands must be established at critical roots; exact nonnegativity alone is insufficient.',
            'The full native affine box is retained even when a source cell narrows its affine variables; upper witnesses do not establish the extra source constraints.',
            'An emitted clipped root is not a certificate of the original physical root margin.',
            'A data-required output cap includes deterministic row allowances and the same profile threshold used for exclusion.',
        ],
        prior_art_explicitly_credited=[
            'September17 already provides full4 affine profiling,14D subdivision and finite-gap residual logic.',
            'The continuous clipped extensions and modulus theorems predate this implementation.',
            'The interval affine backend and coefficient-diameter theorem are preserved v4 results.',
        ],
        limits=[
            'Executed controls are generic arithmetic or abstract LP checks and symbolic optical source checks; the positive numerical optical enclosure/adapter paths remain unexecuted.',
            'No optical interval-width or runtime measurements, compatible physical reconstruction or new inverse angle guarantee are supplied.',
            'Extension upper fits do not prove physical branch, native angular, restricted-source or original-record membership.',
            'Exact-grid closed-source scope and deterministic coordinate allowances remain explicit; measurement/storage provenance and RMS conversion are caller obligations.',
            'Vanishing local widths and finite exact LP completion do not supply a positive residual gap, boundary decision procedure or useful global runtime.',
            'The outer adaptive precision/subdivision driver and final original-physics acceptance gate remain further obligations.',
            'Earlier snapshots, reports, proof code and the five-degree cover are preserved; living logs advance.',
        ],
    )
    output.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', reports=len(reports), source_bindings=len(sources),
                          old_reports_preserved=len(old_reports),
                          old_files_preserved=len(immutable), output=str(output))))


if __name__ == '__main__':
    main()
