"""Freeze correlated cofactor controls and preserve earlier research snapshots."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/results/universal_attack_2026_09_27'
LIVING = {'DIARY.md', 'HANDOFF.md', 'paper/FINISH_LINE.md'}
SNAPSHOTS = [
    ('parallel_attack_manifest.json', 'ef64800e9c4d92838de63f1f0fc79bd51d89482b884e9b73d7817fde1dc657c5'),
    ('joint_shared_cell_manifest_v2.json', 'ec6afaa0d28eef40c304d86ce1b294e607c20a552718351f22367be3648fc1f3'),
    ('optical_symbolic_manifest_v3.json', '012f658feddaad8b9750493bbca402dff32585f3571ac9a6398d07a515a84723'),
    ('data_physics_bridge_manifest_v4.json', '703e04f085d6ce2c37c6f57051c753b87d2b9ef7ebb6e3bf98fc050010d73d49'),
    ('center_oracle_manifest_v5.json', '5babf44bc1622fa1587d6549d11097c9f697848f1e5a61c217dca8ed3a0975c8'),
]
REPORTS = (
    'cofactor_expression_control.json', 'cofactor_expression_independent_audit.json',
    'cofactor_support_control.json', 'cofactor_support_independent_audit.json',
    'optical_cofactor_control.json', 'cofactor_source_independent_audit.json',
    'cofactor_cell_pipeline_control.json', 'cofactor_cell_pipeline_independent_audit.json',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    output = BASE / 'correlated_cofactor_manifest_v6.json'
    if output.exists():
        raise FileExistsError('Snapshot exists; use a new version')
    old = []
    for name, sha in SNAPSHOTS:
        assert digest(BASE/name) == sha, name
        old.append(json.loads((BASE/name).read_text(encoding='utf-8')))
    prior_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = old[1]['explicitly_recorded_earlier_note_revision'][prior_note]
    immutable, old_reports = set(), set()
    for previous in old:
        for name, sha in previous['files'].items():
            if name in LIVING:
                continue
            if name == prior_note:
                sha = revision['current_sha256']
            assert digest(ROOT/name) == sha, name
            immutable.add(name)
        for report in previous['reports']:
            assert digest(ROOT/report['path']) == report['sha256'], report['path']
            old_reports.add(report['path'])
    cover = old[-1]['frozen_five_degree_cover']
    assert digest(ROOT/cover['path']) == cover['sha256']
    sources = set(LIVING) | {relative(Path(__file__))}
    reports, loaded = [], {}
    for name in REPORTS:
        path = BASE/name
        report = json.loads(path.read_text(encoding='utf-8'))
        assert report['status'] == 'PASS', name
        count = report.get('check_count', report.get('checks'))
        if isinstance(count, list): count = len(count)
        assert type(count) is int and count > 0, name
        bindings = report['source_sha256']
        assert isinstance(bindings, dict) and bindings, name
        for source, sha in bindings.items():
            assert digest(ROOT/source) == sha, (name, source)
            sources.add(source)
        reports.append(dict(path=relative(path), sha256=digest(path), check_count=count,
                            verified_source_bindings=sorted(bindings)))
        loaded[name] = report
    shape = dict(full200_source_nodes=94750, full200_cofactor_nodes=95963,
                 full200_formal_rows=400, full200_formal_input_count=814)
    for key, value in shape.items():
        assert loaded['optical_cofactor_control.json'][key] == value, key
    assert loaded['cofactor_cell_pipeline_control.json']['whole_interval_surplus_lower'] == '1/4'
    assert loaded['cofactor_cell_pipeline_control.json']['prior_only_padding_excludes'] is False
    assert loaded['cofactor_expression_control.json']['independent_coefficient_LP_lower'] == '0'
    assert loaded['cofactor_expression_control.json']['sept17_positive_surplus_lower'] == '1/4'
    manifest = dict(date='2026-09-27', status='PASS', phase='correlated_cofactor_cell_exclusion',
        prior_snapshots=[dict(path=relative(BASE/name), sha256=sha, preserved=True)
                         for name, sha in SNAPSHOTS],
        previous_immutable_sources_unchanged=sorted(immutable),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        living_log_updates={p: dict(previous_sha256=old[-1]['files'][p],
                                    current_sha256=digest(ROOT/p)) for p in sorted(LIVING)},
        reports=reports, files={p: digest(ROOT/p) for p in sorted(sources)},
        frozen_five_degree_cover=dict(cover, unchanged=True),
        team_slots_used=4, specialist_subagents=3,
        full200_symbolic_program=shape,
        broad_full18_reconstruction='OPEN', general_seven_degree_inverse='OPEN',
        general_fifteen_degree_inverse='OPEN',
        optical_records_instantiated=0, optical_states_numerically_evaluated=0,
        optical_forward_calls=0, optical_graph_contractor_visits=0,
        optical_cofactor_enclosure_calls=0,
        new_results=[
            'Selected cofactor expressions compile from a shared arithmetic DAG with exact polynomial collection before interval enclosure; original source domains and opaque atoms remain.',
            'A separating rational affine dual compresses to at most five active rows without enumerating row subsets; identity augmentation retains every rank stratum.',
            'Optional optical-first rank padding can improve a selected regional gate while retaining native-prior fallback.',
            'One bounded generic pipeline composes midpoint proposal, support extraction and actual whole-cell scalar replay; proposal accuracy cannot itself authorize exclusion.',
            'On the existing September17 abstract family, the composed correlated gate has surplus lower1/4 while the independent-coefficient LP lower is0.',
            'The full200 actual source compiles with uninstantiated formal target/allowance inputs, preserving14 nonlinear plus4 affine unknowns.',
            'Actual symbolic five-optical-row programs cancel the direct beam-offset terms; augmented source-prior supports correctly retain their surviving terms.',
        ],
        prior_art_explicitly_credited=[
            'Rockafellar1969 elementary-vector theorems underlie the classical circuit completeness and conformal decomposition.',
            'REGULAR_COUPLED_EXCLUSION_2026_09_17 already proves the full identity-augmented cofactor family and the five-row abstract1/6 residual example.',
            'Frozen v4/v5 interval LP, clipped extension and dyadic arithmetic interfaces are reused unchanged.',
        ],
        limits=[
            'Actual optical work is symbolic source compilation and source review only; numerical optical entry points remain unexecuted.',
            'No numerical optical cell exclusion, interval width, runtime or compatible reconstructed system is demonstrated.',
            'The1/4 quantity is a signed cofactor surplus on an existing abstract example, not a new optical residual or angle bound.',
            'Optical-first padding is a proposal heuristic and has no universal regional dominance guarantee.',
            'Source polynomial atomization is exact but can weaken cancellations; interval dependence between distinct atoms remains.',
            'One selected circuit is not complete search; survival or resource exhaustion is unresolved, never physical feasibility.',
            'The fair14D coverage/subdivision driver, useful progress bounds and original-physical acceptance remain obligations.',
            'Extension agreement, native angular membership, physical branch validation and deterministic observation provenance are not supplied by an upper fit or a proposal.',
            'Earlier snapshots, reports, code and five-degree cover are preserved; living logs advance.',
        ])
    output.write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', reports=len(reports), source_bindings=len(sources),
                          old_reports_preserved=len(old_reports), old_files_preserved=len(immutable),
                          output=str(output))))


if __name__ == '__main__': main()
