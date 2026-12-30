"""Freeze profiled coverage/source binding and original-physics acceptance."""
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
    ('correlated_cofactor_manifest_v6.json', 'c95d3724eacaf6e59e9bc703fb47f2fbf28cf57f80a29d0884219a4efa10b2d5'),
]
REPORTS = (
    'profiled_cover_control.json', 'profiled_cover_independent_audit.json',
    'profiled_cover_source_control.json',
    'physical_acceptance_control.json', 'physical_acceptance_independent_audit.json',
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def main():
    output = BASE / 'profiled_cover_acceptance_manifest_v7.json'
    if output.exists():
        raise FileExistsError('Snapshot exists; use a new version')
    previous = []
    for name, sha in SNAPSHOTS:
        assert digest(BASE/name) == sha, name
        previous.append(json.loads((BASE/name).read_text(encoding='utf-8')))
    prior_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = previous[1]['explicitly_recorded_earlier_note_revision'][prior_note]
    immutable, old_reports = set(), set()
    for snapshot in previous:
        for name, sha in snapshot['files'].items():
            if name in LIVING:
                continue
            if name == prior_note:
                sha = revision['current_sha256']
            assert digest(ROOT/name) == sha, name
            immutable.add(name)
        for report in snapshot['reports']:
            assert digest(ROOT/report['path']) == report['sha256'], report['path']
            old_reports.add(report['path'])
    cover = previous[-1]['frozen_five_degree_cover']
    assert digest(ROOT/cover['path']) == cover['sha256']
    sources = set(LIVING) | {relative(Path(__file__))}
    reports, loaded = [], {}
    for name in REPORTS:
        path = BASE/name
        report = json.loads(path.read_text(encoding='utf-8'))
        if name == 'profiled_cover_control.json':
            assert report['passed'] is True, name
        else:
            assert report['status'] == 'PASS', name
        count = report.get('check_count', report.get('checks'))
        if isinstance(count, list):
            count = len(count)
        assert type(count) is int and count > 0, name
        bindings = report['source_hashes'] if name == 'profiled_cover_control.json' else report['source_sha256']
        assert isinstance(bindings, dict) and bindings, name
        for source, sha in bindings.items():
            assert digest(ROOT/source) == sha, (name, source)
            sources.add(source)
        for field in ('optical_records_instantiated', 'optical_expression_evaluations',
                      'optical_cover_starts', 'optical_cover_advances',
                      'optical_forward_calls', 'optical_contractor_visits',
                      'optical_dag_evaluations', 'optical_records', 'optical_states',
                      'optical_evaluations', 'optical_contractions'):
            if field in report:
                assert report[field] == 0, (name, field)
        reports.append(dict(path=relative(path), sha256=digest(path), check_count=count,
                            verified_source_bindings=sorted(bindings)))
        loaded[name] = report
    source = loaded['profiled_cover_source_control.json']
    assert source['full200_source_nodes'] == 94750
    assert source['full200_profile_rows'] == 400
    assert source['nonlinear_inputs'] == 14 and source['affine_unknowns'] == 4
    acceptance = loaded['physical_acceptance_control.json']
    assert acceptance['full200_symbolic_node_count'] == 149599
    assert acceptance['full200_formal_input_count'] == 818
    assert acceptance['numerical_acceptance_path_executed'] is False
    assert acceptance['physical_fit_demonstrated'] is False
    manifest = dict(date='2026-09-27', status='PASS', phase='profiled_cover_and_original_physics_acceptance',
        prior_snapshots=[dict(path=relative(BASE/name), sha256=sha, preserved=True)
                         for name, sha in SNAPSHOTS],
        previous_immutable_sources_unchanged=sorted(immutable),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        living_log_updates={p: dict(previous_sha256=previous[-1]['files'][p],
                                    current_sha256=digest(ROOT/p)) for p in sorted(LIVING)},
        reports=reports, files={p: digest(ROOT/p) for p in sorted(sources)},
        frozen_five_degree_cover=dict(cover, unchanged=True),
        team_slots_used=4, specialist_subagents=3,
        broad_full18_reconstruction='OPEN', general_seven_degree_inverse='OPEN',
        general_fifteen_degree_inverse='OPEN', useful_global_runtime='OPEN',
        optical_records_instantiated=0, optical_states_numerically_evaluated=0,
        optical_forward_calls=0, optical_graph_contractor_visits=0,
        optical_cover_starts=0, optical_cover_advances=0,
        optical_physical_acceptance_calls=0,
        new_results=[
            'A generic FIFO cover replays every closed split, strict exclusion and unresolved leaf against the caller-owned source, data, priors and settings.',
            'Arithmetic resource refusals retry the same cell; each rational interval LP remains frozen while all required work caps grow.',
            'Refinement uses the actual verified LP gap and coefficient diameter; singleton precision and zero initial work caps can progress.',
            'A source-only optical adapter retains all14 nonlinear coordinates and the full4 affine priors, with exact row/data/cap binding for subsequent numerical use.',
            'A separate source compiler reconstructs unclipped original optical physics and retains native priors, original guards and added source constraints.',
            'Closed-source witnesses and strictly transmitted physical witnesses have distinct gates; positive clipped roots never authorize original-physics acceptance.',
        ],
        prior_art_explicitly_credited=[
            'September17 already proves the conditional fair14D positive-gap covering argument.',
            'Earlier specialized exact cover controls already verify closed partitions and source-bound resumption.',
            'Frozen v4-v6 affine LP, validated arithmetic, extension compiler and cofactor gates are reused unchanged.',
            'Existing exact_prior supplies the algebraic native-angle membership comparisons.',
        ],
        limits=[
            'All actual optical construction and review is symbolic; numerical optical entry points remain unexecuted.',
            'No physical witness, observed-data exclusion, useful optical width/runtime or wider inverse angle guarantee is demonstrated.',
            'Conditional completion needs a positive gap of the chosen extension profile; physical infeasibility alone does not imply that gap.',
            'Undefined domains, feasible points, exact boundary equality, permanent faults and finite resources can remain unresolved.',
            'Work quanta and replayed LP witnesses do not certify historical runtime, memory or diagnostic pivot counts.',
            'The physical checker accepts rational transformed candidates and auxiliary witnesses only; added equalities require exact-zero enclosures.',
            'Accepted exact inverse-tangent native parameters would not certify a rounded exported parameter vector or unique recovery.',
            'Observation/storage provenance, global uniqueness, useful full18 confinement and integration into a complete recovery procedure remain obligations.',
            'Earlier snapshots, reports, source files and the five-degree cover are preserved; living logs advance.',
        ])
    output.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(status='PASS', reports=len(reports), source_bindings=len(sources),
        old_reports_preserved=len(old_reports), old_files_preserved=len(immutable),
        output=str(output))))


if __name__ == '__main__':
    main()
