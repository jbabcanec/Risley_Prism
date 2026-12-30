"""Freeze this optical-symbolic follow-through in a new immutable snapshot."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old_specs=[('parallel_attack_manifest.json','ef64800e9c4d92838de63f1f0fc79bd51d89482b884e9b73d7817fde1dc657c5'),
               ('joint_shared_cell_manifest_v2.json','ec6afaa0d28eef40c304d86ce1b294e607c20a552718351f22367be3648fc1f3')]
    old=[json.loads((BASE/name).read_text(encoding='utf-8')) for name,sha in old_specs]
    for name,sha in old_specs:assert digest(BASE/name)==sha,name
    prior_note='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    documented=old[1]['explicitly_recorded_earlier_note_revision'][prior_note]
    immutable=set();old_reports=set()
    for snapshot in old:
        for name,sha in snapshot['files'].items():
            if name in LIVING:continue
            if name==prior_note:sha=documented['current_sha256']
            assert digest(ROOT/name)==sha,name
            immutable.add(name)
        for report in snapshot['reports']:
            assert digest(ROOT/report['path'])==report['sha256'],report['path']
            old_reports.add(report['path'])
    cover=old[1]['frozen_five_degree_cover']
    assert digest(ROOT/cover['path'])==cover['sha256']
    names=[
        'universal_attack_2026_09_27/optical_cone_envelopes_control.json',
        'universal_attack_2026_09_27/optical_relaxation_control.json',
        'universal_attack_2026_09_27/output_geometry_bridge_control.json',
        'constructive_turbo_2026_09_27/output_geometry_bridge_independent_audit.json',
        'constructive_turbo_2026_09_27/optical_shared_cut_2026_09_27.json',
        'constructive_turbo_2026_09_27/optical_shared_cut_independent_audit.json',
        'constructive_turbo_2026_09_27/optical_shared_energy_graph_2026_09_27.json',
        'constructive_turbo_2026_09_27/optical_shared_energy_independent_audit.json',
        'constructive_turbo_2026_09_27/optical_margin_sharpening.json',
        'constructive_turbo_2026_09_27/optical_margin_sharpening_independent_audit.json',
    ]
    # The independent follow-through reports are added explicitly before this
    # script is executed. No unrecognized directory-wide report sweep occurs.
    extra_reports=[
        'constructive_turbo_2026_09_27/optical_cone_independent_review.json',
        'constructive_turbo_2026_09_27/optical_relaxation_independent_audit.json',
        'constructive_turbo_2026_09_27/composed_optical_modulus_algebra.json',
        'constructive_turbo_2026_09_27/composed_optical_modulus_independent_review.json',
    ]
    names.extend(extra_reports)
    reports=[];sources=set(LIVING)
    sources.add(str(Path(__file__).relative_to(ROOT)).replace('\\','/'))
    for suffix in names:
        name='experiments/results/'+suffix
        report=json.loads((ROOT/name).read_text(encoding='utf-8'))
        assert report['status']=='PASS',name
        bindings=report['source_sha256']
        assert isinstance(bindings,dict) and bindings,name
        for path,sha in bindings.items():
            assert digest(ROOT/path)==sha,(name,path)
            sources.add(path)
        reports.append(dict(path=name,sha256=digest(ROOT/name),verified_source_bindings=sorted(bindings)))
    payload=dict(date='2026-09-27',phase='source_checked_optical_constraints',
        prior_snapshots=[dict(path=str((BASE/name).relative_to(ROOT)).replace('\\','/'),sha256=sha,preserved=True)
                         for name,sha in old_specs],
        previous_immutable_sources_unchanged=sorted(immutable),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=documented,
        living_log_updates={p:dict(previous_sha256=old[1]['files'][p],current_sha256=digest(ROOT/p)) for p in sorted(LIVING)},
        reports=reports,files={p:digest(ROOT/p) for p in sorted(sources)},
        frozen_five_degree_cover=dict(cover,unchanged=True),team_slots_used=4,specialist_subagents=3,
        full18_reconstruction='OPEN',general_seven_or_fifteen_degree_inverse='OPEN',
        optical_records_instantiated=0,optical_states_evaluated=0,optical_forward_calls=0,optical_contractor_visits=0,
        scope='Whole-domain symbolic optical proofs, source-checked graph compilation, and abstract algebraic controls',
        limits=[
            'Sharper value bounds and necessary inequalities are not inverse recovery guarantees.',
            'All18 native priors and zero/critical/degenerate branches remain.',
            'Native18/25 angular theorem is separate from the larger rational angular outer graph.',
            'Full200 symbolic compilation uses bounded cut selection, not a full graph contractor run.',
            'Old snapshots, proof code and reports are preserved; living logs advance.',
        ])
    out=BASE/'optical_symbolic_manifest_v3.json'
    if out.exists():raise FileExistsError('Snapshot already exists; create a new version instead')
    out.write_text(json.dumps(payload,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',reports=len(reports),source_bindings=len(sources),
        old_reports_preserved=len(old_reports),old_files_preserved=len(immutable),output=str(out))))


if __name__=='__main__':main()
