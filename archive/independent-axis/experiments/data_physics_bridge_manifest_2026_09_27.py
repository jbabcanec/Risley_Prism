"""New immutable snapshot for output-required margins and affine profiling."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    snapshots=[('parallel_attack_manifest.json','ef64800e9c4d92838de63f1f0fc79bd51d89482b884e9b73d7817fde1dc657c5'),
        ('joint_shared_cell_manifest_v2.json','ec6afaa0d28eef40c304d86ce1b294e607c20a552718351f22367be3648fc1f3'),
        ('optical_symbolic_manifest_v3.json','012f658feddaad8b9750493bbca402dff32585f3571ac9a6398d07a515a84723')]
    old=[json.loads((BASE/name).read_text(encoding='utf-8')) for name,sha in snapshots]
    for name,sha in snapshots:assert digest(BASE/name)==sha,name
    prior_note='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision=old[1]['explicitly_recorded_earlier_note_revision'][prior_note]
    immutable=set();old_reports=set()
    for previous in old:
        for name,sha in previous['files'].items():
            if name in LIVING:continue
            if name==prior_note:sha=revision['current_sha256']
            assert digest(ROOT/name)==sha,name
            immutable.add(name)
        for report in previous['reports']:
            assert digest(ROOT/report['path'])==report['sha256'],report['path']
            old_reports.add(report['path'])
    cover=old[-1]['frozen_five_degree_cover']
    assert digest(ROOT/cover['path'])==cover['sha256']
    names=[
        'universal_attack_2026_09_27/output_transmission_margins_control.json',
        'constructive_turbo_2026_09_27/output_transmission_margins_independent_audit.json',
        'constructive_turbo_2026_09_27/profiled_physical_fiber_progress.json',
        'constructive_turbo_2026_09_27/profiled_data_margin_progress.json',
        'universal_attack_2026_09_27/profiled_data_margin_independent_review.json',
        'constructive_turbo_2026_09_27/critical_holder_sharpness.json',
        'universal_attack_2026_09_27/affine_fiber_profile_control.json',
        'universal_attack_2026_09_27/affine_fiber_profile_independent_audit.json',
        'universal_attack_2026_09_27/output_transmission_refinement_control.json',
        'constructive_turbo_2026_09_27/output_margin_refinement_independent_audit.json',
        'universal_attack_2026_09_27/output_transmission_refinement_source_audit.json',
    ]
    extra_reports=['universal_attack_2026_09_27/coefficient_policy_independent_audit.json']
    names.extend(extra_reports)
    reports=[];sources=set(LIVING)
    sources.add(str(Path(__file__).relative_to(ROOT)).replace('\\','/'))
    for suffix in names:
        name='experiments/results/'+suffix
        report=json.loads((ROOT/name).read_text(encoding='utf-8'))
        assert report['status']=='PASS',name
        bindings=report['source_sha256'];assert isinstance(bindings,dict) and bindings,name
        for path,sha in bindings.items():
            assert digest(ROOT/path)==sha,(name,path)
            sources.add(path)
        reports.append(dict(path=name,sha256=digest(ROOT/name),verified_source_bindings=sorted(bindings)))
    research_dir='experiments/results/universal_attack_2026_09_27/research_affine_fiber/'
    research_manifest=research_dir+'primary_sources_manifest.json'
    research=json.loads((ROOT/research_manifest).read_text(encoding='utf-8'))
    sources.update((research_manifest,'paper/AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md'))
    for item in research['sources']:
        path=research_dir+item['file']
        assert digest(ROOT/path)==item['sha256'],path
        sources.add(path)
    manifest=dict(date='2026-09-27',phase='output_to_transmission_and_profiled_physics_bridge',
        prior_snapshots=[dict(path=str((BASE/name).relative_to(ROOT)).replace('\\','/'),sha256=sha,preserved=True)
                         for name,sha in snapshots],
        previous_immutable_sources_unchanged=sorted(immutable),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        living_log_updates={p:dict(previous_sha256=old[-1]['files'][p],current_sha256=digest(ROOT/p)) for p in sorted(LIVING)},
        reports=reports,files={p:digest(ROOT/p) for p in sorted(sources)},
        frozen_five_degree_cover=dict(cover,unchanged=True),team_slots_used=4,specialist_subagents=3,
        primary_research_sources=research['sources'],
        full18_reconstruction='OPEN',general_fifteen_degree_inverse='OPEN',
        optical_records_instantiated=0,optical_states_numerically_evaluated=0,
        optical_forward_calls=0,optical_graph_contractor_visits=0,
        new_results=[
            'Refined source-bound actual-output inequalities extend the second-root amplitude threshold to165063/3125 and improve the earlier September17 bounds at absolute output cap50.',
            'All four affine physical coordinates remain free in a certified interval minimax oracle with finite exact Bland fallback.',
            'Updated constants and explicit clipped-center extensions connect the already-established14D profile framework to the new LP backend.',
            'An exact strictly transmitted sub15-degree family strengthens the earlier quarter-power sharpness construction, with noncancellation for every native geometry/source.',
            'Primary research motivates a proved finite adaptive upper policy; an exact16-box abstract family improves upper5/3 to1 without changing lower5/9.',
        ],
        prior_art_explicitly_credited=[
            'September17 already proves positive later-root margins at absolute model-output cap50 and terminal threshold150.',
            'September17 already proves full4 affine profiling,14D search, zero-gain handling and bounded-scan linear versus global quarter-power regularity.',
            'September17 already proves forward quarter-power sharpness with first wedge tangent0.3; the new family places all wedges below15degrees.',
            'Previous56.4/1131.2 improvement factors compare with stale graph-builder bounds, not the best earlier analytic bounds.',
        ],
        limits=[
            'No observation or attained optical record is instantiated in the executed controls.',
            'Data-required root margins are optional acceleration; larger-output records and critical branches remain.',
            'Physical coefficient enclosures and unphysical extension-center coefficient enclosures are distinct obligations.',
            'An extension residual or affine-formula fit is not a physical reconstruction without original membership/branch validation.',
            'No universal separation, practical runtime, generating-parameter accuracy or full18 recovery is established.',
            'Coefficient policies are not one common hardware witness; no policy wrapper is implemented and exact rectangular exclusion lower bounds do not improve.',
            'A worst-profile lower bound on an outer coefficient box need not hold on its smaller physically realizable coefficient image.',
            'Old snapshots, reports and proof modules are preserved; living logs advance.',
        ])
    output=BASE/'data_physics_bridge_manifest_v4.json'
    if output.exists():raise FileExistsError('Snapshot exists; use a new version')
    output.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',reports=len(reports),source_bindings=len(sources),
        old_reports_preserved=len(old_reports),old_files_preserved=len(immutable),output=str(output))))


if __name__=='__main__':main()
