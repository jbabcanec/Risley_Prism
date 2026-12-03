"""Exclusive v14 evidence snapshot; hashes only, never optical computation."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'seven_degree_spectral_minorant_manifest_v13.json'
PREVIOUS_SHA='5b686b4905f60b7b960bab7eba57cb93ae30a24c74bb2e7ec16c27ebd9b75436'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'seven_degree_affine_corners_v14_control.json',
    'affine_corner_minorant_independent_audit.json',
    'corner_profile_perspective_control.json',
    'corner_profile_perspective_independent_audit_v14.json',
    'partial_generator_catalog_v14.json',
    'partial_generator_catalog_independent_audit_v14.json',
    'seven_degree_tail_bounds_v14.json',
    'seven_degree_tail_bounds_independent_audit.json',
)


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    output=BASE/'seven_degree_corner_spectral_manifest_v14.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v13 changed')
    prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],
                'Frozen snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots)==13,'Expected thirteen prior snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],
            'Historical note revision changed')
    old_sources,old_reports,spellings={},{},set()
    for snapshot in snapshots:
        for spelling,expected in snapshot['files'].items():
            path=canonical(spelling)
            if path in LIVING:continue
            if path==revised:expected=revision['current_sha256']
            require(digest(ROOT/path)==expected,'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path]==expected,'Conflicting source hash: '+path)
            old_sources[path]=expected;spellings.add(spelling)
        for entry in snapshot['reports']:
            path=canonical(entry['path']);expected=entry['sha256']
            require(digest(ROOT/path)==expected,'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path]==expected,'Conflicting report hash: '+path)
            old_reports[path]=expected
    for key in ('frozen_five_degree_cover','frozen_v7_cover_driver'):
        entry=prior[key]
        require(digest(ROOT/entry['path'])==entry['sha256'],'Frozen cover/driver changed')
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()};reports=[];loaded={}
    for name in REPORTS:
        path=BASE/name;report=read(path)
        require(report['status']=='PASS','Nonpassing report: '+name)
        count=report.get('check_count',report.get('checks'))
        inventory=report.get('check_names',report.get('checks'))
        require(type(count) is int and count>0 and isinstance(inventory,list) and len(inventory)==count,
                'Invalid check inventory: '+name)
        sources=report.get('source_sha256',report.get('sources'))
        require(isinstance(sources,dict) and bool(sources),'Missing source bindings: '+name)
        for source,expected in sources.items():
            require(digest(ROOT/source)==expected,'Stale source: '+name+' / '+source)
            files.add(canonical(source))
        zero={k:v for k,v in report.items() if type(v) is int and
              (k.startswith('optical_') or k.startswith('actual_optical_') or k=='observations_instantiated')}
        require(bool(zero) and all(v==0 for v in zero.values()),'Optical execution counter failure: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)))
        loaded[name]=report
    require(loaded['seven_degree_affine_corners_v14_control.json']['full200']==
        dict(residual_source_nodes=93386,corner_nodes=121378,physical_inputs=18,formal_targets=400,actual_rows=400,corners=16),
        'Corner source shape changed')
    tail=loaded['seven_degree_tail_bounds_v14.json']
    require(tail['degree4_sup_and_RMS_floor']=='19711/1679616000'
        and tail['degree4_functional_samples']==200 and tail['degree4_frequency_hz']=='2'
        and tail['same_physical_generators_approximation_scope'] is True
        and tail['free_node_finite_exponential_models_ruled_out'] is False
        and tail['degree6_one_e_minus_five_accuracy_ruled_out'] is False,'Tail-obstruction scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    snapshot=dict(date='2026-09-27',status='PASS',
        phase='exact_affine_corners_partial_spectral_catalogs_and_finite_record_tail_obstruction',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(spellings),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        retained_five_degree_contraction=prior['retained_five_degree_contraction'],
        retained_seven_degree_conditional_inner_inverse=prior['retained_seven_degree_conditional_inner_inverse'],
        retained_nominal_seven_degree_triangular_algorithm=prior['retained_nominal_seven_degree_triangular_algorithm'],
        retained_full13_outer_forward_transport=prior['retained_full13_outer_forward_transport'],
        retained_conditional_full18_localization=prior['retained_conditional_full18_localization'],
        retained_v13_generator_gap=prior['generator_gap'],retained_v13_complex_strip=prior['complex_strip'],
        retained_v13_harmonic_structure=prior['harmonic_structure'],primary_research=prior['primary_research'],
        exact_affine_corners=dict(proved=True,common_slopes_required=True,original_factorization_preserved=True,
            corners=16,all18_parameters_retained=True,full200_symbolic_nodes=121378,
            numerical_optical_minorant_executed=False,actual_optical_exclusion_proved=False),
        common_slope_selection=dict(exact_linear_fractional_formulation=True,lp_variables=55,lp_inequalities=218,
            exact_proposal_reconstruction=True,exact_optimizer_optimality_proved=False,
            optical_enclosure_and_anchor_premises_verified=False),
        partial_generator_catalog=dict(complete_line_detection_required=False,certified_missing_generator_cap_required=True,
            residual_frame_and_selective_functional_lemmas=True,all_label_separation_still_required_for_pruning=True,
            zero_weak_alias_and_failed_premise_branches_retained=True,actual_optical_catalog_certified=False),
        generator_conditioned_energy=dict(proved=True,torus_L2_only=True,finite_record_upper_error_proved=False),
        finite_record_approximation_obstruction=dict(proved=True,same_physical_generators_only=True,
            degree4_finite200_sup_and_RMS_floor='19711/1679616000',degree4_uniform_1e_minus5_error_impossible=True,
            degree6_reported_sup_floor='1/190000',degree6_reported_full200_RMS_floor='1/200000',
            degree6_uniform_1e_minus5_error_ruled_out=False,free_node_models_ruled_out=False,inverse_ambiguity_proved=False),
        optical_numerical_evaluations=0,observations_instantiated=0,
        full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False)
    with output.open('x',encoding='utf-8') as handle:
        json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),
        preserved_source_spellings=len(spellings),snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
