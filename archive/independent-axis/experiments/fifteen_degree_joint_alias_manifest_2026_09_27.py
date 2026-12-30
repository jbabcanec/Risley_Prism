"""Exclusive v15 evidence snapshot: file hashes only, no optical execution."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'seven_degree_corner_spectral_manifest_v14.json'
PREVIOUS_SHA='f6d530c2a88955c388a52011698322270bae11a04b2047b075a721b4fededb54'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'joint_corner_weights_v15_control.json',
    'joint_corner_weights_independent_audit_v15.json',
    'seven_degree_joint_rows_v15_control.json',
    'joint_row_source_independent_audit_v15.json',
    'alias_energy_quotient_v15.json',
    'alias_energy_quotient_independent_audit_v15.json',
    'fifteen_degree_response_v15.json',
    'fifteen_degree_response_independent_audit_v15.json',
)


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    output=BASE/'fifteen_degree_joint_alias_manifest_v15.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v14 changed')
    prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],
                'Frozen snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots)==14,'Expected fourteen prior snapshots')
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
    require(loaded['seven_degree_joint_rows_v15_control.json']['full200']==
        dict(carrier_nodes=93384,row_nodes=93384,multirow_corner_nodes=108589,
             physical_inputs=18,formal_targets=400,actual_rows=400,row_corners=6400),'Source shape changed')
    require(loaded['joint_corner_weights_v15_control.json']['lp_inequalities']==219
        and loaded['joint_corner_weights_independent_audit_v15.json']['nonzero_slope_tau_zero_face_checked'] is True,
        'Joint selector or zero-face scope changed')
    alias=loaded['alias_energy_quotient_v15.json'];angle=loaded['fifteen_degree_response_v15.json']
    require(alias['full_label_separation_required'] is False and alias['mixed_sign_cancellation_retained'] is True
        and alias['useful_optical_record_remainder_proved'] is False,'Alias scope changed')
    require(angle['native_wedge_cap_degrees']==15 and angle['all_three_common_root_square_margin']=='1/2'
        and angle['supplied_outer_coordinate_count']==13
        and angle['common_response_ratio_floor']=='1/625' and angle['source_gain_floor']=='1/5'
        and angle['all_transmitted_fifteen_degree_inverse_proved'] is False
        and angle['full18_identifiability_or_recovery_proved'] is False,'Fifteen-degree scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',
        phase='fifteen_degree_margin_inverse_joint_residual_selection_and_alias_energy',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(spellings),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],
        retained_v14_finite_record_approximation_obstruction=prior['finite_record_approximation_obstruction'],
        retained_v14_generator_conditioned_energy=prior['generator_conditioned_energy'],
        retained_v14_exact_affine_corners=prior['exact_affine_corners'],
        retained_v14_partial_generator_catalog=prior['partial_generator_catalog'],
        joint_row_and_slope_selection=dict(proved_conditional_algebra=True,lp_variables='55+2m',lp_inequalities=219,
            exact_rational_payload_replay=True,zero_scale_nonzero_slopes_handled=True,
            exact_optimizer_optimality_proved=False,optical_jet_provenance_verified=False),
        original_source_joint_gate=dict(symbolic_binding=True,full200_nodes=108589,physical_inputs=18,
            formal_targets=400,individual_row_corners=6400,grouped_and_collected_variants=True,
            all16_same_slope_corners_required=True,numerical_optical_gate_executed=False,actual_optical_exclusion_proved=False),
        alias_energy_quotient=dict(exact_relaxed_projection=True,full_label_separation_required=False,
            finite_grid_samples=200,mixed_sign_cancellation_and_unknown_DC_retained=True,
            same_sign_native_phase_bound=True,useful_optical_record_remainder_proved=False,
            optical_frequency_cell_binding_verified=False,optical_frequency_recovery_proved=False),
        fifteen_degree_conditional_inner_inverse=dict(proved=True,wedge_cap_degrees=15,
            common_root_square_margin='1/2',supplied_outer_coordinates=13,finite_rotor_sign_coverage_required=True,
            normalized_wedge_response_floor='1/625',source_gain_floor='1/5',
            ordered_witness_row_path=True,whole_domain_convexity_assumed=False,
            all_transmitted_fifteen_degree_inverse_proved=False,algorithm_executed=False),
        fifteen_degree_last_wedge_band=dict(proved=True,band_ratio='6965/5662',
            all_other_parameters_fixed=True,strict_transmission_only=True,nonzero_row_rotor_required=True,
            uniqueness_and_conditional_diameter=True,root_existence_proved=False),
        optical_numerical_evaluations=0,observations_instantiated=0,
        full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,
        **retained)
    require(snapshot['report_checks']==473,'Unexpected v15 evidence inventory')
    with output.open('x',encoding='utf-8') as handle:
        json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),
        preserved_source_spellings=len(spellings),snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
