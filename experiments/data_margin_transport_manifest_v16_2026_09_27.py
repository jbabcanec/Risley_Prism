"""Exclusive v16 evidence snapshot: hashes and saved metadata, no optics."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'fifteen_degree_joint_alias_manifest_v15.json'
PREVIOUS_SHA='2561e0dd6ccf6b8f42edc6bb84a13f0ac0cd39482905741276e10d2f239d9588'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'monotone_sample_transport_v16.json',
    'monotone_transport_independent_audit_v16.json',
    'support_flow_source_v16_control.json',
    'support_flow_source_independent_audit_v16.json',
    'terminal_output_band_v16.json',
    'terminal_output_band_independent_audit_v16.json',
    'output_forced_fifteen_margin_v16.json',
    'output_forced_margin_independent_audit_v16.json',
)


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    output=BASE/'data_margin_transport_manifest_v16.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v15 changed')
    prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],
                'Frozen snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots)==15,'Expected fifteen prior snapshots')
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
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()}
    reports=[];loaded={};source_edges=0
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
            files.add(canonical(source));source_edges+=1
        zero={k:v for k,v in report.items() if type(v) is int and
              (k.startswith('optical_') or k.startswith('actual_optical_') or
               k.startswith('actual_rotor_') or k=='observations_instantiated')}
        require(bool(zero) and all(v==0 for v in zero.values()),'Execution counter failure: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)))
        loaded[name]=report
    flow=loaded['monotone_sample_transport_v16.json']
    require(flow['shared_RMS_flow_excludes'] and flow['independently_inflated_pair_tests_survive']
            and flow['optical_source_binding_verified'] is False and flow['full18_recovery_proved'] is False,
            'Generic relaxation scope changed')
    require(loaded['support_flow_source_v16_control.json']['full200']==dict(
            physical_inputs=18,samples=200,flows=199,feature_nodes=7239,cost_nodes=14234,
            authenticated_optical_nodes=90983),'Source shape changed')
    terminal=loaded['terminal_output_band_v16.json']
    require(terminal['contact_ratio_strict_upper']=='3/11' and terminal['old_unspecialized_output_band']=='27/19'
            and terminal['native18_output_band']=='3/2' and terminal['terminal15_output_band']=='1019/597'
            and terminal['center_root_required'] is False and terminal['actual_terminal_rotor_elimination_new'] is False
            and terminal['full15_outer_confinement_proved'] is False,'Terminal scope changed')
    audit=loaded['terminal_output_band_independent_audit_v16.json']
    require(audit['diameter_is_per_fixed_upstream_fiber'] is True and audit['whole_upstream_union_diameter_proved'] is False,
            'Terminal diameter scope changed')
    angle=loaded['output_forced_fifteen_margin_v16.json']
    require(angle['physical_wedge_cap_degrees']==15 and angle['forced_normalized_exit_root_square_margin']=='1/2'
            and angle['output_band']=='10757/3712' and angle['distance_dependent_output_band']=='d/14-17501/25984'
            and angle['failed_half_margin_necessary_distance_branch']=='d<14*r+17501/1856'
            and angle['unknown_distance_is_not_recovered'] is True
            and angle['selected_rows_need_separate_sign_coverage'] is True
            and angle['conditional_inner_inverse_requires_same13_outer_coordinates'] is True
            and angle['all_transmitted_fifteen_degree_inverse_proved'] is False
            and angle['blind_full18_recovery_proved'] is False,'Output-margin scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',
        phase='data_forced_fifteen_degree_margins_terminal_bands_and_shared_sample_transport',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(spellings),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=source_edges,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],
        additional_research=dict(McShane1934_DOI='10.1090/S0002-9904-1934-05978-0',
            access='Crossref metadata inspected; full publisher/Euclid text inaccessible',
            asymmetric_extension_proved_directly=True),
        retained_v15_joint_row_selection=prior['joint_row_and_slope_selection'],
        retained_v15_original_source_joint_gate=prior['original_source_joint_gate'],
        retained_v15_alias_energy_quotient=prior['alias_energy_quotient'],
        retained_v15_fifteen_degree_inner_inverse=prior['fifteen_degree_conditional_inner_inverse'],
        terminal_novelty_correction=dict(old_September17_band='27/19',
            v15_valid_but_weaker_band='6965/5662',frozen_v15_preserved=True,
            v15_all_three_conditional_inner_inverse_unaffected=True),
        finite_sample_relaxation=dict(wedge_cap_degrees=7,exact_asymmetric_Lipschitz_extension=True,
            directed_sparse_potential_closure=True,negative_cycles_retained=True,
            shared_axis_RMS_flow_gate=True,original_sample_count_required=True,
            optical_realizability_of_relaxed_response=False,actual_optical_exclusion_proved=False),
        original_source_flow_gate=dict(symbolic_binding=True,physical_inputs=18,samples=200,
            feature_nodes=7239,cost_nodes=14234,authenticated_optical_nodes=90983,
            exact_shared_rotor_features=True,original_and_collected_costs=True,
            optical_or_rotor_numerical_gate_executed=False,actual_optical_exclusion_proved=False),
        terminal_output_band=dict(native18_band='3/2',terminal15_band='1019/597',
            contact_ratio_bound='3/11',independent_Bernstein_and_Sturm_proofs=True,
            center_free_rectangle_recurrence_gate=True,all_other15_coordinates_retained=True,
            diameter_is_per_fixed_upstream_fiber=True,whole_upstream_union_diameter_proved=False,
            full200_symbolic_constraints=396,new_dimension_reduction_claimed=False),
        data_forced_fifteen_degree_margin=dict(wedge_cap_degrees=15,
            output_band='d/14-17501/25984',minimum_native_distance_band='10757/3712',
            failed_half_margin_distance_branch='d<14*r+17501/1856',
            unknown_distance_retained=True,normalized_exit_root_square_margin='1/2',
            original_uncentered_coordinates_required=True,validated_data_allowance_required=True,
            selected_row_sign_coverage_separate=True,same13_outer_required_for_inner_inverse=True,
            arbitrary_transmitted_fifteen_degree_inverse_proved=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,
        **retained)
    require(snapshot['report_checks']==456,'Unexpected v16 evidence inventory')
    with output.open('x',encoding='utf-8') as handle:
        json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=source_edges,preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
