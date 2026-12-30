"""Exclusive v21 snapshot; checks immutable history before accepting evidence."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'coupled_row_profile_manifest_v20.json'
PREVIOUS_SHA='8d76a921ab3522b45a9432b0937b5e8d0d65fd4b9310bea2b87450118e2c49a1'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
COUNTERS={'optical_numerical_evaluations','physical_rotor_numerical_evaluations','observations_instantiated',
    'optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
    'optical_forward_calls','optical_observations_instantiated','physical_rotor_evaluations',
    'rotor_expression_evaluations','actual_optical_evaluations','actual_rotor_evaluations',
    'optical_rotor_evaluations','optical_contractor_calls'}
REPORTS=('quarter_margin_transport_v21.json','quarter_margin_transport_independent_audit_v21.json',
    'output_conditioned_response_v21.json','output_conditioned_response_independent_audit_v21.json',
    'output_conditioned_row_transport_v21.json','output_conditioned_row_transport_independent_audit_v21.json')
RESEARCH=('tmp/path_comparison_research_v21_2026_09_27/source_index.json',
    'tmp/risley_inverse_research_v21_2026_09_27/source_index.json')


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(value,message):
    if not value:raise ValueError(message)


def main():
    output=BASE/'output_conditioned_transport_manifest_v21.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v20 changed');prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],'Prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior);require(len(snapshots)==20,'Expected twenty prior snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md';revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],'Historical revision changed')
    old_sources,old_reports,spellings={},{},set()
    for snapshot in snapshots:
        for spelling,expected in snapshot['files'].items():
            path=canonical(spelling)
            if path in LIVING:continue
            if path==revised:expected=revision['current_sha256']
            require(digest(ROOT/path)==expected,'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path]==expected,'Conflicting source binding: '+path)
            old_sources[path]=expected;spellings.add(spelling)
        for entry in snapshot['reports']:
            path=canonical(entry['path']);expected=entry['sha256']
            require(digest(ROOT/path)==expected,'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path]==expected,'Conflicting report binding: '+path)
            old_reports[path]=expected
    for key in ('frozen_five_degree_cover','frozen_v7_cover_driver'):
        item=prior[key];require(digest(ROOT/item['path'])==item['sha256'],'Frozen cover/driver changed')
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()};reports=[];loaded={};expectations=[];edges=0;nested=0
    for name in REPORTS:
        path=BASE/name;report=read(path);require(report['status']=='PASS','Nonpassing report: '+name)
        count=report.get('check_count',report.get('checks'));inventory=report.get('check_names',report.get('checks'))
        require(type(count) is int and count>0 and isinstance(inventory,list) and len(inventory)==count,'Bad inventory: '+name)
        require(all(type(item) is str and item.strip() for item in inventory) and len(set(inventory))==count,'Bad check names: '+name)
        sources=report.get('source_sha256',report.get('sources'));require(isinstance(sources,dict) and bool(sources),'Missing bindings: '+name)
        for source,expected in sources.items():
            require(digest(ROOT/source)==expected,'Stale source: '+name+' / '+source)
            files.add(canonical(source));expectations.append((name,canonical(source),expected));edges+=1
            if canonical(source).startswith('experiments/results/') and source.endswith('.json'):nested+=1
        zero={key:report[key] for key in COUNTERS if key in report}
        require(bool(zero) and all(type(value) is int and value==0 for value in zero.values()),'Execution counter type/value failure: '+name)
        require(report.get('actual_optical_exclusion_proved') is False and report.get('full18_recovery_proved') is False,'Scope failure: '+name)
        require('physical_existence_proved' not in report or report['physical_existence_proved'] is False,'Physical existence scope: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)));loaded[name]=report
    require(tuple(report['check_count'] for report in reports)==(51,60,79,41,57,46),'Final control inventory changed')
    quarter=loaded[REPORTS[0]];qa=loaded[REPORTS[1]];response=loaded[REPORTS[2]];ra=loaded[REPORTS[3]];rows=loaded[REPORTS[4]]
    require(loaded[REPORTS[5]]['source_binding_verified'] is False,'Endpoint audit must retain unproved optical source provenance')
    require(quarter['tube_weights']==['15/4','25/12','19/10'] and quarter['tube_radius']=='5/32'
        and quarter['absolute_response_upper']==['93','50','24'] and quarter['numerical_source_wrapper_executed'] is False,'Quarter theorem scope')
    require(qa['quarter_margin_tube_weights']==quarter['tube_weights'] and qa['quarter_margin_tube_radius']==quarter['tube_radius']
        and qa['unflattened_response_upper']==quarter['absolute_response_upper'] and qa['actual_source_numeric_API_executed'] is False,'Quarter audit scope')
    require(response['A']==['16','21/2','13/2'] and response['B']==['70','75/2','13']
        and response['source_position_eliminated'] is True and response['connecting_quarter_path_required'] is True,'Output response scope')
    require(ra['A']==response['A'] and ra['B']==response['B'] and ra['free_tangent_differentiation_verified'] is True
        and ra['source_position_elimination_verified'] is True and ra['mathematical_theorem_changed'] is False,'Independent response scope')
    require(rows['endpoint_ratio_one_caps']==['86','48','39/2']
        and rows['endpoint_ratio_one_fourteenth_caps']==['498/7','153/4','377/28']
        and rows['original_separate_axis_RMS_charged_once'] is True
        and rows['hidden_interior_generic_fit_retained'] is True
        and rows['derivative_source_binding_verified'] is False and rows['source_binding_verified'] is False,'Finite comparison scope')
    research=[]
    for index_path in RESEARCH:
        index=read(ROOT/index_path);require(index.get('unread_theorem_invoked') is False,'Unread theorem scope: '+index_path)
        artifacts=index['artifacts'];require(isinstance(artifacts,dict) and artifacts,'Missing research evidence: '+index_path)
        for source,expected in artifacts.items():
            require(digest(ROOT/source)==expected,'Research changed: '+source);files.add(canonical(source))
            expectations.append((index_path,canonical(source),expected))
        files.add(index_path);research.append(dict(index=index_path,index_sha256=digest(ROOT/index_path),artifacts=artifacts))
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    for item in reports:require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot: '+item['path'])
    for item in research:require(digest(ROOT/item['index'])==item['index_sha256'],'Research index changed during snapshot')
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='convex_quarter_margins_and_output_conditioned_row_transport',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(report['check_count'] for report in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={path:dict(previous_sha256=prior['files'][path],current_sha256=bindings[path]) for path in sorted(LIVING)},
        primary_research=prior['primary_research'],retained_v20_research=prior['additional_research'],additional_research=research,
        retained_v20_physical_row_coupling=prior['physical_row_coupling'],retained_v20_coupled_profile=prior['coupled_profile'],
        retained_v20_product_contraction=prior['product_contraction'],retained_v20_dual_transport=prior['dual_transport'],
        convex_quarter_margins=dict(prior_convex_identity_credited=True,all_three_air_vertical_lower='1/2',
            absolute_response_upper=['93','50','24'],tube_weights=['15/4','25/12','19/10'],tube_radius='5/32',
            half_anchor_required=True,arbitrary_half_endpoint_segment_assumed=False,
            original_source_symbolic_compilation_verified=True,numerical_source_wrapper_executed=False),
        output_affine_response=dict(A=['16','21/2','13/2'],B=['70','75/2','13'],source_position_intercept_eliminated=True,
            original_unflattened_response=True,admitted_quarter_path_required=True,inverse_lower_modulus_proved=False),
        endpoint_comparison=dict(symmetric_tanh_comparison_proved=True,rational_exponential_enclosures=True,
            crossing_zero_retained=True,interior_output_band_assumed=False,constant_output_coefficients=True,
            all16_common_product_corners=True,original_separate_axis_RMS_charged_once=True,
            endpoint_ratio_one_caps=['86','48','39/2'],endpoint_ratio_one_fourteenth_caps=['498/7','153/4','377/28'],
            actual_optical_derivative_path_source_adapter_implemented=False),
        angle_scope=dict(native_seven_degree_transmission_previously_proved=True,
            conditional_five_unknown_seven_degree_inverse_previously_proved=True,
            thirteen_coordinates_and_rotor_sign_coverage_required=True,
            universal_full18_seven_degree_recovery_proved=False,seven_degree_initialization_tolerance_proved=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,**retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
