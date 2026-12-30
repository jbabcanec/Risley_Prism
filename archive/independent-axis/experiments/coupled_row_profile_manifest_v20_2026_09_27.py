"""Exclusive snapshot of v20 coupled-row mathematics and generic controls."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'shared_rotor_support_manifest_v19.json'
PREVIOUS_SHA='c44072e3570308b7bfae443b5df759e7b3399087e0137b67dd2e40b6d55ab9b6'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
COUNTERS={'optical_numerical_evaluations','physical_rotor_numerical_evaluations','observations_instantiated',
    'optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
    'optical_forward_calls','optical_observations_instantiated','physical_rotor_evaluations',
    'rotor_expression_evaluations','actual_optical_evaluations','actual_rotor_evaluations'}
REPORTS=('row_coupling_v20.json','row_coupling_independent_audit_v20.json',
    'coupled_rotor_profile_v20.json','coupled_rotor_profile_independent_audit_v20.json',
    'shared_product_contraction_v20.json','shared_product_contraction_independent_audit_v20.json',
    'coupled_profile_transport_v20.json','coupled_profile_transport_independent_audit_v20.json')


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(value,message):
    if not value:raise ValueError(message)


def main():
    output=BASE/'coupled_row_profile_manifest_v20.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v19 changed');prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],'Prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior);require(len(snapshots)==19,'Expected nineteen prior snapshots')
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
        zero={k:report[k] for k in COUNTERS if k in report}
        require(bool(zero) and all(type(v) is int and v==0 for v in zero.values()),'Execution counter type/value failure: '+name)
        require(report.get('actual_optical_exclusion_proved') is False and report.get('full18_recovery_proved') is False,'Scope failure: '+name)
        require('physical_existence_proved' not in report or report['physical_existence_proved'] is False,'Physical existence scope: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)));loaded[name]=report
    row=loaded['row_coupling_v20.json'];row_audit=loaded['row_coupling_independent_audit_v20.json']
    profile=loaded['coupled_rotor_profile_v20.json'];contract=loaded['shared_product_contraction_v20.json']
    transport=loaded['coupled_profile_transport_v20.json'];composition=loaded['coupled_profile_transport_independent_audit_v20.json']
    require(row['tube_weights']==['8','4','2'] and row['tube_radius']=='3/20'
        and row['absolute_response_upper']==['2011','890','196']
        and row['exact_response_upper']==['16471777/8192','7289905/8192','1600375/8192']
        and row['numerical_source_wrapper_executed'] is False,'Physical tube scope changed')
    require(row_audit['quarter_margin_tube_weights']==row['tube_weights']
        and row_audit['quarter_margin_tube_radius']==row['tube_radius']
        and row_audit['unflattened_response_upper']==row['absolute_response_upper']
        and row_audit['source_symbolic_replay_verified'] is True
        and row_audit['actual_source_numeric_API_executed'] is False,'Physical audit scope changed')
    require(profile['decisive_generic_profile']=='1/6'
        and profile['individual_couplings_compatible_but_joint_RMS_excluded'] is True
        and profile['complete_fixed_feature_certificate_family_proved'] is True
        and profile['numerical_proposer_complete'] is False
        and profile['source_binding_verified'] is False,'Fixed-profile scope changed')
    require(contract['common_product_incompatibility_bound']=='-1'
        and contract['independent_box_correction_bound']=='2'
        and contract['correlated_original_noise_contraction'] is True
        and contract['all_four_product_coordinates_retained'] is True
        and contract['source_binding_verified'] is False
        and contract['exact_optimizer_optimality_proved'] is False,'Product contractor scope changed')
    require(type(transport['complete_product_corners']) is int and transport['complete_product_corners']==16
        and transport['constant_unbounded_baseline_cancellation'] is True
        and transport['fixed_dual_across_nonlinear_cell'] is True
        and transport['original_separate_axis_RMS_preserved'] is True
        and transport['conditional_finite_cover_theorem_only'] is True
        and transport['actual_inequality_source_adapter_implemented'] is False
        and composition['fixed_profile_direct_composition_verified'] is True
        and composition['whole_nonlinear_widening_retained'] is True,'Whole-cell transport scope changed')
    research_index='tmp/coupled_profile_research_v20_2026_09_27/source_index.json'
    research_record='tmp/coupled_profile_research_v20_2026_09_27/jansson_2004_crossref.json'
    index=read(ROOT/research_index)
    require(digest(ROOT/research_record)==index['sha256'] and index['theorems_from_unread_text_used'] is False
        and index['primary_full_text_attempt']['read'] is False,'New bibliographic read scope changed')
    files.update((research_index,research_record))
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    for item in reports:require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot: '+item['path'])
    retained={k:v for k,v in prior.items() if k.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='coupled_row_profiles_and_local_fifteen_degree_transport',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],additional_research=dict(metadata=research_record,index=research_index,
            DOI='10.1137/S1052623402416839',read_scope='publisher-deposited abstract and bibliographic metadata only',
            full_text_read=False,unread_theorem_invoked=False),
        retained_v19_staircase_gains=prior['staircase_gains'],retained_v19_affine_source_gate=prior['affine_source_gate'],
        retained_v19_shared_scenario_selector=prior['shared_scenario_selector'],retained_v19_rotor_product_constraint=prior['rotor_product_constraint'],
        physical_row_coupling=dict(qualified_fifteen_degree_anchor_required_for_near_bound=True,
            weighted_effective_sine_tube=['8','4','2'],tube_radius='3/20',quarter_margin_continuation_proved=True,
            unflattened_response_upper=['2011','890','196'],arbitrary_half_endpoint_segment_assumed=False,
            identical_original_state_equality=True,all18_source_coordinates_retained=True,
            stable_symbolic_lag_factorization=True,numerical_source_wrapper_executed=False),
        coupled_profile=dict(shared_products_baselines_rows=True,declared_fixed_rational_relaxation=True,
            complete_strict_separation_certificate_family=True,numerical_proposer_complete=False,
            exact_primal_witness_proves_only_relaxation=True,original_separate_axis_RMS=True,
            actual_feature_and_coupling_source_binding=False),
        product_contraction=dict(joint_cuts_keep_common_distance=True,all16_vertex_residual_correction=True,
            approximate_proposals_replayed_exactly=True,noise_combined_on_original_rows=True,
            caller_cut_provenance_verified=False),
        dual_transport=dict(fixed_dual_whole_nonlinear_cell=True,constant_unbounded_blocks_cancel_exactly=True,
            all16_complete_product_corners=True,original_operation_domains_retained=True,
            direct_fixed_profile_composition_audited=True,finite_cover_requires_positive_gap=True,
            actual_inequality_source_adapter_implemented=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,**retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
