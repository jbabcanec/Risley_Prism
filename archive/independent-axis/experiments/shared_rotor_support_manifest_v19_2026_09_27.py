"""Exclusive v19 snapshot of exact/generic controls and symbolic source work."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'shared_reference_source_manifest_v18.json'
PREVIOUS_SHA='f8fc0ee4ea1a125f50244bfab2c23ae5a258728ed373a99977799d5f68664cce'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
COUNTERS={'optical_numerical_evaluations','physical_rotor_numerical_evaluations','observations_instantiated',
    'optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
    'optical_forward_calls','optical_observations_instantiated','physical_rotor_evaluations',
    'rotor_expression_evaluations','actual_optical_evaluations','actual_rotor_evaluations'}
REPORTS=('reverse_flattening_gain_tightening_v19.json','reverse_flattening_gain_independent_audit_v19.json',
    'affine_baseline_support_v19.json','affine_baseline_support_independent_audit_v19.json',
    'shared_scenario_dual_v19.json','shared_scenario_dual_independent_audit_v19.json',
    'rotor_product_support_v19.json','rotor_product_support_independent_audit_v19.json')


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(value,message):
    if not value:raise ValueError(message)


def main():
    output=BASE/'shared_rotor_support_manifest_v19.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v18 changed');prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],'Prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior);require(len(snapshots)==18,'Expected eighteen prior snapshots')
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
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)));loaded[name]=report
    gain=loaded['reverse_flattening_gain_tightening_v19.json'];rotor=loaded['rotor_product_support_v19.json']
    affine=loaded['affine_baseline_support_v19.json'];selector=loaded['shared_scenario_dual_v19.json']
    require(gain['gain_lower_per_distance']==['59/200','6/25','21/1000']
        and gain['gain_upper_per_distance']==['11/2','11/2','6']
        and gain['directly_output_qualified_row_lower']==['59/200','6/25','8337/88000']
        and gain['all_torus_margin_assumed'] is False
        and gain['general_unflattened_early_response_claimed'] is False
        and gain['arbitrary_pair_inverse_claimed'] is False
        and type(gain['calibrated_hardware_coordinates']) is int
        and gain['calibrated_hardware_coordinates']==0,'Gain scope changed')
    require(rotor['physical_inputs_retained']==18 and rotor['source_rows']==400 and rotor['rotor_dependency_count']==6
        and rotor['closed_wedge_sectors']==8 and rotor['common_product_vertices']==16
        and rotor['full200_source_nodes']==167781 and rotor['actual_source_symbolic_binding_verified'] is True
        and rotor['numerical_optical_API_executed'] is False,'Rotor source scope changed')
    require(affine['source_full200_nodes']==168976 and affine['source_retained_prefix_nodes']==161154
        and affine['source_full200_rows']==400 and affine['source_physical_inputs']==18
        and affine['exact_affine_corners']==16 and affine['source_formula_row_clock_binding'] is True
        and affine['all18_unknowns_retained'] is True and affine['source_corner_compiler_implemented'] is True
        and affine['fresh_whole_box_branch_verification'] is True and affine['fixed_dual_and_gains_across_all_corners'] is True
        and affine['separate_axis_original_RMS_preserved'] is True
        and affine['source_direct_lower']==['59/200','6/25','8337/88000']
        and affine['source_upper']==['11/2','11/2','6']
        and affine['numerical_source_certificate_executed'] is False
        and affine['integrated_into_frozen_cover_driver'] is False,'Affine source gate scope changed')
    require(selector['generic_scenarios']==32 and selector['generic_affine_corners_per_nuisance']==16
        and selector['automatic_one_dual_for_all_scenarios'] is True
        and selector['exact_separate_axis_RMS_replay'] is True
        and selector['generic_complete_whole_cell_gate_integration'] is True
        and selector['generic_hidden_interior_fit_retained'] is True
        and selector['finite_scenario_coverage_of_nonlinear_source_proved'] is False
        and selector['actual_source_numeric_API_executed'] is False,'Scenario selector scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    for item in reports:require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot: '+item['path'])
    retained={k:v for k,v in prior.items() if k.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='stronger_staircase_gains_and_shared_six_rotor_product_support',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],retained_v18_additional_research=prior['additional_research'],
        retained_v18_reverse_flattening=prior['reverse_flattening'],retained_v18_terminal_source=prior['terminal_source'],
        retained_v18_harmonic_source=prior['harmonic_source'],retained_v18_common_baseline=prior['common_baseline'],
        staircase_gains=dict(lower_per_distance=['59/200','6/25','21/1000'],upper_per_distance=['11/2','11/2','6'],
            direct_output_lower=['59/200','6/25','8337/88000'],all_native_hardware_ranges_retained=True,
            only_reverse_staircase_derivatives=True,general_inverse_modulus_improved=False),
        affine_source_gate=dict(four_unknown_affine_coordinates=True,all16_upper_corners=True,
            same_fixed_dual_and_nonlinear_cell=True,branch_choices_freshly_enclosed=True,
            grouped_and_collected_forms=True,all_original_domains_retained=True,
            original18_input_source_symbolically_bound=True,numerical_optical_API_executed=False),
        shared_scenario_selector=dict(one_signed_dual_for_all_scenarios=True,
            finite_scenario_sparse_LP_proposal=True,exact_rationalized_support_and_RMS_replay=True,
            solver_claims_untrusted=True,finite_scenarios_do_not_prove_continuous_coverage=True,
            mandatory_fresh_whole_cell_gate=True,hidden_interior_generic_fit_retained=True),
        rotor_product_constraint=dict(axiswise_exact_zero_mass_required=True,all18_candidate_inputs_retained=True,
            selected_support_nonlinear_dependency_upper_bound=6,closed_wedge_sectors=8,common_product_vertices=16,
            original_tangent_sine_endpoint_binding=True,zero_wedges_and_collisions_retained=True,
            one_sector_exclusion_does_not_exclude_crossing_box=True,original_constraints_remain_obligations=True,
            first_rotor_only_test_claimed=False,numerical_optical_API_executed=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,**retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
