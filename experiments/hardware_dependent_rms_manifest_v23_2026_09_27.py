"""Prepare one exclusive v23 snapshot after root finalizes counts and logs.

This generator only reads evidence and writes its single new snapshot. It
never imports or runs an optical, rotor, source, author-control or acquisition
API. Do not execute until root explicitly declares finalization complete.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'global_half_response_manifest_v22.json'
PREVIOUS_SHA='6471a86da2fa6747316ff15ad83e8693a6635bc51ecedbfbaef79bb8b6ae2305'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'finite_snell_secants_v23.json',
    'finite_snell_secants_independent_audit_v23.json',
    'glass_source_projection_v23.json',
    'glass_source_projection_independent_audit_v23.json',
    'affine_rms_profile_v23.json',
    'affine_rms_profile_independent_audit_v23.json',
    'affine_rms_source_v23.json',
    'affine_rms_source_independent_audit_v23.json',
)
# Root confirmed both independent audits and the complete final inventory.
# Root still owns the separate decision to run after finalizing living logs.
EXPECTED_COUNTS=(65,49,51,50,50,29,67,53)
EXPECTED_TOTAL=414
FINALIZED=True
RESEARCH_INDEX='tmp/affine_rms_research_v23_2026_09_27/source_index.json'
RESEARCH_ARTIFACTS={
    'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt',
    'tmp/common_baseline_affine_research_v18_2026_09_27/source_index.json',
    'tmp/affine_rms_research_v23_2026_09_27/duality_read_excerpt.txt',
}
REQUIRED_ZERO={'optical_states','optical_records','optical_expression_evaluations',
    'optical_derivative_boxes','optical_forward_calls','physical_rotor_numerical_evaluations'}
OBSERVATION_COUNTERS={'observations_instantiated','optical_observations_instantiated'}
COUNTERS=REQUIRED_ZERO|OBSERVATION_COUNTERS|{
    'optical_numerical_evaluations','physical_rotor_evaluations','rotor_expression_evaluations',
    'actual_optical_evaluations','actual_rotor_evaluations','optical_rotor_evaluations',
    'optical_contractor_calls'}
OPTIONAL_OPTICAL_EXCLUSION_FIELD={'glass_source_projection_v23.json'}


def require(value,message):
    if not value:
        raise ValueError(message)


def canonical(path):
    require(type(path) is str and bool(path),'Invalid path type or empty path')
    path=path.replace('\\','/')
    require(not Path(path).is_absolute() and '..' not in Path(path).parts,
            'Evidence path must remain inside the repository: '+path)
    return path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        result={}
        for key,value in pairs:
            require(key not in result,'Duplicate JSON key: '+key)
            result[key]=value
        return result
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)


def source_map(report):
    result=report.get('source_sha256',report.get('sources'))
    require(type(result) is dict and bool(result),'Missing source bindings')
    return result


def check_fields(report,truth=(),falsehood=()):
    require(all(report.get(k) is True for k in truth),'Missing or incorrect true scope: '+repr(truth))
    require(all(report.get(k) is False for k in falsehood),'Missing or incorrect false scope: '+repr(falsehood))


def validate_semantics(loaded):
    sec,sa,glass,ga,profile,pa,source,soura=(loaded[name] for name in REPORTS)
    require(sec['angular_U_bounds']==['29/100','5/3']
            and sec['angular_V_bounds']==['3/80','9/5']
            and sec['own_glass_baseline_compensated_jet_floor_per_distance']=='4/5',
            'Exact Snell secant constants')
    check_fields(sec,('both_original_half_margin_rows_required','all18_native_unknowns_retained'),
        ('intermediate_path_required','source_compiler_implemented','source_binding_verified',
         'finite_record_jet_readout_proved'))
    check_fields(sa,('independent_endpoint_defect_identities',
        'independent_original_source_compensation_tangent','both_original_endpoint_half_margins_required'),
        ('intermediate_admissible_path_used','author_optical_experiment_rerun',
         'source_authenticated_compiler_reviewed','finite_record_jet_readout_proved'))
    require(glass['exact_annihilator']=='sum of weights vanishes in every equal-squared-tilt class'
            and type(glass['original_clock_symbolic_distinct_classes_per_axis']) is int
            and glass['original_clock_symbolic_distinct_classes_per_axis']==200,
            'Fixed source projection theorem declaration')
    check_fields(glass,('original_source_formula_used','fixed_weights_glass_interval_scope'),
        ('moving_hardware_weights_obstructed','all_active_impossibility_proved',
         'physical_ambiguity_proved','uniform_native_noisy_rank_bound_proved'))
    check_fields(ga,('independent_implicit_gain_recurrence','exact_tie_and_zero_classes_retained',
        'fixed_weight_quantifiers_checked','leakage_is_source_contribution_only',
        'original_clock_is_symbolic_only','no_defect_found'),('physical_ambiguity_proved',))
    check_fields(profile,('exact_fixed_affine_profile_proved','original_separate_axis_rms_budget',
        'rational_axis_weight_completeness_proved','fixed_coefficient_generic_only'),
        ('rank_assumption_required','source_binding_verified'))
    require(profile['regularized_box_loss_upper']=='4*delta','Ridge correction changed')
    check_fields(pa,('original_RMS_budgets_preserved','regularization_charge_verified',
        'exact_boundary_retained'),('source_binding_verified',))
    require(type(pa['defects_found']) is int and pa['defects_found']==0,'Generic RMS audit defect')
    require(source['determinant_dimensions']==[4,5]
            and type(source['full_source_samples']) is int and source['full_source_samples']==200
            and type(source['formal_target_count']) is int and source['formal_target_count']==400
            and source['full_coefficient_source_nodes']==94750
            and source['full_program_nodes']==119064,'Original RMS source dimensions')
    check_fields(source,('all18_source_preserved','regularization_charge_removed',
        'shared_nonlinear_generic_exclusion','hidden_interior_generic_fit_retained'),
        ('rank_assumption','numerical_optical_wrappers_executed'))
    check_fields(soura,('determinant_signs_and_charged_ridge_verified',
        'original_separate_axis_budget_verified','actual_source_symbolic_replay_verified'),
        ('rank_assumption_required','numerical_optical_wrappers_executed'))


def validate_research():
    index=read(ROOT/RESEARCH_INDEX)
    require(index['title']=='Convex Optimization' and index['authors']==['Stephen Boyd','Lieven Vandenberghe']
            and index['year']==2004 and index['url']=='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf',
            'Primary research identity changed')
    require(index['source_retrieved_and_hash_bound_in']=='v18'
            and index['acquisition_repeated'] is False and index['unread_theorem_invoked'] is False,
            'Primary research acquisition or theorem scope')
    require(set(index['artifacts'])==RESEARCH_ARTIFACTS,'Expected three retained research artifacts')
    for path,expected in index['artifacts'].items():
        require(digest(ROOT/canonical(path))==expected,'Research artifact changed: '+path)
    require('Sections5.1.1-5.1.3' in index['read_scope'] and '5.2.3' in index['read_scope']
            and 'remaining sections are not claimed read' in index['read_scope'],
            'Primary research exact read scope changed')
    full=(ROOT/'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt').read_text(encoding='utf-8')
    excerpt=(ROOT/'tmp/affine_rms_research_v23_2026_09_27/duality_read_excerpt.txt').read_text(encoding='utf-8')
    def pages(text):
        pieces=re.split(r'^PDF PAGE ([0-9]+)\s*$',text,flags=re.M)
        return {int(pieces[i]):pieces[i+1].strip() for i in range(1,len(pieces),2)}
    original,selected=pages(full),pages(excerpt)
    require(set(selected)=={229,230,240,241}
            and all(original[k]==value for k,value in selected.items()),
            'Research excerpt differs from retained original text')
    return dict(index=RESEARCH_INDEX,index_sha256=digest(ROOT/RESEARCH_INDEX),
                artifacts=index['artifacts'],exact_retained_pdf_text_pages=[229,230,240,241],
                read_scope=index['read_scope'],acquisition_repeated=False)


def main():
    output=BASE/'hardware_dependent_rms_manifest_v23.json'
    if output.exists():
        raise FileExistsError('Frozen snapshot exists; use a new version')
    require(FINALIZED is True,'Root has not finalized the v23 report inventory and living logs')
    require(len(EXPECTED_COUNTS)==8 and all(type(x) is int and x>0 for x in EXPECTED_COUNTS)
            and type(EXPECTED_TOTAL) is int and EXPECTED_TOTAL==sum(EXPECTED_COUNTS),
            'Pending or inconsistent v23 report counts')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v22 changed')
    prior=read(PREVIOUS); snapshots=[]
    for item in prior['prior_snapshots']:
        require(item['preserved'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],
                'Prior snapshot changed: '+item['path'])
        snapshots.append(read(ROOT/canonical(item['path'])))
    snapshots.append(prior)
    require(len(snapshots)==22,'Expected twenty-two preserved snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],
            'Inherited historical note exception changed')
    old_sources,old_reports,spellings={},{},set()
    for snapshot in snapshots:
        for spelling,expected in snapshot['files'].items():
            path=canonical(spelling)
            if path in LIVING:
                continue
            if path==revised:
                expected=revision['current_sha256']
            require(digest(ROOT/path)==expected,'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path]==expected,
                    'Conflicting immutable source binding: '+path)
            old_sources[path]=expected;spellings.add(spelling)
        for item in snapshot['reports']:
            path,expected=canonical(item['path']),item['sha256']
            require(digest(ROOT/path)==expected,'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path]==expected,
                    'Conflicting immutable report binding: '+path)
            old_reports[path]=expected
    for key in ('frozen_five_degree_cover','frozen_v7_cover_driver'):
        item=prior[key]
        require(item['unchanged'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],
                'Frozen cover/driver changed')

    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()}
    loaded,reports,expectations={},[],[]
    edges=nested=0
    for name,expected_count in zip(REPORTS,EXPECTED_COUNTS):
        path=BASE/name;report=read(path)
        require(report['status']=='PASS','Nonpassing report: '+name)
        count=report.get('check_count',report.get('checks'))
        inventory=report.get('check_names',report.get('checks'))
        require(type(count) is int and count==expected_count and type(inventory) is list
                and len(inventory)==count and len(set(inventory))==count,
                'Wrong check inventory: '+name)
        require(all(type(x) is str and x.strip() for x in inventory),'Invalid check names: '+name)
        sources=source_map(report)
        for spelling,expected in sources.items():
            source=canonical(spelling)
            require(type(expected) is str and re.fullmatch('[0-9a-f]{64}',expected) is not None,
                    'Invalid source digest: '+source)
            require(digest(ROOT/source)==expected,'Stale source: '+name+' / '+source)
            files.add(source);expectations.append((name,source,expected));edges+=1
            nested+=int(source.startswith('experiments/results/') and source.endswith('.json'))
        observation_fields=OBSERVATION_COUNTERS&set(report)
        required=REQUIRED_ZERO|observation_fields
        require(observation_fields and required<=set(report),'Missing execution counters: '+name)
        zero={key:report[key] for key in COUNTERS if key in report}
        require(all(type(value) is int and value==0 for value in zero.values()),
                'Nonzero or mistyped execution counter: '+name)
        missing='actual_optical_exclusion_proved' not in report
        require(not missing or name in OPTIONAL_OPTICAL_EXCLUSION_FIELD,
                'Missing optical-exclusion scope: '+name)
        require(report.get('actual_optical_exclusion_proved',False) is False,
                'Optical-exclusion overclaim: '+name)
        require(report.get('full18_recovery_proved') is False,'Full18 scope: '+name)
        require('physical_existence_proved' not in report or report['physical_existence_proved'] is False,
                'Physical-existence overclaim: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_required_zero_execution_fields=sorted(required),
            verified_zero_execution_fields=sorted(zero),
            missing_optical_exclusion_scope_explicitly_defaulted_false=missing))
        loaded[name]=report
    validate_semantics(loaded)
    research=validate_research()
    files.add(RESEARCH_INDEX);files.update(canonical(p) for p in research['artifacts'])
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:
        require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    require(bindings[RESEARCH_INDEX]==research['index_sha256'],'Research index changed during snapshot')
    for path,expected in research['artifacts'].items():
        require(bindings[canonical(path)]==expected,'Research artifact changed during snapshot')
    for item in reports:
        require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot')
    for path,expected in old_sources.items():
        require(digest(ROOT/path)==expected,'Frozen source changed during snapshot: '+path)
    for path,expected in old_reports.items():
        require(digest(ROOT/path)==expected,'Frozen report changed during snapshot: '+path)
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v22 changed during generation')
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='hardware_dependent_secants_and_original_RMS_dual',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),
            sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_source_path_spellings_preserved=sorted(spellings),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(x['check_count'] for x in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],additional_research=[research],
        retained_v22_global_half_path=prior['global_half_path'],
        retained_v22_half_response_and_source_transport=prior['half_response_and_source_transport'],
        retained_v22_paired_axis_graph_energy=prior['paired_axis_graph_energy'],
        retained_v22_necessary_relaxation_quotient=prior['necessary_relaxation_quotient'],
        angle_scope=prior['angle_scope'],
        exact_two_row_secants=dict(
            same_candidate_hardware_and_initial_beam=True,both_original_half_margin_endpoints_required=True,
            native_wedge_cap_degrees=15,intermediate_admissible_path_required=False,
            angular_U_bounds=['29/100','5/3'],angular_V_bounds=['3/80','9/5'],
            original_gain_deflection_and_position_relations_retained=True,
            close_root_subtraction_avoided=True,quadratic_mean_product_correction_retained=True,
            all_four_affine_column_differences_proved=True,
            own_index_formal_baseline_compensated_jet_floor_per_distance='4/5',
            finite_record_jet_observation_claimed=False,position_secant_coefficients_all_positive_proved=False,
            source_authenticated_secant_compiler_implemented=False,all18_native_unknowns_retained=True),
        fixed_source_projection_obstruction=dict(
            fixed_weights_over_open_glass_and_source_intervals=True,
            exact_annihilator='class sums vanish at every equal squared effective sine',
            zero_ties_opposite_tilts_retained=True,formal_all_order_polynomial_basis=True,
            symbolic_native_clock_distinct_classes_per_axis=200,example_first_two_wedges_zero=True,
            source_leakage_is_not_full_output_lower_bound=True,
            moving_hardware_or_nonlinear_data_weights_obstructed=False,
            physical_inverse_ambiguity_proved=False,uniform_noisy_rank_floor_proved=False),
        affine_RMS_profile=dict(
            four_unknown_affine_coordinates=True,original_separate_axis_RMS_balls=True,
            exact_box_KKT_oracle=True,maximum_enumerated_faces=81,rank_assumption_required=False,
            positive_ridge_charge_removed='4*delta',rational_axis_weight_strict_separation_complete=True,
            generic_fixed_coefficients_only=True,physical_source_provenance_supplied_by_separate_adapter=True),
        shared_source_RMS_dual=dict(
            actual_shared_fourteen_nonlinear_coefficient_functions=True,full_native_four_affine_box_retained=True,
            determinant_dimensions=[4,5],gram_determinant_positive_floor='delta^4',ridge_strictly_positive=True,
            box_multipliers_nonnegative=True,original_N_and_separate_axis_RMS_retained=True,
            same_data_extension_qualification_required=True,all_original_operation_domains_retained=True,
            source_formula_clock_bounds_constraints_and_rows_reconstructed=True,
            full_source_samples=loaded[REPORTS[6]]['full_source_samples'],
            formal_target_count=loaded[REPORTS[6]]['formal_target_count'],
            full_coefficient_source_nodes=loaded[REPORTS[6]]['full_coefficient_source_nodes'],
            full_program_nodes=loaded[REPORTS[6]]['full_program_nodes'],formal_input_count=416,
            numerical_optical_wrappers_executed=False,whole_cell_optical_gap_proved=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,
        **retained)
    with output.open('x',encoding='utf-8') as handle:
        json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],
        files=len(bindings),report_source_edges=edges,nested_report_edges=nested,
        research_indexes=1,research_artifacts=len(research['artifacts']),preserved_snapshots=len(snapshots),
        preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),
        preserved_source_spellings=len(spellings),snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':
    main()
