"""Exclusive v25 evidence snapshot, read-only except its new output.

No theorem controls, optical sources, data interfaces or rotor kernels run.
Root must finalize the eight reports and three living logs before freezing.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'shared_curvature_manifest_v24.json'
PREVIOUS_SHA='53baaf8a30456a80456d233729ea497cdb7d2b264b898f9182abe0249f755160'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'normalized_geometry_edge_v25.json','normalized_geometry_edge_independent_audit_v25.json',
    'robust_geometry_returns_v25.json','robust_geometry_returns_independent_audit_v25.json',
    'phase_free_return_coverage_v25.json','phase_free_return_coverage_independent_audit_v25.json',
    'selected_geometry_edges_v25.json','selected_geometry_edges_independent_audit_v25.json')
EXPECTED_COUNTS=(80,35,47,49,56,51,55,60)
EXPECTED_TOTAL=433
FINALIZED=True
RESEARCH_INDEX='tmp/robust_geometry_returns_v25_2026_09_27/source_index.json'
BOOK='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
EXCERPT='tmp/robust_geometry_returns_v25_2026_09_27/svd_read_excerpt.txt'
REQUIRED_ZERO={'optical_states','optical_records','optical_expression_evaluations',
    'optical_derivative_boxes','optical_forward_calls','physical_rotor_numerical_evaluations'}
OBSERVATION_COUNTERS={'observations_instantiated','optical_observations_instantiated'}
COUNTERS=REQUIRED_ZERO|OBSERVATION_COUNTERS|{'optical_numerical_evaluations',
    'physical_rotor_evaluations','rotor_expression_evaluations','actual_optical_evaluations',
    'actual_rotor_evaluations','optical_rotor_evaluations','optical_contractor_calls',
    'optical_contractor_visits','optical_source_numerical_calls','numerical_trigonometric_evaluations'}


def require(value,message):
    if not value:raise ValueError(message)


def canonical(path):
    require(type(path) is str and bool(path),'Invalid evidence path')
    path=path.replace('\\','/')
    require(not Path(path).is_absolute() and '..' not in Path(path).parts,'Evidence path leaves repository: '+path)
    return path


def digest(path):return sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        out={}
        for k,v in pairs:require(k not in out,'Duplicate JSON key: '+k);out[k]=v
        return out
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)


def fields(report,truth=(),falsehood=()):
    require(all(report.get(k) is True for k in truth),'Missing true scope: '+repr(truth))
    require(all(report.get(k) is False for k in falsehood),'Missing false scope: '+repr(falsehood))


def semantics(loaded):
    normal,na,robust,ra,clock,ca,source,sa=(loaded[n] for n in REPORTS)
    t=normal['theorem']
    require(t['global_strict_transmitted_wedge_degrees']==15 and t['uniform_native_wedge_degrees']==7,
        'Native angle scopes changed')
    require(t['global_W_s_lower']=='1/6' and t['uniform_W_s_lower']=='1/5'
        and t['uniform_raw_edge_minor_coefficient']=='81/266200','Normalized edge constants changed')
    fields(na,('original_gain_normalization_verified','scalar_connected_path_verified',
        'native_seven_degree_scope_without_half_margin_verified','conditional_actual_row_rank_theorem_verified',
        'zero_increments_and_missing_axes_retained','whole_region_row_match_premise_required'))
    require(type(na['defects_found']) is int and na['defects_found']==0,'Unresolved edge audit defect')
    fields(robust,('full_native_seven_degree_effective_cube_required','approximate_return_minor_proved',
        'same_candidate_hardware_across_each_edge_required','all18_unknowns_retained',
        'zero_targets_failed_allowances_and_boundary_retained','phase_axis_choice_may_vary'),
        ('actual_return_rows_or_clock_coverage_verified','actual_source_compiler_implemented','actual_optical_rank_proved'))
    require(robust['simple_U_derivative_caps']==['306','296','307']
        and robust['simple_V_derivative_caps']==['14','10','0'],'Normalized derivative caps changed')
    fields(ra,('original_seven_degree_cube_required','same_candidate_hardware_required','original_glass_and_beam_retained',
        'strict_positive_component_guards_verified','source_gain_multiplicity_retained',
        'axis_switching_requires_sum_of_squared_minors','equality_and_zero_target_branches_retained',
        'typed_fresh_replay_verified'),('source_provenance_proved','actual_optical_rank_proved'))
    fields(clock,('exact_return_characterization_complete_for_prescribed_construction','target_axes_can_differ',
        'all_four_axis_minor_sum_required_for_whole_phase_scope','unknown_native_phases_retained',
        'signed_wedges_and_speeds_retained','zero_target_branches_retained','original_separate_axis_RMS_budget_retained'),
        ('arbitrary_speed_exact_return_existence_proved','phase_uniform_selected_pair_source_compiler_implemented',
         'actual_optical_rank_floor_evaluated'))
    require(clock['exact_family_Q_range']==[6,99] and clock['open_family_speed_radius']=='1/(200000 Q)'
        and clock['supplied_clock_error_seconds']=='1/1000000000' and clock['gain_weighted_minor_floor']=='1/650000',
        'Fixed clock neighborhood constants changed')
    fields(ca,('exact_finite_clock_classification_verified','phase_dependent_axis_choice_preserved',
        'all_four_axis_minors_required_for_uniform_phase_statement','open_speed_neighborhood_and_supplied_clock_tolerance_verified',
        'analytic_six_row_Gram_floor_verified','zero_targets_and_collisions_retained',
        'original_sample_count_and_separate_axis_RMS_preserved'),
        ('source_compiler_phase_uniform_sum_implemented','numerical_optical_wrappers_executed','actual_optical_rank_floor_evaluated'))
    fields(source,('all_six_whole_cell_guards_required','cross_axis_mass_cancellation_verified',
        'same_axis_opposite_mass_retained','original_domain_prefix_retained',
        'hidden_interior_rank_loss_retained','rank_failure_is_not_exclusion','all18_source_preserved',
        'original_source_symbolic_binding_verified'),('numerical_optical_wrapper_implemented','actual_optical_rank_proved'))
    for k,v in (('coefficient_minor_degree',4),('full200_source_nodes',94750),
        ('full200_program_nodes',100388),('full200_inputs',14),('full200_rows',400)):
        require(type(source.get(k)) is int and source[k]==v,'Incorrect selected source count: '+k)
    fields(sa,('cross_axis_mass_cancellation_verified','same_axis_mass_ratio_verified','all_six_whole_cell_guards_required',
        'original_domains_preserved','phase_uniform_axis_selection_not_implicitly_compiled',
        'actual_source_symbolic_binding_verified'),('source_binding_verified','actual_optical_rank_proved'))


def research_scope(loaded):
    index=read(ROOT/RESEARCH_INDEX)
    require(index['title']=='Boyd and Vandenberghe, Convex Optimization (2004)'
        and index['url']=='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf','Primary source identity')
    require(index['pdf_pages']==[662,663] and 'A.5.4' in index['read_scope']
        and index['new_download'] is False and index['unread_theorem_invoked'] is False,'Exact primary read scope')
    require(set(index['artifacts'])=={BOOK,EXCERPT},'Expected retained original and SVD excerpt')
    for p,h in index['artifacts'].items():require(digest(ROOT/canonical(p))==h,'Primary artifact hash changed')
    def pages(path):
        parts=re.split(r'^PDF PAGE ([0-9]+)\s*$',(ROOT/path).read_text(encoding='utf-8'),flags=re.M)
        return {int(parts[i]):parts[i+1].strip() for i in range(1,len(parts),2)}
    original=pages(BOOK);excerpt=pages(EXCERPT)
    require(set(excerpt)=={662,663} and all(original[p]==v for p,v in excerpt.items()),'Excerpt differs from original retained pages')
    require('A.5.4' in original[662] and '(A.12)' in original[662]
        and 'maximum singular value' in original[663] and 'operator' in original[663],'Original SVD/norm text missing')
    author=loaded['robust_geometry_returns_v25.json']['primary_source']
    require(author['url']==index['url'] and 'A.5.4' in author['read_scope']
        and author['specialized_determinant_perturbation_proved_directly'] is True,'Author citation/proof scope')
    return [dict(index=RESEARCH_INDEX,index_sha256=digest(ROOT/RESEARCH_INDEX),artifacts=index['artifacts'],
        read_scope=index['read_scope'],exact_retained_pdf_text_pages=[662,663],
        acquisition_repeated=False,full_book_read_claimed=False,specialized_perturbation_proved_directly=True)]


def main():
    output=BASE/'controlled_geometry_manifest_v25.json'
    require(not output.exists(),'Frozen snapshot exists; use a new version')
    require(FINALIZED is True,'Root has not finalized v25 evidence and living logs')
    require(len(EXPECTED_COUNTS)==8 and all(type(n) is int and n>0 for n in EXPECTED_COUNTS)
        and sum(EXPECTED_COUNTS)==EXPECTED_TOTAL,'Pending final evidence inventory')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v24 changed')
    prior=read(PREVIOUS);snapshots=[]
    for item in prior['prior_snapshots']:
        require(item['preserved'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],'Prior snapshot changed')
        snapshots.append(read(ROOT/canonical(item['path'])))
    snapshots.append(prior);require(len(snapshots)==24,'Expected twenty-four prior snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md';revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],'Historical exception changed')
    old_sources={};old_reports={};spellings=set()
    for snapshot in snapshots:
        for spelling,expected in snapshot['files'].items():
            path=canonical(spelling)
            if path in LIVING:continue
            if path==revised:expected=revision['current_sha256']
            require(digest(ROOT/path)==expected,'Frozen source changed: '+path)
            require(path not in old_sources or old_sources[path]==expected,'Conflicting immutable source: '+path)
            old_sources[path]=expected;spellings.add(spelling)
        for item in snapshot['reports']:
            path,expected=canonical(item['path']),item['sha256']
            require(digest(ROOT/path)==expected,'Frozen report changed: '+path)
            require(path not in old_reports or old_reports[path]==expected,'Conflicting immutable report: '+path)
            old_reports[path]=expected
    for k in ('frozen_five_degree_cover','frozen_v7_cover_driver'):
        item=prior[k];require(item['unchanged'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],'Frozen cover/driver changed')
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()};reports=[];loaded={};expectations=[];edges=nested=0
    for name,count_expected in zip(REPORTS,EXPECTED_COUNTS):
        path=BASE/name;r=read(path);require(r['status']=='PASS','Nonpassing report: '+name)
        count=r.get('check_count',r.get('checks'));inventory=r.get('check_names',r.get('checks'))
        require(type(count) is int and count==count_expected and type(inventory) is list and len(inventory)==count,
            'Wrong typed report inventory: '+name)
        require(all(type(x) is str and x.strip() for x in inventory) and len(set(inventory))==count,'Invalid check names: '+name)
        src=r.get('source_sha256',r.get('sources'));require(type(src) is dict and bool(src),'Missing source bindings: '+name)
        for spelling,expected in src.items():
            p=canonical(spelling)
            require(type(expected) is str and re.fullmatch('[0-9a-f]{64}',expected) is not None,'Invalid digest: '+p)
            require(digest(ROOT/p)==expected,'Stale source: '+name+' / '+p)
            files.add(p);expectations.append((name,p,expected));edges+=1
            nested+=int(p.startswith('experiments/results/') and p.endswith('.json'))
        obs=OBSERVATION_COUNTERS&set(r);required=REQUIRED_ZERO|obs
        require(obs and required<=set(r),'Missing execution counters: '+name)
        zero={k:r[k] for k in COUNTERS if k in r}
        require(all(type(v) is int and v==0 for v in zero.values()),'Nonzero/mistyped forbidden evaluation: '+name)
        fields(r,falsehood=('actual_optical_exclusion_proved','full18_recovery_proved'))
        require('physical_existence_proved' not in r or r['physical_existence_proved'] is False,'Instance existence scope: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(src),verified_required_zero_execution_fields=sorted(required),
            verified_zero_execution_fields=sorted(zero)))
        loaded[name]=r
    semantics(loaded);research=research_scope(loaded)
    files.add(RESEARCH_INDEX)
    for item in research:files.update(canonical(p) for p in item['artifacts'])
    bindings={p:digest(ROOT/p) for p in sorted(files)}
    for name,p,expected in expectations:require(bindings[p]==expected,'Source changed during snapshot: '+name+' / '+p)
    for item in reports:require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot')
    for p,expected in old_sources.items():require(digest(ROOT/p)==expected,'Frozen source changed during snapshot: '+p)
    for p,expected in old_reports.items():require(digest(ROOT/p)==expected,'Frozen report changed during snapshot: '+p)
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Previous snapshot changed during generation')
    # Preserve all earlier theorem/research scopes, replacing only this
    # snapshot's inventory and adding explicitly labelled v25 developments.
    snapshot=dict(prior)
    snapshot.update(date='2026-09-27',status='PASS',phase='controlled_geometry_edges_and_phase_free_return_coverage',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        retained_v24_research=prior['additional_research'],additional_research=research,
        normalized_geometry_edges=dict(original_M='B*R/(v*T)',strict_transmitted_angle_degrees=15,
            strict_transmitted_W_s_lower='1/6',full_native_angle_degrees=7,full_native_W_s_lower='1/5',
            seven_degree_gain_lower='3/8',seven_degree_raw_minor_coefficient='81/266200',
            exact_actual_row_return_premises_required=True,conditional_four_affine_rank_only=True,
            full14_nonlinear_coordinates_remain_unknown=True),
        robust_geometry_returns=dict(whole_native_seven_degree_effective_sine_cube=True,
            normalized_U_derivative_caps=[306,296,307],normalized_V_derivative_caps=[14,10,0],
            determinant_requires_positive_target_minus_leakage=True,all_nonlinear_hardware_shared=True,
            finite_clock_return_availability_not_universal=True),
        phase_free_clock_coverage=dict(original_sample_count=200,analytic_design_Q=[6,99],
            design_speeds='(+/-20/Q,+/-10/Q,+/-20/(3Q))',lags=['Q','2Q'],
            nonzero_wedge2_wedge3_required=True,all_native_phases_retained=True,
            exact_return_order_characterization=True,near_return_speed_radius='1/(200000*Q)',
            supplied_clock_error_bound_seconds='1/1000000000',amplitude2_amplitude3_lower='1/10',
            robust_gain_weighted_minor_lower='1/650000',fixed_six_row_phase_uniform_Gram_theorem=True,
            conditional_analytic_four_affine_Gram_floor_proved=True,
            finite_four_axis_minor_sum_required=True,phase_uniform_minor_sum_source_compiled=False,
            universal_speed_coverage_proved=False,full18_identification_proved=False),
        selected_geometry_source=dict(original_full_source_nodes=94750,full_program_nodes=100388,
            nonlinear_inputs=14,observations_instantiated=0,minor_coefficient_degree=4,guards=6,
            positive_floor_requires_all_whole_cell_guards=True,source_masses_retained=True,
            cross_axis_masses_cancel_exactly=True,original_domain_prefix_retained=True,
            failure_retains_candidate=True,numerical_optical_wrapper_implemented=False,
            phase_uniform_four_minor_sum_implemented=False,actual_optical_rank_instance_certified=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,actual_optical_curvature_floor_proved=False,full18_recovery_proved=False,
        useful_global_runtime_proved=False,integrated_into_frozen_cover_driver=False,
        T1_through_T10_statuses_unchanged=True,goal_completed=False)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,preserved_snapshots=len(snapshots),
        preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
