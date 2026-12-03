"""Exclusive v24 evidence snapshot; NEVER RUN until root finalizes evidence.

Only reads files and writes one new manifest. No optical, rotor, numerical
source, author-control, audit or acquisition API is imported or executed.
Root confirmed the final eight reports and three living logs for exclusive freezing.
"""
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'hardware_dependent_rms_manifest_v23.json'
PREVIOUS_SHA='c72c40b716ebf60c730a6e943133f0ed646706ce5adc40ec16a38fa04607ff73'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=(
    'rms_tangent_v24.json',
    'rms_tangent_independent_audit_v24.json',
    'rms_curvature_source_v24.json',
    'rms_curvature_source_independent_audit_v24.json',
    'rms_curvature_transport_v24.json',
    'rms_curvature_transport_independent_audit_v24.json',
    'hardware_weighted_affine_rank_v24.json',
    'hardware_weighted_affine_rank_independent_audit_v24.json',
)
# All eight reports and the three living logs are final.
EXPECTED_COUNTS=(49,24,48,47,53,50,163,71)
EXPECTED_TOTAL=505
FINALIZED=True
RANK_RESEARCH_INDEX='tmp/hardware_weighted_affine_rank_v24_2026_09_27/source_index.json'
BOOK='tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt'
RANK_EXCERPT='tmp/hardware_weighted_affine_rank_v24_2026_09_27/schur_read_excerpt.txt'
REQUIRED_ZERO={'optical_states','optical_records','optical_expression_evaluations',
    'optical_derivative_boxes','optical_forward_calls','physical_rotor_numerical_evaluations'}
OBSERVATION_COUNTERS={'observations_instantiated','optical_observations_instantiated'}
COUNTERS=REQUIRED_ZERO|OBSERVATION_COUNTERS|{'optical_numerical_evaluations',
    'physical_rotor_evaluations','rotor_expression_evaluations','actual_optical_evaluations',
    'actual_rotor_evaluations','optical_rotor_evaluations','optical_contractor_calls'}


def require(value,message):
    if not value:raise ValueError(message)


def canonical(path):
    require(type(path) is str and bool(path),'Invalid evidence path')
    path=path.replace('\\','/')
    require(not Path(path).is_absolute() and '..' not in Path(path).parts,
            'Evidence path leaves repository: '+path)
    return path


def digest(path):return sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(pairs):
        out={}
        for key,value in pairs:
            require(key not in out,'Duplicate JSON key: '+key);out[key]=value
        return out
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique)


def sources(report):
    value=report.get('source_sha256',report.get('sources'))
    require(type(value) is dict and bool(value),'Missing actual source bindings')
    return value


def fields(report,truth=(),falsehood=()):
    require(all(report.get(key) is True for key in truth),'Missing true scope: '+repr(truth))
    require(all(report.get(key) is False for key in falsehood),'Missing false scope: '+repr(falsehood))


def exact_int(report,key,value):
    require(type(report.get(key)) is int and report[key]==value,'Wrong typed integer: '+key)


def validate_semantics(loaded):
    tangent,ta,curv,ca,transport,fa,rank,ra=(loaded[name] for name in REPORTS)
    fields(tangent,('moving_dual_nonconvex_generic_family_excluded',
        'fixed_row_dual_obstruction_exact_convex_hull','hidden_interior_generic_fit_retained',
        'fixed_coefficient_family_complete','all18_source_retained'),
        ('one_fixed_anchor_uniformly_complete','ridge_used','rank_assumption',
         'source_binding_verified','numerical_optical_wrappers_executed'))
    exact_int(tangent,'full200_symbolic_source_nodes',94750)
    exact_int(tangent,'full200_tangent_nodes',111185)
    exact_int(tangent,'full200_formal_targets',400)
    require(tangent['full200_collection_status']=='unresolved','Bounded source collection fallback scope')
    fields(ta,('independent_rankthree_moving_family','exact_fixed_dual_obstruction',
        'original_separate_axis_RMS_preserved','actual_source_symbolic_replay_verified'),
        ('numerical_optical_wrappers_executed',))
    exact_int(ta,'defects_found',0)
    fields(curv,('all18_source_preserved','all32_curvature_guards_required',
        'curvature_is_verified_premise','generic_curvature_improves_tangent',
        'rank_degenerate_cells_retained','original_separate_axis_RMS_preserved'),
        ('numerical_optical_wrappers_executed','actual_optical_curvature_proved'))
    for name,value in (('ridge_charge',0),('coefficient_surplus_degree',4),('full_source_samples',200),
                       ('formal_target_count',400),('full_coefficient_source_nodes',94750),('full_program_nodes',129791)):
        exact_int(curv,name,value)
    fields(ca,('all32_guards_verified','arbitrary_box_multipliers_verified',
        'original_separate_axis_RMS_verified','rank_failure_retained','false_floor_blocks_exclusion',
        'whole_cell_hidden_fit_retained','actual_source_symbolic_replay_verified'),
        ('source_binding_verified','numerical_optical_wrappers_executed','actual_optical_curvature_proved'))
    fields(transport,('exact_generic_face_checker_implemented','full_gram_singularity_handled_by_face',
        'original_coefficient_domains_checked_before_cancellation',
        'virtual_stationary_point_is_not_automatically_feasible','active_face_equality_guards_retained',
        'original_weighted_rms_budget_not_duplicated'),
        ('hybrid_penalty_source_interface_implemented','actual_source_curvature_floor_verified',
         'source_binding_verified'))
    exact_int(transport,'full_curvature_signed_guards',32)
    exact_int(transport,'actual_source_symbolic_compilations',0)
    # Final independent audit must bind the repaired original rational domains.
    fields(fa,('original_coefficient_domains_checked','original_domain_issue_found_and_repaired',
        'virtual_face_lower_without_feasibility_verified','feasible_attainment_separately_checked',
        'full_Gram_PSD_provenance_required','original_weighted_RMS_budget_not_duplicated',
        'factor_two_convention_verified'),
        ('source_binding_verified',))
    exact_int(fa,'actual_source_symbolic_compilations',0)
    exact_int(fa,'remaining_defects_found',0)
    exact_int(fa,'author_source_bindings_replayed',7)
    fields(rank,('rank_zero_branches_retained','original_separate_axis_RMS_budget_retained',
        'source_projection_hardware_dependent','rank_polynomial_no_new_divisions',
        'conditional_rank_floor_only','all18_native_unknowns_retained',
        'one_active_prism_actual_affine_null_direction_proved','original_source_symbolic_binding_verified'),
        ('numerical_optical_wrapper_implemented',))
    for name,value in (('full_symbolic_samples',200),('full_symbolic_rows',400),('full_source_nodes',94750),('full_program_nodes',103199)):
        exact_int(rank,name,value)
    fields(ra,('hardware_dependent_source_projection_verified','zero_mass_rank_branches_retained',
        'native_one_active_affine_null_identity_verified','original_separate_axis_RMS_scope_retained',
        'source_box_null_step_local_only','source_face_gram_is_selected_piece_not_global_boundary_hessian',
        'original_source_symbolic_binding_verified','source_domain_prefix_retained'),
        ('actual_optical_rank_floor_verified',))
    exact_int(ra,'actual_source_symbolic_samples',3)


def page_map(text):
    parts=re.split(r'^PDF PAGE ([0-9]+)\s*$',text,flags=re.M)
    return {int(parts[i]):parts[i+1].strip() for i in range(1,len(parts),2)}


def validate_research(loaded):
    index=read(ROOT/RANK_RESEARCH_INDEX)
    require(index['title']=='Boyd and Vandenberghe, Convex Optimization (2004)'
        and index['url']=='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf'
        and index['new_download'] is False,'Rank primary-source identity/acquisition scope')
    require(index['pdf_pages']==[664,665] and 'Appendix A.5.5' in index['read_scope']
        and 'No full-book read claimed' in index['read_scope'],'Rank exact primary read scope')
    require(set(index['artifacts'])=={BOOK,RANK_EXCERPT},'Expected two Schur research artifacts')
    for path,expected in index['artifacts'].items():
        require(digest(ROOT/canonical(path))==expected,'Stale primary artifact: '+path)
    original=page_map((ROOT/BOOK).read_text(encoding='utf-8'))
    excerpt=page_map((ROOT/RANK_EXCERPT).read_text(encoding='utf-8'))
    require(set(excerpt)=={664,665} and all(original[p]==text for p,text in excerpt.items()),
            'Schur excerpt differs from the retained original pages')
    inline=loaded[REPORTS[4]]['primary_source']
    require(inline['url']==index['url'] and inline['unread_theorem_invoked'] is False,
            'Curvature primary theorem/read scope')
    scope=inline['read_scope']
    require('Section9.1.2' in scope and '459' in scope and '460' in scope
        and '9.7' in scope and '9.10' in scope and 'acquisition not repeated' in scope,
        'Curvature primary exact section/read scope')
    require(all(p in original for p in (473,474))
        and '9.1.2' in original[473] and 'Strong convexity and implications' in original[473]
        and all(marker in original[473]+original[474] for marker in ('(9.7)','(9.8)','(9.9)','(9.10)')),
        'Retained original strong-convexity theorem text missing')
    require(sources(loaded[REPORTS[4]])[BOOK]==digest(ROOT/BOOK),'Curvature author does not bind original primary text')
    return [dict(index=RANK_RESEARCH_INDEX,index_sha256=digest(ROOT/RANK_RESEARCH_INDEX),
                artifacts=index['artifacts'],read_scope=index['read_scope'],exact_retained_pdf_text_pages=[664,665],
                acquisition_repeated=False,full_book_read_claimed=False),
            dict(source_report='experiments/results/universal_attack_2026_09_27/'+REPORTS[4],
                source_report_sha256=digest(BASE/REPORTS[4]),artifacts={BOOK:digest(ROOT/BOOK)},
                read_scope=scope,exact_retained_pdf_text_pages=[473,474],unread_theorem_invoked=False,
                acquisition_repeated=False,full_book_read_claimed=False)]


def main():
    output=BASE/'shared_curvature_manifest_v24.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(FINALIZED is True,'Root has not finalized v24 evidence and living logs')
    require(len(EXPECTED_COUNTS)==8 and all(type(n) is int and n>0 for n in EXPECTED_COUNTS)
        and type(EXPECTED_TOTAL) is int and EXPECTED_TOTAL==sum(EXPECTED_COUNTS),'Pending report counts')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v23 changed')
    prior=read(PREVIOUS);snapshots=[]
    for item in prior['prior_snapshots']:
        require(item['preserved'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],
            'Prior snapshot changed: '+item['path']);snapshots.append(read(ROOT/canonical(item['path'])))
    snapshots.append(prior);require(len(snapshots)==23,'Expected twenty-three prior snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md';revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],
            'Historical note exception changed')
    old_sources,old_reports,spellings={},{},set()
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
    for key in ('frozen_five_degree_cover','frozen_v7_cover_driver'):
        item=prior[key]
        require(item['unchanged'] is True and digest(ROOT/canonical(item['path']))==item['sha256'],
                'Frozen cover/driver changed')
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()}
    loaded,reports,expectations={},[],[];edges=nested=0
    for name,count_expected in zip(REPORTS,EXPECTED_COUNTS):
        path=BASE/name;report=read(path);require(report['status']=='PASS','Nonpassing report: '+name)
        count=report.get('check_count',report.get('checks'));inventory=report.get('check_names',report.get('checks'))
        require(type(count) is int and count==count_expected and type(inventory) is list and len(inventory)==count,
                'Wrong typed final inventory: '+name)
        require(all(type(n) is str and n.strip() for n in inventory) and len(set(inventory))==count,
                'Invalid check inventory: '+name)
        src=sources(report)
        for spelling,expected in src.items():
            p=canonical(spelling)
            require(type(expected) is str and re.fullmatch('[0-9a-f]{64}',expected) is not None,'Bad source digest: '+p)
            require(digest(ROOT/p)==expected,'Stale source: '+name+' / '+p)
            files.add(p);expectations.append((name,p,expected));edges+=1
            nested+=int(p.startswith('experiments/results/') and p.endswith('.json'))
        obs=OBSERVATION_COUNTERS&set(report);required=REQUIRED_ZERO|obs
        require(obs and required<=set(report),'Missing required execution counters: '+name)
        zero={key:report[key] for key in COUNTERS if key in report}
        require(all(type(value) is int and value==0 for value in zero.values()),'Mistyped/nonzero execution: '+name)
        require(report.get('actual_optical_exclusion_proved') is False,'Missing/true optical exclusion scope: '+name)
        require(report.get('full18_recovery_proved') is False,'Missing/true full18 scope: '+name)
        require('physical_existence_proved' not in report or report['physical_existence_proved'] is False,
                'Physical existence overclaim: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(src),verified_required_zero_execution_fields=sorted(required),
            verified_zero_execution_fields=sorted(zero)))
        loaded[name]=report
    validate_semantics(loaded);research=validate_research(loaded)
    files.add(RANK_RESEARCH_INDEX)
    for item in research:files.update(canonical(p) for p in item['artifacts'])
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:
        require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    for item in research:
        if 'index' in item:require(bindings[item['index']]==item['index_sha256'],'Research index changed')
        for path,expected in item['artifacts'].items():require(bindings[canonical(path)]==expected,'Research artifact changed')
    for item in reports:require(digest(ROOT/item['path'])==item['sha256'],'Report changed during snapshot')
    for path,expected in old_sources.items():require(digest(ROOT/path)==expected,'Frozen source changed during snapshot: '+path)
    for path,expected in old_reports.items():require(digest(ROOT/path)==expected,'Frozen report changed during snapshot: '+path)
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v23 changed during generation')
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='moving_residual_duals_and_shared_curvature',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],additional_research=research,
        retained_v23_research=prior['additional_research'],retained_v23_exact_two_row_secants=prior['exact_two_row_secants'],
        retained_v23_fixed_source_projection_obstruction=prior['fixed_source_projection_obstruction'],
        retained_v23_affine_RMS_profile=prior['affine_RMS_profile'],retained_v23_shared_source_RMS_dual=prior['shared_source_RMS_dual'],
        angle_scope=prior['angle_scope'],
        moving_residual_tangent=dict(candidate_dependent_residual_dual=True,normalized_affine_anchor_fixed_per_certificate=True,
            gradient_collection_before_absolute_value=True,original_separate_axis_RMS_retained=True,
            ridge_used=False,rank_assumption_required=False,complete_fixed_coefficient_certificate_family=True,
            one_fixed_anchor_uniformly_complete=False,exact_generic_fixed_row_dual_convex_hull_obstruction=True,
            actual_all18_source_retained=True,formal_target_count=400,full_source_nodes=94750,full_program_nodes=111185,
            bounded_full_source_collection_falls_back=True,numerical_optical_wrappers_executed=False),
        shared_source_curvature=dict(fixed_invertible_preconditioner_required=True,
            whole_cell_signed_floor_guards=32,strict_positive_floor_required=True,guard_equality_allowed=True,
            correction_metric='norm(S^T e)^2/m',coefficient_surplus_degree=4,ridge_charge=0,
            arbitrary_nonnegative_box_multipliers_allowed=True,all32_guards_and_strict_surplus_required=True,
            rank_failure_retains_cell=True,actual_all18_source_retained=True,formal_target_count=400,
            full_source_nodes=94750,full_program_nodes=129791,numerical_optical_wrappers_executed=False,
            actual_optical_curvature_floor_proved=False),
        active_face_curvature=dict(full_Gram_PSD_provenance_required=True,original_rational_coefficient_domains_required=True,
            free_face_curvature_is_whole_cell_obligation=True,virtual_stationary_point_can_supply_lower_bound=True,
            virtual_stationary_point_not_automatically_feasible=True,feasible_attainment_requires_separate_admission=True,
            active_sign_equality_boundaries_retained=True,rank_deficient_full_Gram_supported=True,
            original_RMS_budget_not_duplicated=True,actual_source_compiler_implemented=False,
            actual_optical_curvature_floor_proved=False),
        hardware_weighted_affine_rank=dict(source_projection_depends_on_candidate_hardware=True,
            original_two_source_columns_retained=True,shared_geometry_Schur_edges=True,
            zero_source_mass_and_rank_zero_branches_retained=True,original_separate_axis_RMS_retained=True,
            polynomial_rank_gate_introduces_no_new_divisions=True,rank_floor_remains_conditional=True,
            native_one_active_prism_affine_null_direction_proved=True,source_bounds_can_restore_face_curvature_not_matrix_rank=True,
            all18_unknowns_retained=True,full_source_samples=200,full_source_rows=400,full_source_nodes=94750,
            full_program_nodes=103199,numerical_optical_wrapper_implemented=False,uniform_native_rank_floor_proved=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,actual_optical_curvature_floor_proved=False,full18_recovery_proved=False,
        useful_global_runtime_proved=False,integrated_into_frozen_cover_driver=False,
        T1_through_T10_statuses_unchanged=True,goal_completed=False,**retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,research_reads=len(research),
        preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),
        preserved_source_spellings=len(spellings),snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
