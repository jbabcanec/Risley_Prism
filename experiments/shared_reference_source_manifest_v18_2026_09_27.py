"""Exclusive v18 snapshot: source hashes and saved exact/generic evidence only."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'terminal_shared_cell_manifest_v17.json'
PREVIOUS_SHA='bed3978c6180dda66108ca0a6037c8b958233d6f090347d5d1aa97f6f0da3676'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
COUNTERS={'optical_numerical_evaluations','physical_rotor_numerical_evaluations','observations_instantiated',
    'optical_states','optical_records','optical_expression_evaluations','optical_derivative_boxes',
    'optical_forward_calls','optical_observations_instantiated','physical_rotor_evaluations',
    'rotor_expression_evaluations','actual_optical_evaluations','actual_rotor_evaluations'}
REPORTS=('reverse_flattening_reference_cone_v18.json','reverse_flattening_independent_audit_v18.json',
    'flat_terminal_reference_source_v18.json','flat_terminal_reference_source_independent_audit_v18.json',
    'terminal_harmonic_source_v18.json','terminal_harmonic_source_independent_audit_v18.json',
    'shared_flat_baseline_v18.json','shared_flat_baseline_independent_audit_v18.json',
    'common_baseline_affine_research_v18.json','common_baseline_affine_independent_audit_v18.json')


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(value,message):
    if not value:raise ValueError(message)


def main():
    output=BASE/'shared_reference_source_manifest_v18.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v17 changed')
    prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],'Frozen prior snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots)==17,'Expected seventeen prior snapshots')
    revised='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised],'Historical note revision changed')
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
        entry=prior[key];require(digest(ROOT/entry['path'])==entry['sha256'],'Frozen cover or driver changed')
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()};reports=[];loaded={};edges=0;nested=0;expectations=[]
    for name in REPORTS:
        path=BASE/name;report=read(path)
        require(report['status']=='PASS','Nonpassing report: '+name)
        count=report.get('check_count',report.get('checks'));inventory=report.get('check_names',report.get('checks'))
        require(type(count) is int and count>0 and isinstance(inventory,list) and len(inventory)==count,'Invalid check inventory: '+name)
        require(all(type(item) is str and item.strip() for item in inventory) and len(set(inventory))==count,'Invalid check names: '+name)
        sources=report.get('source_sha256',report.get('sources'))
        require(isinstance(sources,dict) and bool(sources),'Missing source bindings: '+name)
        for source,expected in sources.items():
            require(digest(ROOT/source)==expected,'Stale source: '+name+' / '+source)
            files.add(canonical(source));edges+=1
            expectations.append((name,canonical(source),expected))
            if canonical(source).startswith('experiments/results/') and source.endswith('.json'):nested+=1
        zero={k:report[k] for k in COUNTERS if k in report}
        require(bool(zero) and all(type(v) is int and v==0 for v in zero.values()),'Execution counter type/value failure: '+name)
        require(report.get('actual_optical_exclusion_proved') is False and report.get('full18_recovery_proved') is False,'Scope failure: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)))
        loaded[name]=report
    physical=loaded['reverse_flattening_reference_cone_v18.json'];flat=loaded['flat_terminal_reference_source_v18.json']
    harmonic=loaded['terminal_harmonic_source_v18.json'];common=loaded['shared_flat_baseline_v18.json']
    require(physical['gain_upper_per_distance']==['11/2','11/2','6'] and physical['gain_lower_per_distance']==['1/3125']*3
        and physical['terminal_gain_lower_per_distance']=='8337/88000' and physical['terminal_working_band']=='9/8'
        and physical['arbitrary_pair_path_proved'] is False,'Physical theorem scope changed')
    require(flat['full200_node_count']==161154 and flat['full200_reference_rows']==400 and flat['retained_physical_inputs']==18
        and flat['terminal_rotor_ancestors_eliminated'] is True and flat['terminal_glass_retained'] is True
        and flat['actual_source_and_row_association_verified'] is True and flat['original_extension_node_count']==94750
        and flat['original_fifteen_degree_membership_verified'] is False
        and flat['qualifying_output_premise_verified'] is False,'Flat reference scope changed')
    require(harmonic['full200_node_count']==165346 and harmonic['physical_inputs']==18 and harmonic['formal_data_inputs']==400
        and harmonic['source_correlation_adapter_implemented'] is True and harmonic['numerical_source_certificate_executed'] is False
        and harmonic['lower_gain_per_distance']=='8337/88000' and harmonic['upper_gain_per_distance']=='6'
        and harmonic['exact_affine_corners']==16 and harmonic['closed_sectors']==2
        and harmonic['original_sample_count']==200,'Harmonic source scope changed')
    require(common['exact_fixed_feature_profile_complete'] is True and common['source_rows']==400
        and common['source_physical_inputs']==18 and common['source_feature_nodes']==7912
        and common['source_outputs']==1202 and common['actual_source_formula_row_clock_binding'] is True
        and common['all18_unknowns_retained'] is True and common['frozen_cover_integrated'] is False
        and common['optical_numerical_API_executed'] is False
        and common['arbitrary_mixed_fifteen_degree_path_assumed'] is False
        and common['source_half_margin_qualification_required'] is True
        and common['generic_200_profile_energy']=='450' and common['generic_original_RMS_budget']=='200','Common baseline scope changed')
    research=loaded['common_baseline_affine_research_v18.json']
    require(research['actual_source_affine_support_identity_proved'] is True
        and research['source_corner_compiler_implemented'] is False and research['affine_corner_count']==16
        and research['generic_separate_interval_upper']=='11' and research['generic_complete_corner_upper']=='7'
        and research['primary_author_full_text_url']=='https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf','Research scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    for name,path,expected in expectations:
        require(bindings[path]==expected,'Source changed during snapshot: '+name+' / '+path)
    for entry in reports:
        require(digest(ROOT/entry['path'])==entry['sha256'],'Report changed during snapshot: '+entry['path'])
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='reverse_flattening_shared_baseline_and_original_source_constraints',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=edges,verified_nested_report_edges=nested,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],retained_v17_research_application=prior['research_application'],
        additional_research=dict(author_full_text_url=research['primary_author_full_text_url'],
            source_specific_positive_distance_support_factorization=True,exact_four_affine_upper_corners=16,
            generic_interval_upper_before='11',generic_interval_upper_after='7',
            source_corner_compiler_implemented=False,actual_nonlinear_cell_sharpness_proved=False),
        retained_v17_automatic_flat_reference=prior['automatic_flat_reference'],
        retained_v17_terminal_harmonic_constraint=prior['terminal_harmonic_constraint'],
        retained_v17_reference_face_constraint=prior['reference_face_constraint'],
        retained_v17_terminal_tube=prior['terminal_tube'],retained_v17_fifteen_degree_order_hull=prior['fifteen_degree_order_hull'],
        reverse_flattening=dict(wedge_cap_degrees=15,order=[3,2,1],qualified_half_margin_rows_required=True,
            all_torus_margin_required=False,arbitrary_pair_path_proved=False,
            lower_per_distance=['1/3125']*3,upper_per_distance=['11/2','11/2','6'],
            shared_all_flat_baseline=True,direct_small_output_terminal_lower='8337/88000'),
        terminal_source=dict(all18_candidate_inputs_retained=True,external_zero_reference_allowed=True,
            terminal_speed_phase_wedge_absent_from_reference=True,terminal_glass_retained=True,
            source_formula_clock_and_priors_verified=True,full200_nodes=161154),
        harmonic_source=dict(original_tangent_to_sine_conversion_guarded=True,closed_sign_sectors=2,
            zero_wedges_and_collisions_retained=True,paired_rows_required=True,original_N_RMS_charged=True,
            source_correlation_unpolarized=True,whole_cell_affine_corners=16,
            all18_inputs_and400_formal_targets=True,full200_nodes=165346,numerical_optical_API_executed=False),
        common_baseline=dict(exact_finite_row_cone_RMS_projection=True,attaining_dual=True,
            fixed_signed_weights_verified_on_whole_cell=True,separate_axis_RMS_support=True,
            original18_input_baseline_and_rotor_formula_binding=True,
            compact_analytic_feature_DAG_is_necessary_condition_only=True,
            inherited_row_qualification_integrated=False,numerical_optical_API_executed=False),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,**retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=edges,nested_report_edges=nested,preserved_snapshots=len(snapshots),
        preserved_reports=len(old_reports),preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
