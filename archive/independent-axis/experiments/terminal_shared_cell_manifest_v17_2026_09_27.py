"""Exclusive v17 evidence snapshot; hashes and saved exact reports only."""
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
PREVIOUS=BASE/'data_margin_transport_manifest_v16.json'
PREVIOUS_SHA='356a3794bfb3364299334a051fbd007b2a591606e88510029b8e1c13dc9a3ddf'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
REPORTS=('terminal_harmonic_cut_v17.json','terminal_harmonic_independent_audit_v17.json',
    'reference_face_terminal_v17.json','reference_face_independent_audit_v17.json',
    'terminal_tube_v17.json','terminal_tube_independent_audit_v17.json',
    'fifteen_degree_order_hull_v17.json','fifteen_degree_order_hull_independent_audit_v17.json')


def digest(path):return sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def canonical(path):return path.replace('\\','/')
def require(condition,message):
    if not condition:raise ValueError(message)


def main():
    output=BASE/'terminal_shared_cell_manifest_v17.json'
    if output.exists():raise FileExistsError('Frozen snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v16 changed')
    prior=read(PREVIOUS);snapshots=[]
    for entry in prior['prior_snapshots']:
        require(entry['preserved'] is True and digest(ROOT/entry['path'])==entry['sha256'],
                'Frozen snapshot changed: '+entry['path'])
        snapshots.append(read(ROOT/entry['path']))
    snapshots.append(prior)
    require(len(snapshots)==16,'Expected sixteen prior snapshots')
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
    files=set(LIVING)|{Path(__file__).relative_to(ROOT).as_posix()};reports=[];loaded={};source_edges=0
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
              (k.startswith(('optical_','actual_optical_','actual_rotor_','physical_rotor_','rotor_expression_'))
               or k=='observations_instantiated')}
        require(bool(zero) and all(v==0 for v in zero.values()),'Execution counter failure: '+name)
        reports.append(dict(path=path.relative_to(ROOT).as_posix(),sha256=digest(path),check_count=count,
            verified_source_bindings=sorted(sources),verified_zero_execution_fields=sorted(zero)))
        loaded[name]=report
    harmonic=loaded['terminal_harmonic_cut_v17.json'];reference=loaded['reference_face_terminal_v17.json']
    tube=loaded['terminal_tube_v17.json'];order=loaded['fifteen_degree_order_hull_v17.json']
    require(harmonic['automatic_flat_reference_ratio']=='9861/6104'
        and harmonic['lower_terminal_gain_per_distance']=='1173/88000'
        and harmonic['upper_terminal_gain_per_distance']=='12'
        and harmonic['closed_amplitude_sectors']==2 and harmonic['zero_amplitude_retained'] is True
        and harmonic['frequency_separation_required'] is False
        and harmonic['actual_correlation_source_association_verified'] is False,'Harmonic scope changed')
    require(reference['affine_corner_count']==16 and reference['threshold_only'] is True
        and reference['unconditional_residual_bound_proved'] is False
        and reference['source_adapter_implemented'] is False,'Reference scope changed')
    require(tube['every_pair_admits_shared_nuisance_and_rotor'] is True
        and tube['implicit_graph_without_center_root'] is True
        and tube['all15_generic_nuisance_inputs_vary'] is True
        and tube['optical_source_binding_verified'] is False,'Tube scope changed')
    require(order['actual_anchor_order_hull_margin_inheritance_proved'] is True
        and order['arbitrary_mixed_fifteen_degree_support_proved'] is False
        and order['positive_amplitude_floor_needed_for_distance'] is True
        and order['nonconfinement_all_three_wedges_nonzero'] is True
        and len(order['magnitude_only_nonconfinement_free_outer_indices'])==11,'Order-hull scope changed')
    bindings={path:digest(ROOT/path) for path in sorted(files)}
    retained={key:value for key,value in prior.items() if key.startswith('retained_')}
    snapshot=dict(date='2026-09-27',status='PASS',phase='terminal_shared_cell_constraints_and_fifteen_degree_order_hulls',
        prior_snapshots=prior['prior_snapshots']+[dict(path=PREVIOUS.relative_to(ROOT).as_posix(),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_source_path_spellings_preserved=sorted(spellings),
        previous_reports_preserved=sorted(old_reports),carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=prior['frozen_five_degree_cover'],frozen_v7_cover_driver=prior['frozen_v7_cover_driver'],
        reports=reports,report_checks=sum(r['check_count'] for r in reports),files=bindings,
        verified_current_report_source_edges=source_edges,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=bindings[p]) for p in sorted(LIVING)},
        primary_research=prior['primary_research'],retained_v16_research_metadata=prior['additional_research'],
        retained_v16_terminal_novelty_correction=prior['terminal_novelty_correction'],
        retained_v16_finite_sample_relaxation=prior['finite_sample_relaxation'],
        retained_v16_source_flow_gate=prior['original_source_flow_gate'],
        retained_v16_terminal_band=prior['terminal_output_band'],
        retained_v16_output_forced_margin=prior['data_forced_fifteen_degree_margin'],
        research_application=dict(already_catalogued_primary_texts=True,
            xnewton='https://www.lirmm.fr/~trombetton/publis/xnewton_cpaior_2012.pdf',
            jaulin_affine_graph='https://webperso.ensta.fr/Jaulin/paper_gutter_ijar.pdf',
            actual_optical_contractor_sharpness_proved=False),
        automatic_flat_reference=dict(wedge_cap_degrees=15,selected_rows_pass_v16_output_gate=True,
            reference_band_ratio='9861/6104',working_band_ratio='13/8',
            gain_per_distance=('1173/88000','12'),extra_reference_band_premise_removed=True,
            original_small_output_condition_retained=True),
        terminal_harmonic_constraint=dict(both_axes_at_same_selected_samples_required=True,
            original_sample_count_retained=True,closed_amplitude_sign_sectors=2,
            amplitude_zero_and_frequency_collisions_retained=True,finite_Fourier_approximation=False,
            single_relaxation_amplitude_elimination_exact=True,shared_affine_corners=16,
            input_correlation_unpolarized=True,optical_source_adapter_implemented=False),
        reference_face_constraint=dict(shared_nonlinear_and_affine_cell=True,
            correlated_polynomial_remainders=True,separate_axis_RMS_support=True,
            reference_inside_or_guard_only_outside_band=True,threshold_only=True,
            source_and_enclosure_provenance_verified=False),
        terminal_tube=dict(joint_squared_error=True,closed_or_open_projection_endpoints_retained=True,
            implicit_equality_graph_without_center_root=True,whole_speed_disk_support=True,
            stronger_generic_example_than_every_pair=True,all15_generic_nuisance_inputs_retained=True,
            actual_optical_projection_association_verified=False),
        fifteen_degree_order_hull=dict(actual_comparable_anchors_required=True,
            half_margin_inheritance=True,directed_lower_response='1/3125',
            mixed_pair_seven_degree_cone_not_extended=True,shared_distance_wedge_product_constraints=True,
            distance_bound_requires_positive_weighted_amplitude_floor=True,
            magnitude_only_nonconfinement_of_eleven_coordinates=True,all_three_wedges_nonzero_in_obstruction=True),
        optical_numerical_evaluations=0,physical_rotor_numerical_evaluations=0,observations_instantiated=0,
        actual_optical_exclusion_proved=False,full18_recovery_proved=False,useful_global_runtime_proved=False,
        integrated_into_frozen_cover_driver=False,T1_through_T10_statuses_unchanged=True,goal_completed=False,
        **retained)
    with output.open('x',encoding='utf-8') as handle:json.dump(snapshot,handle,indent=2);handle.write('\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),checks=snapshot['report_checks'],files=len(bindings),
        report_source_edges=source_edges,preserved_snapshots=len(snapshots),preserved_reports=len(old_reports),
        preserved_canonical_sources=len(old_sources),preserved_source_spellings=len(spellings),
        snapshot=output.relative_to(ROOT).as_posix(),sha256=digest(output))))


if __name__=='__main__':main()
