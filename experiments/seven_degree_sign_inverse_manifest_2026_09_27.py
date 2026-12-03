"""Package v11 finite-sign inner inversion and shared-response cone evidence.

Imports no optical model or numerical evaluator. Run only after the final
reports and living logs are stable; the snapshot is created exactly once.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
PREVIOUS=BASE/'seven_degree_response_manifest_v10.json'
PREVIOUS_SHA='d91a22a2e6a24e54c08e449949aca30a1dcb8febe9b086902bf31ac3e0ffa5df'
REPORT_COUNTS={
    'seven_degree_sign_design.json':50,
    'seven_degree_sign_design_independent_audit.json':62,
    'seven_degree_response_envelopes.json':69,
    'seven_degree_response_envelopes_independent_audit.json':46,
    'finite_lag_response_cones.json':94,
    'finite_lag_response_cones_independent_audit.json':84,
    'sign_injectivity_research.json':117,
    'seven_degree_triangular_readout.json':104,
    'seven_degree_triangular_readout_independent_audit.json':61,
}
EXPECTED_FINAL_REPORTS=9
ZERO_FIELDS=(
    'optical_values','optical_records','optical_states','optical_dag_evaluations',
    'optical_records_instantiated','optical_states_evaluated',
    'optical_expression_evaluations','optical_forward_calls','optical_contractor_visits',
    'optical_Taylor_enclosures','optical_derivative_boxes','optical_inverse_iterations',
    'actual_optical_data_or_expressions_evaluated','numerical_trigonometric_evaluations',
    'observations_instantiated',
)


def require(condition,label):
    if not condition:raise ValueError(label)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def relative(path):return path.relative_to(ROOT).as_posix()
def read_json(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    output=BASE/'seven_degree_sign_inverse_manifest_v11.json'
    if output.exists():raise FileExistsError('Snapshot exists; use a new version')
    require(len(REPORT_COUNTS)==EXPECTED_FINAL_REPORTS and all(type(n) is int and n>0 for n in REPORT_COUNTS.values()),
            'All final report names and counts must be set before execution')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v10 snapshot changed')
    prior=read_json(PREVIOUS)
    require(len(prior['prior_snapshots'])==9,'Expected exactly v1-v9 before v10')
    snapshots=[];prior_bindings={}
    for entry in prior['prior_snapshots']:
        path=ROOT/entry['path']
        require(entry['preserved'] is True and digest(path)==entry['sha256'],entry['path'])
        require(entry['path'] not in prior_bindings,'Duplicate prior snapshot')
        snapshots.append(read_json(path));prior_bindings[entry['path']]=entry['sha256']
    snapshots.append(prior);prior_bindings[relative(PREVIOUS)]=PREVIOUS_SHA
    require(len(prior_bindings)==10,'Exactly ten earlier snapshots required')
    revised_note='paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision=prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised_note],
            'Historical note exception changed')
    old_sources={};old_reports={}
    for snapshot in snapshots:
        for name,sha in snapshot['files'].items():
            if name in LIVING:continue
            if name==revised_note:sha=revision['current_sha256']
            require(digest(ROOT/name)==sha,'Frozen source changed: '+name)
            require(name not in old_sources or old_sources[name]==sha,'Conflicting frozen source: '+name)
            old_sources[name]=sha
        for entry in snapshot['reports']:
            name,sha=entry['path'],entry['sha256']
            require(digest(ROOT/name)==sha,'Frozen report changed: '+name)
            require(name not in old_reports or old_reports[name]==sha,'Conflicting frozen report: '+name)
            old_reports[name]=sha
    cover=prior['frozen_five_degree_cover']
    require(digest(ROOT/cover['path'])==cover['sha256'],'Frozen five-degree cover changed')
    cover_driver='risley_lattice/profiled_cover_2026_09_27.py'
    require(cover_driver in old_sources,'Frozen v7 coverage driver not preserved')

    files=set(LIVING)|{relative(Path(__file__))};reports=[];loaded={}
    for name,expected_count in REPORT_COUNTS.items():
        path=BASE/name;report=read_json(path)
        require(report['status']=='PASS','Report did not pass: '+name)
        alternate=name in ('seven_degree_response_envelopes.json','finite_lag_response_cones_independent_audit.json',
                           'seven_degree_triangular_readout.json')
        count=report['checks'] if alternate else report['check_count']
        inventory=report['check_names'] if alternate else report['checks']
        require(type(count) is int and count==expected_count,'Unexpected final report count: '+name)
        require(isinstance(inventory,list) and len(inventory)==expected_count,
                'Report count differs from check inventory: '+name)
        bindings=report['sources'] if alternate else report['source_sha256']
        require(isinstance(bindings,dict) and bool(bindings),'Missing source bindings: '+name)
        for source,sha in bindings.items():
            require(isinstance(source,str) and digest(ROOT/source)==sha,
                    'Stale report source binding: '+name+' / '+str(source))
            files.add(source)
        zero_fields=[]
        for field in ZERO_FIELDS:
            if field in report:
                require(type(report[field]) is int and report[field]==0,
                        'Optical execution: '+name+' / '+field)
                zero_fields.append(field)
        required_groups=(('optical_records','optical_states','optical_expression_evaluations'),
                         ('optical_records_instantiated','optical_states_evaluated','optical_expression_evaluations'),
                         ('actual_optical_data_or_expressions_evaluated','optical_derivative_boxes'))
        require(any(all(field in zero_fields for field in group) for group in required_groups),
                'Missing optical execution-scope counters: '+name)
        loaded[name]=report
        reports.append(dict(path=relative(path),sha256=digest(path),check_count=expected_count,
            verified_source_bindings=sorted(bindings),verified_zero_execution_fields=zero_fields))

    sign=loaded['seven_degree_sign_design.json'];ss=sign['scope']
    require(ss['conditional_joint_seven_degree_injectivity'] is True and
            ss['finite_sign_coverage_required'] is True and
            ss['supplied_hardware_coordinates']==7 and ss['supplied_rotor_coordinates']==6,
            'New conditional inner inverse theorem changed')
    require(ss['all_prior_separated_rotors_proved'] is False and ss['blind_full18_recovery'] is False and
            ss['fast_inner_iteration_proved'] is False,'Conditional inverse scope overstated')
    for key,value in (('sup_design_frequency_radius','1/250'),('rms_design_frequency_radius','1/2000'),
                      ('phase_radius_degrees','1'),('sign_margin','1/8')):
        require(F(ss[key])==F(value),'Sign-design declaration changed: '+key)
    require(ss['rms_witness_rows_per_orthant']==12 and ss['numerical_trigonometric_evaluations']==0,
            'Repeated sign coverage or execution scope changed')
    sign_audit=loaded['seven_degree_sign_design_independent_audit.json']
    require(sign_audit['source_sha256'][relative(BASE/'seven_degree_sign_design.json')]==digest(BASE/'seven_degree_sign_design.json'),
            'Sign audit does not bind final author report')
    require(tuple(map(F,sign_audit['base_speeds']))==(F(5,8),F(5,4),F(5,2)) and
            sign_audit['X_selected_indices']==list(range(1,16,2)) and
            sign_audit['Y_selected_indices']==list(range(1,30,4)), 'Analytic design changed')
    require(sign_audit['original_sample_count']==200 and sign_audit['repeated_selected_count']==96 and
            sign_audit['rows_per_orthant']==12 and F(sign_audit['RMS_multiplicity_squared'])==F(3,50),
            'Sign-design RMS convention changed')
    for key,value in (('robust_sign_margin','1/8'),('declared_clock_error_seconds','1/10000'),
                      ('RMS_inverse_constant_squared','3200/27'),
                      ('same_record_compatible_diameter_multiplier_squared','12800/27'),
                      ('sup_degree_discrepancy_coefficient','163840/127'),
                      ('RMS_degree_discrepancy_coefficient','675840/127')):
        require(F(sign_audit[key])==F(value),'Audited inverse modulus changed: '+key)
    require(sign_audit['fixed_outer_hardware_and_rotors_required'] is True and
            sign_audit['conditional_seven_degree_joint_inner_injectivity'] is True and
            sign_audit['covers_entire_old_separated_rotor_class'] is False and
            sign_audit['full18_recovery_proved'] is False and sign_audit['iterative_solver_executed'] is False,
            'Independent sign-design scope changed')

    env=loaded['seven_degree_response_envelopes.json']
    ea=loaded['seven_degree_response_envelopes_independent_audit.json']
    lower=(F(32,175),F(294912,3129875),F(2717908992,43470833875))
    upper=(F(3168,721),F(3740,707),F(16940,3609))
    for report in (env,ea):
        require(report['raw_response_upper']==[49,44,56] and report['source_relative_upper']==[125,112,143],
                'Seven-degree response upper envelopes changed')
        require(tuple(map(F,report['common_weight_lower']))==lower and
                tuple(map(F,report['common_weight_upper']))==upper,'Common-response weights changed')
        require(report['general_seven_degree_inverse_proved'] is False,'Response envelope overclaims general inverse')
    require(ea['author_report_sha256']==digest(BASE/'seven_degree_response_envelopes.json'),
            'Envelope audit does not bind final author report')
    require(env['common_factor']=='Phi=1/(G3*v3^3)' and
            tuple(map(F,env['common_factor_bounds']))==(F(512,1331),F(446192623331875,11132555231232)),
            'Shared factor declaration changed')
    require(tuple(map(F,env['formal_increment']))==(F(1,100),F(-1,4000),F(0)) and
            F(env['formal_cone_margin'])==F(1789,3535000)>0 and
            F(env['independent_window_margin'])==F(-6077,218750)<0,
            'Abstract mixed-sign improvement changed')
    require(env['joint_covariance_proved'] is False and ea['full18_recovery_proved'] is False,
            'Scalar-envelope scope changed')
    cone=loaded['finite_lag_response_cones.json']
    require(cone['independent_polytope_comparisons']==24 and cone['observations_instantiated']==0,
            'Abstract finite-lag support evidence changed')
    cone_audit=loaded['finite_lag_response_cones_independent_audit.json']
    require(cone_audit['optical_source_binding_proved'] is False and
            cone_audit['independent_vertex_counts']==[25,8,0,2,4,28] and
            cone_audit['shared_fixture_vertex_count']==25,
            'Independent exact-polytope evidence or source-binding scope changed')
    research=loaded['sign_injectivity_research.json']
    require(research['primary_doi']=='10.1007/s10208-014-9239-3' and
            research['primary_fulltext_url']=='https://arxiv.org/html/1311.5493v2',
            'Verified primary sign-injectivity source changed')
    require(research['direction_signs_checked']==80 and research['missing_orthant_null_matrices']==8 and
            research['additional_zero_safe_null_matrices']==6 and research['observations_instantiated']==0,
            'Qualitative sign-class controls changed')
    triangular=loaded['seven_degree_triangular_readout.json']
    require(tuple(map(F,triangular['nominal_rotors']))==(F(5,8),F(5,4),F(5,2)) and
            triangular['nominal_phases']==[0,0,0] and triangular['exact_grid']=='t_k=k/20' and
            triangular['y_indices_in_solution_order']==[0,8,4,2] and triangular['x_index']==2,
            'Exact nominal triangular design changed')
    require(triangular['unknown_coordinates']==['A1','A2','A3','pX','pY'] and
            triangular['supplied_coordinate_count']==13 and
            tuple(map(F,triangular['wedge_sine_error_multipliers']))==(F(1),F(4901),F(64701043,3)),
            'Triangular unknowns or error propagation changed')
    require(triangular['ideal_halvings']==38 and triangular['ideal_scalar_query_cap']==114 and
            triangular['finite_arithmetic_halvings']==40 and triangular['finite_arithmetic_scalar_query_cap']==120,
            'Ideal and finite-arithmetic oracle-query bounds must stay distinct')
    for key in ('finite_arithmetic_width_and_source_error','returned_sine_rounding_bound','degree_conversion_rounding_bound'):
        require(F(triangular[key])==F(1,2**60),'Triangular certified arithmetic tolerance changed: '+key)
    require(F(triangular['finite_arithmetic_common_error_coefficient'])==F(2035,192) and
            triangular['nominal_constructive_algorithm_theorem'] is True and
            triangular['optical_algorithm_executed'] is False and
            triangular['neighboring_rotor_box_algorithm_proved'] is False and
            triangular['blind_full18_recovery_proved'] is False,
            'Triangular constructive theorem scope changed')
    ta=loaded['seven_degree_triangular_readout_independent_audit.json']
    require(ta['source_sha256'][relative(BASE/'seven_degree_triangular_readout.json')]==digest(BASE/'seven_degree_triangular_readout.json'),
            'Triangular independent audit does not bind final author report')
    require(ta['generic_scalar_cases']==120 and ta['generic_outside_image_cases']==4 and
            ta['generic_perturbed_triangular_cases']==4 and ta['generic_clipped_stages']==6,
            'Independent generic scalar/triangular coverage changed')

    current_files={p:digest(ROOT/p) for p in sorted(files)}
    manifest=dict(date='2026-09-27',status='PASS',
        phase='seven_degree_finite_sign_inner_inverse_and_correlated_response_cones',
        prior_snapshots=prior['prior_snapshots']+[dict(path=relative(PREVIOUS),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=dict(cover,unchanged=True),
        frozen_v7_cover_driver=dict(path=cover_driver,sha256=old_sources[cover_driver],unchanged=True),
        reports=reports,files=current_files,report_checks=sum(REPORT_COUNTS.values()),
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=current_files[p]) for p in sorted(LIVING)},
        retained_five_degree_contraction=dict(scope=prior['conditional_inverse_range_unchanged'],unchanged=True),
        new_seven_degree_conditional_inner_inverse=dict(proved=True,
            unknown_inner_coordinates=['ax1','ax2','ax3','bm_px','bm_py'],supplied_outer_coordinate_count=13,
            compared_endpoints_have_same_hardware_rotors_and_physical_order=True,
            wedge_angle_degrees=[-7,7],all_native_glass_geometry_beam_source_ranges_retained=True,
            finite_sign_design_required=True,entire_old_separated_rotor_class_proved=False,
            X_sign_coverage_suffices_for_five_coordinate_uniqueness=True,
            both_axes_sign_coverage_gives_two_source_stability=True,
            sign_margin='1/8',nominal_speeds=['5/8','5/4','5/2'],phase_radius_degrees='1',
            sup_frequency_radius='1/250',RMS_frequency_radius='1/2000',
            original_sample_count=200,RMS_witness_rows_per_orthant=12,
            clock_error_allowance_seconds='1/10000',clock_array_numerically_audited=False,
            sup_modulus='||Delta p||_infinity + (d/400)||Delta sin(ax)||_1 <= (8/3) R_sup',
            RMS_modulus='||Delta p||_infinity + (d/400)||Delta sin(ax)||_1 <= (8/3)sqrt(50/3) R_RMS <= 11 R_RMS',
            compatible_pair_same_record_error_factor='2',
            candidate_vs_compatible_error='rho+eta, using certified residuals in the same position norm',
            physical_fit_existence_proved=False,robust_rotor_box_algorithm_proved=False,numerical_inverse_executed=False),
        nominal_seven_degree_triangular_algorithm=dict(proved=True,
            exact_nominal_speeds=['5/8','5/4','5/2'],exact_phases=[0,0,0],exact_sample_grid='t_k=k/20',
            Y_row_indices_in_solve_order=[0,8,4,2],X_source_row_index=2,
            unknown_coordinates=['ax1','ax2','ax3','bm_px','bm_py'],supplied_outer_coordinate_count=13,
            scalar_clipped_monotone_inversions=3,affine_source_computations=2,
            full_search_interval_wedge_degrees=[-7,7],initial_basin_required=False,
            original_scalar_evaluation_oracle_required=True,uncertain_comparisons_admit_tolerance_stopping=True,
            ideal_source_arithmetic=dict(halvings_per_scalar=38,scalar_enclosure_requests_at_most=114),
            finite_arithmetic=dict(halvings_per_scalar=40,scalar_enclosure_requests_at_most=120,
                query_width_source_error_returned_sine_rounding_and_degree_rounding='2^-60',
                common_error_coefficient='2035/192'),
            noiseless_compatible_parameter_error_upper=dict(each_wedge_degrees='1/1000',each_source_position='1/1000'),
            known_hardware_and_data_arithmetic_precision_assumed=True,
            useful_noise_bound_demonstrated=False,bit_complexity_or_wall_clock_bound_proved=False,
            extended_to_neighboring_rotor_boxes=False,algorithm_implemented_on_optical_model=False,
            optical_inverse_iterations_executed=0),
        response_envelopes=dict(raw_effective_sine_response_over_distance_upper=[49,44,56],
            source_relative_response_upper=[125,112,143],
            common_factor='Phi=1/(G*v3^3)',common_factor_bounds=env['common_factor_bounds'],
            common_weight_lower=list(map(str,lower)),common_weight_upper=list(map(str,upper)),
            mixed_sign_scalar_necessary_inequalities=True,all18_unknowns_may_remain_in_prior_boxes=True,
            domain_restricted_to_seven_degree_wedges=True,abstract_support_is_not_physical_attainability=True),
        generic_finite_lag_support=dict(exact_rational_relaxation_support=True,
            common_factor_preserved_through_integration=True,direct_column_bounds_intersected=True,
            maximum_piecewise_support_candidates=8,shared_synchronized_increment_retained=True,
            optical_source_bounds_verified_by_generic_kernel=False,observations_instantiated=0,
            strict_lag_exclusion_executed=False,full18_confinement_proved=False),
        verified_primary_research=dict(doi=research['primary_doi'],fulltext=research['primary_fulltext_url'],
            downloaded_primary_material_source_hashed=True,
            whole_sign_class_injectivity_connection=True,nonzero_four_coordinate_direction_signs=80,
            all_eight_strict_orthants_sharp_only_for_unrestricted_positive_magnitude_strict_row_class=True,
            exact_zero_rows_can_supply_other_injective_designs=True,
            primary_generalized_polynomial_theorem_applied_to_optical_map=False,
            bounded_magnitude_secant_LP_proposed=True,actual_optical_secant_LP_executed=False),
        prior_symbolic_source_compilation=prior['full200_symbolic_compilation'],
        prior_exact_native_seven_degree_bounds=prior['exact_native_seven_degree_bounds'],
        scope=dict(generic_numerical_controls=True,exact_scalar_and_integer_quadrant_proofs=True,
            optical_records_instantiated=0,optical_states_evaluated=0,optical_expression_evaluations=0,
            optical_Taylor_enclosures=0,optical_derivative_boxes=0,optical_forward_calls=0,
            optical_contractor_visits=0,optical_inverse_iterations=0,numerical_trigonometric_evaluations=0,
            numerical_optical_path_executed=False,new_components_integrated_into_frozen_v7_cover=False,
            actual_canonical_covariance_positivity_proved=False,physical_witness_demonstrated=False),
        broad_full18_inverse='OPEN',general_seven_degree_inverse='OPEN',
        transmitted_fifteen_degree_inverse='OPEN',useful_global_runtime='OPEN',goal_completed=False,
        established=[
            'Actual positive seven-degree screen responses and finite sign coverage yield a global endpoint inverse modulus for three wedges and two sources at the same supplied thirteen-coordinate fiber.',
            'Exact quadrant reduction and perturbation bounds establish nonempty native six-dimensional rotor boxes with both-axis sign coverage, including twelve witnesses per orthant for a deterministic RMS modulus.',
            'At the exact nominal rotor design, triangular zero patterns yield a constructive inner theorem with three whole-interval scalar bisections and two affine source steps, conditional on a validated original-function oracle.',
            'New actual response upper envelopes and common-factor weights give sharper mixed-sign finite-lag necessary inequalities without fixing the eighteen unknown physical coordinates.',
            'An exact generic polytope support primitive preserves common response and synchronized rotor factors; independent optical source validity remains an explicit premise.',
            'Verified primary sign-vector literature clarifies the whole-sign-class argument and its limits; exact zero-row designs and bounded correlated magnitudes are retained rather than imposing an unjustified optical necessity claim.',
        ],
        prior_art_explicitly_credited=[
            'The v10 seven-degree branch, source-gain and effective-sine response theorems supply the original physical derivative premises.',
            'The old September17 affine source projection and finite-lag separators, and September18 synchronized-rotor ordering obstruction, remain prior work.',
            'The earlier five-degree separated-design contraction is preserved; finite sign coverage gives a different full-record theorem and does not certify the old compressed five-feature covariance.',
            'Muller et al., DOI 10.1007/s10208-014-9239-3, supplies verified primary sign-vector context; its generalized-polynomial hypotheses are not asserted for the canonical optical response.',
        ],
        limits=[
            'The new seven-degree inner theorem fixes thirteen supplied coordinates and requires finite sign coverage; it is not a blind full18 theorem or a result for all separated rotor settings.',
            'Injectivity and compatible-set diameter bounds neither establish existence of a physical fit nor provide a fast implemented recovery algorithm.',
            'The triangular algorithm uses exact nominal rotor zeros and supplied hardware; its 120 scalar-oracle request bound is not an executed optical solver, bit-complexity bound or robust-box algorithm.',
            'No optical numerical point, record, expression, derivative box, contractor, inverse iteration or floating-point clock was evaluated.',
            'Generic finite-lag extremizers belong to an outer relaxation, not necessarily to the physical model; whole-cell optical input bounds and strict data separation remain unexecuted obligations.',
            'Source positivity does not settle mixed-coordinate covariance, global source/hardware recovery, zero-wedge full18 ambiguities or broad native-prior confinement.',
            'All earlier snapshots, report bindings and frozen coverage drivers remain unchanged; no new component is inserted into the frozen v7 coverage algorithm.',
        ])
    for name,sha in {**old_sources,**old_reports,**prior_bindings,**current_files}.items():
        require(digest(ROOT/name)==sha,'Input changed during snapshot creation: '+name)
    for report in reports:
        require(digest(ROOT/report['path'])==report['sha256'],'New report changed during snapshot creation')
    require(digest(ROOT/cover['path'])==cover['sha256'],'Five-degree cover changed during packaging')
    with output.open('x',encoding='utf-8') as stream:stream.write(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),report_checks=manifest['report_checks'],
        current_files=len(current_files),old_reports_preserved=len(old_reports),
        old_files_preserved=len(old_sources),prior_snapshots_preserved=len(prior_bindings),output=str(output))))


if __name__=='__main__':main()
