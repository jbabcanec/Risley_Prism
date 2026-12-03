"""Package v10 source covariance, normalized response and scalar bounds.

Read-only evidence validation followed by one new immutable JSON snapshot.
This script imports no optical model, evaluator, record or inverse driver.
Run only after all reports and the three living logs are final.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING={'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
PREVIOUS=BASE/'seven_degree_taylor_covariance_manifest_v9.json'
PREVIOUS_SHA='5aca2a9389fda74c07fdf3f86f2b15cd2e53df806102af84b6c432fbf07096fe'
REPORT_COUNTS={
    'source_covariance_certificate_control.json':57,
    'source_covariance_certificate_independent_audit.json':45,
    'seven_degree_covariance_source_control.json':38,
    'seven_degree_covariance_source_independent_audit.json':50,
    'source_normalized_response.json':45,
    'source_normalized_response_independent_audit.json':27,
    'seven_degree_gain_refinement.json':42,
    'seven_degree_gain_independent_audit.json':62,
    'seven_degree_response_ratios.json':75,
    'seven_degree_response_ratios_independent_audit.json':55,
}
ZERO_FIELDS=(
    'optical_values','optical_records','optical_states','optical_dag_evaluations',
    'optical_graphs_constructed','optical_records_instantiated','optical_states_evaluated',
    'optical_expression_evaluations','optical_forward_calls','optical_contractor_visits',
    'optical_Taylor_enclosures','optical_derivative_boxes','optical_inverse_iterations',
    'actual_optical_data_or_expressions_evaluated',
)


def require(condition,label):
    if not condition:raise ValueError(label)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def relative(path):return path.relative_to(ROOT).as_posix()
def read_json(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    output=BASE/'seven_degree_response_manifest_v10.json'
    if output.exists():raise FileExistsError('Snapshot exists; use a new version')
    require(len(REPORT_COUNTS)==10 and all(type(n) is int and n>0 for n in REPORT_COUNTS.values()),
            'All ten final report names/counts must be set before execution')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v9 snapshot changed')
    prior=read_json(PREVIOUS)
    require(len(prior['prior_snapshots'])==8,'Expected exactly v1-v8 before v9')
    snapshots=[];prior_bindings={}
    for entry in prior['prior_snapshots']:
        path=ROOT/entry['path']
        require(entry['preserved'] is True and digest(path)==entry['sha256'],entry['path'])
        require(entry['path'] not in prior_bindings,'Duplicate prior snapshot')
        snapshots.append(read_json(path));prior_bindings[entry['path']]=entry['sha256']
    snapshots.append(prior);prior_bindings[relative(PREVIOUS)]=PREVIOUS_SHA
    require(len(prior_bindings)==9,'Exactly nine earlier snapshots required')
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
        legacy_ratio=name=='seven_degree_response_ratios.json'
        count=report['checks'] if legacy_ratio else report['check_count']
        inventory=report['check_names'] if legacy_ratio else report['checks']
        require(type(count) is int and count==expected_count,
                'Unexpected final report count: '+name)
        require(isinstance(inventory,list) and len(inventory)==expected_count,
                'Report count differs from check inventory: '+name)
        bindings=report['sources'] if legacy_ratio else report['source_sha256']
        require(isinstance(bindings,dict) and bool(bindings),'Missing source bindings: '+name)
        for source,sha in bindings.items():
            require(isinstance(source,str) and digest(ROOT/source)==sha,
                    'Stale report source binding: '+name+' / '+str(source))
            files.add(source)
        zero_fields=[]
        for field in ZERO_FIELDS:
            if field in report:
                require(type(report[field]) is int and report[field]==0,'Optical execution: '+name+' / '+field)
                zero_fields.append(field)
        required_groups=(('optical_records','optical_states','optical_expression_evaluations'),
                         ('optical_records_instantiated','optical_states_evaluated','optical_expression_evaluations'),
                         ('actual_optical_data_or_expressions_evaluated','optical_derivative_boxes'))
        require(any(all(field in zero_fields for field in group) for group in required_groups),
                'Missing optical execution-scope counters: '+name)
        loaded[name]=report
        reports.append(dict(path=relative(path),sha256=digest(path),check_count=expected_count,
            verified_source_bindings=sorted(bindings),verified_zero_execution_fields=zero_fields))

    kernel=loaded['source_covariance_certificate_control.json']
    require(F(kernel['uncollected_diagonal_lower'])==F(-23,32) and
            F(kernel['proved_margin'])==F(1,8) and F(kernel['proved_L'])==3 and
            F(kernel['conditional_squared_contraction_factor'])==F(575,576) and
            kernel['correlated_varying_weights_and_ratios_proved'] is True and
            kernel['actual_optical_inverse_proved'] is False,'Generic shared-covariance result changed')
    ka=loaded['source_covariance_certificate_independent_audit.json']
    require(ka['optical_covariance_proved'] is False and ka['full18_recovery_proved'] is False,
            'Generic independent audit overclaims optical result')
    source=loaded['seven_degree_covariance_source_control.json']
    expected_shape=dict(coefficient_source_nodes=88560,covariance_source_nodes=189834,
                        physical_inputs=18,axis_samples=200)
    require(source['full200']==expected_shape,'Actual full200 symbolic source shape changed')
    require(source['generic_derivative_values_evaluated'] is True and
            source['covariance_positivity_proved'] is False and source['seven_degree_inverse_proved'] is False,
            'Actual covariance-source scope changed')
    sa=loaded['seven_degree_covariance_source_independent_audit.json']
    require(sa['actual_optical_source_construction_only'] is True and
            sa['actual_covariance_positivity_proved'] is False and sa['seven_degree_inverse_proved'] is False,
            'Independent original-source scope changed')
    normalized=loaded['source_normalized_response.json']
    require(F(normalized['generic_certified_m_lower'])==F(1,16) and
            F(normalized['generic_old_window_eta_squared'])==F(2048,289) and
            normalized['native_seven_degree_covariance_or_normalized_criterion_verified'] is False and
            normalized['exact_old_fiber_projection_claimed_new'] is False and
            normalized['full18_recovery_proved'] is False,'Normalized-response result or scope changed')
    na=loaded['source_normalized_response_independent_audit.json']
    require(F(na['generic_certified_margin'])==F(1,16) and F(na['generic_certified_lipschitz'])==F(1,3) and
            na['source_clipping_transitions_present'] is True and
            na['optical_whole_region_criterion_verified'] is False and na['full18_recovery_proved'] is False,
            'Independent normalized-response scope changed')
    gain=loaded['seven_degree_gain_refinement.json'];ga=loaded['seven_degree_gain_independent_audit.json']
    exact_gain=F(1391569403904,3569540986655)
    require(F(gain['exact_three_prism_gain_lower'])==exact_gain and
            F(ga['exact_three_prism_gain_lower'])==exact_gain and
            F(gain['simple_three_prism_gain_lower'])==F(3,8),'Exact source-gain floor changed')
    require(tuple(map(F,gain['per_prism_source_gain_lower']))==(F(3072,3577),F(55296,69445),F(57344,100589)),
            'Stage gain floors changed')
    require(F(gain['exact_fixed_wedge_source_noise_multiplier'])==1/exact_gain and
            F(gain['simple_fixed_wedge_source_noise_multiplier'])==F(8,3) and
            F(ga['physical_source_noise_multiplier'])==1/exact_gain,'Physical source-noise units changed')
    for field,value in (('final_outgoing_vertical_lower',F(2,5)),('atan_argument_upper',F(21,5))):
        require(F(gain[field])==value and F(ga[field])==value,'Gain declaration changed: '+field)
    require(F(gain['normalized_atan_source_slope_lower'])==F(1,50) and
            F(gain['sharper_normalized_atan_source_slope_lower'])==F(75,3728) and
            F(ga['normalized_source_atan_derivative_floor'])==F(1,50) and
            F(ga['sharper_normalized_source_atan_derivative_floor'])==F(75,3728),
            'Normalized z=p/d slope floor changed')
    positions=('5/32','3673/7680','2241937/2150400','64651067/17203200')
    require(tuple(map(F,gain['normalized_position_caps']))==tuple(map(F,positions)) and
            tuple(map(F,ga['normalized_position_caps']))==tuple(map(F,positions)),
            'Signed-position envelope declaration changed')
    require(gain['full_native_seven_degree_branch_scope'] is True and gain['all_real_times'] is True and
            gain['coupled_wedge_inverse_proved'] is False and gain['full18_inverse_proved'] is False and
            ga['coupled_inverse_proved'] is False and ga['full18_inverse_proved'] is False,
            'Scalar theorem scope changed')
    require(ga['author_report_sha256']==digest(BASE/'seven_degree_gain_refinement.json'),
            'Gain audit does not bind final author report')
    ratios=loaded['seven_degree_response_ratios.json']
    ratio_audit=loaded['seven_degree_response_ratios_independent_audit.json']
    ratio_floors=(F(96,4375),F(1152,48125),F(26112,529375))
    require(tuple(map(F,ratios['response_ratio_floors']))==ratio_floors and
            all(value>F(1,50) for value in ratio_floors),'Physical effective-sine response floors changed')
    minima=dict(A2=F(254441107,6236160),B2=F(401794577,31570560),
        l1=F(565155915749,129313013760),l2=F(20816729,3157056),l3=F(1249903,71680))
    require({k:F(v) for k,v in ratios['affine_envelope_minima'].items()}==minima,
            'Response lever whole-geometry minima changed')
    require(ratios['joint_covariance_proved'] is False and ratios['seven_degree_inverse_proved'] is False,
            'Positive scalar response ratios overclaimed as joint inverse')
    require(F(ratio_audit['actual_effective_sine_response_ratio_lower'])==F(1,50) and
            F(ratio_audit['effective_sine_response_over_distance_lower'])==F(3,400) and
            {k:F(v) for k,v in ratio_audit['contact_absolute_upper'].items()}==dict(C=F(3,5),D=F(1,5)) and
            tuple(map(F,ratio_audit['normalized_lever_lower']))==(F(2,25),F(3,25),F(17,50)),
            'Independent response/lever declarations changed')
    require(ratio_audit['finite_lag_requires_componentwise_order'] is True and
            ratio_audit['optical_inverse_or_covariance_proved'] is False and
            ratio_audit['full18_recovery_proved'] is False,
            'Independent scalar-response scope changed')

    current_files={p:digest(ROOT/p) for p in sorted(files)}
    manifest=dict(date='2026-09-27',status='PASS',
        phase='seven_degree_shared_covariance_normalized_response_and_physical_scalar_bounds',
        prior_snapshots=prior['prior_snapshots']+[dict(path=relative(PREVIOUS),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=dict(cover,unchanged=True),
        frozen_v7_cover_driver=dict(path=cover_driver,sha256=old_sources[cover_driver],unchanged=True),
        reports=reports,files=current_files,report_checks=sum(REPORT_COUNTS.values()),
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=current_files[p]) for p in sorted(LIVING)},
        full200_symbolic_compilation=dict(expected_shape,nonlinear_inputs=14,affine_inputs=4,
                                         observation_inputs=0,physical_values_assigned=0),
        exact_native_seven_degree_bounds=dict(source_gain_strict_lower=str(exact_gain),
            simple_source_gain_strict_lower='3/8',source_gain_strict_upper='1331/512',
            last_outgoing_vertical_strict_lower='2/5',atan_argument_absolute_upper='21/5',
            normalized_source_atan_strict_lower='75/3728',rounded_normalized_source_atan_strict_lower='1/50',
            normalized_source_coordinate='z=physical_source_position/workpiece_distance',
            physical_fixed_wedge_source_noise_multiplier_upper='8/3',
            physical_fixed_wedge_atan_source_noise_multiplier_upper='50',
            angular_sine_derivative_bounds=['512/1331','8/3'],all_real_times=True,
            arbitrary_rotors_for_scalar_bounds=True,native_source_width_cap='10',
            doubled_noise_comparison_requires_same_observed_record_and_fixed_hardware=True),
        effective_sine_response_bounds=dict(ratio='F_sj/(d*F_p)',
            strict_component_floors=list(map(str,ratio_floors)),strict_common_floor='1/50',
            scaled_feature_kappa_floor='1/(50*c_j), with caller-fixed positive c_j',
            normalized_lever_floors=['2/25','3/25','17/50'],
            effective_sine_response_over_distance_strict_lower='3/400',
            finite_lag_consequence_requires_componentwise_order=True,
            joint_covariance_positivity_proved=False),
        scope=dict(generic_numerical_controls=True,free_all_domain_scalar_identities=True,
            actual_optical_source_construction_only=True,optical_records_instantiated=0,
            optical_states_evaluated=0,optical_expression_evaluations=0,optical_Taylor_enclosures=0,
            optical_derivative_boxes=0,optical_forward_calls=0,optical_contractor_visits=0,
            optical_inverse_iterations=0,numerical_optical_path_executed=False,
            covariance_optical_adapter_integrated_into_frozen_v7_cover=False,
            optical_covariance_positive_margin_verified=False,
            optical_normalized_whole_region_criterion_verified=False,physical_witness_demonstrated=False),
        conditional_inverse_range_unchanged=prior['conditional_inverse_range_unchanged'],
        broad_full18_inverse='OPEN',general_seven_degree_inverse='OPEN',
        transmitted_fifteen_degree_inverse='OPEN',actual_canonical_covariance_positivity='OPEN',
        useful_global_runtime='OPEN',goal_completed=False,
        established=[
            'A generic exact shared-moment certificate collects denominator-cleared endpoint principal minors before Taylor enclosure, with a separately verified operator norm bound for conditional contraction.',
            'The original-source compiler constructs both-axis u,S,r associations and symbolic wedge derivatives with every physical input retained; zero wedges and speed collisions are not divided out.',
            'Source normalization removes source-estimator derivatives and gives a fixed-design whole-region criterion; its demonstrated covariance gains are abstract and data-dependent regional hypotheses remain explicit.',
            'Exact all-domain scalar bounds strengthen source gain, final outgoing vertical direction, normalized atan source slope and deterministic fixed-wedge source-noise constants through seven degrees.',
            'Positive all-domain backward response levers give an actual effective-sine response floor at every prism; this scalar result retains adverse source/beam/wedge signs without asserting joint monotonicity.',
        ],
        prior_art_explicitly_credited=[
            'The September17 affine source interval projection, geometry elimination and cofactor characterization are reused, not claimed as new completeness results.',
            'Source/angular reciprocity, exact affine transfer and the frozen seven-degree branch theorem supply the physical premises.',
            'The fixed-metric monotone-operator contraction principle and frozen generic Taylor/cofactor algebra are reused.',
        ],
        limits=[
            'No optical numerical expression, data record, derivative enclosure, covariance test, contractor or inverse run is executed in this phase.',
            'The generic covariance success and normalized-response examples are abstract; the source-only compiler supplies no optical matrix positivity or inverse theorem.',
            'Source-normalized strong monotonicity requires bounds on an entire convex region at a fixed supplied hardware/rotor fiber; near-fit-only or disconnected compatible-set bounds do not suffice.',
            'The optical compiler retains only the source intersection with the proved seven-degree rational box, and an outer search must retain the rest of the original prior.',
            'Native angle membership, additional source restrictions, physical acceptance and complete domain coverage remain separate obligations.',
            'Scalar source/wedge response positivity does not by itself prove joint covariance positivity, useful global runtime or blind recovery.',
            'The new covariance source/kernel is not integrated into the frozen v7 coverage driver; the prior five-degree inverse scope remains unchanged.',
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
