"""Freeze v9 generic Taylor, restricted optical source, and covariance work.

Packaging only: read existing reports/source hashes, never import or execute
an optical model, expression evaluator, derivative, record or inverse driver.
Run only after the three living logs have reached their approved final state.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'experiments/results/universal_attack_2026_09_27'
LIVING = {'DIARY.md','HANDOFF.md','paper/FINISH_LINE.md'}
PREVIOUS = BASE/'seven_degree_research_manifest_v8.json'
PREVIOUS_SHA = 'e5153b4ed054f133a7117c4661421083406ed0e618deb6c86e0e920ff182d74f'
REPORT_COUNTS = {
    'smooth_dag_taylor_control.json':60,
    'smooth_dag_taylor_independent_audit.json':45,
    'seven_degree_coefficients_control.json':43,
    'cofactor_taylor_control.json':32,
    'seven_degree_cofactor_taylor_control.json':26,
    'seven_degree_taylor_independent_audit.json':42,
    'seven_degree_source_covariance.json':38,
    'seven_degree_source_covariance_independent_audit.json':40,
}
ZERO_FIELDS = (
    'optical_values','optical_records','optical_states','optical_dag_evaluations',
    'optical_graphs_constructed','optical_records_instantiated','optical_states_evaluated',
    'optical_expression_evaluations','optical_forward_calls','optical_contractor_visits',
    'optical_Taylor_enclosures','optical_derivative_boxes','optical_inverse_iterations',
)


def require(condition,label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    output = BASE/'seven_degree_taylor_covariance_manifest_v9.json'
    if output.exists():
        raise FileExistsError('Snapshot exists; use a new version')
    require(digest(PREVIOUS)==PREVIOUS_SHA,'Frozen v8 snapshot changed')
    prior = read_json(PREVIOUS)
    require(len(prior['prior_snapshots'])==7,'Expected exactly v1-v7 before v8')
    snapshots, prior_bindings = [], dict()
    for entry in prior['prior_snapshots']:
        path = ROOT/entry['path']
        require(entry['preserved'] is True and digest(path)==entry['sha256'],entry['path'])
        require(entry['path'] not in prior_bindings,'Duplicate prior snapshot')
        snapshots.append(read_json(path));prior_bindings[entry['path']]=entry['sha256']
    snapshots.append(prior);prior_bindings[relative(PREVIOUS)]=PREVIOUS_SHA
    require(len(prior_bindings)==8,'Exactly eight earlier snapshots required')

    revised_note = 'paper/FINITE_FEASIBLE_SADDLE_ESCAPE_2026_09_27.md'
    revision = prior['carried_forward_prior_note_revision']
    require(revision==snapshots[1]['explicitly_recorded_earlier_note_revision'][revised_note],
            'Historical note exception changed')
    old_sources, old_reports = {}, {}
    for snapshot in snapshots:
        for name,sha in snapshot['files'].items():
            if name in LIVING:
                continue
            if name==revised_note:
                sha=revision['current_sha256']
            require(digest(ROOT/name)==sha,'Frozen source changed: '+name)
            require(name not in old_sources or old_sources[name]==sha,'Conflicting frozen source binding: '+name)
            old_sources[name]=sha
        for report in snapshot['reports']:
            name,sha=report['path'],report['sha256']
            require(digest(ROOT/name)==sha,'Frozen report changed: '+name)
            require(name not in old_reports or old_reports[name]==sha,'Conflicting frozen report binding: '+name)
            old_reports[name]=sha
    cover = prior['frozen_five_degree_cover']
    require(digest(ROOT/cover['path'])==cover['sha256'],'Frozen five-degree cover changed')
    cover_driver = 'risley_lattice/profiled_cover_2026_09_27.py'
    require(cover_driver in old_sources,'Frozen v7 generic cover driver is not bound')

    files=set(LIVING)|{relative(Path(__file__))}
    reports,loaded=[],{}
    for name,expected_count in REPORT_COUNTS.items():
        path=BASE/name;report=read_json(path)
        require(report['status']=='PASS','Report did not pass: '+name)
        require(type(report['check_count']) is int and report['check_count']==expected_count,
                'Unexpected final check count: '+name)
        require(isinstance(report['checks'],list) and len(report['checks'])==expected_count,
                'Check inventory differs from count: '+name)
        bindings=report['source_sha256']
        require(isinstance(bindings,dict) and bool(bindings),'Missing current source bindings: '+name)
        for source,sha in bindings.items():
            require(isinstance(source,str) and digest(ROOT/source)==sha,'Stale report binding: '+name+' / '+str(source))
            files.add(source)
        recorded_zero_fields=[]
        for field in ZERO_FIELDS:
            if field in report:
                require(type(report[field]) is int and report[field]==0,'Optical execution outside scope: '+name+' / '+field)
                recorded_zero_fields.append(field)
        require(bool(recorded_zero_fields),'Report lacks execution-scope counters: '+name)
        if name=='smooth_dag_taylor_control.json':
            require(all(field in report for field in ('optical_records','optical_states','optical_dag_evaluations')),
                    'Generic backend scope counters missing')
        elif name in ('seven_degree_source_covariance.json','seven_degree_source_covariance_independent_audit.json'):
            require(all(field in report for field in ('optical_records','optical_states','optical_expression_evaluations')),
                    'Covariance scope counters missing')
        else:
            require(all(field in report for field in ('optical_records_instantiated','optical_states_evaluated','optical_expression_evaluations')),
                    'Derivative/source scope counters missing: '+name)
        reports.append(dict(path=relative(path),sha256=digest(path),check_count=expected_count,
            verified_source_bindings=sorted(bindings),verified_zero_execution_fields=recorded_zero_fields))
        loaded[name]=report

    backend=loaded['smooth_dag_taylor_control.json']
    require(type(backend['independent_oracle_probes']) is int and backend['independent_oracle_probes']==74,
            'Expected74 additional generic oracle probes')
    require(F(backend['reciprocal_taylor_lower'])==1 and F(backend['cofactor_taylor_surplus'])==F(3,64),
            'Generic Taylor example declarations changed')
    compiler=loaded['seven_degree_coefficients_control.json']
    expected_compiler=dict(full200_source_nodes=88560,full200_coefficient_rows=400,
        full200_guard_bindings=8416,full200_domain_operation_nodes=6812,
        full200_exit_branches=1200,nonlinear_inputs=14,affine_unknowns=4)
    for field,value in expected_compiler.items():
        require(type(compiler[field]) is int and compiler[field]==value,'Full200 compiler declaration: '+field)
    require(compiler['physical_existence_proved'] is False,'Compiler must not claim existence')
    generic_gate=loaded['cofactor_taylor_control.json']
    require(generic_gate['natural_cofactor_excludes'] is False and
        F(generic_gate['independent_coefficient_profile_lower'])==0 and
        F(generic_gate['strict_analytic_surplus_lower'])==F(1,64) and
        F(generic_gate['Taylor_surplus_lower'])>F(1,64),'Generic correlated Taylor comparison changed')
    optical=loaded['seven_degree_cofactor_taylor_control.json']
    require(optical['full200']==dict(source_nodes=88560,cofactor_nodes=139155,formal_inputs=814,rows=400),
            'Formal full200 composition counts changed')
    require(optical['numerical_optical_path_executed'] is False,'Optical Taylor path was executed')
    combined=loaded['seven_degree_taylor_independent_audit.json']
    require(combined['actual_optical_source_construction_only'] is True and
            combined['generic_numerical_controls'] is True,'Combined audit scope changed')
    covariance=loaded['seven_degree_source_covariance.json']
    covariance_audit=loaded['seven_degree_source_covariance_independent_audit.json']
    require(F(covariance['seven_degree_raw_mean_source_derivative_lower'])==F(1,2**21) and
        F(covariance['sharper_rational_source_derivative_lower'])==F(2048,2563893625) and
        F(covariance['source_derivative_upper'])==3 and covariance['source_bounds_strict'] is True,
        'Normalized raw-mean source margins changed')
    require(F(covariance_audit['exact_mean_source_lower'])==F(2048,2563893625),
            'Independent mean-source margin differs')
    for field in ('old_five_feature_Y_DC_automatically_positive',
        'generic_countermodel_is_a_native_optical_counterexample',
        'actual_canonical_covariance_positive_proved','seven_degree_inverse_proved','full18_recovery_proved'):
        require(covariance[field] is False,'Covariance scope overclaimed: '+field)
    for field in ('seven_degree_canonical_covariance_positive_proved',
        'generic_counterexample_claimed_native','full18_recovery_proved'):
        require(covariance_audit[field] is False,'Independent covariance scope overclaimed: '+field)

    current_files={p:digest(ROOT/p) for p in sorted(files)}
    manifest=dict(date='2026-09-27',status='PASS',
        phase='seven_degree_unclipped_coefficients_correlated_taylor_and_source_covariance',
        prior_snapshots=prior['prior_snapshots']+[
            dict(path=relative(PREVIOUS),sha256=PREVIOUS_SHA,preserved=True)],
        previous_immutable_sources_unchanged=sorted(old_sources),
        previous_reports_preserved=sorted(old_reports),
        carried_forward_prior_note_revision=revision,
        frozen_five_degree_cover=dict(cover,unchanged=True),
        frozen_v7_cover_driver=dict(path=cover_driver,sha256=old_sources[cover_driver],unchanged=True),
        reports=reports,files=current_files,
        living_log_updates={p:dict(previous_sha256=prior['files'][p],current_sha256=current_files[p])
                            for p in sorted(LIVING)},
        report_checks=sum(REPORT_COUNTS.values()),additional_generic_oracle_probes=74,
        full200_symbolic_compilation=dict(coefficient_nodes=88560,cofactor_nodes=139155,
            coefficient_rows=400,nonlinear_inputs=14,affine_unknowns=4,formal_data_inputs=800,
            total_formal_program_inputs=814,original_exit_branches=1200,
            domain_operation_nodes=6812,source_guard_bindings=8416),
        scope=dict(generic_numerical_controls=True,actual_optical_source_construction_only=True,
            optical_records_instantiated=0,optical_states_evaluated=0,
            optical_expression_evaluations=0,optical_Taylor_enclosures=0,
            optical_derivative_boxes=0,optical_forward_calls=0,optical_contractor_visits=0,
            optical_inverse_iterations=0,numerical_optical_path_executed=False,
            Taylor_optical_adapter_integrated_into_frozen_v7_cover=False,
            optical_positive_gap_demonstrated=False,physical_witness_demonstrated=False),
        normalized_raw_mean_source_derivative_bounds=dict(strict_lower='1/2097152',
            sharper_strict_lower='2048/2563893625',strict_upper='3',
            coordinate='z=source_position/workpiece_distance',
            supplied_outer_hardware_and_rotors=True,
            raw_Y_mean_replaces_old_fitted_Y_DC=True),
        conditional_inverse_range_unchanged=prior['conditional_inverse_range_unchanged'],
        broad_full18_inverse='OPEN',general_seven_degree_inverse='OPEN',
        transmitted_fifteen_degree_inverse='OPEN',
        actual_canonical_covariance_positivity='OPEN',useful_global_runtime='OPEN',goal_completed=False,
        established=[
            'A generic exact selected-output jet and Taylor interface retains complete source value domains, interval direction seeds and the correct half-second remainder.',
            'Correlated cofactor Taylor bounds exclude an abstract nonlinear shared-parameter family retained by both its natural cofactor range and independent-coefficient LP.',
            'A source-only compiler reconstructs original unclipped affine coefficients on the explicit rational seven-degree source intersection, retaining fourteen nonlinear and four native affine unknowns.',
            'Formal full200 composition preserves all400 uninstantiated target/allowance pairs and every original source domain; numerical optical entry points remain unexecuted.',
            'The raw-mean source readout has a proved normalized positive derivative floor; exact source elimination produces weighted covariance and correlated ratio-error matrices, including clipped-source pieces.',
            'An abstract determinant-orientation example shows why positive scalar response slopes and source affinity alone cannot prove fixed-preconditioner joint monotonicity.',
        ],
        prior_art_explicitly_credited=[
            'Existing second-order interval AD, exact ArithmeticDual and formal-series arithmetic precede this replayable generic interface.',
            'September17 already supplies correlated cofactor elimination and Taylor/mean-value exclusion ideas.',
            'The frozen seven-degree scalar proof supplies branch margins; the original affine transfer and source/angular reciprocity identities are reused.',
            'Ryu/Boyd strong-monotonicity principles and the previously inspected interval-Taylor contractor paper supply general methodology, not optical inverse hypotheses.',
        ],
        limits=[
            'Every evaluated new numerical example is abstract. Actual optical source work is symbolic and does not instantiate observations, rays or inverse candidates.',
            'The compiler covers only the source intersection with wedge tangents±1/8 and beam tangents±15/32; an outer search must retain the rest of the full prior.',
            'Native angular membership, added source restrictions and physical acceptance remain separate obligations; a formula upper witness does not discharge them.',
            'Analytic positive roots do not imply a wide natural interval pass will succeed; no useful optical derivative width or positive-gap runtime has been demonstrated.',
            'The new Taylor optical adapter is not integrated into the frozen v7 coverage driver; bounded source composition alone supplies no new fair-cover execution result.',
            'The raw Y mean is a changed fifth feature; positive pointwise source slopes do not automatically make the old fitted Y DC functional positive.',
            'The actual canonical source-weighted wedge covariance inequality remains unproved. Its generic orientation countermodel is not a native optical or200-time rotor example.',
            'The conditional five-degree inverse, full18 goal and seven/fifteen-degree inverse limits remain unchanged.',
        ])
    # Reject a source/report/log edit that races the read-only packaging pass.
    for name,sha in {**old_sources,**old_reports,**prior_bindings,**current_files}.items():
        require(digest(ROOT/name)==sha,'Input changed during snapshot creation: '+name)
    for report in reports:
        require(digest(ROOT/report['path'])==report['sha256'],'New report changed during snapshot creation')
    require(digest(ROOT/cover['path'])==cover['sha256'],'Five-degree cover changed during packaging')
    with output.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',reports=len(reports),report_checks=manifest['report_checks'],
        current_files=len(current_files),old_reports_preserved=len(old_reports),
        old_files_preserved=len(old_sources),prior_snapshots_preserved=len(prior_bindings),output=str(output))))


if __name__=='__main__':
    main()
