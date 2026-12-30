"""Independent archive-selection and full-18 artifact audit for frozen pilot.

Reads saved records and NPZ arrays only. It neither imports nor runs an optical
model or inverse solver. Valid unsuccessful protocol results pass the audit
with recovered=False. Physical interval arithmetic is not replayed here.
"""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'.codex-deps'))
FOLDER = ROOT/'experiments/results/full18_target_2026_09_16'
FROZEN_MANIFEST_SHA = '72237a1c923e41b8fceeb4253edea9864cf505a075b7d784ee0cd2ad23411241'
EXPECTED_CASES = [162450, 316177, 428374]
ALGORITHM = 'risley_lattice/physical_weak_dictionary.py'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def source_path(name):
    path = Path(name)
    return path if path.is_absolute() else ROOT/path


def physical_ok(record):
    if not isinstance(record, dict):
        return False
    if (record.get('status') != 'certified_admissible' or record.get('all_samples') is not True or
            record.get('n_points') != 1600 or record.get('retained_samples') != 1600):
        return False
    margins = record.get('margins', {})
    keys = ['tir', 'fwd', 'graze']+(['tan'] if 'tan' in margins else [])
    return all(isinstance(margins.get(k), (float, int)) and not isinstance(margins[k], bool)
               and math.isfinite(margins[k]) and margins[k] > 0 for k in keys)


def selection_audit(folder):
    manifest_path = folder/'physical_weak_pilot_manifest.json'
    manifest = load(manifest_path)
    checks = []

    def check(ok, label):
        checks.append(dict(check=label, passed=bool(ok)))

    check(sha(manifest_path) == FROZEN_MANIFEST_SHA, 'selection_manifest:frozen_sha256')
    check(manifest['frozen_before_new_optical_runs'] is True, 'selection_manifest:declared_prefreeze')
    check(manifest['selected_case_ids'] == EXPECTED_CASES, 'selection_manifest:declared_three_cases')
    check(sha(ROOT/ALGORITHM) == manifest['algorithm_source_sha256'], 'algorithm:frozen_source_hash')
    raw_path = Path(manifest['raw_source'])
    class_path = source_path(manifest['classification_source'])
    check(sha(raw_path) == manifest['raw_source_sha256'], 'raw_archive:sha256')
    check(sha(class_path) == manifest['classification_source_sha256'], 'physical_classification:sha256')
    valid, classification = set(), {}
    with class_path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            if row['physical']['status'] == 'certified_admissible':
                valid.add(row['case'])
            if row['case'] in EXPECTED_CASES:
                classification[row['case']] = dict(line=line_number, record=row)
    check(len(valid) == manifest['certified_admissible_population'], 'classification:admissible_count')
    excluded, exclusion_paths = {320811}, set()
    for evidence in manifest['exclusion_sources']:
        path = source_path(evidence['path'])
        exclusion_paths.add(path.resolve())
        check(sha(path) == evidence['sha256'], 'prior_evidence:sha256:'+evidence['path'])
        cases = set()
        for line in path.open(encoding='utf-8'):
            row = json.loads(line)
            if 'case' in row:
                cases.add(row['case'])
        check(len(cases) == evidence['case_ids_count'], 'prior_evidence:case_count:'+evidence['path'])
        excluded.update(cases)
    base = ROOT/'experiments/results/lisa_2026_09_10'
    expected_paths = {p.resolve() for p in base.glob('*.jsonl') if p.name != 'local_identifiability_all.jsonl'}
    expected_paths.update((base/sub/'cases.jsonl').resolve() for sub in ('full_replay_v1', 'relation_followup_v1'))
    check(exclusion_paths == expected_paths, 'selection:exclusion_file_set_matches_rule')
    check(sorted(excluded) == manifest['excluded_case_ids'], 'selection:excluded_case_ids')
    check(len(excluded) == manifest['excluded_case_ids_count'], 'selection:excluded_count')
    eligible, original_rows, targets = [], 0, {}
    with raw_path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            original_rows += 1
            case = row['case']
            if case in EXPECTED_CASES:
                targets[case] = dict(line=line_number, record=row)
            if case not in valid or case in excluded:
                continue
            x = row['trail'][-1].get('x18')
            if (x is None or len(x) != 18 or not all(math.isfinite(v) for v in x) or
                    min(abs(v) for v in x[3:6]) >= 0.01):
                continue
            key = f"physical-weak-pilot-v1:{row['seed0']}:{case}"
            eligible.append((hashlib.sha256(key.encode('ascii')).hexdigest(), case))
    eligible.sort()
    selected = [case for _, case in eligible[:3]]
    check(original_rows == manifest['original_rows'], 'selection:raw_count')
    check(len(eligible) == manifest['eligible_cases'], 'selection:eligible_count')
    check(selected == EXPECTED_CASES, 'selection:independent_hash_order')
    for entry in manifest['selected']:
        case = entry['case']; saved = targets[case]; row = saved['record']; final = row['trail'][-1]
        key = f"physical-weak-pilot-v1:{row['seed0']}:{case}"
        check(entry['selection_key'] == key and entry['selection_sha256'] == hashlib.sha256(key.encode('ascii')).hexdigest(), f'{case}:selection_key')
        check(entry['saved_final_x18'] == final['x18'], f'{case}:selection_saved_vector')
        check(entry['raw_extracted_line'] == saved['line'], f'{case}:raw_line')
        check(entry['source_member'] == row['source_member'] and entry['source_member_line'] == row['source_line'], f'{case}:archive_member_provenance')
        check(entry['saved_final_T'] == final['T'], f'{case}:saved_duration')
        weak = min(range(3), key=lambda i: abs(final['x18'][3+i]))
        check(entry['estimated_weak_prism'] == weak and entry['estimated_weak_abs_angle_deg'] == abs(final['x18'][3+weak]), f'{case}:estimated_weak_prism')
    report = dict(audit_passed=all(c['passed'] for c in checks), checks=checks,
                  original_rows=original_rows, eligible_cases=len(eligible), excluded_cases=len(excluded),
                  selected_case_ids=selected, frozen_manifest_sha256=sha(manifest_path),
                  physical_status_filter_uses_truth_derived_prior_evidence=True,
                  parameter_values_used_for_selection=False, stored_recovery_outcomes_used_for_selection=False,
                  independently_verified_selection=True)
    return report, manifest, targets, classification


def case_audit(folder, case, pilot, archived, classified):
    import numpy as np
    prefix = str(case)
    paths = {key: folder/(prefix+'.'+key+'.json') for key in ('manifest', 'solver', 'result', 'truth')}
    manifest, solver, result, truth_record = [load(paths[key]) for key in ('manifest', 'solver', 'result', 'truth')]
    checks = []

    def check(ok, label):
        checks.append(dict(check=label, passed=bool(ok)))

    for name, row in (('manifest', manifest), ('solver', solver), ('result', result), ('truth', truth_record)):
        check(row.get('case') == case and row.get('seed0') == archived['seed0'], name+':case_and_seed')
    check(classified['physical']['status'] == 'certified_admissible', 'classification:admissible')
    input_path = folder/manifest['input_npz']; input_hash = sha(input_path)
    check(input_hash == manifest['input_npz_sha256'] == result['input_npz_sha256'], 'input_npz:file_hash')
    check(sha(paths['truth']) == manifest['truth_sha256'] == result['truth_sha256'], 'separate_truth:file_hash')
    check(sha(paths['manifest']) == result['manifest_sha256'], 'case_manifest:file_hash')
    check(sha(paths['solver']) == result['solver_sha256'], 'solver_result:file_hash')
    check(Path(manifest['truth_file']).name == paths['truth'].name, 'manifest:truth_path')
    check(Path(result['inputs_npz']).name == input_path.name, 'result:input_path')
    check(manifest.get('native_tolerance') == result.get('native_tolerance') == 0.001, 'original_native_tolerance')
    check(manifest.get('n_points') == 1600 and manifest.get('time_limit') == 80., 'original_sample_protocol')
    check(truth_record['truth_native'] == classified['truth'] == result['truth_native'], 'truth:independent_classification_and_duplicate')
    truth = np.asarray(truth_record['truth_native'], dtype=np.float64)
    if truth.shape != (18,) or not np.isfinite(truth).all():
        raise ValueError('Invalid separately saved truth')
    with np.load(input_path, allow_pickle=False) as data:
        check(set(data.files) == {'x0', 'observations'}, 'input_npz:exact_keyset_no_truth')
        for key, shape in (('x0', (18,)), ('observations', (1600, 2))):
            array = data[key]; saved = manifest['arrays'][key]
            check(array.shape == shape and list(array.shape) == saved['shape'], key+':shape')
            check(str(array.dtype) == saved['dtype'] == 'float64' and bool(np.isfinite(array).all()), key+':finite_float64')
            check(hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == saved['sha256'], key+':bytes_hash')
            if key == 'x0':
                check(array.tobytes() == np.asarray(archived['trail'][-1]['x18'], dtype=np.float64).tobytes(), 'initial:independent_archive_bytes')
    check(manifest.get('original_archived_mse') == archived['trail'][-1]['mse'], 'manifest:original_mse')
    for origin, record in (('manifest', manifest), ('result', result)):
        check(record.get('selection_manifest') == 'physical_weak_pilot_manifest.json', origin+':selection_manifest_path')
        check(record.get('selection_manifest_sha256') == FROZEN_MANIFEST_SHA, origin+':selection_manifest_hash')
    check(manifest.get('pilot_case_ids') == EXPECTED_CASES, 'manifest:exact_pilot_cases')
    check(manifest.get('frozen_algorithm_sha256') == pilot['algorithm_source_sha256'], 'manifest:frozen_algorithm_hash')
    check(manifest.get('selection_uses_preexisting_truth_side_physical_classification') is True and
          manifest.get('selection_uses_true_parameter_values_or_stored_errors') is False, 'manifest:selection_scope')
    wrapper = 'experiments/physical_weak_pilot.py'
    check(result.get('pilot_supervisor_sha256') == manifest.get('source_hashes', {}).get(wrapper) == sha(ROOT/wrapper),
          'result:pilot_supervisor_hash')
    for origin, record in (('manifest', manifest), ('solver', solver)):
        check(bool(record.get('source_hashes')), origin+':source_hashes_present')
        for name, digest in record.get('source_hashes', {}).items():
            path = source_path(name)
            check(path.is_file() and sha(path) == digest, origin+':source_hash:'+name)
    check(solver.get('source_hashes', {}).get(ALGORITHM) == pilot['algorithm_source_sha256'], 'solver:frozen_dictionary_hash')
    check(manifest.get('truth_enters_worker') is False and solver.get('truth_read_by_worker') is False, 'worker:declared_truth_isolation')
    check(solver.get('all18_released') is True, 'worker:declared_all18_release')
    check(result.get('x18') == solver.get('x18'), 'result:solver_estimate_match')
    check(result.get('mse') == solver.get('mse'), 'result:solver_mse_match_without_model_replay')
    check((result.get('physical') or {}) == (solver.get('physical') or {}), 'result:physical_record_match')
    solution = solver.get('x18'); exact_errors = None; max_error = None; in_prior = False
    if solution is not None:
        x = np.asarray(solution, dtype=np.float64)
        if x.shape != (18,) or not np.isfinite(x).all():
            raise ValueError('Malformed saved native estimate')
        lower = np.array([-3.5]*3+[-18.]*6+[1.3]*3+[50., 2., -25., -25., -5., -5.])
        upper = np.array([3.5]*3+[18.]*6+[1.8]*3+[200., 15., 25., 25., 5., 5.])
        in_prior = bool(np.all(x >= lower) and np.all(x <= upper))
        exact_errors = [abs(F.from_float(float(a))-F.from_float(float(b))) for a, b in zip(x, truth)]
        max_error = max(exact_errors)
    below_tolerance = max_error is not None and max_error < F.from_float(0.001)
    physics = physical_ok(solver.get('physical'))
    recovered = bool(below_tolerance and physics and in_prior)
    check(result.get('error_vector') == (None if exact_errors is None else list(map(float, exact_errors))), 'result:all18_recomputed_errors')
    check(result.get('max_native_error') == (None if max_error is None else float(max_error)), 'result:recomputed_max_error')
    check(result.get('recovered') is recovered, 'result:recomputed_recovery_flag')
    if physics:
        check(not physical_ok(dict(solver['physical'], retained_samples=1599)), 'negative_control:partial_physics_not_counted')
    passed = all(c['passed'] for c in checks)
    return dict(case=case, audit_passed=passed, recovered=recovered,
                counted_recovery=bool(recovered and passed), valid_protocol_failure=bool(not recovered and passed),
                max_native_error=None if max_error is None else float(max_error),
                exact_native_error_vector=None if exact_errors is None else list(map(str, exact_errors)),
                exact_binary64_native_tolerance=str(F.from_float(0.001)), native_prior_contains_estimate=in_prior,
                full1600_physical_metadata_valid=physics, worker_timed_out=result.get('worker_timed_out'),
                worker_exit_code=result.get('worker_exit_code'), checks=checks,
                artifact_sha256={p.name: sha(p) for p in list(paths.values())+[input_path]},
                physical_certificate_arithmetic_replayed=False, deterministic_accuracy_certified=False)


def summary_audit(folder, cases):
    summary = load(folder/'physical_weak_pilot.results.json')
    checks = []

    def check(ok, label):
        checks.append(dict(check=label, passed=bool(ok)))

    check(summary.get('case_ids') == EXPECTED_CASES, 'summary:exact_pilot_cases')
    check(summary.get('selection_manifest_sha256') == FROZEN_MANIFEST_SHA, 'summary:frozen_selection_hash')
    check(summary.get('pilot_supervisor_sha256') == sha(ROOT/'experiments/physical_weak_pilot.py'), 'summary:supervisor_hash')
    check(summary.get('original_development_case_included') is False and summary.get('all_failed_trials_retained') is True,
          'summary:failure_preserved_development_excluded')
    check(summary.get('recovered_count') == sum(row['counted_recovery'] for row in cases), 'summary:independent_recovery_count')
    rows = summary.get('results', [])
    check([row.get('case') for row in rows] == EXPECTED_CASES, 'summary:result_case_order')
    for row in rows:
        result = load(folder/(str(row['case'])+'.result.json'))
        check(all(row.get(key) == result.get(key) for key in
                  ('case', 'recovered', 'max_native_error', 'mse', 'seconds', 'total_seconds', 'worker_timed_out')),
              str(row['case'])+':summary_saved_result_match')
    return dict(audit_passed=all(c['passed'] for c in checks), checks=checks,
                summary_sha256=sha(folder/'physical_weak_pilot.results.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=FOLDER)
    parser.add_argument('--selection-only', action='store_true')
    args = parser.parse_args(); started = time.monotonic(); folder = args.directory.resolve()
    output = folder/('physical_weak_pilot.selection_audit.json' if args.selection_only else 'physical_weak_pilot.audit.json')
    try:
        selection, pilot, targets, classification = selection_audit(folder)
        cases = [] if args.selection_only else [case_audit(folder, case, pilot, targets[case]['record'],
                    classification[case]['record']) for case in EXPECTED_CASES]
        summary = None if args.selection_only else summary_audit(folder, cases)
        passed = selection['audit_passed'] and all(c['audit_passed'] for c in cases) and (summary is None or summary['audit_passed'])
        report = dict(audit_passed=passed, selection=selection, cases=cases, summary=summary,
                      counted_recoveries=sum(c['counted_recovery'] for c in cases) if passed else 0,
                      valid_protocol_failures=sum(c['valid_protocol_failure'] for c in cases),
                      prior_saved_recoveries=501,
                      combined_saved_recoveries=501+sum(c['counted_recovery'] for c in cases) if passed and cases else None,
                      admissible_remaining=15759-501-sum(c['counted_recovery'] for c in cases) if passed and cases else None,
                      selection_only=args.selection_only, seconds=time.monotonic()-started,
                      script_sha256=sha(Path(__file__)), forward_model_evaluations=0, inverse_solver_runs=0,
                      physical_certificate_arithmetic_replayed=False,
                      scope='Three preselected weak-estimate cases, filtered by prior truth-derived physical classification; no population rate or noisy accuracy claim')
    except Exception as error:
        report = dict(audit_passed=False, counted_recoveries=0, error=repr(error),
                      seconds=time.monotonic()-started, forward_model_evaluations=0, inverse_solver_runs=0)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: report.get(k) for k in ('audit_passed', 'counted_recoveries', 'valid_protocol_failures',
          'combined_saved_recoveries', 'admissible_remaining', 'seconds', 'error')}), flush=True)
    return 0 if report['audit_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
