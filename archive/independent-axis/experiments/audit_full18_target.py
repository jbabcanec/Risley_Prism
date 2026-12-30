"""Independent read-only audit of a bounded full-18 archive recovery result.

Checks NPZ/truth/source hashes, all eighteen native errors, and the metadata
of the saved full-record physical check. It imports no forward model/solver
and does not replay physical interval arithmetic. A pass is an artifact and
numerical-recovery audit, not a new deterministic accuracy certificate.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'.codex-deps'))
DEFAULT_DIRECTORY = ROOT/'experiments/results/full18_target_2026_09_16'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physical_coverage_ok(physical):
    """Require the saved physical certificate to cover all 1600 samples."""
    if not isinstance(physical, dict):
        return False
    if (physical.get('status') != 'certified_admissible' or
            physical.get('n_points') != 1600 or physical.get('retained_samples') != 1600 or
            physical.get('all_samples') is not True):
        return False
    margins = physical.get('margins', {})
    keys = ('tir', 'fwd', 'graze')+ (('tan',) if 'tan' in margins else ())
    return all(isinstance(margins.get(key), (int, float)) and
               not isinstance(margins.get(key), bool) and
               math.isfinite(margins[key]) and margins[key] > 0
               for key in keys)


def audit(directory, case):
    import numpy as np
    started = time.monotonic()
    directory = Path(directory).resolve()
    prefix = str(case)
    manifest_path = directory/(prefix+'.manifest.json')
    solver_path = directory/(prefix+'.solver.json')
    result_path = directory/(prefix+'.result.json')
    archive_path = directory/'archive_target_audit.json'
    manifest, solver, result, archive = [json.loads(p.read_text(encoding='utf-8'))
                                         for p in (manifest_path, solver_path, result_path, archive_path)]
    problems, checks = [], []

    def check(condition, label):
        checks.append(dict(check=label, passed=bool(condition)))
        if not condition:
            problems.append(label)

    for label, record in (('manifest', manifest), ('solver', solver), ('result', result)):
        check(record.get('case') == case and record.get('seed0') == 424242, label+':case_and_seed')
    candidate = next(c for c in archive['candidates'] if c['case'] == case)
    inputs_path = directory/manifest['input_npz']
    truth_path = directory/manifest['truth_file']
    input_hash, truth_hash, solver_hash = sha(inputs_path), sha(truth_path), sha(solver_path)
    check(input_hash == manifest['input_npz_sha256'], 'input_npz:file_sha256')
    check(truth_hash == manifest['truth_sha256'], 'separate_truth:file_sha256')
    check(result.get('input_npz_sha256') == input_hash, 'result:input_npz_hash')
    check(result.get('solver_sha256') == solver_hash, 'result:solver_json_hash')
    check(result.get('manifest_sha256') == sha(manifest_path), 'result:manifest_hash')
    check(result.get('truth_sha256') == truth_hash, 'result:truth_hash')
    check(Path(result.get('inputs_npz', '')).name == inputs_path.name, 'result:inputs_npz_path')
    truth_record = json.loads(truth_path.read_text(encoding='utf-8'))
    check(truth_record.get('case') == case and truth_record.get('seed0') == 424242, 'separate_truth:case_and_seed')
    truth = np.asarray(truth_record['truth_native'], dtype=np.float64)
    if truth.shape != (18,) or not np.isfinite(truth).all():
        raise ValueError('Separate truth must be a finite native 18-vector')
    check(truth.tolist() == candidate['scoring_only_truth'], 'separate_truth:matches_independent_archive_record')
    check(result.get('truth_native') == truth.tolist(), 'result:truth_duplicate')
    with np.load(inputs_path, allow_pickle=False) as data:
        check(set(data.files) == {'x0', 'observations'}, 'input_npz:exact_keys_without_truth')
        arrays = {key: data[key].copy() for key in ('x0', 'observations')}
    array_hashes = {}
    for key, array in arrays.items():
        saved = manifest['arrays'][key]
        array_hash = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        array_hashes[key] = array_hash
        check(array_hash == saved['sha256'], key+':contiguous_bytes_sha256')
        check(list(array.shape) == saved['shape'], key+':manifest_shape')
        check(str(array.dtype) == saved['dtype'] == 'float64', key+':float64_dtype')
        check(bool(np.isfinite(array).all()), key+':finite')
    check(arrays['x0'].shape == (18,), 'initial:18_coordinates')
    check(arrays['observations'].shape == (1600, 2), 'observations:1600_by_2')
    initial_bytes = np.asarray(candidate['saved_initial_estimate'], dtype=np.float64).tobytes()
    check(arrays['x0'].tobytes() == initial_bytes, 'initial:matches_archived_estimate_bytes')
    if 'original_archived_mse' in manifest:
        check(manifest['original_archived_mse'] == candidate['saved_last_rung']['mse'], 'manifest:original_archived_mse')

    # Independently link the target-audit truth to its hashed classification row.
    classified = archive['sources']['classification']
    classification_path = Path(classified['path'])
    check(sha(classification_path) == classified['sha256'], 'archive_classification:file_sha256')
    classification_row = None
    with classification_path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if line_number == candidate['classification_line']:
                classification_row = json.loads(line)
                break
    check(classification_row is not None and classification_row['case'] == case and
          classification_row['truth'] == truth.tolist(), 'separate_truth:matches_hashed_classification_row')

    source_checks = []
    source_hashes = solver.get('source_hashes', {})
    check(bool(source_hashes), 'solver:source_hashes_present')
    for origin, hashes in (('solver', source_hashes), ('manifest', manifest.get('source_hashes', {}))):
        check(bool(hashes), origin+':source_hashes_present')
        for name, digest in hashes.items():
            path = Path(name)
            if not path.is_absolute():
                path = ROOT/path
            actual = sha(path) if path.is_file() else None
            check(actual == digest, origin+'_source:'+name)
            source_checks.append(dict(origin=origin, path=str(path), sha256=actual, expected=digest))
    check(manifest.get('truth_enters_worker') is False and solver.get('truth_read_by_worker') is False,
          'worker:declared_truth_isolation')
    check(solver.get('all18_released') is True, 'solver:declared_all18_release')

    solution = solver.get('x18')
    check(result.get('x18') == solution, 'result:matches_solver_estimate')
    check(result.get('physical') == solver.get('physical'), 'result:matches_saved_physical_check')
    tolerance = Fraction.from_float(0.001)  # Matches the original binary64 threshold.
    check(result.get('native_tolerance') == 0.001, 'result:original_native_tolerance')
    exact_errors, rounded_errors, maximum = None, None, None
    valid_solution = False
    if solution is not None:
        x = np.asarray(solution, dtype=np.float64)
        valid_solution = x.shape == (18,) and bool(np.isfinite(x).all())
        check(valid_solution, 'solution:finite_native_18_vector')
        if valid_solution:
            lower = np.array([-3.5]*3+[-18.]*6+[1.3]*3+[50., 2., -25., -25., -5., -5.])
            upper = np.array([3.5]*3+[18.]*6+[1.8]*3+[200., 15., 25., 25., 5., 5.])
            check(bool(np.all(x >= lower) and np.all(x <= upper)), 'solution:original_native_prior')
            exact_errors = [abs(Fraction.from_float(float(a))-Fraction.from_float(float(b)))
                            for a, b in zip(x, truth)]
            rounded_errors = list(map(float, exact_errors))
            maximum = max(exact_errors)
    below_tolerance = maximum is not None and maximum < tolerance
    physical_ok = physical_coverage_ok(solver.get('physical'))
    recovered = bool(valid_solution and below_tolerance and physical_ok)
    check(result.get('error_vector') == rounded_errors, 'result:all_18_error_values')
    check(result.get('max_native_error') == (None if maximum is None else float(maximum)), 'result:max_native_error')
    check(result.get('recovered') is recovered, 'result:recovery_boolean')

    # Read-only negative controls for the counting contract.
    if physical_ok:
        partial = dict(solver['physical'], retained_samples=1599)
        check(not physical_coverage_ok(partial), 'negative_control:partial_physics_not_counted')
        invalid = dict(solver['physical'], margins=dict(solver['physical']['margins'], tir=0))
        check(not physical_coverage_ok(invalid), 'negative_control:zero_margin_not_counted')
    return dict(audit_passed=not problems, case=case, seed0=424242,
                recovered_count=1 if recovered and not problems else 0,
                numerical_recovery_criteria_satisfied=recovered,
                all_18_below_native_tolerance=below_tolerance,
                full_1600_physical_metadata_valid=physical_ok,
                exact_native_error_vector=None if exact_errors is None else list(map(str, exact_errors)),
                rounded_native_error_vector=rounded_errors,
                exact_max_native_error=None if maximum is None else str(maximum),
                max_native_error=None if maximum is None else float(maximum),
                native_tolerance=0.001, exact_binary64_tolerance=str(tolerance),
                checks=checks, problems=problems, source_checks=source_checks,
                artifact_sha256={str(p.name): sha(p) for p in (manifest_path, solver_path, result_path, archive_path, inputs_path, truth_path)},
                input_array_sha256=array_hashes,
                audit_script_sha256=sha(Path(__file__)), seconds=time.monotonic()-started,
                forward_model_evaluations=0, optimizer_runs=0,
                physical_certificate_arithmetic_replayed=False, deterministic_accuracy_certified=False,
                scope='Saved artifact/provenance audit and independent full-18 error recount; physical coverage metadata checked without recomputing optical enclosures')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--directory', type=Path, default=DEFAULT_DIRECTORY)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.directory/(str(args.case)+'.audit.json')
    try:
        report = audit(args.directory, args.case)
    except Exception as error:
        report = dict(audit_passed=False, case=args.case, recovered_count=0,
                      error=repr(error), forward_model_evaluations=0, optimizer_runs=0)
    output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({key: report.get(key) for key in ('audit_passed', 'case', 'recovered_count',
          'max_native_error', 'full_1600_physical_metadata_valid', 'seconds', 'problems', 'error')}), flush=True)
    return 0 if report['audit_passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
