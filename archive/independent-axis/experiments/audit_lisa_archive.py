#!/usr/bin/env python3
"""Read Lisa's tar archive without extracting or executing its contents.

Reproduce the delivered tag/schema selection, retaining seed in the audit key,
then independently regenerate truth and check every selected rung. Writes new
audit artifacts only; never modifies the archive or existing sweep outputs.
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tarfile
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / '.codex-deps').is_dir():
    sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
from risley_lattice.model import case_at, NAMES, RG

RANK = {'atlas5': 0, 'atlas4': 1, 'atlas3': 2, 'atlas2': 3}


def rows(path, stats=None):
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.jsonl'):
                if stats is not None:
                    stats['ignored_members'] += 1
                continue
            parts = Path(member.name).name.removeprefix('sweep_').removesuffix('.jsonl').split('_')
            tag = '_'.join(parts[1:-1])
            if stats is not None:
                stats['files_' + tag] += 1
            with archive.extractfile(member) as stream:
                for line_number, line in enumerate(stream, 1):
                    try:
                        row = json.loads(line)
                        key = (row['exp'], row.get('seed0', 424242), row['case'], row.get('snr'))
                    except (ValueError, TypeError, KeyError):
                        if stats is not None:
                            stats['malformed_or_missing_identity'] += 1
                        continue
                    yield tag, member.name, line_number, row, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dest = args.output / 'raw_audit.json'
    failures_path = args.output / 'unresolved_cases.jsonl'
    if dest.exists() or failures_path.exists():
        raise SystemExit('Refusing to overwrite previous audit outputs; choose a new directory.')

    counts = Counter()
    tags = Counter()
    seeds = Counter()
    experiments = Counter()
    schemas = Counter()
    selected = {}
    conflicts = []
    n = 0
    for tag, member, line, row, key in rows(args.archive, counts):
        n += 1
        tags[tag] += 1
        seeds[str(key[1])] += 1
        experiments[str((key[0], key[3]))] += 1
        trail = row.get('trail') or []
        schemas[tuple(sorted(trail[0])) if trail else ()] += 1
        if tag not in RANK:
            counts['unselected_tag_rows'] += 1
            continue
        if trail and 'x18' not in trail[0]:
            counts['missing_x18_field_rejected'] += 1
            continue
        order = (RANK[tag], member, line)
        complete = bool(trail) and all('min_cycles' in rung for rung in trail)
        previous = selected.get(key)
        if previous is not None:
            counts['duplicate_rows'] += 1
            if previous[2] != row.get('T_solved'):
                counts['duplicate_T_solved_disagreements'] += 1
                if len(conflicts) < 20:
                    conflicts.append({'key': key, 'previous_source': previous[0],
                                      'current_source': order, 'previous_T': previous[2],
                                      'current_T': row.get('T_solved')})
        if previous is None or order < previous[0]:
            selected[key] = (order, complete, row.get('T_solved'))
        if n % 100000 == 0:
            print(f'inventory: {n:,} rows, {len(selected):,} unique identities', flush=True)

    # The delivered merge omits seed. Check whether that changes any identity.
    cross_seed = 0
    if len(seeds) > 1:
        legacy = {}
        for exp, seed, case, snr in selected:
            k = (exp, case, snr)
            if k in legacy and legacy[k] != seed:
                cross_seed += 1
            legacy[k] = seed

    complete_keys = {k for k, v in selected.items() if v[1]}
    first_success = Counter()
    class_counts = Counter()
    class_combos = Counter()
    selected_tags = Counter()
    check = Counter()
    max_err_difference = 0.0
    max_success_error = 0.0
    examples = []
    errors = np.empty((len(complete_keys), 18), dtype=np.float64)
    success_n = 0
    fields = Counter()
    distinct_final_how = Counter()
    input_case_min = None
    input_case_max = None
    reviewed = 0
    with failures_path.open('x', encoding='utf-8') as failures:
        for tag, member, line, row, key in rows(args.archive):
            choice = selected.get(key)
            if key not in complete_keys or choice[0] != (RANK.get(tag, 999), member, line):
                continue
            reviewed += 1
            selected_tags[tag] += 1
            case_id = int(key[2])
            input_case_min = case_id if input_case_min is None else min(input_case_min, case_id)
            input_case_max = case_id if input_case_max is None else max(input_case_max, case_id)
            truth = case_at(case_id, int(key[1]))
            trail = row['trail']
            times = [r.get('T') for r in trail]
            if times != [10.0, 20.0, 40.0, 80.0][:len(times)]:
                check['unexpected_ladder'] += 1
            actual_success = None
            final_error = None
            for rung in trail:
                fields.update(rung.keys())
                vector = rung.get('x18')
                if vector is None:
                    check['null_x18_rungs'] += 1
                    continue
                vector = np.asarray(vector, dtype=float)
                if vector.shape != (18,) or not np.isfinite(vector).all():
                    check['invalid_vector_rungs'] += 1
                    continue
                error_vector = np.abs(vector - truth)
                error = float(error_vector.max())
                final_error = error
                stored_error = rung.get('err')
                if stored_error is not None and math.isfinite(stored_error):
                    difference = abs(error - stored_error)
                    max_err_difference = max(max_err_difference, difference)
                    if difference > 1e-10 + 1e-10 * abs(stored_error):
                        check['error_field_mismatches'] += 1
                        if len(examples) < 20:
                            examples.append({'case': case_id, 'T': rung.get('T'),
                                             'stored_error': stored_error, 'recomputed_error': error})
                else:
                    check['missing_or_nonfinite_error'] += 1
                if error < 1e-3 and actual_success is None:
                    actual_success = rung.get('T')
            if actual_success != row.get('T_solved'):
                check['T_solved_mismatches'] += 1
                if len(examples) < 20:
                    examples.append({'case': case_id, 'stored_T': row.get('T_solved'),
                                     'recomputed_T': actual_success})
            if actual_success is not None:
                successful_rung = next(r for r in trail if r.get('T') == actual_success)
                ev = np.abs(np.asarray(successful_rung['x18']) - truth)
                errors[success_n] = ev
                success_n += 1
                max_success_error = max(max_success_error, float(ev.max()))
                first_success[str(actual_success)] += 1
                distinct_final_how[str(successful_rung.get('how'))] += 1
                if times[-1] != actual_success:
                    check['trailing_rungs_after_success'] += 1
            else:
                check['unresolved'] += 1
                classes = sorted({c.split()[0] for c in (trail[-1].get('cert') or []) if c})
                class_counts.update(classes)
                class_combos[' + '.join(classes)] += 1
                failures.write(json.dumps({'case': case_id, 'seed0': key[1], 'tag': tag,
                                           'source_member': member, 'source_line': line,
                                           'classes': classes, 'final_error': final_error,
                                           'trail': trail}, allow_nan=False) + '\n')
            if reviewed % 100000 == 0:
                print(f'recomputed: {reviewed:,} cases; {success_n:,} recovered', flush=True)

    E = errors[:success_n]
    parameter_stats = {}
    for j, name in enumerate(NAMES):
        parameter_stats[name] = {'median': float(np.median(E[:, j])),
                                 'p90': float(np.percentile(E[:, j], 90)),
                                 'p99': float(np.percentile(E[:, j], 99)),
                                 'maximum': float(np.max(E[:, j])),
                                 'median_over_range': float(np.median(E[:, j]) / RG[j])}
    cumulative = {str(t): sum(v for k, v in first_success.items() if float(k) <= t)
                  for t in (10, 20, 40, 80)}
    hashes = {}
    for label, path in [('archive', args.archive), ('audit_script', Path(__file__)),
                        ('current_model_generator', ROOT / 'risley_lattice' / 'model.py')]:
        with path.open('rb') as f:
            hashes[label] = hashlib.file_digest(f, 'sha256').hexdigest()
    result = {'scope': 'Raw archive recount and saved-vector audit; no forward solve or deterministic certification run.',
              'truth_generator': 'Current risley_lattice.model.case_at; every finite saved-vector error independently checked.',
              'archive': str(args.archive), 'hashes': hashes, 'numpy': np.__version__,
              'raw_rows': n, 'inventory': counts, 'rows_by_tag': tags, 'rows_by_seed': seeds,
              'experiments_and_snr': experiments, 'unique_before_schema_filter': len(selected),
              'schema_excluded_cases': len(selected) - len(complete_keys),
              'legacy_key_cross_seed_collisions': cross_seed, 'retained_cases': reviewed,
              'selected_rows_by_tag': selected_tags, 'case_id_min': input_case_min,
              'case_id_max': input_case_max, 'checks': check, 'recovered_cases': success_n,
              'first_success_counts': first_success, 'cumulative_recovered_counts': cumulative,
              'cumulative_recovered_percent': {t: 100 * k / reviewed for t, k in cumulative.items()},
              'max_stored_recomputed_error_difference': max_err_difference,
              'max_recovered_parameter_error': max_success_error,
              'failure_class_counts': class_counts, 'failure_class_combinations': class_combos,
              'rung_field_counts': fields, 'successful_how_counts': distinct_final_how,
              'duplicate_outcome_examples': conflicts, 'validation_examples': examples,
              'parameter_errors_on_successes': parameter_stats,
              'schema_counts': [{'fields': list(k), 'rows': v} for k, v in schemas.items()],
              'unresolved_records': str(failures_path)}
    with dest.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ['raw_rows', 'unique_before_schema_filter',
          'schema_excluded_cases', 'retained_cases', 'recovered_cases', 'checks',
          'cumulative_recovered_counts', 'cumulative_recovered_percent',
          'max_stored_recomputed_error_difference']}, indent=2), flush=True)
    print(f'audit saved: {dest}', flush=True)


if __name__ == '__main__':
    main()
