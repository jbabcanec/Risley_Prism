"""Recompute the reported counts from saved per-record evidence."""
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main():
    battery = rows(HERE/'battery_final.jsonl')
    validation = rows(HERE/'validation_bounded/results.jsonl')
    certificates = rows(HERE/'recovery_certified_checks.jsonl')
    assert sorted(r['case'] for r in battery) == list(range(1, 31))
    assert sorted(r['case'] for r in validation) == list(range(1, 13))
    metadata = json.loads((HERE/'battery_final.meta.json').read_text())
    for path, expected in metadata['source_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == expected, path
    physical = [r for r in battery if r['result']['physical_branch']['status'] == 'certified']
    valid_truths = [r for r in validation if r['scoring_truth_branch']['status'] == 'certified']
    summary = dict(
        model='independent_axis', tolerance=0.001, eta=1e-8,
        battery=dict(records=len(battery), numerical_recoveries=sum(r['recovered'] for r in battery),
            physically_admissible_recoveries=sum(r['recovered'] for r in physical),
            branch_invalid_controls=[r['case'] for r in battery if
                r['result']['physical_branch']['status'] == 'proved_invalid'],
            max_native_error=max(r['max_native_error'] for r in battery),
            median_seconds=median(r['seconds'] for r in battery),
            sum_seconds=sum(r['seconds'] for r in battery),
            physical_compatibility_counts=dict(Counter(r['result']['compatibility']['status'] for r in physical)),
            timing_scope='per-record solver plus point assessment; no Hessian certificate; other jobs overlapped'),
        validation=dict(seed=20261102, records=len(validation), seconds_per_record=60,
            numerical_recoveries=sum(r['recovered'] for r in validation),
            physically_admissible_records=len(valid_truths),
            physically_admissible_recoveries=sum(r['recovered'] for r in valid_truths),
            timeouts=sorted(r['case'] for r in validation if r['status']=='timeout'),
            invalid_truth_controls=[r['case'] for r in validation if
                r['scoring_truth_branch']['status']=='proved_invalid']),
        conditional_certificates=[dict(case=r['case'], eta=r['eta'],
            status=r['assessment']['local_certificate']['status'],
            meets_tolerance=r['assessment']['local_certificate'].get('within_requested_tolerance', False),
            max_native_bound=max(r['assessment']['local_certificate'].get('native_error_bounds',[0])) or None)
            for r in certificates],
        unresolved=['global exterior-branch exclusion', 'global convergence',
                    'two fixed-sample timeout records', 'some conditional noise-accuracy checks'],
        stopped_exploratory_runs={
            'battery.jsonl':'system Python; stopped after nine completed records during case 10',
            'battery_hybrid.jsonl':'system Python; stopped after nine completed records during case 10',
            'case10_integration.jsonl':'system Python; interrupted with no completed output',
            'holdout_final.jsonl':'uncapped preliminary seed20261101 run; interrupted during first record; excluded from rates'},
        source_sha256=metadata['source_sha256'])
    (HERE/'SUMMARY.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
