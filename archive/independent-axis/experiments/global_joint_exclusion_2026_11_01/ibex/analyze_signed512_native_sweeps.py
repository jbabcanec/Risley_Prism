"""Exact matched accounting for the current first512 signed native cohort."""
from pathlib import Path
import json
import analyze_signed_native_sweeps as baseline

HERE=Path(__file__).resolve().parent


def main():
    baseline.D=HERE/'signed512_native512'
    baseline.main()
    path=baseline.D/'comparison.json';result=json.loads(path.read_text())
    prior_path=HERE/'signed_native512/certificate.json'
    prior=json.loads(prior_path.read_text())
    old_labels={(r['native_key'],r['phase']) for r in prior['excluded_labels']}
    proposed={(r['native_key'],r['phase']) for batch in result['batches'].values() for r in batch['excluded_labels']}
    result.update(accounting_wrapper_sha256=baseline.sha(__file__),
        cohort='current proved first512 signed frontier with two-sided native beam bounds',
        old_cohort_comparison_not_claimed=True,
        distinct_proposed_empty_labels=len(proposed),old_native_certificate_sha256=baseline.sha(prior_path),
        proposed_labels_already_in_old_native_proof=[dict(native_key=k,phase=p) for k,p in sorted(proposed&old_labels)],
        proposed_labels_not_in_old_native_proof=[dict(native_key=k,phase=p) for k,p in sorted(proposed-old_labels)])
    path.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
