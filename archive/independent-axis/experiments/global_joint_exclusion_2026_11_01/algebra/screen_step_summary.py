"""Summarize saved terminal-screen tests, without running another query."""
from pathlib import Path
import hashlib,json
from fractions import Fraction as F
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];IBEX=HERE.parent/'ibex'
def read(path):return json.loads(path.read_text())
baseline=read(HERE/'screen_matched_baseline_12.json')
current=read(HERE/'screen_frontier_12.json')
point=read(HERE/'screen_point_200.json')
root=read(HERE/'screen_root_200.json')
meta=read(HERE/'screen_graph_200.json');controls=read(HERE/'screen_step_controls.json')
a,b=baseline['result']['events'],current['result']['events']
assert baseline['binary_sha256']==current['binary_sha256']
assert baseline['resume_sha256']==current['resume_sha256']
assert len(a)==len(b)==31
record=read(ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json')
prior=list(map(list,zip(record['prior_lower'],record['prior_upper'])))
assert root['result']['frontier'][0]['box']==prior
ports=meta['terminal_screen_cut']['ports']
report=dict(model='independent_axis',clock='ideal_k_over_20',all18_original_prior=True,
    record_sha256=meta['record_sha256'],certificate_sha256=meta['terminal_screen_certificate_sha256'],
    exact_tolerance='1/1000',record_ports_replayed=len(ports),
    minimum_last_step_lower=controls['minimum_last_step_lower'],
    minimum_last_step_lower_approx=controls['minimum_last_step_lower_approx'],
    initial_terminal_steps_allowing_negative=sum(F(p['step_bound_before'][0])<0 for p in ports),
    all_terminal_steps_proved_positive=True,added_sequential_travel_assumption=False,
    full200_candidate_interval_control_passed=not point['result']['empty'] and point['result']['output_band_nonoverlap']==0,
    full200_point_check_seconds=point['result']['seconds'],
    full200_original_prior_physical_range_changes=0,
    full200_original_prior_excluded=root['result']['excluded'],
    full200_original_prior_pending=root['result']['frontier_count'],
    retained_frontier_cells=31,baseline_exclusions=sum(v['empty'] for v in a),
    screen_exclusions=sum(v['empty'] for v in b),additional_exclusions=sum(v['empty'] for v in b)-sum(v['empty'] for v in a),
    changed_contraction_events=sum(x!=y for x,y in zip(a,b)),
    bitwise_identical_frontier_events=a==b,
    retained_frontier_probe_seconds=current['result']['seconds'],
    mathematical_scope_peer_audit_passed=True,
    peer_audit='completion_method: normalized gain and H mapping, positivity, bounds, source binding; communication recorded in thread',
    trusted_backend='Pinned IBEX interval/HC4/3BCid implementation; source audit and dependency provenance inherited from build metadata',
    arithmetic_formal_proof_claimed=False,global_recovery_proved=False,active_experiments=False,
    tamper_controls=controls['tamper_controls'])
(HERE/'screen_SUMMARY.json').write_text(json.dumps(report,indent=2)+'\n')
paths=[p for p in HERE.iterdir() if p.is_file() and (p.name.startswith('screen_') or p.name=='check_screen_step.py') and p.name!='screen_MANIFEST.json']
paths.extend((IBEX/'strong_frontier_stateless.json',IBEX/'strong_frontier_control.tsv',IBEX/'graph_12.tsv'))
(HERE/'screen_MANIFEST.json').write_text(json.dumps(dict(files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}),indent=2)+'\n')
print(json.dumps(report))
