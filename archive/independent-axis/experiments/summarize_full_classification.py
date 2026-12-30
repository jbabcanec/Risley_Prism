"""Combine completed all-case bounds with separate recovery/theory evidence."""
from lisa_failure_probe import *


def main():
    base=ROOT/'experiments/results/lisa_2026_09_10'
    path=base/'classification_all';rows=load_rows(path/'cases.jsonl')
    progress=json.loads((path/'summary.json').read_text())
    assert progress['complete'] and len(rows)==18402
    physics=Counter();failure_classes=defaultdict(Counter);target_coords=Counter()
    fixed_noise=Counter();thresholds=[];ties=[];all_recoveries={}
    for r in load_rows(base/'recovery_validation.jsonl'):
        if 'case' in r:all_recoveries[r['case']]=dict(error=r['error'],source='windowed')
    for r in load_rows(base/'coincident_recovery.jsonl'):
        if r['error'] is not None and r['error']<1e-3:
            all_recoveries[r['case']]=dict(error=r['error'],source='collision')
    for r in rows:
        status=r['physical']['status'];physics[status]+=1
        label='+'.join(sorted(r['classes']));failure_classes[label]['total']+=1
        failure_classes[label][status]+=1
        if r['exact_equal_speed_magnitudes']:ties.append(r['case'])
        if status=='proved_violation':fixed_noise['physically_excluded']+=1
        elif status=='certified_admissible':
            if r['accuracy_by_noise']['1e-05']['native_impossible']:
                fixed_noise['accuracy_impossible_at_eta_1e5_native_tol_1e3']+=1
                failure_classes[label]['accuracy_impossible_at_eta_1e5']+=1
            else:fixed_noise['accuracy_unresolved_at_eta_1e5_native_tol_1e3']+=1
            if r.get('native_ambiguity_eta') is not None:thresholds.append(r['native_ambiguity_eta'])
            for w in r.get('witnesses',[]):
                if w['origin']=='linear_cancellation':target_coords[NAMES[w['coordinate']]]+=1
        else:fixed_noise['physical_domain_unresolved']+=1
        if r['case'] in all_recoveries:
            all_recoveries[r['case']]['all_sample_physics']=status
            all_recoveries[r['case']]['ambiguous_at_reference_noise']=r.get('accuracy_by_noise',{}).get('1e-05',{}).get('native_impossible')
    theory=load_rows(base/'coincident_theory.jsonl')
    q=[0,.1,.5,.9,1]
    summary=dict(total=len(rows),physical=dict(physics),reference_partition=dict(fixed_noise),
        reference_units='eta=1e-5 model position units; error tolerance=1e-3 in each native parameter coordinate',
        noise_levels=progress['noise'],exact_equal_speed_magnitude_cases=len(ties),
        per_case_threshold_quantiles={str(p):float(v) for p,v in zip(q,np.quantile(thresholds,q))},
        threshold_scope='Verified witness thresholds, not optimal noise ceilings; below a threshold remains unresolved',
        proposal_target_coordinates=dict(target_coords),classes={k:dict(v) for k,v in failure_classes.items()},
        recovered_cases=all_recoveries,numerically_recovered_count=len(all_recoveries),
        all_sample_physical_recoveries=sum(r['all_sample_physics']=='certified_admissible' for r in all_recoveries.values()),
        recovery_scope='Seven targeted blind numerical rescues to date; no full 18k blind solver sweep performed',
        coincident_theory=[dict(case=r['case'],speeds=r['speeds'],injective=r['certificate'].get('injective',False),
                               beta=r['certificate'].get('beta')) for r in theory],
        elapsed_classification_seconds=progress['seconds'],
        proof_assumptions='Reduced per-axis model, known 20 Hz clock and spatial calibration, ivx A-fp/A-libm; no statistics',
        data_sha256=hashlib.sha256((path/'cases.jsonl').read_bytes()).hexdigest(),
        reused_recovery_evidence_sha256=hashlib.sha256((base/'recovery_validation.jsonl').read_bytes()).hexdigest())
    (path/'findings.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
