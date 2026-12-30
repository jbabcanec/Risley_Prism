"""Regenerate compact follow-up findings from the saved development records."""
from lisa_failure_probe import *
from risley_lattice.fmodel import forward_iv
from risley_lattice.ivx import MarginError


def main():
    base=ROOT/'experiments/results/lisa_2026_09_10'
    runs={name:load_rows(base/f'windowed_{name}_T80.jsonl') for name in ['fft','pencil']}
    scores={name:{r['case']:r for r in rows} for name,rows in runs.items()}
    assert set(scores['fft'])==set(scores['pencil'])
    probe={r['case']:r for r in load_rows(base/'probe_spectral_T80.jsonl')}
    recovery=[]
    for case in sorted(scores['fft']):
        a=scores['pencil'][case];b=scores['fft'][case]
        # Production policy tries pencil first and only retries FFT if needed.
        chosen=a if a['mse'] is not None and a['mse']<1e-18 else min([a,b],key=lambda r:np.inf if r['mse'] is None else r['mse'])
        success=chosen['error'] is not None and chosen['error']<1e-3
        try:
            _,_,_,_,margins=forward_iv(case_at(case),np.zeros(18),1600,80.)
            full_physics=dict(valid=True,margins=margins)
        except MarginError as error:
            full_physics=dict(valid=False,reason=str(error))
        recovery.append(dict(case=case,classes=probe[case]['classes'],
            pencil_success=a['error'] is not None and a['error']<1e-3,
            fft_success=b['error'] is not None and b['error']<1e-3,
            policy_success=success,selected_frontend=chosen['frontend'],error=chosen['error'],
            physical_point_check=probe[case]['truth_physical'],full_unmasked_physical_check=full_physics))
    witnesses=[]
    for r in load_rows(base/'ambiguity_T80.jsonl'):
        w=r['witness']
        if not w['ok']:
            witnesses.append(dict(case=r['case'],ok=False,reason=w['reason']));continue
        j=int(np.argmax(w['coordinate_floors']))
        witnesses.append(dict(case=r['case'],ok=True,
            common_eta=w['common_observation_eta'],actual_eta=w['actual_observation_eta'],
            largest_floor=w['coordinate_floors'][j],parameter=NAMES[j],
            floors_exceeding_native_1e3=[NAMES[i] for i,v in enumerate(w['coordinate_floors']) if v>1e-3],
            actual_impossible_at_1e5=w['actual_accuracy_impossible'],
            min_abs_wedge=float(min(abs(np.asarray(r['minus'])[3:6])))))
    result=dict(scope='Development diagnostics on selected previously unresolved synthetic cases, not held-out rates',
        acquisition=dict(n_points=1600,time_limit=80.,sample_interval=DT),
        recovery=recovery,
        recovery_counts=dict(attempted=len(recovery),pencil=sum(r['pencil_success'] for r in recovery),
            fft=sum(r['fft_success'] for r in recovery),policy=sum(r['policy_success'] for r in recovery),
            policy_with_full_unmasked_physical_check=sum(r['policy_success'] and r['full_unmasked_physical_check']['valid'] for r in recovery)),
        witness_scope='12 hash-selected archived MSE false accepts; ALL 1600 samples; reference eta=1e-5 model position units; native per-coordinate tolerance=1e-3',
        witnesses=witnesses,
        witness_counts=dict(attempted=len(witnesses),interval_checked=sum(r['ok'] for r in witnesses),
            actual_accuracy_impossible=sum(r.get('actual_impossible_at_1e5',False) for r in witnesses)))
    import scipy
    sources=['risley_lattice/model.py','risley_lattice/spectral.py','risley_lattice/solve.py',
        'risley_lattice/separable.py','risley_lattice/windowed.py','risley_lattice/ambiguity.py',
        'risley_lattice/fmodel.py','risley_lattice/ivx.py','risley_lattice/ivx2.py',
        'risley_lattice/certify_det2.py','experiments/lisa_failure_probe.py',
        'experiments/lisa_windowed_recovery.py','experiments/lisa_ambiguity_probe.py',
        'experiments/lisa_recovery_validation.py','experiments/ambiguity_validation.py']
    result['source_hashes']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources}
    result['runtime']=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,
        blas_threads=1,timing_scope='Exploratory processes sometimes overlapped; no timing superiority claim')
    (base/'followup_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
