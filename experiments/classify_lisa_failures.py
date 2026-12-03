"""Checkpointed per-case physical/witness classification of ALL failures.

Synthetic truth generates observations and proposes ambiguity witnesses, never
initializes the blind recovery solver. A proof is solely the final interval
endpoint check. Noise ambiguity and noiseless numerical recovery are independent.
"""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor
from risley_lattice.fmodel import forward_point, forward_iv
from risley_lattice.ivx import MarginError
from risley_lattice.ambiguity import certify_pair

NOISE_LEVELS = (1e-9, 1e-7, 1e-5, 1e-3)
NATIVE_TOL = np.full(18, 1e-3)
KNOWN = {}
FULL_T = 80.
FULL_N = 1600


def initialize():
    global KNOWN
    source=ROOT/'experiments/results/lisa_2026_09_10/recovery_validation.jsonl'
    KNOWN={r['case']:r['x18'] for r in load_rows(source) if 'case' in r}


def physical_error(error):
    return dict(status='proved_violation' if getattr(error,'proved_violation',False) else 'inconclusive',
        condition=error.name,lower=error.value,
        upper=getattr(error,'certified_upper',None),sample=getattr(error,'sample_index',None))


def proposals(truth):
    """Linear least-squares cancellation directions; NO guarantee here.

    Minimize ||J d||_2 subject to d_j=h. For full-rank J, d is proportional
    to column j of (J^T J)^-1. Compute via SVD in range-scaled coordinates,
    then interval-check finite endpoints on the entire 80-second recording.
    The initial Jacobian uses only the 10-second prefix to reduce cost.
    """
    _,_,J,_,_=forward_iv(truth,np.zeros(18),200,10.)
    _,s,Vt=np.linalg.svd(J*RG,full_matrices=False)
    inv=Vt.T/np.maximum(s,s[0]*1e-14)
    cov=inv@inv.T
    candidates=[]
    for j in range(18):
        if cov[j,j]<=0:continue
        d=RG*cov[:,j]/cov[j,j]*(1.1e-3/RG[j])
        for mode,a,b in [('symmetric',truth-d,truth+d),
                         ('positive',truth,truth+2*d),('negative',truth,truth-2*d)]:
            if np.all(a>=LO) and np.all(a<=HI) and np.all(b>=LO) and np.all(b<=HI):
                predicted=float(max(np.max(abs(J@(a-truth))),np.max(abs(J@(b-truth)))))
                candidates.append((predicted,j,mode,a,b))
                break
    candidates.sort(key=lambda c:(c[0],c[1]))
    return candidates,dict(singular_min=float(s[-1]),singular_max=float(s[0]),
        rank_diagnostic=int(np.linalg.matrix_rank(J*RG)),
        note='Numerical proposal diagnostics only; no rank or noise guarantee')


def evaluate(row):
    start=time.perf_counter();case=row['case'];truth=case_at(case,row['seed0'])
    y=vec2pat(truth,FULL_N,FULL_T)
    record=dict(case=case,seed0=row['seed0'],classes=row['classes'],
        source_member=row['source_member'],source_line=row['source_line'],truth=truth.tolist(),
        T=FULL_T,n_points=FULL_N,all_samples=True,
        numerical_recovery=dict(attempted=False,recovered=False),
        native_tolerance=NATIVE_TOL.tolist(),noise_levels=list(NOISE_LEVELS))
    try:
        fm,fr,margins=forward_point(truth,FULL_N,FULL_T)
        record['physical']=dict(status='certified_admissible',margins=margins)
    except MarginError as error:
        record['physical']=physical_error(error)
    equal_pairs=[(i,j) for i in range(3) for j in range(i+1,3) if abs(truth[i])==abs(truth[j])]
    record['exact_equal_speed_magnitudes']=equal_pairs
    if case in KNOWN:
        x=np.asarray(KNOWN[case]);diff=vec2pat(x,FULL_N,FULL_T)-y
        record['numerical_recovery']=dict(attempted=True,origin='freshly rescored prior blind recovery',
            recovered=bool(np.max(abs(x-truth))<1e-3),error=float(np.max(abs(x-truth))),
            full_mse=float(np.mean(diff**2)),x18=x.tolist())
    if record['physical']['status']!='certified_admissible':
        record['witness_status']='not_evaluated_physical_domain'
        record['seconds']=time.perf_counter()-start
        return record
    witnesses=[];attempts=[]
    # Saved fitted vector is also a proposal, never presumed data compatible.
    last=row['trail'][-1]
    if last['x18'] is not None:
        saved=np.asarray(last['x18'])
        diff=vec2pat(saved,FULL_N,FULL_T)-y
        sup=float(np.max(abs(diff)))
        record['archive_full_sup_residual']=sup
        if sup<2*max(NOISE_LEVELS) and np.max(abs(saved-truth))>2e-3:
            check=certify_pair(truth,saved,n_points=FULL_N,time_limit=FULL_T,
                pattern=y,eta=1e-5,tolerance=NATIVE_TOL)
            attempts.append(dict(origin='archived_fit',ok=check['ok'],reason=check.get('reason')))
            if check['ok']:
                witnesses.append(dict(origin='archived_fit',a=truth.tolist(),b=saved.tolist(),certificate=check))
    try:
        candidates,diagnostics=proposals(truth)
        record['jacobian_proposal']=diagnostics
        for predicted,j,mode,a,b in candidates[:2]:
            check=certify_pair(a,b,n_points=FULL_N,time_limit=FULL_T,
                pattern=y,eta=1e-5,tolerance=NATIVE_TOL)
            attempts.append(dict(origin='linear_cancellation',coordinate=j,mode=mode,
                predicted_prefix_noise=predicted,ok=check['ok'],reason=check.get('reason')))
            if check['ok']:
                witnesses.append(dict(origin='linear_cancellation',coordinate=j,mode=mode,
                    a=a.tolist(),b=b.tolist(),certificate=check))
                break
    except (MarginError,ValueError,np.linalg.LinAlgError) as error:
        record['proposal_error']=str(error)
    record['witness_attempts']=attempts
    record['witnesses']=witnesses
    record['witness_status']='certified_pair' if witnesses else 'unresolved_search'
    record['accuracy_by_noise']={}
    for eta in NOISE_LEVELS:
        native=[];scaled=[]
        for witness in witnesses:
            cert=witness['certificate']
            if cert['actual_observation_eta']<=eta:
                native.extend(i for i,b in enumerate(cert['coordinate_floors']) if b>NATIVE_TOL[i])
                scaled.extend(i for i,b in enumerate(cert['scaled_floors']) if b>1e-3)
        record['accuracy_by_noise'][str(eta)]=dict(native_impossible=bool(native),
            scaled_impossible=bool(scaled),native_coordinates=sorted(set(native)),
            scaled_coordinates=sorted(set(scaled)))
    if witnesses:
        meaningful=[w['certificate']['actual_observation_eta'] for w in witnesses
                    if any(w['certificate']['exceeds_tolerance'])]
        record['native_ambiguity_eta']=min(meaningful) if meaningful else None
    record['seconds']=time.perf_counter()-start
    return record


def safe_evaluate(row):
    try:return evaluate(row)
    except Exception as error:
        return dict(case=row['case'],seed0=row['seed0'],runtime_error=repr(error),status='unresolved_runtime_error')


def summary(records):
    counts=Counter();noise={str(e):Counter() for e in NOISE_LEVELS}
    for r in records:
        counts['records']+=1
        if 'runtime_error' in r:counts['runtime_errors']+=1;continue
        counts['physical_'+r['physical']['status']]+=1
        counts['witness_'+r.get('witness_status','missing')]+=1
        counts['exact_equal_speed_magnitude_cases']+=bool(r['exact_equal_speed_magnitudes'])
        counts['numerically_recovered']+=r['numerical_recovery']['recovered']
        for eta,c in r.get('accuracy_by_noise',{}).items():
            noise[eta]['native_impossible']+=c['native_impossible']
            noise[eta]['scaled_impossible']+=c['scaled_impossible']
    return dict(counts=dict(counts),noise={k:dict(v) for k,v in noise.items()})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    rows=sorted(load_rows(args.input),key=identity_order)
    if args.limit:rows=rows[:args.limit]
    args.output.mkdir(parents=True,exist_ok=True)
    manifest_path=args.output/'manifest.json';records_path=args.output/'cases.jsonl'
    files=['risley_lattice/fmodel.py','risley_lattice/ivx.py','risley_lattice/ambiguity.py',
        'risley_lattice/model.py','reverse_problem_v2/core.py','experiments/classify_lisa_failures.py']
    manifest=dict(input=str(args.input.resolve()),input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        selection='SHA256 lisa-probe-v1 identities',selected_count=len(rows),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        noise_levels=NOISE_LEVELS,native_tolerance=1e-3,scaled_tolerance=1e-3,
        reference_noise=1e-5,n_points=FULL_N,T=FULL_T,dt=DT,
        scope='All samples. Noise ambiguity and noiseless numerical recovery are independent.',
        recovery_budget='Reuse and rescore five prior blind recoveries; remaining cases have not had exhaustive recovery search',
        witness_budget='Archived candidate if residual screen passes; at most two linear-cancellation proposals',
        workers=args.workers,python=sys.version,numpy=np.__version__)
    manifest=json.loads(json.dumps(manifest))
    if args.resume:
        previous=json.loads(manifest_path.read_text())
        if previous!=manifest:raise ValueError('Manifest mismatch: cannot resume changed experiment')
        completed=load_rows(records_path)
    else:
        if records_path.exists() or manifest_path.exists():raise ValueError('Output already exists; use --resume or a new directory')
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8');completed=[]
    done={r['case'] for r in completed}
    if len(done)!=len(completed):raise ValueError('Duplicate checkpoint records')
    remaining=[r for r in rows if r['case'] not in done]
    start=time.perf_counter()
    with records_path.open('a',encoding='utf-8') as stream, ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        for record in pool.map(safe_evaluate,remaining,chunksize=8):
            stream.write(json.dumps(record,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))+'\n')
            stream.flush();completed.append(record)
            if len(completed)%100==0 or len(completed)==len(rows):
                report=summary(completed);report.update(seconds=time.perf_counter()-start,expected=len(rows),complete=len(completed)==len(rows))
                (args.output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                print(json.dumps(report),flush=True)

if __name__=='__main__':main()
