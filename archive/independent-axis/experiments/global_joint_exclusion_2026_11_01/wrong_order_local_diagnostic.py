"""Bounded all18 fits from the five nonidentity blind-candidate permutations.

This is a numerical diagnostic, never an exclusion or uniqueness proof. Only
the frozen observations and the observation-only candidate are read. Every
native coordinate is free on its ORIGINAL broad interval. The local NumPy
trace uses the independent-axis Snell equations at float(k/20); the saved best
points are separately checked by decision_clock's exact-clock enclosures.
"""
from pathlib import Path
from fractions import Fraction as F
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import hashlib,itertools,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
import scipy
from scipy.optimize import least_squares
from risley_lattice.model import LO,HI
from risley_lattice.decision_clock import assess_point_ideal,forward_point_ideal

RECORD=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
CANDIDATE=RECORD.with_name('candidate.json')
OUT=HERE/'wrong_order_local_12s.json'
RG=HI-LO;DEG=np.pi/180


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def forward(theta,n):
    """Vectorized smooth unit-ray equations, optionally a complex-step batch."""
    p=np.asarray(theta);single=p.ndim==1
    if single:p=p[None,:]
    t=np.arange(n,dtype=float)/20
    angle=2*np.pi*p[:,:3,None]*t+p[:,6:9,None]*DEG
    wedge=np.sin(p[:,3:6]*DEG)[:,:,None]
    faces=(wedge*np.cos(angle),wedge*np.sin(angle));outputs=[]
    numeric=not np.iscomplexobj(p);margins=dict(exit_root=np.inf,forward=np.inf,denominator=np.inf)
    for axis in range(2):
        u=np.sin(p[:,14+axis,None]*DEG)+np.zeros((len(p),n))
        v=np.cos(p[:,14+axis,None]*DEG)+np.zeros((len(p),n))
        position=p[:,16+axis,None]+6*u/v
        for j in range(3):
            s=faces[axis][:,j];c=np.sqrt(1-s*s);ng=p[:,9+j,None]
            B=np.sqrt(ng*ng-u*u);q=c*u+s*B;D=c*B-s*u
            radicand=1-q*q
            if numeric and (np.any(radicand<=0) or np.any(D<=0)):
                raise ValueError('Nonphysical transmission or entry denominator')
            E=np.sqrt(radicand);next_u=c*q-s*E;next_v=s*q+c*E
            if numeric and np.any(next_v<=0):raise ValueError('Nonforward exit')
            gain=B*E/(next_v*D)
            distance=p[:,13,None] if j<2 else p[:,12,None]
            position=gain*(position+3*u/B)+distance*next_u/next_v
            u,v=next_u,next_v
            if numeric:
                margins['exit_root']=min(margins['exit_root'],float(np.min(E)))
                margins['forward']=min(margins['forward'],float(np.min(v)))
                margins['denominator']=min(margins['denominator'],float(np.min(D)))
        outputs.append(position)
    result=np.stack(outputs,axis=-1)
    if not np.isfinite(result).all():raise ValueError('Nonfinite physical trace')
    return (result[0] if single else result),margins


class BudgetExceeded(Exception):pass


def one(permutation,candidate,y,eta):
    initial=candidate.copy()
    for start in (0,3,6,9):initial[start:start+3]=candidate[start+np.asarray(permutation)]
    initial_check=assess_point_ideal(initial,y,eta=eta)
    start=time.perf_counter();deadline=start+12.;calls=0;jac_calls=0;invalid=0
    best=None;best_sse=np.inf;initial_numeric=None;gentle=False
    try:initial_numeric,_=forward(initial,len(y))
    except ValueError:
        # One deterministic gentle initializer only; never a truth-fed rescue.
        initial[3:6]*=.9;initial[14:16]*=.9;gentle=True
        try:initial_numeric,_=forward(initial,len(y))
        except ValueError:
            return dict(permutation=list(permutation),initial_point_check=initial_check,
                gentle_initialization_used=True,status='NONPHYSICAL_BOTH_INITIALIZERS',
                numerical_failure_is_not_exclusion=True,seconds=time.perf_counter()-start)
    used_initial=initial.copy();initial_sse=float(np.sum((initial_numeric-y)**2))
    def check_time():
        if time.perf_counter()>=deadline:raise BudgetExceeded()
    def residual(z):
        nonlocal calls,invalid,best,best_sse
        check_time();calls+=1;x=np.clip(LO+RG*z,LO,HI)
        try:pred,_=forward(x,len(y));r=(pred-y).ravel()
        except ValueError:invalid+=1;return np.full(y.size,1e6)
        sse=float(r@r)
        if sse<best_sse:best,best_sse=x.copy(),sse
        return r
    def jacobian(z):
        nonlocal jac_calls
        check_time();jac_calls+=1;x=LO+RG*z;h=1e-25
        batch=np.broadcast_to(x,(18,18)).astype(complex).copy()
        batch[np.arange(18),np.arange(18)]+=1j*h*RG
        pred,_=forward(batch,len(y))
        return (pred.reshape(18,-1).imag/h).T
    result=None
    try:
        result=least_squares(residual,(initial-LO)/RG,jac=jacobian,bounds=(np.zeros(18),np.ones(18)),
            method='trf',x_scale='jac',ftol=1e-14,xtol=1e-14,gtol=None,max_nfev=100000)
        termination=dict(reason='SCIPY_TERMINATION',status=int(result.status),message=result.message,
            nfev=int(result.nfev),njev=int(result.njev),optimality=float(result.optimality))
    except BudgetExceeded:termination=dict(reason='TWELVE_SECOND_BUDGET',status=None)
    elapsed=time.perf_counter()-start
    if best is None:raise AssertionError('Physical initial point was not evaluated')
    predicted,margins=forward(best,len(y));check=assess_point_ideal(best,y,eta=eta)
    possible=list(itertools.permutations(range(3)))
    final_order=min(possible,key=lambda p:float(np.max(np.abs(best[:3]-candidate[list(p)]))))
    return dict(permutation=list(permutation),initial_point_check=initial_check,used_initial=used_initial.tolist(),
        gentle_initialization_used=gentle,initial_mse=initial_sse/y.size,initial_max_abs_residual=float(np.max(abs(initial_numeric-y))),
        best_parameters=best.tolist(),best_mse=best_sse/y.size,best_max_abs_residual=float(np.max(abs(predicted-y))),
        best_numeric_physical_margins=margins,best_exact_clock_point_check=check,
        residual_calls=calls,jacobian_calls=jac_calls,nonphysical_trial_calls=invalid,
        optimization_seconds=elapsed,wall_budget_seconds=12.,termination=termination,
        closest_candidate_speed_permutation=list(final_order),closest_candidate_speed_distance=float(np.max(abs(best[:3]-candidate[list(final_order)]))),
        all18_coordinates_free=True,original_broad_bounds_used=True,numerical_failure_is_not_exclusion=True)


def main():
    if OUT.exists():raise FileExistsError(OUT)
    record=json.loads(RECORD.read_text());saved=json.loads(CANDIDATE.read_text())
    if sha(RECORD)!=saved['record_sha256'] or record['clock']!='ideal_k_over_20' or record['model']!='independent_axis':raise ValueError('Different record/model')
    candidate=np.asarray(saved['result']['parameters'],float);y=np.asarray(record['positions'],float);eta=float(record['eta'])
    pred,_=forward(candidate,len(y));fm,fr,_=forward_point_ideal(candidate,len(y))
    if np.any(abs(pred.ravel()-fm)>fr):raise AssertionError('NumPy trace leaves exact ideal-clock candidate enclosure')
    # Independent centered-difference control of the complex-step derivative.
    z=(candidate-LO)/RG;h=1e-25;batch=np.broadcast_to(candidate,(18,18)).astype(complex).copy()
    batch[np.arange(18),np.arange(18)]+=1j*h*RG
    analytic=forward(batch,len(y))[0].reshape(18,-1).imag.T/h
    step=1e-6;errors=[]
    for j in range(18):
        a=candidate.copy();b=candidate.copy();a[j]+=step*RG[j];b[j]-=step*RG[j]
        numerical=(forward(a,len(y))[0]-forward(b,len(y))[0]).ravel()/(2*step)
        error=float(np.max(abs(numerical-analytic[:,j]))/(1+np.max(abs(analytic[:,j]))));errors.append(error)
    if max(errors)>1e-5:raise AssertionError('Complex-step Jacobian parity failed')
    source_paths=[Path(__file__),ROOT/'risley_lattice/decision_clock.py',ROOT/'risley_lattice/fmodel.py',ROOT/'risley_lattice/ivx.py',ROOT/'risley_lattice/model.py']
    sources={str(p.relative_to(ROOT)):sha(p) for p in source_paths}
    report=dict(schema='bounded_all18_wrong_order_local_diagnostic.v1',model='independent_axis',clock='ideal_k_over_20',
        record_sha256=sha(RECORD),candidate_sha256=sha(CANDIDATE),inputs_read=[str(RECORD.relative_to(ROOT)),str(CANDIDATE.relative_to(ROOT))],
        candidate_initialization_only=True,generating_truth_read=False,original_bounds=[LO.tolist(),HI.tolist()],
        numeric_clock='binary64 evaluation of each exact rational k/20; saved best points checked by exact-clock interval API',
        scipy=scipy.__version__,numpy=np.__version__,python=sys.version,source_hashes=sources,
        candidate_numpy_trace_inside_independent_ideal_clock_enclosure=True,max_jacobian_relative_control_error=max(errors),
        permutation_results=[],optimizer_failure_is_not_exclusion=True,global_recovery_proved=False)
    started=time.perf_counter()
    for permutation in itertools.permutations(range(3)):
        if permutation==(0,1,2):continue
        result=one(permutation,candidate,y,eta);report['permutation_results'].append(result)
        if any(sha(ROOT/name)!=value for name,value in sources.items()):raise ValueError('Diagnostic source changed')
        report['seconds']=time.perf_counter()-started
        OUT.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
        print(json.dumps({k:result.get(k) for k in ('permutation','best_max_abs_residual','optimization_seconds','termination','closest_candidate_speed_permutation')}),flush=True)
    return report


if __name__=='__main__':main()
