"""Bounded numerical second512 diagnosis with the proved Q/x1 correlation."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import hashlib,json,time
import first_upper_pending_lp_probe as common
import upstream_position_correlation as correlation
np=common.np;differential_evolution=common.differential_evolution
HERE=common.HERE;ROOT=common.ROOT
S,X,DELTA,BUMP,NLO,NHI,_,_=map(float,correlation.constants(128,*correlation.native_prior()[9]))


def qbounds(x):
    lo=np.maximum(-X,x-BUMP);hi=np.minimum(X,x+BUMP)
    glo=lo/np.sqrt(np.where(lo>=0,NHI,NLO)**2-lo*lo)
    ghi=hi/np.sqrt(np.where(hi>=0,NLO,NHI)**2-hi*hi)
    alo=-5+6*lo/np.sqrt(1-lo*lo)+3*glo;ahi=5+6*hi/np.sqrt(1-hi*hi)+3*ghi
    lower=np.where(alo>=0,.59,1.025)*alo;upper=np.where(ahi>=0,1.025,.59)*ahi
    return np.maximum(lower,-9.05),np.minimum(upper,9.05)


def value(points,radius,details=False):
    points=np.atleast_2d(points);x,y,z,n,N=points.T
    with np.errstate(all='ignore'):
        a=common.rays(x,y,n);b=common.rays(y,z,N);T1=x/np.sqrt(1-x*x)
        factor=a['v']*(a['D']-a['E'])/(a['c']*a['E']*b['A']*b['v']**3)
        M=b['J']*a['A']-b['K']*a['C'];Lg=b['K']+M*T1+b['J']*a['T']
        qlo,qhi=qbounds(x);mid=(qlo+qhi)/2;scale=(qhi-qlo)/10
        wc=factor[:,None]*np.column_stack((scale*M,Lg,np.ones(len(x))))
        w0=factor*(M*mid+3*M*a['g']+3*b['J']*b['g']+b['R'])
        A=b['A']*a['A'];yc=np.column_stack((scale*A,b['A']*(a['A']*T1+a['T']),b['T']))
        y0=A*mid+3*b['A']*(a['A']*a['g']+b['g'])
        best,hardware=common.geometry_lp(wc,w0,yc,y0,radius)
        violation=np.maximum(qlo-qhi,0)
        for r,e in ((a,1/6),(b,.4)):
            violation+=np.maximum(np.abs(r['s'])-common.S,0)+np.maximum(e-r['E'],0)+np.maximum(-r['c'],0)+np.maximum(-r['D'],0)
        ymin=y0+np.sum(np.where(yc>=0,yc*common.LO,yc*common.HI),axis=1)
        ymax=y0+np.sum(np.where(yc>=0,yc*common.HI,yc*common.LO),axis=1)
        violation+=np.maximum(ymin-radius,0)/100+np.maximum(-radius-ymax,0)/100
        valid=(violation<=2e-14)&np.isfinite(best)
        objective=np.nan_to_num(np.where(valid,-best,1e5+1e5*violation),nan=1e9,posinf=1e9,neginf=1e9)
    if details:return objective,best,hardware,(a,b),yc,y0,violation,mid,scale,(qlo,qhi)
    return objective


if __name__=='__main__':
    started=time.perf_counter();path=HERE/'second_partial_upper_512_v3_checkpoint_02.json';pending=json.loads(path.read_text())
    radius=float(F(pending['output_strip_abs_upper']));rng=np.random.default_rng(20261101);rows=[]
    for index,row in enumerate(pending['pending']):
        bounds=np.array([[float(F(v)) for v in p] for p in row['cell']]);lo,hi=bounds.T
        sample=lo+(hi-lo)*rng.random((2048,5));sample=np.vstack((sample,(lo+hi)/2,np.array(list(product(*bounds)))))
        obj=value(sample,radius);count=int(np.count_nonzero(obj<0));init=sample[np.argsort(obj)[:100]]
        result=differential_evolution(lambda z:value(z.T,radius),bounds,seed=20261101+index,init=init,maxiter=120,
            polish=False,tol=1e-10,atol=0,vectorized=True,updating='deferred')
        z=result.x;obj,best,hardware,stages,yc,y0,violation,mid,scale,qb=value(z[None,:],radius,True);valid=bool(obj[0]<0)
        saved=dict(pending_index=index,path=row['path'],box=row['cell'],feasible_initial_points=count,
            relaxed_physical_point_found=valid,air_point=z.tolist(),maximum_found=float(best[0]) if valid else None,
            violation=float(violation[0]))
        if valid:
            hw=hardware[0].copy();hw[0]=mid[0]+scale[0]*hw[0]
            saved.update(upstream_Q_gap_screen=hw.tolist(),correlated_Q_interval=[float(v[0]) for v in qb],output=float(y0[0]+yc[0]@hardware[0]),
                projected_faces=[float(r['s'][0]) for r in stages],normal_roots=[float(r['E'][0]) for r in stages])
        rows.append(saved);print(json.dumps(saved),flush=True)
    feasible=[r for r in rows if r['relaxed_physical_point_found']];best=max(feasible,key=lambda r:r['maximum_found'],default=None)
    report=dict(status='NUMERICAL_CORRELATED_Q_DIAGNOSTIC_ONLY',rows=rows,largest_found=best,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),pending_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        correlation_source_sha256=hashlib.sha256(Path(correlation.__file__).read_bytes()).hexdigest(),
        first_prism_not_constructed=True,rigorous_native_counterexample_proved=False,rigorous_upper_bound_proved=False,
        candidate_or_truth_read=False,global_recovery_proved=False,seconds=time.perf_counter()-started)
    out=HERE/'second_upper_correlated_pending_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(maximum_found=None if best is None else best['maximum_found'],seconds=report['seconds'])),flush=True)
