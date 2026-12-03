"""Targeted numerical second512 outer-chart LP diagnostic, not a proof."""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import hashlib,json,time
import first_upper_pending_lp_probe as common
np=common.np;differential_evolution=common.differential_evolution
HERE=common.HERE;ROOT=common.ROOT


def value(points,radius,details=False):
    points=np.atleast_2d(points);x,y,z,n,N=points.T
    with np.errstate(all='ignore'):
        a=common.rays(x,y,n);b=common.rays(y,z,N);T1=x/np.sqrt(1-x*x)
        factor=a['v']*(a['D']-a['E'])/(a['c']*a['E']*b['A']*b['v']**3)
        M=b['J']*a['A']-b['K']*a['C'];Lg=b['K']+M*T1+b['J']*a['T']
        wc=factor[:,None]*np.column_stack((1.81*M,Lg,np.ones(len(x))))
        w0=factor*(3*M*a['g']+3*b['J']*b['g']+b['R'])
        yc=np.column_stack((1.81*b['A']*a['A'],b['A']*(a['A']*T1+a['T']),b['T']))
        y0=3*b['A']*(a['A']*a['g']+b['g'])
        best,hardware=common.geometry_lp(wc,w0,yc,y0,radius)
        violation=np.zeros(len(x))
        for r,e in ((a,1/6),(b,.4)):
            violation+=np.maximum(np.abs(r['s'])-common.S,0)+np.maximum(e-r['E'],0)+np.maximum(-r['c'],0)+np.maximum(-r['D'],0)
        ymin=y0+np.sum(np.where(yc>=0,yc*common.LO,yc*common.HI),axis=1)
        ymax=y0+np.sum(np.where(yc>=0,yc*common.HI,yc*common.LO),axis=1)
        violation+=np.maximum(ymin-radius,0)/100+np.maximum(-radius-ymax,0)/100
        valid=(violation<=2e-14)&np.isfinite(best)
        objective=np.nan_to_num(np.where(valid,-best,1e5+1e5*violation),nan=1e9,posinf=1e9,neginf=1e9)
    if details:return objective,best,hardware,(a,b),yc,y0,violation
    return objective


if __name__=='__main__':
    started=time.perf_counter();pending_path=HERE/'second_partial_upper_512_v2_checkpoint_02.json';pending=json.loads(pending_path.read_text())
    radius=float(F(pending['output_strip_abs_upper']));rng=np.random.default_rng(20261101);rows=[]
    for index,row in enumerate(pending['pending']):
        bounds=np.array([[float(F(v)) for v in p] for p in row['cell']]);lo,hi=bounds.T
        sample=lo+(hi-lo)*rng.random((2048,5));sample=np.vstack((sample,(lo+hi)/2,np.array(list(product(*bounds)))))
        obj=value(sample,radius);count=int(np.count_nonzero(obj<0));init=sample[np.argsort(obj)[:100]]
        result=differential_evolution(lambda z:value(z.T,radius),bounds,seed=20261101+index,init=init,maxiter=100,
            polish=False,tol=1e-10,atol=0,vectorized=True,updating='deferred')
        z=result.x;obj,best,hardware,stages,yc,y0,violation=value(z[None,:],radius,True);valid=bool(obj[0]<0)
        saved=dict(pending_index=index,path=row['path'],original_box=row['cell'],feasible_initial_points=count,
            relaxed_physical_point_found=valid,air_point=z.tolist(),maximum_found=float(best[0]) if valid else None,
            violation=float(violation[0]),function_population_calls=result.nfev)
        if valid:
            hw=hardware[0].copy();hw[0]*=1.81
            saved.update(upstream_Q_gap_screen=hw.tolist(),output=float(y0[0]+yc[0]@hardware[0]),
                projected_faces=[float(r['s'][0]) for r in stages],normal_roots=[float(r['E'][0]) for r in stages],gains=[float(r['A'][0]) for r in stages])
        rows.append(saved);print(json.dumps({k:saved[k] for k in ('pending_index','relaxed_physical_point_found','maximum_found','violation')}),flush=True)
    feasible=[r for r in rows if r['relaxed_physical_point_found']];best=max(feasible,key=lambda r:r['maximum_found'],default=None)
    report=dict(schema='second512_relaxed_chart_lp_diagnostic.v1',status='NUMERICAL_DIAGNOSTIC_ONLY',
        pending_sha256=hashlib.sha256(pending_path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        lp_helper_source_sha256=hashlib.sha256(Path(common.__file__).read_bytes()).hexdigest(),rows=rows,largest_found=best,seconds=time.perf_counter()-started,
        upstream_Q_independent_enlargement=True,original_first_prism_not_constructed=True,
        rigorous_upper_bound_proved=False,rigorous_native_counterexample_proved=False,candidate_or_truth_read=False,global_recovery_proved=False)
    out=HERE/'second_upper_pending_lp_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(maximum_found=best['maximum_found'] if best else None,seconds=report['seconds'])),flush=True)
