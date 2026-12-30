"""Numerical diagnosis of third512 pending cells in its enlarged Q chart.

Q is the independently bounded upstream source argument, |Q|<=33.5.
We do not reconstruct the first two prisms. A value above512 would obstruct
this relaxed proof kernel, not establish an original18-parameter counterexample.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import hashlib,json,time
import first_upper_pending_lp_probe as common
np=common.np;differential_evolution=common.differential_evolution
HERE=common.HERE;ROOT=common.ROOT


def value(points,radius,details=False):
    points=np.atleast_2d(points);x,u,n=points.T
    with np.errstate(all='ignore'):
        r=common.rays(x,u,n);Tin=x/np.sqrt(1-x*x)
        K=(r['D']-r['E'])/(r['c']*r['E']*r['v']**2)
        # Reparameterize Q=(67/10)*source so the existing exact-at-point
        # three-variable LP enumerator still uses source in[-5,5].
        wc=np.column_stack((-K*r['C']*6.7,-K*r['C']*Tin,K));w0=-3*K*r['C']*r['g']
        yc=np.column_stack((r['A']*6.7,r['A']*Tin,r['T']));y0=3*r['A']*r['g']
        best,hardware=common.geometry_lp(wc,w0,yc,y0,radius)
        violation=np.maximum(np.abs(r['s'])-common.S,0)+np.maximum(.4-r['E'],0)+np.maximum(-r['c'],0)+np.maximum(-r['D'],0)
        ymin=y0+np.sum(np.where(yc>=0,yc*common.LO,yc*common.HI),axis=1)
        ymax=y0+np.sum(np.where(yc>=0,yc*common.HI,yc*common.LO),axis=1)
        violation+=np.maximum(ymin-radius,0)/100+np.maximum(-radius-ymax,0)/100
        valid=(violation<=2e-14)&np.isfinite(best)
        objective=np.where(valid,-best,1e5+1e5*violation)
        objective=np.nan_to_num(objective,nan=1e9,posinf=1e9,neginf=1e9)
    if details:return objective,best,hardware,r,yc,y0,violation
    return objective


if __name__=='__main__':
    started=time.perf_counter();pending_path=HERE/'third_partial_upper_512_checkpoint_01.json';pending=json.loads(pending_path.read_text())
    radius=float(F(pending['output_strip_abs_upper']));rng=np.random.default_rng(20261101);rows=[]
    for index,row in enumerate(pending['pending']):
        bounds=np.array([[float(F(v)) for v in p] for p in row['cell']]);lo,hi=bounds.T
        sample=lo+(hi-lo)*rng.random((2048,3));sample=np.vstack((sample,(lo+hi)/2,np.array(list(product(*bounds)))))
        obj=value(sample,radius);count=int(np.count_nonzero(obj<0));init=sample[np.argsort(obj)[:60]]
        result=differential_evolution(lambda z:value(z.T,radius),bounds,seed=20261101+index,init=init,maxiter=120,
            polish=False,tol=1e-10,atol=0,vectorized=True,updating='deferred')
        z=result.x;obj,best,hardware,r,yc,y0,violation=value(z[None,:],radius,True);valid=bool(obj[0]<0)
        saved=dict(pending_index=index,path=row['path'],original_box=row['cell'],feasible_initial_points=count,
            relaxed_physical_point_found=valid,air_point=z.tolist(),maximum_found=float(best[0]) if valid else None,
            violation=float(violation[0]),function_population_calls=result.nfev)
        if valid:
            hw=hardware[0].copy();hw[0]*=6.7
            saved.update(upstream_Q_gap_screen=hw.tolist(),output=float(y0[0]+yc[0]@hardware[0]),
                projected_face=float(r['s'][0]),normal_root=float(r['E'][0]),gain=float(r['A'][0]))
        rows.append(saved);print(json.dumps(saved),flush=True)
    feasible=[r for r in rows if r['relaxed_physical_point_found']];best=max(feasible,key=lambda r:r['maximum_found'],default=None)
    report=dict(schema='third512_relaxed_chart_lp_diagnostic.v1',status='NUMERICAL_DIAGNOSTIC_ONLY',
        pending_sha256=hashlib.sha256(pending_path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        lp_helper_source_sha256=hashlib.sha256(Path(common.__file__).read_bytes()).hexdigest(),
        rows=rows,largest_found=best,seconds=time.perf_counter()-started,
        upstream_Q_independent_enlargement=True,original_first_two_prisms_not_constructed=True,
        rigorous_upper_bound_proved=False,rigorous_native_counterexample_proved=False,
        candidate_or_truth_read=False,global_recovery_proved=False)
    out=HERE/'third_upper_pending_lp_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(maximum_found=best['maximum_found'] if best else None,seconds=report['seconds'])),flush=True)
