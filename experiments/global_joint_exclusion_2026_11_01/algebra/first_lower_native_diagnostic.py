"""Bounded numerical search for a counterexample to a proposed uniform lower.

This uses original native scalar optics and optimizes affine geometry over
all box corners and output-plane/edge intersections. It produces no bound.
"""
from pathlib import Path
import json,time,hashlib
import first_upper_complete_tree_diagnostic as native
old=native.old;np=old.np


def value(points,R,details=False):
    air,extra=native.native_to_air(points)
    with np.errstate(all='ignore'):
        wc,w0,yc,y0,violation,stages=old.coefficients(air)
        negative,geometry=old.geometry_lp(-wc,-w0,yc,y0,R);minimum=-negative
        violation+=extra;valid=(violation<=2e-14)&np.isfinite(minimum)
        objective=np.nan_to_num(np.where(valid,minimum,1e5+1e5*violation),nan=1e9,posinf=1e9,neginf=1e9)
    if details:return objective,minimum,geometry,air,violation,yc,y0
    return objective


def main():
    out=old.HERE/'first_lower_native_diagnostic.json'
    if out.exists():raise FileExistsError(out)
    started=time.perf_counter();record_path=old.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());R=max(abs(p[0]) for p in record['positions'])+record['eta']
    bounds=np.array([(0,np.sin(np.deg2rad(25))),(-old.S,old.S),(-old.S,old.S),(-old.S,old.S),(1.3,1.8),(1.3,1.8),(1.3,1.8)])
    rng=np.random.default_rng(20261102);best=None;reports=[];deadline=started+35
    for run in range(7):
        if time.perf_counter()>=deadline:break
        limit=min(deadline,time.perf_counter()+4.5);lo,hi=bounds.T;initial=lo+(hi-lo)*rng.random((196,7))
        initial[0]=[0,0,0,0,1.3,1.3,1.3]
        if best is not None:initial[1]=best['native_optical_point']
        result=old.differential_evolution(lambda z:value(z.T,R),bounds,seed=20261102+run,init=initial,
            maxiter=5000,polish=False,tol=1e-11,atol=0,vectorized=True,updating='deferred',
            callback=lambda x,convergence:time.perf_counter()>=limit)
        obj,w,geometry,air,violation,yc,y0=value(result.x[None,:],R,True)
        report=dict(run=run,numerically_feasible=bool(obj[0]<1e5),native_optical_point=result.x.tolist(),
            numerical_partial=float(w[0]),geometry_source_gap_screen=geometry[0].tolist(),
            output=float(y0[0]+yc[0]@geometry[0]),violation=float(violation[0]))
        if report['numerically_feasible']:
            faces=result.x[1:4];up=faces.copy();down=faces.copy();up[0]+=1e-7;down[0]-=1e-7
            fd=(old.forward(result.x[0],up,result.x[4:],geometry[0])-old.forward(result.x[0],down,result.x[4:],geometry[0]))/2e-7
            report['finite_difference_partial']=float(fd)
            if best is None or report['numerical_partial']<best['numerical_partial']:best=report
        reports.append(report);print(json.dumps(report),flush=True)
    report=dict(status='NUMERICAL_DIAGNOSTIC_ONLY',runs=reports,smallest_found=best,
        rigorous_lower_bound_proved=False,rigorous_counterexample_proved=False,
        candidate_or_truth_read=False,global_recovery_proved=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numerical_support_source_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),seconds=time.perf_counter()-started)
    out.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
