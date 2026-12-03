"""Bounded first-partial maximum search using the completed1024 tree.

All optical and affine geometry ranges are original native ranges. Native
projected-face coordinates remove unattainable independent outgoing-ray
combinations during optimization. The common pointwise geometry LP is only
a numerical proposer. No candidate, observed fitting initialization or truth
is used, and this file does not prove an upper bound.
"""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,time
import first_upper_pending_lp_probe as old
np=old.np;differential_evolution=old.differential_evolution
HERE=old.HERE;ROOT=old.ROOT


def native_to_air(points):
    points=np.atleast_2d(points);x=points[:,0];initial=x.copy();outs=[];violation=np.zeros(len(x))
    with np.errstate(all='ignore'):
        for j in range(3):
            s=points[:,1+j];n=points[:,4+j];c=np.sqrt(1-s*s);B=np.sqrt(n*n-x*x)
            q=c*x+s*B;violation+=np.maximum(abs(q)-1,0)
            E=np.sqrt(np.maximum(0,1-q*q));u=c*q-s*E;v=s*q+c*E
            violation+=np.maximum(-v,0);outs.append(u);x=u
    return np.column_stack((initial,*outs,points[:,4:])),violation


def value(points,radius,details=False):
    air,extra=native_to_air(points);obj,best,geometry,stages,yc,y0,violation=old.value(air,radius,True)
    violation+=extra;valid=(violation<=2e-14)&np.isfinite(best)
    obj=np.where(valid,-best,1e5+1e5*violation);obj=np.nan_to_num(obj,nan=1e9,posinf=1e9,neginf=1e9)
    if details:return obj,best,geometry,air,stages,yc,y0,violation
    return obj


def main():
    start=time.perf_counter();deadline=start+30
    directory=HERE.parent/'ibex/first_face_upper_v4';summary=json.loads((directory/'cover60.json').read_text())
    certificate=json.loads((directory/'certificate.json').read_text());tree=directory/'cover60.jsonl'
    expected=certificate['artifact_hashes'][str(tree.relative_to(ROOT))]
    assert hashlib.sha256(tree.read_bytes()).hexdigest()==expected
    root=np.array(summary['result']['root']);pending={'':root};leaves=[];kinds={}
    for line in tree.read_text().splitlines():
        row=json.loads(line);box=pending.pop(row['path'])
        if row['kind']=='split':
            j=row['dimension'];mid=row['midpoint'];left=box.copy();right=box.copy();left[j,1]=mid;right[j,0]=mid
            pending[row['path']+'0']=left;pending[row['path']+'1']=right
        else:
            kinds[row['kind']]=kinds.get(row['kind'],0)+1
            if row['kind']=='proved_upper':leaves.append((row['path'],box))
    assert not pending
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    radius=max(abs(row[0]) for row in record['positions'])+record['eta']
    beam=np.sin(25*np.pi/180);bounds=np.array([(0,beam),(-old.S,old.S),(-old.S,old.S),(-old.S,old.S),(1.3,1.8),(1.3,1.8),(1.3,1.8)])
    mids=np.array([box.mean(axis=1) for _,box in leaves]);mid_obj,mid_best,mid_geo,stages,_,_,mid_violation=old.value(mids,radius,True)
    admissible=(mid_obj<0)&(mids[:,0]<=beam)
    native=np.column_stack((mids[:,0],*[r['s'] for r in stages],mids[:,4:]))
    feasible=native[admissible];rank=np.argsort(mid_obj[admissible]);feasible=feasible[rank]
    rng=np.random.default_rng(20261103);population_size=196;results=[]
    best=None
    for run in range(6):
        if time.perf_counter()>=deadline:break
        limit=min(deadline,time.perf_counter()+4.2)
        lo,hi=bounds.T;random=lo+(hi-lo)*rng.random((population_size,7))
        if len(feasible):
            take=min(98,len(feasible));selection=np.linspace(0,min(len(feasible)-1,2000),take).astype(int)
            random[:take]=feasible[selection]
        # Preserve the leading observed feasible point, while varying the
        # remaining population and seed for separate basins.
        if best is not None:random[0]=best['native_optical_point']
        result=differential_evolution(lambda z:value(z.T,radius),bounds,seed=20261103+run,init=random,
            maxiter=5000,polish=False,tol=1e-11,atol=0,vectorized=True,updating='deferred',
            callback=lambda x,convergence:time.perf_counter()>=limit)
        z=result.x;obj,w,geom,air,stage,yc,y0,violation=value(z[None,:],radius,True)
        saved=dict(run=run,feasible=bool(obj[0]<0),native_optical_point=z.tolist(),
            maximum_found=float(w[0]) if obj[0]<0 else None,violation=float(violation[0]),population_calls=result.nfev)
        if obj[0]<0:
            hw=geom[0];faces=z[1:4];delta=1e-7;up=faces.copy();down=faces.copy();up[0]+=delta;down[0]-=delta
            fd=(old.forward(z[0],up,z[4:],hw)-old.forward(z[0],down,z[4:],hw))/(2*delta)
            saved.update(air_point=air[0].tolist(),geometry_source_gap_screen=hw.tolist(),
                output=float(y0[0]+yc[0]@hw),finite_difference_derivative=float(fd),
                relative_derivative_discrepancy=float(abs(fd-w[0])/max(1,abs(w[0]))),
                root_values=[float(r['E'][0]) for r in stage],gain_values=[float(r['A'][0]) for r in stage])
            if best is None or saved['maximum_found']>best['maximum_found']:best=saved
        results.append(saved);print(json.dumps(saved),flush=True)
    report=dict(schema='complete_first1024_tree_lower_cap_diagnostic.v1',status='NUMERICAL_DIAGNOSTIC_ONLY',
        completed_tree_sha256=expected,completed_certificate_sha256=hashlib.sha256((directory/'certificate.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        numerical_support_source_sha256=hashlib.sha256(Path(old.__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),output_strip_abs_upper=radius,
        tree_terminal_counts=kinds,bounded_leaf_midpoints_tested=len(mids),native_feasible_midpoints=int(admissible.sum()),
        largest_feasible_midpoint_partial=float(np.max(mid_best[admissible])) if np.any(admissible) else None,
        optimizer_coordinate_order=['beam_sine','projected_face_sine1','projected_face_sine2','projected_face_sine3','n1','n2','n3'],
        native_optical_bounds=bounds.tolist(),geometry_lp='Originalsource[-5,5],gap[2,15],screen[50,200]; all box vertices and output-plane/edge intersections',
        results=results,largest_found=best,time_budget_seconds=30,seconds=time.perf_counter()-start,
        candidate_or_truth_read=False,rigorous_partial_upper_proved=False,rigorous_counterexample_proved=False,global_recovery_proved=False)
    out=HERE/'first_upper_complete_tree_diagnostic.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(maximum_found=None if best is None else best['maximum_found'],seconds=report['seconds'])),flush=True)


if __name__=='__main__':main()
