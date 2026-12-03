"""Bounded adversarial diagnostics for finite-endpoint secant coefficients."""
from endpoint_secant_probe import *
from scipy.optimize import differential_evolution


def evaluate(z,radius):
    z=np.asarray(z);z=z[:,None] if z.ndim==1 else z
    beam=np.deg2rad(z[0]);source=z[1];ng=z[2:5].T;gap=z[5];distance=z[6]
    a,y1,p1=trace(beam,source,ng,gap,distance,z[7:10].T)
    b,y2,p2=trace(beam,source,ng,gap,distance,z[10:13].T);W,_=secants(a,b)
    penalty=np.maximum(np.abs(y1)-radius,0)+np.maximum(np.abs(y2)-radius,0)
    for rows in (a,b):penalty+=100*np.maximum(1/6-rows[1]['E'],0)+100*np.maximum(.4-rows[2]['E'],0)
    valid=p1&p2&np.isfinite(W).all(1)
    return W,penalty,valid,y1,y2


if __name__=='__main__':
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    radius=max(abs(row[0]) for row in record['positions'])+record['eta'];S=np.sin(np.pi/10)
    bounds=[(-25,25),(-5,5)]+[(1.3,1.8)]*3+[(2,15),(50,200)]+[(-S,S)]*6
    results=[];started=time.perf_counter()
    for j in range(3):
        launch=time.perf_counter()
        def objective(z):
            W,penalty,valid,_,_=evaluate(z,radius)
            return np.where(valid,-W[:,j]+100000*penalty,1e12)
        result=differential_evolution(objective,bounds,popsize=12,maxiter=300,tol=1e-9,polish=False,
            seed=20261101+j,vectorized=True,updating='deferred',workers=1,
            callback=lambda x,convergence:time.perf_counter()-launch>20)
        W,penalty,valid,y1,y2=evaluate(result.x,radius)
        results.append(dict(coordinate=j,maximum_found=float(W[0,j]),all_weights=W[0].tolist(),
            original_native_scalar_test_point=result.x.tolist(),constraint_penalty=float(penalty[0]),
            physical=bool(valid[0]),qualified=bool(valid[0] and penalty[0]<=1e-10),
            endpoint_outputs=[float(y1[0]),float(y2[0])],iterations=result.nit,seconds=time.perf_counter()-launch))
    out=HERE/'endpoint_secant_adversarial.json'
    if out.exists():raise FileExistsError(out)
    report=dict(status='NUMERICAL_DIAGNOSTIC_ONLY',results=results,record_radius=radius,
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        secant_source_sha256=hashlib.sha256((HERE/'endpoint_secant_probe.py').read_bytes()).hexdigest(),
        total_seconds=time.perf_counter()-started,no_global_coefficient_upper_proved=True,no_native_region_excluded=True,
        candidate_fit_or_truth_read=False,global_recovery_proved=False)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='results'}),flush=True)
    print(json.dumps([dict(coordinate=r['coordinate'],maximum_found=r['maximum_found'],qualified=r['qualified'],iterations=r['iterations']) for r in results]),flush=True)
