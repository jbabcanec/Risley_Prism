"""Adversarial numerical derivative probe; no theorem or exclusion claim."""
from pathlib import Path
import json,time
from monotonicity_probe import np,trace
from scipy.optimize import differential_evolution


def main():
    start=time.perf_counter();reports=[]
    cap=np.sin(np.deg2rad(18));beam=np.sin(np.deg2rad(25))
    bounds=[(-cap,cap)]*3+[(1.3,1.8)]*3+[(-beam,beam),(-5,5),(2,15),(50,200)]
    for prism in range(3):
        def objective(vector):
            z=np.asarray(vector);scalar=z.ndim==1
            if scalar:z=z[:,None]
            s=z[:3].T.astype(complex);s[:,prism]+=1e-25j
            values,valid=trace(s,z[3:6].T,z[6],z[7],z[8],z[9])
            answer=np.where(valid,values.imag/1e-25,1e9)
            return float(answer[0]) if scalar else answer
        result=differential_evolution(objective,bounds,seed=20261101+prism,
            vectorized=True,updating='deferred',popsize=24,maxiter=350,tol=1e-8,polish=False)
        report=dict(prism=prism,minimum_numerical_derivative=float(result.fun),
            parameters=result.x.tolist(),generations=result.nit,evaluations=result.nfev,
            negative_counterexample_found=bool(result.fun<0))
        reports.append(report);print(json.dumps(report),flush=True)
    output=dict(status='diagnostic_only',parameter_order=['s1','s2','s3','n1','n2','n3','beam_sine','source','gap','distance'],
        probes=reports,seconds=time.perf_counter()-start,global_monotonicity_proved=False,exclusion_claimed=False)
    Path(__file__).with_suffix('.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':main()
