"""Isolate extra iterations from gradient stopping in one near-fit case."""
from lisa_failure_probe import *
from scipy.optimize import least_squares
from risley_lattice.separable import ProjectedResidual,NONLINEAR


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    row=next(r for r in load_rows(ROOT/'experiments/results/lisa_2026_09_10/archive_fit_recovery_v1.jsonl') if r['case']==367816)
    x0=np.array(row['x18']);truth=case_at(row['case']);y=vec2pat(truth,1600,80.)
    with args.output.open('x',encoding='utf-8') as out:
        for mode,gtol,ftol in [('original_tolerances_700',1e-12,1e-12),('no_gradient_cutoff_700',None,1e-14)]:
            start=time.perf_counter()
            r=ProjectedResidual(x0,y.ravel(),np.ones(3200,bool),1600,80.)
            fit=least_squares(r.fun,x0[NONLINEAR],jac=r.jac,bounds=(LO[NONLINEAR],HI[NONLINEAR]),
                x_scale=RG[NONLINEAR],ftol=ftol,gtol=gtol,xtol=1e-14,max_nfev=700)
            r.fun(fit.x);x=r.v.copy()
            result=dict(case=row['case'],mode=mode,x18=x.tolist(),
                error=float(np.max(abs(x-truth))),mse=float(np.mean((vec2pat(x,1600,80.)-y)**2)),
                nfev=fit.nfev,status=fit.status,message=fit.message,seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print({k:v for k,v in result.items() if k!='x18'},flush=True)


if __name__=='__main__':main()
