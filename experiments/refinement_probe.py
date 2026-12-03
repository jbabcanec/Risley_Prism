"""Compare numerical scaling and stopping rules on saved near-fit candidates."""
from lisa_failure_probe import *
from scipy.optimize import least_squares
from risley_lattice.separable import ProjectedResidual, NONLINEAR
from risley_lattice.solve import trf


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--cases',default='367816,13901,693471')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    ids={int(v) for v in args.cases.split(',')}
    rows=[r for r in load_rows(args.input) if r['case'] in ids]
    if {r['case'] for r in rows}!=ids:raise ValueError('Missing requested cases')
    with args.output.open('x',encoding='utf-8') as out:
        for row in rows:
            truth=case_at(row['case']);y=vec2pat(truth,1600,80.)
            for mode in ['scaled_residual','scaled_residual_jac','gauss_newton']:
                x0=np.array(row['x18']);r=ProjectedResidual(x0,y.ravel(),np.ones(3200,bool),1600,80.)
                start=time.perf_counter();q=x0[NONLINEAR].copy();diagnostics=[]
                if mode.startswith('scaled_residual'):
                    scale=1e6
                    fit=least_squares(lambda q:scale*r.fun(q),q,jac=lambda q:scale*r.jac(q),
                        bounds=(LO[NONLINEAR],HI[NONLINEAR]),
                        x_scale='jac' if mode.endswith('_jac') else RG[NONLINEAR],
                        ftol=1e-14,gtol=None,xtol=1e-14,max_nfev=700)
                    q=fit.x;diagnostics=dict(nfev=fit.nfev,status=fit.status,message=fit.message)
                else:
                    for iteration in range(100):
                        f=r.fun(q).copy();J=r.jac(q);old=float(f@f)
                        dq=np.linalg.lstsq(J*RG[NONLINEAR],-f,rcond=1e-15)[0]*RG[NONLINEAR]
                        accepted=False
                        for k in range(24):
                            step=2.**(-k);trial=q+step*dq
                            if np.any(trial<=LO[NONLINEAR]) or np.any(trial>=HI[NONLINEAR]):continue
                            fn=r.fun(trial);new=float(fn@fn)
                            if new<old:
                                q=trial;accepted=True;break
                        diagnostics.append(dict(iteration=iteration,cost=old,step=step,accepted=accepted))
                        if not accepted:break
                r.fun(q);x=r.v.copy();mse=float(np.mean((vec2pat(x,1600,80.)-y)**2))
                result=dict(case=row['case'],mode=mode,initial_error=float(np.max(abs(x0-truth))),
                    error=float(np.max(abs(x-truth))),mse=mse,x18=x.tolist(),
                    diagnostics=diagnostics,seconds=time.perf_counter()-start)
                out.write(json.dumps(result)+'\n');out.flush()
                print({k:v for k,v in result.items() if k not in ('x18','diagnostics')},flush=True)


if __name__=='__main__':main()
