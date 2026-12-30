"""Full-record spectral init, short-prefix completion, full-record verification.

All candidates and selection use data only. Truth enters generation/scoring.
This bounded development experiment does not establish a recovery rate.
"""
from lisa_failure_probe import *
from risley_lattice.spectral import extract_speeds
from risley_lattice.angles import nominal_rest, proj_phases
from risley_lattice.solve import _branch_inits, trf
from risley_lattice.separable import trf_separable


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frontend',choices=['fft','pencil'],default='fft')
    parser.add_argument('--cases',default='')
    parser.add_argument('--budget',type=int,default=60)
    parser.add_argument('--raw-bases',action='store_true')
    args=parser.parse_args()
    ids={int(c) for c in args.cases.split(',') if c}
    rows=[r for r in load_rows(args.input) if not ids or r['case'] in ids]
    with args.output.open('x',encoding='utf-8') as out:
        for row in rows:
            start=time.perf_counter();truth=np.asarray(row['truth']);T=row['T'];n=int(T/DT)
            y=vec2pat(truth,n,T);N,info=extract_speeds(y,DT,frontend=args.frontend)
            print(f"START {row['case']} N={N} truth-diagnostic={truth[:3]}",flush=True)
            mask=np.asarray(info.get('mask',np.ones(n,bool)))
            p=min(200,n);yp=y[:p];mp=mask[:p];rest=nominal_rest(yp)
            candidates=[] if N is None else [N]
            candidates.extend(np.asarray(a) for a in info.get('alts',[])[:6])
            if args.raw_bases:
                lines=np.asarray(info['lines']);amplitudes=np.asarray(info['line_amplitudes'])
                ids=[i for i in np.argsort(-amplitudes) if .1<=abs(lines[i])<=3.5]
                raw=[]
                for k in ids[2:]:
                    ns=lines[[ids[0],ids[1],k]]
                    raw.append(ns[np.argsort(-abs(ns))])
                candidates=raw+candidates
            trials=[];best=None
            for ci,speeds in enumerate(candidates):
                if len(speeds)!=3 or np.max(abs(speeds))>3.5:continue
                if args.raw_bases:
                    from risley_lattice.lattice import lattice_fit
                    _,K,c,_=lattice_fit(y[:,0]+1j*y[:,1],np.arange(n)*DT,mask,speeds,
                        B=3,iters=0,sharp=True)
                    cc=np.array([c[np.argmin(abs(K-np.eye(3)[i]).sum(1))] for i in range(3)])
                    phases=np.angle(cc,deg=True);amps=abs(cc)
                else:
                    phases,amps=proj_phases(yp,speeds)
                for init,tag in _branch_inits(speeds,phases,amps,rest):
                    x,mse=trf_separable(np.r_[init,rest],yp.ravel(),np.repeat(mp,2),LO,HI,
                        max_nfev=args.budget,n_pts=p,time_limit=p*DT)
                    full_mse=float(np.mean((vec2pat(x,n,T)[mask]-y[mask])**2))
                    if mse<1e-10:
                        x,full_mse=trf(x,y.ravel(),np.repeat(mask,2),LO,HI,
                            max_nfev=40,n_pts=n,time_limit=T)
                    trials.append(dict(candidate=ci,branch=tag,prefix_mse=mse,full_mse=full_mse))
                    if best is None or full_mse<best[1]:best=(x,full_mse)
                    if full_mse<1e-18:break
                if best is not None and best[1]<1e-18:break
            result=dict(case=row['case'],T=T,frontend=args.frontend,prefix_points=p,budget=args.budget,
                raw_bases=args.raw_bases,N=None if N is None else N.tolist(),trials=trials,
                x18=None if best is None else best[0].tolist(),
                mse=None if best is None else best[1],
                error=None if best is None else float(np.max(abs(best[0]-truth))),
                mask=mask.tolist(),seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print(json.dumps({k:v for k,v in result.items() if k not in ('mask','x18','trials')}),flush=True)

if __name__=='__main__':main()
