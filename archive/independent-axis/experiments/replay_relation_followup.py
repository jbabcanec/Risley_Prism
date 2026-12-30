"""Reimpose an observed near-equal speed hypothesis before long local fitting."""
from lisa_failure_probe import *
from scipy.optimize import least_squares
from risley_lattice.relations import RelationResidual
from risley_lattice.precision import polish_extended
from risley_lattice.fmodel import forward_point


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/full_replay_v1/cases.jsonl'
    original=next(r for r in load_rows(source) if r['case']==args.case)
    x=np.array(original['x18']);truth=case_at(args.case);y=vec2pat(truth,1600,80.)
    i,j=min(((i,j) for i in range(3) for j in range(i+1,3)),
        key=lambda pair:abs(abs(x[pair[0]])-abs(x[pair[1]])))
    k=next(k for k in range(3) if k not in (i,j))
    B=np.zeros((3,2));B[k,0]=1;B[i,1]=1;B[j,1]=np.sign(x[j]*x[i])
    assert abs(abs(x[i])-abs(x[j]))<1/80.,'No near-relation in returned estimate'
    start=time.perf_counter();r=RelationResidual(x,y[:200],B)
    fit=least_squares(r.fun,r.q0,jac=r.jac,bounds=(r.lo,r.hi),x_scale=r.scale,
        max_nfev=3000,ftol=1e-14,xtol=1e-14,gtol=None)
    r.fun(fit.x);proposal=r.base.v.copy()
    x,mse,info=polish_extended(proposal,y,max_nfev=1000)
    _,_,physical=forward_point(x,1600,80.)
    error=float(np.max(abs(x-truth)))
    record=dict(case=args.case,x18=x.tolist(),error=error,recovered=error<.001,
        mse=mse,relation_map=B.tolist(),relation_nfev=fit.nfev,info=info,
        physical_margins=physical,seconds=time.perf_counter()-start,
        scope='Adaptive observation-only repair from frozen replay estimate',
        original_row_sha256=hashlib.sha256(json.dumps(original,sort_keys=True).encode()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open('x',encoding='utf-8') as out:out.write(json.dumps(record)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k not in ('x18','info')}),flush=True)


if __name__=='__main__':main()
