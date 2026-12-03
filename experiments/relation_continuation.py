"""Data-only continuation of a saved repeated-speed candidate."""
from lisa_failure_probe import *
from risley_lattice.relations import fit_speed_relation
from risley_lattice.separable import trf_separable


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--case',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    row=next(r for r in load_rows(args.input) if r['case']==args.case)
    x=np.asarray(row['x18']);truth=case_at(row['case']);y=vec2pat(truth,1600,80.)
    # Infer the closest repeated-magnitude pair from the saved estimate only.
    i,j=min(((i,j) for i in range(3) for j in range(i+1,3)),key=lambda p:abs(abs(x[p[0]])-abs(x[p[1]])))
    k=next(i0 for i0 in range(3) if i0 not in (i,j))
    B=np.zeros((3,2));B[k,0]=1;B[i,1]=1;B[j,1]=np.sign(x[i]*x[j])
    with args.output.open('x',encoding='utf-8') as out:
        for n,budget in [(200,1000),(800,400),(1600,200)]:
            start=time.perf_counter()
            x,mse,info=fit_speed_relation(x,y[:n],B,max_nfev=budget)
            result=dict(case=row['case'],stage=f'relation_T{n*DT}',x18=x.tolist(),
                mse=mse,full_mse=float(np.mean((vec2pat(x,1600,80.)-y)**2)),
                error=float(np.max(abs(x-truth))),info=info,seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print({k:v for k,v in result.items() if k!='x18'},flush=True)
        start=time.perf_counter()
        x,mse=trf_separable(x,y.ravel(),np.ones(3200,bool),LO,HI,max_nfev=200,n_pts=1600,time_limit=80.)
        result=dict(case=row['case'],stage='released',x18=x.tolist(),mse=mse,
            error=float(np.max(abs(x-truth))),seconds=time.perf_counter()-start)
        out.write(json.dumps(result)+'\n');out.flush()
        print({k:v for k,v in result.items() if k!='x18'},flush=True)


if __name__=='__main__':main()
