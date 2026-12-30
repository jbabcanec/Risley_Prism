"""Data-only final polishing experiment for near-fitting windowed outputs."""
from lisa_failure_probe import *
from risley_lattice.separable import trf_separable


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[r for r in load_rows(args.input) if r['mse'] is not None and 1e-18<=r['mse']<1e-4]
    with args.output.open('x',encoding='utf-8') as out:
        for row in rows:
            print('START',row['case'],flush=True)
            T=row['T'];n=int(T/DT);truth=case_at(row['case']);y=vec2pat(truth,n,T)
            start=time.perf_counter()
            x,mse=trf_separable(np.asarray(row['x18']),y.ravel(),np.repeat(row['mask'],2),LO,HI,
                n_pts=n,time_limit=T,max_nfev=100)
            result=dict(case=row['case'],T=T,x18=x.tolist(),mse=mse,
                error=float(np.max(abs(x-truth))),seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print({k:v for k,v in result.items() if k!='x18'},flush=True)

if __name__=='__main__':main()
