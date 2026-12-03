"""Independent glass-index starts preserving leading deflection amplitudes."""
from lisa_failure_probe import *
from itertools import product
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.precision import polish_extended


def evaluate(spec):
    case,x0,glass=spec;t=case_at(case);y=vec2pat(t,1600,80.);x0=np.array(x0)
    x=x0.copy();x[9:12]=glass
    # Paraxial product compensation is a proposal only; canonical residual
    # chooses the result, and no claim assumes this approximation is exact.
    x[3:6]=np.rad2deg(np.arctan(np.tan(np.deg2rad(x0[3:6]))*(x0[9:12]-1)/(x[9:12]-1)))
    x=np.clip(x,LO,HI);start=time.perf_counter()
    x,mse,info=polish_extended(x,y,max_nfev=1600)
    return dict(case=case,glass_start=list(glass),x18=x.tolist(),mse=mse,
        error=float(np.max(abs(x-t))),info=info,seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    r=load_rows(ROOT/'experiments/results/lisa_2026_09_10/relation_extended_357166.jsonl')[0]
    specs=[(r['case'],r['x18'],g) for g in product((1.35,1.65),repeat=3)]
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,s) for s in specs]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k!='x18'},flush=True)


if __name__=='__main__':main()
