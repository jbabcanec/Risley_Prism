"""Test a longer prefix fit on saved estimates under a fixed iteration budget."""
from lisa_failure_probe import *
from risley_lattice.precision import polish_extended
from concurrent.futures import ProcessPoolExecutor,as_completed


def evaluate(row):
    truth=case_at(row['case']);y=vec2pat(truth,1600,80.)
    x0=np.array(row['x18']);start=time.perf_counter()
    x,mse,info=polish_extended(x0,y)
    return dict(case=row['case'],initial_error=float(np.max(abs(x0-truth))),
        x18=x.tolist(),error=float(np.max(abs(x-truth))),mse=mse,info=info,
        seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--cases',default='367816,13901,693471')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    ids={int(v) for v in args.cases.split(',')}
    rows=[r for r in load_rows(args.input) if r['case'] in ids]
    if {r['case'] for r in rows}!=ids:raise ValueError('Missing requested cases')
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(evaluate,rows):
            out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k!='x18'},flush=True)


if __name__=='__main__':main()
