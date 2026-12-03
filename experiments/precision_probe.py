"""Data-only correction-based refinement of saved estimates."""
from lisa_failure_probe import *
from risley_lattice.precision import polish_precision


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
            t=case_at(row['case']);y=vec2pat(t,1600,80.);x0=np.array(row['x18'])
            start=time.perf_counter();x,mse,info=polish_precision(x0,y)
            result=dict(case=row['case'],initial_error=float(np.max(abs(x0-t))),
                error=float(np.max(abs(x-t))),x18=x.tolist(),mse=mse,info=info,
                seconds=time.perf_counter()-start)
            out.write(json.dumps(result)+'\n');out.flush()
            print({k:v for k,v in result.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
