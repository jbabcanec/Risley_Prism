"""Adaptive development follow-up of the twelve unsolved 30-case proposals."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.clusters import solve18_clusters


def evaluate(row):
    truth=case_at(row['case']);y=vec2pat(truth,1600,80.);start=time.perf_counter()
    try:
        x,mse,route,info=solve18_clusters(y)
        return dict(case=row['case'],x18=None if x is None else x.tolist(),mse=mse,route=route,
            error=None if x is None else float(np.max(abs(x-truth))),info={k:v for k,v in info.items() if k in ('trials','generators','screen_errors')},
            seconds=time.perf_counter()-start)
    except Exception as exc:return dict(case=row['case'],runtime_error=repr(exc),seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/frequency_candidates_v1.jsonl'
    rows=[r for r in load_rows(source) if r.get('error') is None or r['error']>=1e-3]
    manifest=dict(cases=[r['case'] for r in rows],selection='All failures of the frozen 30-case frequency-candidate development cohort',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        solver_sha256=hashlib.sha256((ROOT/'risley_lattice/clusters.py').read_bytes()).hexdigest())
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
