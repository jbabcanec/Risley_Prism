"""Development test of residual frequency proposals on near-fit speed failures."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.residual_recovery import polish_residual_frequencies


def evaluate(row):
    t=case_at(row['case']);y=vec2pat(t,1600,80.);start=time.perf_counter()
    try:
        x,mse,info=polish_residual_frequencies(np.array(row['x18']),y)
        error=float(np.max(abs(x-t)))
        return dict(case=row['case'],x18=x.tolist(),mse=mse,error=error,recovered=error<1e-3,
            info=info,seconds=time.perf_counter()-start)
    except Exception as exc:return dict(case=row['case'],recovered=False,runtime_error=repr(exc),seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/extended_archive_v1.jsonl'
    rows=[r for r in load_rows(source) if not r['recovered'] and np.max(abs(np.array(r['x18'])[:3]-case_at(r['case'])[:3]))>1e-5]
    args.output.with_suffix('.manifest.json').write_text(json.dumps(dict(cases=[r['case'] for r in rows],
        selection='All near-fit extension failures with diagnostic signed-speed error >1e-5; development only',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        solver_sha256=hashlib.sha256((ROOT/'risley_lattice/residual_recovery.py').read_bytes()).hexdigest()),indent=2))
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
