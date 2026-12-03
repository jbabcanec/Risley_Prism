"""Paired longer-prefix refinement of the frozen 339 near-fit archive cases."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.precision import polish_extended
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError


def evaluate(row):
    start=time.perf_counter();truth=case_at(row['case'],row['seed0'])
    x0=np.array(row['trail'][-1]['x18']);y=vec2pat(truth,1600,80.)
    r=dict(case=row['case'],seed0=row['seed0'],initial_error=float(np.max(abs(x0-truth))))
    try:
        x,mse,info=polish_extended(x0,y)
        error=float(np.max(abs(x-truth)))
        r.update(x18=x.tolist(),mse=mse,error=error,recovered=bool(error<1e-3),info=info)
        try:
            _,_,margins=forward_point(x,1600,80.)
            r['estimate_physical']=dict(status='certified_admissible',margins=margins)
        except MarginError as exc:r['estimate_physical']=dict(status='refused',reason=str(exc))
    except Exception as exc:r.update(runtime_error=repr(exc),recovered=False)
    r['seconds']=time.perf_counter()-start
    return r


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    base=ROOT/'experiments/results/lisa_2026_09_10/archive_fit_recovery_v1.manifest.json'
    frozen=json.loads(base.read_text());ids=set(frozen['cases'])
    rows=[r for r in load_rows(args.input) if r['case'] in ids]
    if len(rows)!=len(ids):raise ValueError('Incomplete frozen cohort')
    rows.sort(key=identity_order)
    manifest=dict(cases=[r['case'] for r in rows],count=len(rows),
        selection_manifest_sha256=hashlib.sha256(base.read_bytes()).hexdigest(),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['risley_lattice/precision.py','experiments/extended_archive_recovery.py']},
        protocol='Original saved estimate; prefix 200 samples / 1000 iterations; canonical full polish; no truth in selection')
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    completed=[]
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();completed.append(r);out.write(json.dumps(r)+'\n');out.flush()
            if len(completed)%10==0 or len(completed)==len(rows):
                summary=dict(completed=len(completed),expected=len(rows),
                    recovered=sum(r['recovered'] for r in completed),
                    runtime_errors=sum('runtime_error' in r for r in completed))
                args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
                print(summary,flush=True)


if __name__=='__main__':main()
