"""Adaptive follow-up of all 48 failures in the frozen near-fit cohort."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.glass_search import polish_glass_grid
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError


def evaluate(row):
    t=case_at(row['case']);y=vec2pat(t,1600,80.);start=time.perf_counter()
    result=dict(case=row['case'])
    try:
        x,mse,info=polish_glass_grid(np.array(row['x18']),y)
        error=float(np.max(abs(x-t)))
        result.update(x18=x.tolist(),error=error,mse=mse,recovered=bool(error<1e-3),info=info)
        try:
            _,_,margins=forward_point(x,1600,80.)
            result['estimate_physical']=dict(status='certified_admissible',margins=margins)
        except MarginError as exc:result['estimate_physical']=dict(status='refused',reason=str(exc))
    except Exception as exc:result.update(runtime_error=repr(exc),recovered=False)
    result['seconds']=time.perf_counter()-start;return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/extended_archive_v1.jsonl'
    rows=[r for r in load_rows(source) if not r['recovered']]
    manifest=dict(cases=[r['case'] for r in rows],count=len(rows),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in
            ['risley_lattice/glass_search.py','risley_lattice/precision.py','experiments/glass_archive_recovery.py']},
        scope='Adaptive development follow-up; selection from prior parameter-error evaluation; restart and ranking data-only')
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    completed=[]
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();completed.append(r);out.write(json.dumps(r)+'\n');out.flush()
            summary=dict(completed=len(completed),expected=len(rows),recovered=sum(v['recovered'] for v in completed),
                runtime_errors=sum('runtime_error' in v for v in completed))
            args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))
            print(dict(summary,case=r['case'],error=r.get('error')),flush=True)


if __name__=='__main__':main()
