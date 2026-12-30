"""Freeze and check the integrated ladder on development and fresh pilot cases."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.recovery_ladder import solve18_recovery_ladder


def evaluate(row):
    t=case_at(row['case'],row['seed0']);y=vec2pat(t,1600,80.);start=time.perf_counter()
    try:
        x,mse,route,info=solve18_recovery_ladder(y)
        error=None if x is None else float(np.max(abs(x-t)))
        return dict(case=row['case'],seed0=row['seed0'],x18=None if x is None else x.tolist(),
            error=error,recovered=error is not None and error<1e-3,mse=mse,route=route,info=info,
            seconds=time.perf_counter()-start)
    except Exception as exc:return dict(case=row['case'],recovered=False,runtime_error=repr(exc),seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--fresh',type=int,default=0)
    args=parser.parse_args()
    resultdir=ROOT/'experiments/results/lisa_2026_09_10'
    if args.fresh:
        excluded=set()
        for name in ['frequency_candidates_v1.jsonl','relation_recovery_v1.jsonl','archive_fit_recovery_v1.manifest.json']:
            path=resultdir/name
            if name.endswith('manifest.json'):excluded.update(json.loads(path.read_text())['cases'])
            else:excluded.update(r['case'] for r in load_rows(path))
        rows=[r for r in load_rows(resultdir/'classification_all/cases.jsonl')
            if r['physical']['status']=='certified_admissible' and r['case'] not in excluded]
        rows.sort(key=lambda r:hashlib.sha256(f"ladder-holdout-v1:{r['seed0']}:{r['case']}".encode()).hexdigest())
        rows=rows[:args.fresh];selection='Fresh hash-selected pilot; no tuning on results during this run'
    else:
        rows=[dict(case=c,seed0=424242) for c in [313904,357166,406607,514333,260303,145328,649657]]
        selection='Seven development cases exercise repeated-order, merged-line and weak-line routes'
    files=['recovery_ladder.py','frequency_candidates.py','clusters.py','relations.py','precision.py','glass_search.py']
    manifest=dict(cases=[r['case'] for r in rows],selection=selection,
        source_hashes={f:hashlib.sha256((ROOT/'risley_lattice'/f).read_bytes()).hexdigest() for f in files},
        native_tolerance=1e-3,known_truth_used='Generate observations and score only; never passed to ladder')
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    print('SELECTED',[r['case'] for r in rows],flush=True)
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
