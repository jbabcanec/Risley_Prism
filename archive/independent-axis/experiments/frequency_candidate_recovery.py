"""Frozen stratified development test on previously reference-unresolved cases."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from risley_lattice.frequency_candidates import solve18_frequency_candidates


def evaluate(row):
    truth=case_at(row['case'],row['seed0']);y=vec2pat(truth,1600,80.)
    start=time.perf_counter()
    try:
        x,mse,route,info=solve18_frequency_candidates(y)
        return dict(case=row['case'],classes=row['classes'],x18=None if x is None else x.tolist(),
            mse=mse,route=route,error=None if x is None else float(np.max(abs(x-truth))),
            trials=info.get('trials'),screen=info.get('screen'),
            seconds=time.perf_counter()-start)
    except Exception as exc:
        return dict(case=row['case'],runtime_error=repr(exc),seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    source=ROOT/'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
    groups=defaultdict(list)
    for row in load_rows(source):
        if row['physical']['status']!='certified_admissible' or row['exact_equal_speed_magnitudes']:continue
        if row['accuracy_by_noise']['1e-05']['native_impossible']:continue
        groups['+'.join(sorted(row['classes']))].append(row)
    rows=[]
    for label in sorted(groups):rows.extend(sorted(groups[label],key=identity_order)[:2])
    manifest=dict(cases=[r['case'] for r in rows],count=len(rows),
        selection='First two identity hashes per exclusive archived class, reference-unresolved, no exact ties',
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        solver_sha256=hashlib.sha256((ROOT/'risley_lattice/frequency_candidates.py').read_bytes()).hexdigest())
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2))
    print('SELECTED',len(rows),flush=True)
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','trials','screen')},flush=True)


if __name__=='__main__':main()
