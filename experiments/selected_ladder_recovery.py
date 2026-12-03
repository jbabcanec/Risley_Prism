"""Run the frozen integrated ladder on explicitly selected development cases."""
from lisa_failure_probe import *
from recovery_ladder_validation import evaluate
from concurrent.futures import ProcessPoolExecutor,as_completed


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[dict(case=int(c),seed0=424242) for c in args.cases.split(',')]
    args.output.with_suffix('.manifest.json').write_text(json.dumps(dict(cases=[r['case'] for r in rows],
        selection='Adaptive development diagnosis, fresh observation-only ladder solve',
        solver_sha256=hashlib.sha256((ROOT/'risley_lattice/recovery_ladder.py').read_bytes()).hexdigest()),indent=2))
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(evaluate,r) for r in rows]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
