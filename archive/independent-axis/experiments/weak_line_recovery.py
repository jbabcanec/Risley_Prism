"""Retain weaker observed lines on the three remaining 30-case failures."""
from lisa_failure_probe import *
from risley_lattice.frequency_candidates import solve18_frequency_candidates
from concurrent.futures import ProcessPoolExecutor


def evaluate(case):
    t=case_at(case);y=vec2pat(t,1600,80.);start=time.perf_counter()
    x,mse,route,info=solve18_frequency_candidates(y,max_lines=12,keep=20,refine_nfev=200)
    return dict(case=case,x18=None if x is None else x.tolist(),mse=mse,route=route,
        error=None if x is None else float(np.max(abs(x-t))),trials=info.get('trials'),
        screen=info.get('screen'),seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    ids=[260303,145328,649657]
    args.output.with_suffix('.manifest.json').write_text(json.dumps(dict(cases=ids,
        selection='Three remaining cases after frequency-candidate and cluster stages',
        max_lines=12,keep=20,refine_nfev=200,source_sha256=hashlib.sha256((ROOT/'risley_lattice/frequency_candidates.py').read_bytes()).hexdigest()),indent=2))
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(evaluate,ids):
            out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','trials','screen')},flush=True)


if __name__=='__main__':main()
