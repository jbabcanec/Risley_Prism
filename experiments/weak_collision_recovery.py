"""Small-share collision tests on the three remaining near-fit failures."""
from lisa_failure_probe import *
from risley_lattice.weak_collision import split_weak_prism
from concurrent.futures import ProcessPoolExecutor


def evaluate(row):
    t=case_at(row['case']);y=vec2pat(t,1600,80.);start=time.perf_counter()
    x,mse,info=split_weak_prism(np.array(row['x18']),y)
    return dict(case=row['case'],x18=x.tolist(),mse=mse,error=float(np.max(abs(x-t))),info=info,
        seconds=time.perf_counter()-start)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[r for r in load_rows(ROOT/'experiments/results/lisa_2026_09_10/extended_archive_v1.jsonl') if r['case'] in (13936,511874,99565)]
    with args.output.open('x',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=3) as pool:
        for r in pool.map(evaluate,rows):
            out.write(json.dumps(r)+'\n');out.flush()
            print({k:v for k,v in r.items() if k not in ('x18','info')},flush=True)


if __name__=='__main__':main()
