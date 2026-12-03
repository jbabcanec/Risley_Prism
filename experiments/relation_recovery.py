"""Predeclared comparison of relation-preserving initialization on six cases."""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor
from risley_lattice.relations import solve18_relations


def evaluate(case):
    start = time.perf_counter()
    truth = case_at(case)
    y = vec2pat(truth, 1600, 80.)
    x, mse, route, info = solve18_relations(y)
    return dict(case=case, seed0=424242, truth=truth.tolist(),
        x18=None if x is None else x.tolist(), mse=mse, route=route,
        error=None if x is None else float(np.max(abs(x-truth))),
        trials=info.get('trials'), generators=info.get('generators'),
        mask=np.asarray(info.get('mask', np.ones(1600, bool))).tolist(),
        seconds=time.perf_counter()-start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', default='313904,357166,55086,73884,29640,128325')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    ids = [int(v) for v in args.cases.split(',')]
    manifest = dict(cases=ids, selection='Predeclared six collision development cases',
        target='Noiseless native-coordinate max error < 0.001',
        source_sha256=hashlib.sha256((ROOT/'risley_lattice/relations.py').read_bytes()).hexdigest())
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2))
    with args.output.open('x', encoding='utf-8') as out, ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(evaluate, ids):
            out.write(json.dumps(result)+'\n'); out.flush()
            print({k:v for k,v in result.items() if k not in ('truth','x18','mask','trials')}, flush=True)


if __name__ == '__main__':
    main()
