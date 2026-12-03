"""Recover near-fitting archived failures using saved estimates, never truth.

Case selection uses admissibility from the preceding population audit and an
archived residual cutoff, not a newly measured recovery outcome. Truth is used
only to regenerate observations, score output, and describe physical validity.
"""
from lisa_failure_probe import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from risley_lattice.separable import trf_separable
from risley_lattice.fmodel import forward_point
from risley_lattice.ivx import MarginError


def evaluate(row):
    start = time.perf_counter()
    case, seed = row['case'], row['seed0']
    truth = case_at(case, seed)
    y = vec2pat(truth, 1600, 80.)
    saved = row['trail'][-1]
    x0 = np.asarray(saved['x18'])
    result = dict(case=case, seed0=seed, initial_error=float(np.max(abs(x0-truth))),
        archive_mse=saved['mse'], initial_unmasked_mse=float(np.mean((vec2pat(x0,1600,80.)-y)**2)))
    try:
        x, mse = trf_separable(x0, y.ravel(), np.ones(3200, bool), LO, HI,
            max_nfev=120, n_pts=1600, time_limit=80.)
        error = float(np.max(abs(x-truth)))
        result.update(x18=x.tolist(), mse=mse, error=error, recovered=bool(error<1e-3))
        try:
            _, _, margins = forward_point(x, 1600, 80.)
            result['estimate_physical'] = dict(status='certified_admissible', margins=margins)
        except MarginError as exc:
            result['estimate_physical'] = dict(status='refused', reason=str(exc))
    except Exception as exc:
        result.update(runtime_error=repr(exc), recovered=False)
    result['seconds'] = time.perf_counter()-start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cutoff', type=float, default=1e-8)
    args = parser.parse_args()
    classification = ROOT/'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
    proofs = {r['case']:r for r in load_rows(classification)}
    rows = [r for r in load_rows(args.input)
        if proofs[r['case']]['physical']['status']=='certified_admissible'
        and r['trail'][-1]['x18'] is not None and r['trail'][-1]['mse']<args.cutoff]
    rows.sort(key=identity_order)
    files = ['risley_lattice/separable.py','risley_lattice/solve.py',
             'experiments/archive_fit_recovery.py']
    manifest = dict(cases=[r['case'] for r in rows], count=len(rows),
        cutoff=args.cutoff, input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        classification_sha256=hashlib.sha256(classification.read_bytes()).hexdigest(),
        source_hashes={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files},
        n_points=1600, T=80., all_samples=True, max_nfev=120,
        scope='Saved-estimate recovery, no true parameters supplied as initializers')
    args.output.with_suffix('.manifest.json').write_text(json.dumps(manifest, indent=2))
    completed=[]
    print('SELECTED',len(rows),flush=True)
    with args.output.open('x', encoding='utf-8') as out, ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(evaluate,row) for row in rows]
        for future in as_completed(futures):
            result=future.result();completed.append(result)
            out.write(json.dumps(result)+'\n');out.flush()
            if len(completed)%10==0 or len(completed)==len(rows):
                summary=dict(completed=len(completed), expected=len(rows),
                    recovered=sum(r['recovered'] for r in completed),
                    runtime_errors=sum('runtime_error' in r for r in completed))
                print(summary,flush=True)
                args.output.with_suffix('.summary.json').write_text(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
