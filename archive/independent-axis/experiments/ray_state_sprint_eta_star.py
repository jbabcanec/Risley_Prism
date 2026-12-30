#!/usr/bin/env python3
"""Sprint 1 pass B: certified noise threshold eta* for every polished,
certified case in a results JSONL of ray_state_sprint_15deg.py.

Reads x_polished (blind + polish output, no truth) and the truth only to
regenerate the scan. eta* is the largest data-error level at which the
second-order certificate still closes (certify_eta_max2, geometric bisection,
every probe independently verified). Writes eta_star[_tag].jsonl.

  python experiments/ray_state_sprint_eta_star.py [--tag TAG] [--steps 8]
"""
import os
for _name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '1'
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

OUT_DIR = ROOT / 'experiments' / 'results' / 'ray_state_sprint_2026_09_28'


def one(args):
    row, steps = args
    from risley_lattice.model import vec2pat, RG
    from risley_lattice import certify_eta_max2
    t0 = time.monotonic()
    truth = np.asarray(row['truth'], float)
    x = np.asarray(row['x_polished'], float)
    pat = vec2pat(truth)
    smask = np.ones(len(pat), bool)
    es, cert = certify_eta_max2(x, pat, smask, steps=steps)
    out = {'case': row['case'], 'eta_star': es, 'seconds': time.monotonic() - t0,
           'polished_err_max': row.get('polished_err_max'),
           'max_wedge_deg': float(np.max(np.abs(truth[3:6])))}
    if es is not None and cert.get('ok'):
        b = np.asarray(cert['b'])
        out.update(b_max_at_eta_star=float(b.max()),
                   b_range_max_at_eta_star=float(np.max(b / RG)),
                   covered_at_eta_star=bool(np.all(np.abs(x - truth) <= b)))
    else:
        out['reason'] = cert.get('reason')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tag', default='')
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--workers', type=int, default=15)
    a = ap.parse_args()
    src = OUT_DIR / ('results' + (('_' + a.tag) if a.tag else '') + '.jsonl')
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get('certified') and r.get('x_polished')]
    out = OUT_DIR / ('eta_star' + (('_' + a.tag) if a.tag else '') + '.jsonl')
    done = set()
    if out.exists():
        done = {json.loads(l)['case'] for l in out.read_text().splitlines() if l.strip()}
    todo = [(r, a.steps) for r in rows if r['case'] not in done]
    print(f"{len(todo)} certified cases to bisect ({a.steps} steps, {a.workers} workers)", flush=True)
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(a.workers) as pool, open(out, 'a', encoding='utf-8') as f:
        for r in pool.imap_unordered(one, todo):
            f.write(json.dumps(r, allow_nan=False) + '\n'); f.flush()
            es = r['eta_star']
            print(f"{r['case']:>3} eta* {('%.2e' % es) if es is not None else 'none'}"
                  f"  b_max {r.get('b_max_at_eta_star', float('nan')):.1e}"
                  f"  cov {r.get('covered_at_eta_star', '-')}  wedge {r['max_wedge_deg']:.1f}"
                  f"  {r['seconds']:.0f}s", flush=True)
    allrows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    es = np.array([r['eta_star'] for r in allrows if r['eta_star'] is not None])
    print(f"\neta*: n={len(es)}  min {es.min():.2e}  median {np.median(es):.2e}  max {es.max():.2e}"
          f"   coverage at eta*: {sum(1 for r in allrows if r.get('covered_at_eta_star'))}/{len(es)}"
          f"   {time.time()-t0:.0f}s wall")


if __name__ == '__main__':
    main()
