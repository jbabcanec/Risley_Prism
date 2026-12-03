"""Deterministic, bounded follow-up of the archived unresolved campaign.

Truth is used to regenerate synthetic observations and score estimates only.
Selection uses archived labels and case identity, never new recovery outcomes.
"""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if (ROOT / '.codex-deps').is_dir():
    sys.path.insert(0, str(ROOT / '.codex-deps'))
import numpy as np
from risley_lattice.model import case_at, DT, LO, HI, RG, NAMES, vec2pat


def identity_order(row):
    return hashlib.sha256(f"lisa-probe-v1:{row['seed0']}:{row['case']}".encode()).hexdigest()


def load_rows(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def inventory(rows):
    groups = defaultdict(list)
    totals = Counter()
    by_class = defaultdict(Counter)
    for row in rows:
        label = '+'.join(sorted(row['classes']))
        groups[label].append(row)
        last = row['trail'][-1]
        truth = case_at(row['case'], row['seed0'])
        x = last['x18']
        count = Counter(total=1)
        if x is None:
            count['no_vector'] += 1
        else:
            x = np.asarray(x)
            eN = float(np.max(abs(x[:3] - truth[:3])))
            if eN < 1e-5:
                count['speeds_within_1e-5'] += 1
            if eN < 1 / last['T']:
                count['speeds_within_1_over_T'] += 1
            if last.get('mse', 1e30) < 1e-12:
                count['old_mse_accepts_wrong_parameters'] += 1
            # Matching sorted absolute speeds is diagnostic, not a symmetry.
            if np.max(abs(np.sort(abs(x[:3]))-np.sort(abs(truth[:3])))) < 1e-5:
                count['speed_magnitudes_within_1e-5'] += 1
        totals.update(count)
        by_class[label].update(count)
    chosen = []
    for label in sorted(groups):
        chosen.extend(sorted(groups[label], key=identity_order)[:2])
    return dict(totals=dict(totals), classes={k:dict(v) for k,v in by_class.items()},
        selection_rule='First two SHA256(lisa-probe-v1:seed:case) per exclusive label combination',
        selected=[dict(case=r['case'], seed0=r['seed0'], classes=r['classes']) for r in chosen])


def probe(row, mode, duration, budget):
    from risley_lattice.fmodel import forward_iv
    from risley_lattice.ivx import MarginError
    from risley_lattice.spectral import deglitch_mask, extract_speeds
    from risley_lattice.separable import trf_separable
    from risley_lattice.solve import trf
    start = time.perf_counter()
    truth = case_at(row['case'], row['seed0'])
    n = int(round(duration / DT))
    y = vec2pat(truth, n, duration)
    mask = deglitch_mask(y)
    result = dict(case=row['case'], seed0=row['seed0'], classes=row['classes'],
        mode=mode, T=duration, max_nfev=budget, mask=mask.tolist(), truth=truth.tolist())
    try:
        _, _, _, _, margins = forward_iv(truth, np.zeros(18), n, duration, smask=mask)
        result['truth_physical'] = dict(valid=True, margins=margins)
    except MarginError as e:
        result['truth_physical'] = dict(valid=False, reason=str(e))
    rung = min(row['trail'], key=lambda r:abs(r['T']-duration))
    result['archive'] = {k:rung.get(k) for k in ('T','mse','err','how','masked')}
    x0 = None
    if mode in ('saved-separable', 'saved-standard'):
        x0 = rung['x18']
    elif mode in ('spectral', 'fft-spectral'):
        N, info = extract_speeds(y, DT, frontend='fft' if mode=='fft-spectral' else 'pencil')
        result['N'] = None if N is None else N.tolist()
        result['info'] = {k:v for k,v in info.items() if k!='mask'}
        result['N_error'] = None if N is None else float(np.max(abs(N-truth[:3])))
    elif mode in ('fft-solve', 'pencil-solve'):
        from risley_lattice.solve import solve18
        from risley_lattice import separable
        original=separable.trf_separable
        def bounded_fit(*a,**kw):
            kw['max_nfev']=min(kw.get('max_nfev',budget),budget)
            return original(*a,**kw)
        separable.trf_separable=bounded_fit
        try:
            x,mse,how,info=solve18(y,completion='separable',frontend='fft' if mode=='fft-solve' else 'pencil')
        finally:
            separable.trf_separable=original
        result.update(x18=None if x is None else x.tolist(),mse=mse,how=how,
            error=None if x is None else float(np.max(abs(x-truth))),
            N=None if info.get('N') is None else np.asarray(info['N']).tolist(),
            mask=np.asarray(info.get('mask',mask)).tolist())
    else:
        raise ValueError(mode)
    if x0 is not None:
        x0 = np.asarray(x0)
        result['initial_error'] = float(np.max(abs(x0-truth)))
        result['initial_speed_error'] = float(np.max(abs(x0[:3]-truth[:3])))
        result['initial_mse_here'] = float(np.mean((vec2pat(x0,n,duration)[mask]-y[mask])**2))
        fitter = trf_separable if mode=='saved-separable' else trf
        x, mse = fitter(x0, y.ravel(), np.repeat(mask,2), LO, HI,
            max_nfev=budget, n_pts=n, time_limit=duration)
        result.update(x18=x.tolist(), mse=mse, error=float(np.max(abs(x-truth))),
            scaled_error=float(np.max(abs(x-truth)/RG)),
            parameter_errors=dict(zip(NAMES,abs(x-truth).tolist())))
    result['seconds'] = time.perf_counter()-start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--mode',choices=['inventory','saved-separable','saved-standard','spectral','fft-spectral','fft-solve','pencil-solve'],default='inventory')
    parser.add_argument('--cases',default='')
    parser.add_argument('--duration',type=float,default=10)
    parser.add_argument('--budget',type=int,default=120)
    args = parser.parse_args()
    rows = load_rows(args.input)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.mode=='inventory':
        result = inventory(rows)
        with args.output.open('x',encoding='utf-8') as f:
            json.dump(result,f,indent=2)
        print(json.dumps(result),flush=True)
        return
    ids = {int(s) for s in args.cases.split(',') if s}
    selected = [r for r in rows if r['case'] in ids]
    if len(selected)!=len(ids):
        raise ValueError('Some requested cases are missing or repeated')
    with args.output.open('x',encoding='utf-8') as f:
        for row in selected:
            print(f"START case={row['case']} mode={args.mode} T={args.duration}",flush=True)
            result = probe(row,args.mode,args.duration,args.budget)
            raw = json.dumps(result,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else float(v))
            f.write(raw+'\n');f.flush()
            print(json.dumps({k:v for k,v in result.items() if k not in ('mask','truth','x18','info','parameter_errors')}),flush=True)


if __name__=='__main__':
    main()
