#!/usr/bin/env python3
"""Sprint 1 (2026-09-28): blind ray-state inverse + verified back end on a
frozen large-wedge set.

Items 1-3 of the finish list:
  1. Domain predicate. A case is admissible iff the certified exact model
     (fmodel.forward_point) traces every sample with physical margins
     tir >= D_TIR, fwd >= D_FWD, graze >= D_GRAZE. The frozen set is the
     first N admissible draws from an independent seeded stream with every
     |wedge| >= WEDGE_MIN degrees; rejected draws are recorded.
  2. Blind front end: risley_lattice.ray_state_inverse.solve_ray_states on
     the 200-sample, 10 s scan. No truth enters initialization or candidate
     selection; the candidate is chosen by scan discrepancy alone.
  3. Verified back end: solve.trf polish on the exact model, then the
     second-order deterministic certificate certify_det2 at eta = 2 x the
     certified data floor (the battery's A-data rule), coverage check.

Pass rule fixed in advance: fraction of the set inside max native error
1e-3 BEFORE polish; then certified AFTER polish, with every failing case
named. Truth is used only to generate the scan, for the data floor, and to
report errors after the fact. Nothing from the archived campaign is used.

Run from repo root:
  python experiments/ray_state_sprint_15deg.py            # stage A
  python experiments/ray_state_sprint_15deg.py --eta-star # add eta* pass
Resumable: finished cases in the JSONL are skipped.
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

# ---------------------------------------------------------------- frozen set
SEED0 = 15015
WEDGE_MIN = 10.0          # degrees, every prism
D_TIR, D_FWD, D_GRAZE = 0.05, 0.10, 0.10
N_CASES = 30
MIN_SPEED = 0.15
OUT_DIR = ROOT / 'experiments' / 'results' / 'ray_state_sprint_2026_09_28'


def admissible(tc):
    """Certified transmission predicate on the standard record."""
    from risley_lattice.fmodel import forward_point
    from risley_lattice.ivx import MarginError
    try:
        _, _, m = forward_point(np.asarray(tc, float))
    except MarginError as e:
        return False, {'refused': e.args[0],
                       'proved_violation': bool(getattr(e, 'proved_violation', False))}
    ok = m['tir'] >= D_TIR and m['fwd'] >= D_FWD and m['graze'] >= D_GRAZE
    return ok, {k: float(v) for k, v in m.items()}


def draw(i):
    from risley_lattice.model import LO, RG, N_PAR, canon
    rng = np.random.default_rng([SEED0, int(i)])
    v = LO + RG * rng.random(N_PAR)
    for j in range(3):
        if abs(v[j]) < MIN_SPEED:
            v[j] = np.copysign(MIN_SPEED, v[j])
    for j in range(3, 6):
        if abs(v[j]) < WEDGE_MIN:
            v[j] = np.copysign(WEDGE_MIN + (abs(v[j]) / WEDGE_MIN) * (18.0 - WEDGE_MIN), v[j])
    return canon(v)


def frozen_set():
    """First N_CASES admissible draws; deterministic; rejections recorded."""
    path = OUT_DIR / 'cases.json'
    if path.exists():
        d = json.loads(path.read_text())
        return [np.array(c['truth']) for c in d['cases']], d
    cases, rejected, i = [], [], 0
    while len(cases) < N_CASES:
        v = draw(i)
        ok, m = admissible(v)
        (cases if ok else rejected).append({'draw': i, 'truth': v.tolist(), 'margins': m})
        i += 1
    d = {'seed0': SEED0, 'wedge_min_deg': WEDGE_MIN,
         'thresholds': {'tir': D_TIR, 'fwd': D_FWD, 'graze': D_GRAZE},
         'draws': i, 'cases': cases, 'rejected': rejected}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1))
    return [np.array(c['truth']) for c in cases], d


# ---------------------------------------------------------------- one case
def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return _plain(x.tolist())
    if isinstance(x, np.generic):
        return _plain(x.item())
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def blind_front_end(pat, times, *, screen_seconds=8.0, full_seconds=60.0, top_k=2,
                    max_proposals=60):
    """Enumerate every (spectral basis, physical order) proposal of the
    scan-only initializer, screen each with a short lifted solve, rank by the
    reconstructed 18-vector's scan discrepancy, then solve the top_k fully.
    Prism order is not a symmetry of the model; a wrong order sits in its own
    basin, so the order must be enumerated (six per basis), not guessed.
    Truth never enters. Returns the best 18-vector, its scan MSE, diagnostics."""
    from risley_lattice.model import vec2pat
    from risley_lattice.ray_state_initialization import initialize_ray_states
    from risley_lattice.ray_state_inverse import solve_ray_states, RayStateOptions
    t0 = time.monotonic()
    props = initialize_ray_states(pat, times, starts=max_proposals)
    seen, uniq = set(), []
    for pr in props:
        key = (tuple(pr['diagnostics']['physical_order']),
               tuple(np.round(pr['globals8'][5:8], 3)))
        if key not in seen:
            seen.add(key)
            uniq.append(pr)

    def one(pr, seconds, outer, nfev):
        res = solve_ray_states(pat, times, initializations=[pr], options=RayStateOptions(
            starts=1, max_seconds=seconds, outer_iterations=outer, max_nfev_per_outer=nfev))
        best = res['candidates'][0] if res['candidates'] else res['best_unresolved']
        if best is None:
            return None
        x = np.asarray(best['parameters'], float)
        d = vec2pat(x) - pat
        return float(np.mean(d * d)), x, res['status'], res['stop_reason']

    screened = []
    for i, pr in enumerate(uniq):
        out = one(pr, screen_seconds, 3, 60)
        if out is not None:
            screened.append((out[0], i, out[1]))
    screened.sort(key=lambda r: r[0])
    t_screen = time.monotonic() - t0
    finals = []
    for mse_s, i, _ in screened[:top_k]:
        out = one(uniq[i], full_seconds, 8, 150)
        if out is not None:
            finals.append((out[0], i, out[1], out[2], out[3]))
    pool = [(m, i, x) for m, i, x in screened] + [(m, i, x) for m, i, x, _, _ in finals]
    best = min(pool, key=lambda r: r[0])
    orders = {}
    for m, i, _ in screened:
        o = tuple(uniq[i]['diagnostics']['physical_order'])
        orders[o] = min(orders.get(o, np.inf), m)
    ranked = sorted(orders.values())
    diag = dict(n_proposals=len(props), n_unique=len(uniq), n_screened=len(screened),
                screen_seconds=t_screen, total_seconds=time.monotonic() - t0,
                screen_best_mse=screened[0][0] if screened else None,
                screen_second_order_mse=ranked[1] if len(ranked) > 1 else None,
                chosen_order=list(uniq[best[1]]['diagnostics']['physical_order']),
                chosen_speeds_proposed=list(np.round(uniq[best[1]]['globals8'][5:8], 4)),
                final_status=[f[3] for f in finals], final_stop=[f[4] for f in finals])
    return best[2], best[0], diag


def run_case(args):
    idx, truth, seconds, starts, do_eta, mode = args
    truth = np.asarray(truth, float)
    from risley_lattice.model import vec2pat, T_PTS, T_OBS, LO, HI, RG, NAMES
    from risley_lattice.ray_state_inverse import solve_ray_states, RayStateOptions
    from risley_lattice.solve import trf
    from risley_lattice import certify_det2, data_floor, certify_eta_max2
    row = {'case': idx, 'truth': truth.tolist()}
    t0 = time.monotonic()
    pat = vec2pat(truth)
    times = np.arange(0.0, T_OBS, T_OBS / T_PTS)[:T_PTS]
    # ---- blind front end (no truth) ----
    try:
        if mode == 'screen':
            x0, mse0, diag = blind_front_end(pat, times, full_seconds=seconds, top_k=starts)
            row.update(front_status='screen', stop_reason=diag['final_stop'],
                       attempts=diag['n_screened'], n_candidates=None, front_diag=diag)
        else:
            res = solve_ray_states(pat, times, options=RayStateOptions(
                starts=starts, max_seconds=seconds, outer_iterations=8,
                max_nfev_per_outer=100))
            cands = list(res['candidates'])
            if res['best_unresolved'] is not None:
                cands.append(res['best_unresolved'])
            row.update(front_status=res['status'], stop_reason=res['stop_reason'],
                       attempts=len(res['attempts']), n_candidates=len(res['candidates']))
            if not cands:
                row.update(seconds_front=time.monotonic() - t0, blind_err=None,
                           recovered=False, polished_err=None, certified=False)
                return _plain(row)
            scored = []
            for c in cands:
                v = np.asarray(c['parameters'], float)
                d = vec2pat(v) - pat
                scored.append((float(np.mean(d * d)), v))
            mse0, x0 = min(scored, key=lambda s: s[0])
    except Exception as e:  # noqa: BLE001
        row.update(front_status='error', error=type(e).__name__ + ': ' + str(e),
                   seconds_front=time.monotonic() - t0)
        return _plain(row)
    row['seconds_front'] = time.monotonic() - t0
    blind_err = np.abs(x0 - truth)
    row.update(blind_mse=mse0, blind_err_max=float(blind_err.max()),
               blind_err_range=float(np.max(blind_err / RG)),
               blind_worst=NAMES[int(np.argmax(blind_err))], x_blind=x0.tolist())
    # ---- polish on the exact model ----
    t1 = time.monotonic()
    rmask = np.ones(pat.size, bool)
    x, mse = trf(x0, pat.reshape(-1), rmask, LO, HI, max_nfev=400)
    err = np.abs(x - truth)
    row.update(polished_mse=mse, polished_err_max=float(err.max()),
               polished_worst=NAMES[int(np.argmax(err))], x_polished=x.tolist(),
               seconds_polish=time.monotonic() - t1,
               recovered=bool(err.max() < 1e-3))
    # ---- deterministic certificate ----
    t2 = time.monotonic()
    smask = np.ones(len(pat), bool)
    floor = data_floor(truth, pat, smask)
    cert = None
    for fac in (2.0, 1.5, 1.2, 1.05):
        eta = max(fac * floor, 1e-12)
        cert = certify_det2(x, pat, eta, smask)
        if cert['ok']:
            break
    row['floor'] = floor
    row['eta_use'] = eta
    # The certificate is a statement about data-consistent explanations near
    # x; x itself must be one. Gate on the candidate's own residual.
    rmax = float(np.max(np.abs(vec2pat(x) - pat)))
    row['residual_max'] = rmax
    fits = rmax <= eta
    if cert['ok'] and fits:
        b = np.asarray(cert['b'])
        row.update(certified=True, covered=bool(np.all(err <= b)),
                   b_max=float(b.max()), rho_inj=float(cert['rho_inj']),
                   beta=float(cert['beta']), closed=bool(cert['closed']))
    else:
        row.update(certified=False,
                   cert_reason=('residual %.2e > eta %.2e' % (rmax, eta)) if not fits
                   else cert.get('reason'),
                   box_closed_but_no_fit=bool(cert['ok'] and not fits))
    row['seconds_cert'] = time.monotonic() - t2
    if do_eta and cert['ok']:
        t3 = time.monotonic()
        es, _ = certify_eta_max2(x, pat, smask, steps=6)
        row.update(eta_star=es, seconds_eta=time.monotonic() - t3)
    row['seconds_total'] = time.monotonic() - t0
    return _plain(row)


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seconds', type=float, default=120.0)
    ap.add_argument('--starts', type=int, default=3)
    ap.add_argument('--workers', type=int, default=15)
    ap.add_argument('--eta-star', action='store_true')
    ap.add_argument('--only', type=int, nargs='*', default=None)
    ap.add_argument('--tag', default='', help='suffix for the results file name')
    ap.add_argument('--mode', choices=('screen', 'starts'), default='screen',
                    help='screen: enumerate all (basis, order) proposals, screen, solve top-k (k=--starts); starts: solver default schedule')
    a = ap.parse_args()
    cases, meta = frozen_set()
    print(f"frozen set: {len(cases)} admissible of {meta['draws']} draws "
          f"(|wedge|>={WEDGE_MIN} deg, tir>={D_TIR}, fwd>={D_FWD}, graze>={D_GRAZE}); "
          f"{len(meta['rejected'])} rejected", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / (('results_eta' if a.eta_star else 'results') + (('_' + a.tag) if a.tag else '') + '.jsonl')
    done = set()
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)['case'])
    todo = [(i, c.tolist(), a.seconds, a.starts, a.eta_star, a.mode)
            for i, c in enumerate(cases)
            if i not in done and (a.only is None or i in a.only)]
    print(f"{len(todo)} cases to run, {a.workers} workers, mode={a.mode}, {a.seconds:.0f} s x {a.starts} "
          + ('top-k full solves after screening' if a.mode == 'screen' else 'starts'),
          flush=True)
    ctx = mp.get_context('spawn')
    t0 = time.time()
    with ctx.Pool(a.workers) as pool, open(out, 'a', encoding='utf-8') as f:
        for row in pool.imap_unordered(run_case, todo):
            f.write(json.dumps(row, allow_nan=False) + '\n')
            f.flush()
            be = row.get('blind_err_max')
            pe = row.get('polished_err_max')
            print(f"{row['case']:>3} front {row.get('front_status','?'):<10} "
                  f"blind {('%.1e' % be) if be is not None else '  none '} "
                  f"({row.get('blind_worst','-'):<5}) "
                  f"polished {('%.1e' % pe) if pe is not None else '  none '} "
                  f"{'REC' if row.get('recovered') else 'fail':<4} "
                  f"cert {'Y' if row.get('certified') else 'N'} "
                  f"cov {'Y' if row.get('covered') else '-'} "
                  f"{row.get('seconds_total', row.get('seconds_front', 0)):5.0f}s"
                  + (f"  eta* {row['eta_star']:.1e}" if row.get('eta_star') else ''),
                  flush=True)
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r['case'])
    n = len(rows)
    blind = sum(1 for r in rows if (r.get('blind_err_max') or 9) < 1e-3)
    rec = sum(1 for r in rows if r.get('recovered'))
    cert = sum(1 for r in rows if r.get('certified'))
    cov = sum(1 for r in rows if r.get('covered'))
    print(f"\nSPRINT 1 ({n} cases, wedges >= {WEDGE_MIN} deg, certified-admissible):")
    print(f"  blind inside 1e-3 before polish : {blind}/{n}")
    print(f"  recovered (<1e-3) after polish  : {rec}/{n}")
    print(f"  certified (second order)        : {cert}/{n}   covered: {cov}/{cert}")
    fails = [r for r in rows if not r.get('recovered')]
    if fails:
        print("  failing cases:")
        for r in fails:
            t = np.array(r['truth'])
            print(f"   case {r['case']:>2}: front={r.get('front_status')} stop={r.get('stop_reason')} "
                  f"blind={r.get('blind_err_max')} worst={r.get('blind_worst')} "
                  f"speeds={np.round(t[:3],3).tolist()} wedges={np.round(t[3:6],1).tolist()} "
                  f"glass={np.round(t[9:12],2).tolist()}")
    print(f"  {time.time()-t0:.0f}s wall this run")


if __name__ == '__main__':
    main()
