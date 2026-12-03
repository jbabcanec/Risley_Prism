#!/usr/bin/env python3
"""SECOND-ORDER deterministic certification battery (2026-09-06).

Same protocol as certify_det_battery.py (data floor -> solve18 ->
closed certificate at 2x floor -> ground-truth coverage, which must be
N/N) with the second-order certificate of risley_lattice/certify_det2:
exact midpoint-Hessian products keep the cancellation the first-order
|C||J_rad| bound discards, and the contraction is measured in the
box-weighted norm. The battery reports, per case, the certifiable-noise
threshold eta*_2 next to the first-order eta*_1 of the stored
first-order run, and the hardware classification (SOLVED iff the
hardware error level is at or below eta*_2) on a grid of sensor error
levels that reaches realistic hardware (1e-5 .. 1e-3 in pattern units).

Run from repo root: python experiments/certify_det2_battery.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import json
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from risley_lattice import (vec2pat, battery_cases, solve18, MSE_OK, NAMES,
                            RG, data_floor)
from risley_lattice.certify_det2 import certify_det2, certify_eta_max2

ETA_FLOOR_FACTOR = 2.0
EPS_HW = (1e-11, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3)
HERE = os.path.dirname(os.path.abspath(__file__))


def load_first_order():
    f = os.path.join(HERE, 'results', 'certify_det.jsonl')
    out = {}
    if os.path.exists(f):
        for line in open(f, encoding='utf-8'):
            row = json.loads(line)
            out[row['case']] = row
    return out


if __name__ == '__main__':
    cases = battery_cases()
    old = load_first_order()
    print(f"\n{'='*100}")
    print("SECOND-ORDER DETERMINISTIC CERTIFICATION BATTERY  (A-data: eta = "
          f"{ETA_FLOOR_FACTOR:.0f}x certified floor; worst-case, no statistics)")
    print(f"{'='*100}")
    rows = []
    n_solved = n_cert = n_cov = n_cov_star = 0
    etas, ratios, maxb = [], [], []
    hw = {e: 0 for e in EPS_HW}
    t0 = time.time()
    for ci, tc in enumerate(cases):
        pat = vec2pat(tc)
        x18, mse, how, info = solve18(pat)
        if x18 is None or mse >= MSE_OK:
            print(f"{ci+1:>3} UNSOLVED ({how})", flush=True)
            rows.append({'case': ci + 1, 'solved': False, 'how': how})
            continue
        n_solved += 1
        smask = info.get('mask', np.ones(len(pat), bool))
        floor = data_floor(tc, pat, smask)
        eta_use = max(ETA_FLOOR_FACTOR * floor, 1e-12)
        tc0 = time.time()
        cert = certify_det2(x18, pat, eta_use, smask)
        if not cert['ok']:
            print(f"{ci+1:>3} SOLVED but NOT CERTIFIED at eta={eta_use:.1e}: "
                  f"{cert['reason']}", flush=True)
            rows.append({'case': ci + 1, 'solved': True, 'certified': False,
                         'reason': cert['reason'], 'floor': floor,
                         'eta_use': eta_use})
            continue
        n_cert += 1
        errs = np.abs(x18 - tc)
        b = cert['b']
        covered = bool(np.all(errs <= b))
        n_cov += covered
        eta_star, cert_star = certify_eta_max2(x18, pat, smask)
        cov_star = None
        if eta_star is not None:
            etas.append(eta_star)
            cov_star = bool(np.all(errs <= cert_star['b']))
            n_cov_star += cov_star
            for e in EPS_HW:
                hw[e] += (e <= eta_star)
        old_row = old.get(ci + 1, {})
        eta1 = old_row.get('eta_star')
        ratio = (eta_star / eta1) if (eta_star and eta1) else None
        if ratio:
            ratios.append(ratio)
        maxb.append(float(b.max()))
        worst_i = int(np.argmax(errs / b))
        print(f"{ci+1:>3} CERT-2  eta {eta_use:.1e}  eta*_2 "
              f"{(eta_star if eta_star else np.nan):.1e}  eta*_1 "
              f"{(eta1 if eta1 else np.nan):.1e}  gain "
              f"{(ratio if ratio else np.nan):8.0f}x  rho_x {cert['rho_inj']:.0e}  "
              f"beta_r {cert['beta']:.2f}  max-b {b.max():8.1e}  max-err "
              f"{errs.max():8.1e}  cov={'Y' if covered else 'N'}"
              f"/{'Y' if cov_star else ('N' if cov_star is False else '-')}"
              f"  worst@{NAMES[worst_i]}  ({how}) [{time.time()-tc0:.0f}s]",
              flush=True)
        if not covered or cov_star is False:
            bad = [f"{NAMES[i]}: err {errs[i]:.2e} > b {b[i]:.2e}"
                   for i in range(18) if errs[i] > b[i]]
            print("     *** COVERAGE MISS (assumption falsified or bug): "
                  + "; ".join(bad), flush=True)
        rows.append({'case': ci + 1, 'solved': True, 'certified': True,
                     'order': 2, 'rho_inj': cert['rho_inj'],
                     'r_x': (np.asarray(cert['r_x']).tolist()
                             if cert['r_x'] is not None else None),
                     'beta_r': cert['beta'], 'eta_use': eta_use,
                     'eta_star2': eta_star, 'eta_star1': eta1,
                     'b': b.tolist(), 'errs': errs.tolist(),
                     'covered': covered, 'covered_at_star': cov_star,
                     'b_at_star': (cert_star['b'].tolist()
                                   if eta_star else None),
                     'margins': cert['margins'], 'floor': floor,
                     'how': how})

    dt_all = time.time() - t0
    print(f"\n  solved {n_solved}/30   certified {n_cert}/{n_solved}   "
          f"coverage at 2x floor {n_cov}/{n_cert}   coverage at eta*_2 "
          f"{n_cov_star}/{len(etas)}   (both must be full)")
    if etas:
        print(f"  second-order certifiable-noise threshold eta*_2: "
              f"min {min(etas):.1e}  median {np.median(etas):.1e}  "
              f"max {max(etas):.1e}")
    if ratios:
        print(f"  gain over first order eta*_2/eta*_1: min {min(ratios):.0f}x  "
              f"median {np.median(ratios):.0f}x  max {max(ratios):.0f}x")
    print("  hardware classification (SOLVED = sensor error <= eta*_2):")
    for e in EPS_HW:
        print(f"    eps {e:.0e}: {hw[e]:2d} solved  {len(etas)-hw[e]:2d} "
              f"not certified at this level")
    print(f"  {dt_all:.0f}s total")
    out = os.path.join(HERE, 'results', 'certify_det2.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(f"  results -> {out}")
