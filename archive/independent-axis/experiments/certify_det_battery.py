#!/usr/bin/env python3
"""DETERMINISTIC certification battery: worst-case analytical bounds, no
statistics. For every solved case the certificate must cover the true
error with certainty -- a single miss falsifies a stated assumption (fp
model, libm accuracy, data-error bound eta) or reveals a bug; there is no
"unlucky draw".

Per case:
  1. data floor: certified bound on |y - F(theta_true)| (validates the
     A-data assumption for the synthetic generator);
  2. solve18 (unchanged pipeline);
  3. certify_det at eta_use = fac*floor, fac the largest of
     {2, 1.5, 1.2, 1.05} that closes (any fac > 1 is valid A-data since
     the floor is itself certified): PRIMARY closed certificate --
     exclusion box + deterministic per-parameter bounds;
  4. certify_eta_max: the linearization-validity noise threshold eta* --
     the largest data-error level this instance certifies at (real
     hardware with sensor error <= eta* inherits the certificate);
  5. ground-truth check: |x18 - truth| <= b componentwise (must ALWAYS
     hold -- a miss falsifies an assumption), tightness vs. the old
     statistical 3-sigma bounds.

Run from repo root: python experiments/certify_det_battery.py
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
                            RG, certify_success, certify_det,
                            certify_eta_max, certify_ambiguity, data_floor)

ETA_FLOOR_FACTOR = 2.0    # A-data for synthetic data: 2x the certified floor


def ambiguity_demo(x18, pattern, smask, rx_dw):
    """Constructive non-uniqueness just outside the exclusion box: pin
    d_W off by delta > its certified exclusion radius, refit the rest,
    certify how well the alternative reproduces the data."""
    from scipy.optimize import least_squares
    from risley_lattice import LO, HI
    target = pattern.reshape(-1)
    rmask = np.repeat(smask, 2)
    delta_s = max(10.0 * rx_dw, 1e-6)
    x_alt0 = x18.copy()
    x_alt0[12] += delta_s * RG[12]
    free = [i for i in range(18) if i != 12]

    def resid(xf):
        v = x_alt0.copy()
        v[free] = xf
        return (vec2pat(v).reshape(-1) - target)[rmask]

    r = least_squares(resid, x_alt0[free], method='trf',
                      bounds=(LO[free], HI[free]),
                      ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=400)
    x_alt = x_alt0.copy()
    x_alt[free] = r.x
    amb, sup = certify_ambiguity(x_alt, pattern, np.inf, smask)
    return delta_s, sup, amb


if __name__ == '__main__':
    cases = battery_cases()
    print(f"\n{'='*100}")
    print(f"DETERMINISTIC CERTIFICATION BATTERY  (A-data: eta = "
          f"{ETA_FLOOR_FACTOR:.0f}x certified floor; worst-case, "
          f"no statistics)")
    print(f"{'='*100}")
    rows = []
    n_solved = n_cert = n_cov = 0
    floors = []
    etastars = []
    ratios = []
    t0 = time.time()
    for ci, tc in enumerate(cases):
        pat = vec2pat(tc)
        x18, mse, how, info = solve18(pat)
        if x18 is None or mse >= MSE_OK:
            print(f"{ci+1:>3} UNSOLVED ({how}) -- deterministic failure "
                  f"certificates are constructive (certify_ambiguity); "
                  f"see spectral stage", flush=True)
            rows.append({'case': ci + 1, 'solved': False, 'how': how})
            continue
        n_solved += 1
        smask = info.get('mask', np.ones(len(pat), bool))
        floor = data_floor(tc, pat, smask)
        floors.append(floor)
        # any factor > 1 is valid A-data (the floor itself is certified);
        # prefer the largest safety factor that still closes
        for fac in (ETA_FLOOR_FACTOR, 1.5, 1.2, 1.05):
            eta_use = max(fac * floor, 1e-12)
            cert = certify_det(x18, pat, eta_use, smask)
            if cert['ok']:
                break
        if not cert['ok']:
            print(f"{ci+1:>3} SOLVED but NOT CERTIFIED at eta="
                  f"{eta_use:.1e}: {cert['reason']}", flush=True)
            rows.append({'case': ci + 1, 'solved': True, 'certified': False,
                         'reason': cert['reason'], 'floor': floor,
                         'eta_use': eta_use})
            continue
        n_cert += 1
        errs = np.abs(x18 - tc)
        b = cert['b']
        covered = bool(np.all(errs <= b))
        n_cov += covered
        eta_star, _ = certify_eta_max(x18, pat, smask)
        if eta_star is not None:
            etastars.append(eta_star)
        b_old = certify_success(x18, pat, np.repeat(smask, 2))
        ratio = float(np.median(b / np.maximum(b_old, 1e-300)))
        ratios.append(ratio)
        worst_i = int(np.argmax(errs / b))
        print(f"{ci+1:>3} CERT-DET  eta {eta_use:.1e}  "
              f"eta* {(eta_star if eta_star is not None else np.nan):.1e}  "
              f"rho_x {cert['rho_inj']:.0e}  beta {cert['beta']:.2f}  "
              f"max-b {b.max():8.1e}  max-err {errs.max():8.1e}  "
              f"cov={'Y' if covered else 'N'}  det/3sig {ratio:7.1f}x  "
              f"worst@{NAMES[worst_i]}  ({how})", flush=True)
        if not covered:
            bad = [f"{NAMES[i]}: err {errs[i]:.2e} > b {b[i]:.2e}"
                   for i in range(18) if errs[i] > b[i]]
            print("     *** COVERAGE MISS (assumption falsified or bug): "
                  + "; ".join(bad))
        rows.append({'case': ci + 1, 'solved': True, 'certified': True,
                     'rho_inj': cert['rho_inj'],
                     'r_x': np.asarray(cert['r_x']).tolist(),
                     'beta': cert['beta'], 'eta_use': eta_use,
                     'eta_star': eta_star,
                     'b': b.tolist(), 'errs': errs.tolist(),
                     'covered': covered, 'closed': cert['closed'],
                     'margins': cert['margins'], 'floor': floor,
                     'ratio_vs_3sig': ratio, 'how': how})

    # constructive ambiguity demo on the first certified case
    demo = next((r for r in rows if r.get('certified')), None)
    if demo is not None:
        ci = demo['case'] - 1
        pat = vec2pat(cases[ci])
        x18, mse, how, info = solve18(pat)
        smask = info.get('mask', np.ones(len(pat), bool))
        try:
            rx_dw = demo['r_x'][12]
            d_s, sup, amb = ambiguity_demo(x18, pat, smask, rx_dw)
            print(f"\n  AMBIGUITY (case {ci+1}): d_W pinned off by "
                  f"{d_s:.0e} scaled (> certified exclusion {rx_dw:.0e}), "
                  f"rest refit -> certified sup-deviation {sup:.2e}: "
                  f"any data-error level above this makes the pair "
                  f"provably indistinguishable")
        except Exception as e:      # demo only -- never block the battery
            print(f"\n  AMBIGUITY demo failed: {e}")

    dt_all = time.time() - t0
    print(f"\n  solved {n_solved}/30   certified {n_cert}/{n_solved}   "
          f"coverage {n_cov}/{n_cert} (must be {n_cert}/{n_cert})")
    if floors:
        print(f"  certified data floors: max {max(floors):.2e}")
    if etastars:
        print(f"  linearization-validity threshold eta*: "
              f"min {min(etastars):.1e}  median "
              f"{np.median(etastars):.1e}  max {max(etastars):.1e}")
    if ratios:
        print(f"  deterministic vs 3-sigma bound width: median "
              f"{np.median(ratios):.1f}x  (the price of worst-case)")
    print(f"  {dt_all:.0f}s total")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'results', 'certify_det.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(f"  results -> {out}")
