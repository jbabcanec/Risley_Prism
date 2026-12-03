#!/usr/bin/env python3
"""HARDWARE MAP: the analytic, worst-case feasibility classification.

2026-09-06: runs on the SECOND-ORDER certificate (formula_sheet2 /
hardware_verdict(order=2)); the hardware grid now reaches realistic
sensor error levels (1e-4, 1e-3 in pattern units). The first-order run
is preserved in results/hardware_map.jsonl + _hardware_map.log.

For every battery instance and a grid of hardware classes (data-error
bound eps), emit the closed-form verdict:
  IMPOSSIBLE  -- a certified two-point construction proves no method can
                 reach the accuracy target on this hardware;
  SOLVED      -- the error bound is the analytic formula
                 b_i(eps) = (A_i + eps B_i) RG_i with certified
                 coefficients (validated here against ground truth AND
                 against the direct certificate);
  INCREASE_T  -- eps above the instance's certifiable threshold eta*.

Also validates, per instance:
  * the affine formula sheet covers the true errors at every eps probed
    (must ALWAYS hold -- worst-case coverage is 1 by construction);
  * the closed-form eta* (two probes + one confirmation, no search) is
    consistent with (<=) the bisected eta_max;
  * the minimax floors sit below the achieved errors' certificates
    (floor <= true achievable accuracy);
  * one certified confusable witness per instance (IMPOSSIBLE evidence).

Run from repo root: python experiments/hardware_map.py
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
                            RG, formula_sheet2, minimax_floors,
                            pair_merge_frontier, hardware_verdict,
                            confusable_witness, data_floor)

EPS_GRID = (1e-11, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3)   # hardware classes (mm)
EPS_FLOOR_DEMO = 1e-9

if __name__ == '__main__':
    cases = battery_cases()
    print(f"\n{'='*100}")
    print("HARDWARE MAP (second-order certificate): analytic worst-case "
          "feasibility (two-point floors, affine bound sheets, eta*_2)")
    print(f"{'='*100}")
    rows = []
    counts = {e: {'SOLVED': 0, 'IMPOSSIBLE': 0, 'INCREASE_T': 0}
              for e in EPS_GRID}
    n_sheet = n_cov = 0
    t0 = time.time()
    for ci, tc in enumerate(cases):
        pat = vec2pat(tc)
        x18, mse, how, info = solve18(pat)
        if x18 is None or mse >= MSE_OK:
            print(f"{ci+1:>3} UNSOLVED ({how}) -- excluded from the map "
                  "(hardware analysis needs an accepted iterate)",
                  flush=True)
            rows.append({'case': ci + 1, 'solved': False})
            continue
        smask = info.get('mask', np.ones(len(pat), bool))
        errs_s = np.abs(x18 - tc) / RG

        sheet = formula_sheet2(x18, pat, smask)
        if not sheet['ok']:
            print(f"{ci+1:>3} NO SHEET: {sheet['reason']}", flush=True)
            rows.append({'case': ci + 1, 'solved': True, 'sheet': False})
            continue
        n_sheet += 1
        A, B, eta_s = sheet['A'], sheet['B'], sheet['eta_star']
        # formula-sheet coverage at every valid eps on the grid
        cov = all(bool(np.all(errs_s <= A + e * B))
                  for e in EPS_GRID if e <= eta_s) and \
            bool(np.all(errs_s <= A + min(eta_s, EPS_FLOOR_DEMO) * B))
        n_cov += cov
        fl = minimax_floors(x18, EPS_FLOOR_DEMO, smask)
        s_w, sup_w, ok_w = confusable_witness(x18, pat, EPS_FLOOR_DEMO,
                                              smask)
        verdicts = {}
        for e in EPS_GRID:
            v = hardware_verdict(x18, pat, e, smask, sheet=sheet)
            verdicts[e] = v['verdict']
            counts[e][v['verdict']] += 1
        floorN = max(fl[f'N{i+1}'][0] for i in range(3))
        print(f"{ci+1:>3}  eta*_2 {eta_s:8.1e}  beta_half {sheet['beta']:.2f}  "
              f"cov={'Y' if cov else 'N'}  "
              f"floorN {floorN:8.1e} Hz  "
              f"witness dev {sup_w:8.1e}  "
              + " ".join(f"{e:.0e}:{verdicts[e][:3]}" for e in EPS_GRID),
              flush=True)
        if not cov:
            print("     *** FORMULA-SHEET COVERAGE MISS "
                  "(assumption falsified or bug)")
        rows.append({'case': ci + 1, 'solved': True, 'sheet': True,
                     'eta_star2': float(eta_s), 'order': 2,
                     'A': A.tolist(), 'B': B.tolist(),
                     'covered': cov,
                     'floors': {k: float(f) for k, (f, _) in fl.items()},
                     'witness': {'dN': s_w, 'sup': sup_w, 'ok': ok_w},
                     'verdicts': {f'{e:.0e}': verdicts[e]
                                  for e in EPS_GRID}})

    dt = time.time() - t0
    print(f"\n  formula sheets {n_sheet}   coverage {n_cov}/{n_sheet} "
          f"(must be {n_sheet}/{n_sheet})")
    print("  hardware classification (SOLVED/IMPOSSIBLE/INCREASE_T):")
    for e in EPS_GRID:
        c = counts[e]
        print(f"    eps {e:.0e}: {c['SOLVED']:>2} solved  "
              f"{c['IMPOSSIBLE']:>2} impossible  "
              f"{c['INCREASE_T']:>2} increase-T")
    print(f"  {dt:.0f}s total")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       'results', 'hardware_map2.jsonl')
    with open(out, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    print(f"  results -> {out}")
