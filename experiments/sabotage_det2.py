#!/usr/bin/env python3
"""SABOTAGE TEST of the second-order certificate (regression, 2026-09-06).

The certificate is a dichotomy: for an accepted iterate x, either the
bound covers the truth, or the truth lies outside the certified box (and
then the box contains no explanation of the data at all). A corrupted
answer x' = x + perturbation therefore must produce one of three honest
outcomes: REFUSED (no closed certificate), CLOSED with the truth inside
the box and covered, or CLOSED with the truth outside the box. The one
outcome that would falsify an assumption or expose a bug is a closed
certificate whose box contains the truth but whose bound does not cover
it. Required count of that outcome: exactly 0.

Run from repo root: python experiments/sabotage_det2.py [cases...]
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from risley_lattice import (vec2pat, battery_cases, solve18, MSE_OK, NAMES,
                            RG, data_floor)
from risley_lattice.certify_det2 import certify_det2

SCALES = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
PARAMS = (0, 3, 6, 9, 12, 13, 16)          # N1 ax1 ay1 ng1 d_W gap bm_px


if __name__ == '__main__':
    which = [int(a) for a in sys.argv[1:]] or [1, 20, 22]
    cases = battery_cases()
    rng = np.random.default_rng(7)
    tot = {'refused': 0, 'covered': 0, 'outside': 0, 'VIOLATION': 0}
    t0 = time.time()
    for ci in which:
        tc = cases[ci - 1]
        pat = vec2pat(tc)
        x18, mse, how, info = solve18(pat)
        if x18 is None or mse >= MSE_OK:
            print(f"case {ci}: unsolved, skipped"); continue
        smask = info.get('mask', np.ones(len(pat), bool))
        eta = 2.0 * data_floor(tc, pat, smask)
        trials = [(j, s) for j in PARAMS for s in SCALES]
        trials += [('rnd', s) for s in SCALES for _ in range(2)]
        print(f"\ncase {ci}: eta {eta:.1e}, {len(trials)} corrupted answers")
        for j, s in trials:
            xp = x18.copy()
            if j == 'rnd':
                v = rng.normal(size=18); v /= np.max(np.abs(v))
                xp += s * RG * v
                tag = f"rnd  {s:.0e}"
            else:
                xp[j] += s * RG[j]
                tag = f"{NAMES[j]:5s} {s:.0e}"
            t1 = time.time()
            c = certify_det2(xp, pat, eta, smask)
            dt = time.time() - t1
            err = np.abs(xp - tc)
            if not c['ok']:
                tot['refused'] += 1
                print(f"  {tag}: REFUSED  [{dt:.0f}s]")
                continue
            box = c['r_x'] if c['r_x'] is not None else c['r_close']
            inside = bool(np.all(err <= box * RG))
            covered = bool(np.all(err <= c['b']))
            if inside and not covered:
                tot['VIOLATION'] += 1
                bad = [f"{NAMES[i]}: err {err[i]:.2e} > b {c['b'][i]:.2e}"
                       for i in range(18) if err[i] > c['b'][i]]
                print(f"  {tag}: *** VIOLATION *** " + "; ".join(bad))
            elif inside:
                tot['covered'] += 1
                print(f"  {tag}: closed, truth inside box, COVERED "
                      f"(max b {c['b'].max():.1e})  [{dt:.0f}s]")
            else:
                tot['outside'] += 1
                print(f"  {tag}: closed, truth OUTSIDE the certified box "
                      f"(honest dichotomy)  [{dt:.0f}s]")
    print(f"\n  refused {tot['refused']}  covered {tot['covered']}  "
          f"outside-box {tot['outside']}  VIOLATIONS {tot['VIOLATION']} "
          f"(must be 0)   {time.time()-t0:.0f}s")
