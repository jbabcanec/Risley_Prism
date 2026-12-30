#!/usr/bin/env python3
"""Trace one battery instance through every pipeline stage and print the
real numbers used in the walkthrough slides.
Run from repo root: python paper/walkthrough_trace.py"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from itertools import product as iproduct

from risley_lattice import (vec2pat, battery_cases, DT, NAMES, LO, HI, RG,
                            solve18, MSE_OK)
from risley_lattice.spectral import deglitch_mask, interp_masked, clean_lines
from risley_lattice.lattice import (matrix_pencil, lattice_fit, kset,
                                    coverage_score, model_eval)
from risley_lattice.angles import proj_phases, calibrate_ax, nominal_rest

CASE = 0
tc = battery_cases()[CASE]
pat = vec2pat(tc)
t = np.arange(len(pat)) * DT
z = pat[:, 0] + 1j * pat[:, 1]
fs = 1.0 / DT

print("=" * 72)
print(f"WALKTHROUGH TRACE, battery case {CASE+1}")
print("=" * 72)
print("truth:")
for nm, v in zip(NAMES, tc):
    print(f"   {nm:>6} = {v:+.6f}")

# ---- step 1: mask
mask = deglitch_mask(pat)
zc = interp_masked(z, t, mask)
print(f"\n[1] MASK: {int((~mask).sum())} of {len(pat)} samples masked")
if (~mask).any():
    idx = np.where(~mask)[0]
    print(f"    indices {idx[:8]}")
    print(f"    excursion at those samples: "
          f"{np.max(np.abs(z[idx])):.1f} vs typical "
          f"{np.median(np.abs(z[mask])):.1f}")

# ---- step 2: lines
lines, amps, res_clean = clean_lines(z, zc, t, mask, DT)
order = np.argsort(-np.abs(amps))
print(f"\n[2] LINES: {len(lines)} found, CLEAN residual {res_clean:.2e}")
print("    strongest lines (freq Hz, relative amplitude):")
amax = np.max(np.abs(amps))
for j in order[:10]:
    print(f"      {lines[j]:+8.4f}   {abs(amps[j])/amax:8.4f}")

# ---- step 3: generator selection
print("\n[3] GENERATOR SELECTION")
truth_gens = np.sort(tc[:3])[::-1]
cand_pool = [lines[j] for j in order[:8]]
w = np.abs(amps)
rows = []
for trio in iproduct(range(len(cand_pool)), repeat=3):
    i, j, k = trio
    if not (i < j < k):
        continue
    g = np.array([cand_pool[i], cand_pool[j], cand_pool[k]])
    if np.min(np.abs(g)) < 0.15 or np.max(np.abs(g)) > 3.6:
        continue
    cv = coverage_score(np.asarray(lines), w, g, fs)
    rows.append((cv, g))
rows.sort(key=lambda r: -r[0])
print("    coverage score, top candidate trios:")
for cv, g in rows[:5]:
    tag = ""
    gg = np.sort(np.abs(g))[::-1]
    if np.allclose(gg, np.sort(np.abs(truth_gens))[::-1], atol=2e-2):
        tag = "   <-- true speeds (up to sign)"
    print(f"      {cv:6.4f}   [{g[0]:+7.4f} {g[1]:+7.4f} {g[2]:+7.4f}]{tag}")
# subharmonic demonstration: does a finer lattice fit at least as well?
gwin = rows[0][1]
g_half = gwin.copy(); g_half[0] = g_half[0] / 2.0
_, K_w, c_w, res_w = lattice_fit(z, t, mask, list(gwin))
_, K_h, c_h, res_h = lattice_fit(z, t, mask, list(g_half))
print(f"\n    fit residual, winning trio      : {res_w:.3e}")
print(f"    fit residual, N1 halved (finer) : {res_h:.3e}  "
      f"({'fits at least as well' if res_h <= res_w * 1.02 else 'worse'})")
print(f"    coverage, winning trio          : {rows[0][0]:.4f}")
print(f"    coverage, N1 halved             : "
      f"{coverage_score(np.asarray(lines), w, g_half, fs):.4f}")

# ---- step 4: readout
print("\n[4] READOUT")
N_est, info = None, None
from risley_lattice import extract_speeds
N_est, info = extract_speeds(pat, DT)
print(f"    recovered speeds : {np.round(N_est, 6)}")
print(f"    true speeds      : {np.round(tc[:3], 6)}")
ph, am = proj_phases(pat, N_est)
rest0 = nominal_rest(pat)
coefs = calibrate_ax(N_est, rest0)
print("    phase of each fundamental line vs true orientation:")
for i in range(3):
    print(f"      prism {i+1}: phase {ph[i]:+8.3f} deg   "
          f"true ay {tc[6+i]:+8.3f} deg")
print("    amplitude of each fundamental line vs true tilt:")
for i in range(3):
    print(f"      prism {i+1}: amp {am[i]:8.4f}   true ax {tc[3+i]:+8.3f} deg")
print(f"    nominal init for the other nine: "
      f"{np.round(rest0, 3)}")

# ---- step 5: Newton
print("\n[5] NEWTON SOLVE")
x18, mse, how, info2 = solve18(pat)
err = np.abs(x18 - tc)
print(f"    route: {how}, final MSE {mse:.2e} (threshold {MSE_OK:.0e})")
print(f"    max parameter error {err.max():.2e}, median {np.median(err):.2e}")
print("    worst three parameters:")
for i in np.argsort(-err)[:3]:
    print(f"      {NAMES[i]:>6}: recovered {x18[i]:+.9f}  "
          f"true {tc[i]:+.9f}  err {err[i]:.2e}")
print("=" * 72)
