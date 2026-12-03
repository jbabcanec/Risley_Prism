#!/usr/bin/env python3
"""Assumption test suite A1-A8: every mathematical claim behind the
spectral inverse, tested. The paper cites these numbers.
Run from repo root: python experiments/assumptions.py"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from itertools import product as iproduct
import numpy as np
from scipy.optimize import least_squares

from risley_lattice import (N_PAR, LO, HI, DT, FS, T_OBS, vec2pat, pat_P,
                            battery_cases, extract_speeds, calibrate_ax,
                            invert_cubic, nominal_rest, wrap)

CASES = battery_cases()


def proj_c(pattern, f):
    z = pattern[:, 0] + 1j * pattern[:, 1]
    z = z - z.mean()
    tg = np.arange(len(z)) / FS
    return np.vdot(np.exp(2j * np.pi * f * tg), z) / len(z)


def pat_T(v, T):
    return pat_P(v[:3], v[3:6], v[6:9], v[9:12], v[12:],
                 n_points=int(round(T * FS)), time_limit=T)


print(f"\n{'='*94}")
print("ASSUMPTION TEST SUITE  (30-case seed-2026 battery unless stated)")
print(f"{'='*94}")

# A1: exact flip symmetry
d_flip = []
for tc in CASES:
    v2 = tc.copy()
    v2[3:6] = -v2[3:6]
    v2[6:9] = wrap(v2[6:9] + 180.0)
    d_flip.append(np.max(np.abs(vec2pat(tc) - vec2pat(v2))))
d_flip = np.array(d_flip)
print(f"A1 flip symmetry exact:            max|dF| = {d_flip.max():.2e}   "
      f"{'PASS' if d_flip.max() < 1e-9 else 'FAIL'}", flush=True)

# A2: main line beats conjugate leak
ratios, viol2 = [], 0
for tc in CASES:
    p = vec2pat(tc)
    for i in range(3):
        a_main = abs(proj_c(p, tc[i]))
        a_leak = abs(proj_c(p, -tc[i]))
        ratios.append(a_leak / max(a_main, 1e-12))
        viol2 += a_leak > a_main
ratios = np.array(ratios)
print(f"A2 main > conjugate leak:          leak/main med "
      f"{np.median(ratios):.3f} max {ratios.max():.3f}  "
      f"violations {viol2}/90   {'PASS' if viol2 <= 2 else 'FAIL'}",
      flush=True)

# A3: phase readout law
ph_err = []
for tc in CASES:
    p = vec2pat(tc)
    for i in range(3):
        ph = np.degrees(np.angle(proj_c(p, tc[i])))
        ph_true = tc[6 + i] + (180.0 if tc[3 + i] < 0 else 0.0)
        ph_err.append(abs(wrap(ph - ph_true)))
ph_err = np.array(ph_err)
print(f"A3 phase = ay (+180 if ax<0):      err med {np.median(ph_err):.2f} "
      f"deg  p90 {np.percentile(ph_err, 90):.2f}  max {ph_err.max():.2f}   "
      f"{'PASS' if np.median(ph_err) < 3 else 'FAIL'}", flush=True)

# A4: lattice support floor
def true_lattice_resid(p, sp, B):
    tg = np.arange(len(p)) / FS
    z = p[:, 0] + 1j * p[:, 1]
    K = np.array([k for k in iproduct(range(-B, B + 1), repeat=3)
                  if sum(abs(x) for x in k) <= B], float)
    E = np.exp(2j * np.pi * np.outer(tg, K @ sp))
    c, *_ = np.linalg.lstsq(E, z, rcond=1e-8)
    return np.linalg.norm(z - E @ c) / np.linalg.norm(z - z.mean())

r4 = np.array([true_lattice_resid(vec2pat(tc), tc[:3], 4) for tc in CASES])
n_bad = int((r4 > 1e-2).sum())
print(f"A4 lattice support (B=4 resid):    med {np.median(r4):.1e}  "
      f"max {r4.max():.1e}  inadequate(TIR) {n_bad}/30   "
      f"{'PASS' if n_bad <= 3 else 'FAIL'}", flush=True)

# A5: fundamental dominance
viol5, tot5 = 0, 0
for tc in CASES:
    if true_lattice_resid(vec2pat(tc), tc[:3], 3) > 1e-2:
        continue
    p = vec2pat(tc)
    tg = np.arange(len(p)) / FS
    z = p[:, 0] + 1j * p[:, 1]
    KA = np.array([k for k in iproduct(range(-3, 4), repeat=3)
                   if sum(abs(x) for x in k) <= 3], float)
    E = np.exp(2j * np.pi * np.outer(tg, KA @ tc[:3]))
    c, *_ = np.linalg.lstsq(E, z, rcond=1e-8)
    o = np.abs(KA).sum(1)
    a_fund = min(abs(c[np.argmin(np.abs(KA - e).sum(1))])
                 for e in np.eye(3))
    tot5 += 1
    viol5 += bool((np.abs(c[o >= 2]) > a_fund).any())
print(f"A5 weakest fundamental > order>=2: violated in {viol5}/{tot5} cases "
      f"(rank-extension canonicalization tolerates this)   "
      f"{'PASS' if viol5 <= tot5 // 3 else 'WARN'}", flush=True)

# A6: amplitude law inversion
err_true, err_nom = [], []
for tc in CASES[:15]:
    p = vec2pat(tc)
    for fixed9, store in ((tc[9:], err_true), (nominal_rest(p), err_nom)):
        try:
            coefs = calibrate_ax(tc[:3], fixed9)
        except Exception:
            continue
        for i in range(3):
            amp = abs(proj_c(p, tc[i]))
            mag = np.degrees(np.arctan(invert_cubic(*coefs[i], amp)))
            store.append(abs(mag - abs(tc[3 + i])))
print(f"A6 amplitude->|ax| inversion:      true geometry med "
      f"{np.median(err_true):.2f} deg, nominal geometry med "
      f"{np.median(err_nom):.2f} deg (p90 {np.percentile(err_nom, 90):.2f})"
      f"   {'PASS' if np.median(err_nom) < 4 else 'WARN'}", flush=True)

# A7: measured 18-D TRF basin
_LOf, _HIf = LO.astype(float), HI.astype(float)

def trf_quick(x0, target_flat, nfev=1200):
    def residual(x):
        return vec2pat(x).reshape(-1) - target_flat
    r = least_squares(residual, np.clip(x0, _LOf, _HIf), jac='2-point',
                      bounds=(_LOf, _HIf), method='trf',
                      ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=nfev)
    return float(np.mean(r.fun ** 2))

print("A7 measured 18-D TRF basin vs spectral-like init error "
      "(10 cases x 3 seeds):", flush=True)
rng7 = np.random.default_rng(7)
for scale in (0.5, 1.0, 2.0, 4.0):
    ok = tot = 0
    for tc in CASES[:10]:
        target = vec2pat(tc).reshape(-1)
        for _ in range(3):
            d = np.zeros(N_PAR)
            d[:3] = rng7.normal(0, 3e-4 * scale, 3)
            d[3:6] = rng7.normal(0, 1.5 * scale, 3)
            d[6:9] = rng7.normal(0, 2.0 * scale, 3)
            d[9:12] = rng7.normal(0, 0.08 * scale, 3)
            d[12] = rng7.normal(0, 40 * scale)
            d[13] = rng7.normal(0, 4 * scale)
            d[14:16] = rng7.normal(0, 3 * scale, 2)
            d[16:18] = rng7.normal(0, 2 * scale, 2)
            mse = trf_quick(tc + d, target)
            ok += mse < 1e-12; tot += 1
    print(f"     perturbation x{scale:<4} -> TRF success {ok}/{tot}",
          flush=True)

# A8: certified T_req rescues
print("A8 information scaling: failed cases vs observation time T",
      flush=True)
for ci in (10, 17, 3, 26):
    tc = CASES[ci]
    sep = min(abs(abs(tc[i]) - abs(tc[j]))
              for i in range(3) for j in range(i + 1, 3))
    row = f"     case {ci+1:>2} (sep {sep:.3f}):"
    for T in (10.0, 20.0, 40.0, 80.0):
        p = pat_T(tc, T)
        N, info = extract_speeds(p, DT)
        e = np.max(np.abs(N - tc[:3])) if N is not None else 999.0
        row += f"  T={T:.0f}:{'OK' if e < 0.02 else f'{e:.2f}'}"
    print(row, flush=True)

# A9: second-order interval AD (the certificate's Hessian enclosure):
# midpoint parity with the first-order model, Hessian vs finite
# differences, and containment of exact values/gradients/Hessians at
# random interior points of a box. Coverage of the certificate rests on
# this containment; a single violation would falsify A-arith or a bug.
from risley_lattice import RG
from risley_lattice.fmodel import forward_iv, forward_iv2
tc9 = CASES[0]
Fm1, Fr1, Jm1, Jr1, _ = forward_iv(tc9, np.zeros(N_PAR))
Fm2, Fr2, Jm2, Jr2, Hm, Hr, _ = forward_iv2(tc9, np.zeros(N_PAR))
parity = np.array_equal(Fm1, Fm2) and np.array_equal(Jm1, Jm2)
fd_rel = 0.0
for l in range(N_PAR):
    h = 1e-6 * RG[l]
    xp, xm = tc9.copy(), tc9.copy()
    xp[l] += h; xm[l] -= h
    _, _, Jp, _, _ = forward_iv(xp, np.zeros(N_PAR))
    _, _, Jn, _, _ = forward_iv(xm, np.zeros(N_PAR))
    fd = (Jp - Jn) / (2 * h)
    sc = max(np.max(np.abs(Hm[:, :, l])), 1e-12)
    fd_rel = max(fd_rel, np.max(np.abs(fd - Hm[:, :, l])) / sc)
r9 = np.array([1e-6] * 3 + [1e-4] * 6 + [1e-3] * 5 + [1e-4] * 2 + [1e-3] * 2)
Fb, Frb, Jb, Jrb, Hb, Hrb, _ = forward_iv2(tc9, r9 * RG)
rng9 = np.random.default_rng(9)
viol9 = 0
for _ in range(40):
    th = tc9 + RG * r9 * rng9.uniform(-1, 1, N_PAR)
    Fp, _, Jp, _, Hp, _, _ = forward_iv2(th, np.zeros(N_PAR))
    viol9 += int((np.abs(Fp - Fb) > Frb).any() or (np.abs(Jp - Jb) > Jrb).any()
                 or (np.abs(Hp - Hb) > Hrb).any())
print(f"A9 second-order interval AD:       midpoint parity {parity}, "
      f"Hessian vs FD max rel {fd_rel:.1e}, containment violations "
      f"{viol9}/40   {'PASS' if parity and fd_rel < 1e-5 and viol9 == 0 else 'FAIL'}",
      flush=True)

print(f"{'='*94}")
