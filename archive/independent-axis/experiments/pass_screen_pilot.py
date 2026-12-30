#!/usr/bin/env python3
"""Pass-screen pilot (2026-10-23): does a REGION certificate, one closed
certificate for EVERY truth in a class box (not for one point), have sane
constants on the independent-axis model?

Setting. Scaled coordinates delta = (theta - x_c)/RG around a cell center
x_c. A class cell B = {|delta| <= rho} holds the unknown truth theta*. The
data are y = F(theta*) + e with a hard componentwise bound |e| <= eta on all
400 pattern coordinates (no glitch mask: the class margins exclude TIR).

Region theorem (frozen preconditioner; proved in PASS_SCREEN_PILOT.md,
section 2, on the ivx rigor model A-fp, A-libm, A-blas plus the branch
margins certified over the region). Let C = pinv(J_s(x_c)), r > 0 a Newton
ball (scaled radii), R = {|delta| <= rho + r} the region, and
    K = |E0| + |G|[rho + r] + |C| H_rad[rho + r]
the certify_det2 contraction matrix evaluated with the center's exact
products and the Hessian radius enclosed over R (this is _box_K at radius
rho + r). If
    K r + eta * l1C <= r         componentwise                        (*)
then for every theta* in B and every |e| <= eta:
  (a) the simplified Newton iteration x <- x - C (F(x) - y) maps the ball
      {|x - theta*| <= r} into itself, contracts in the r-weighted max norm
      with factor beta_r(K) < 1, and converges from EVERY start in the ball
      to its unique fixed point x^ there, with |x^ - theta*| <= b,
      b = (I - K)^-1 eta l1C <= r;
  (b) any x in R with |C (F(x) - y)| <= eps satisfies
      |x - theta*| <= (I - K)^-1 (eps + eta l1C) (bound for any fit that
      lands in the region, the pipeline's TRF output included);
  (c) F is injective on R, and two machines in R whose patterns agree
      within 2 eta differ by at most 2 (I - K)^-1 eta l1C.
Everything in (*) is evaluated with the same outward rounding covers as
certify_det2. The largest eta closing (*) for a fixed (rho, r) is
    eta_max = min_j ((I - K) r)_j / l1C_j,
and for a fixed region the best ball r <= r_max is a small LP, verified
afterwards in certified arithmetic.

What is MEASURED (not proved): the readout error of the pipeline's blind
first stage (extract_speeds + angle_init + nominal_rest) on 200 truths drawn
uniformly from the 0.5 percent class box under adversarial-sign noise, as
a sizing of the proof obligation "the initializer lands inside r".

Parts: (1) center choice and class margins (interval checks plus a
certified torus sweep of the TIR / forward / grazing margins over ALL
rotation phases, which covers every speed in the box); (2) region scans:
the task's uniform-fraction boxes 0.5/1/2/4 percent, a downward uniform
scan, sensitivity-shaped cells rho = sigma * l1C/max(l1C), a
one-coordinate-at-a-time widening scan with the cell-count bound it
implies, and a joint cell; (3) the readout measurement; (4) the point
certificate eta* at the same center for the verdict.

Deterministic: BLAS threads pinned, fixed seeds, fixed task order; the
process pool only distributes independent evaluations.

Run from repo root: python experiments/pass_screen_pilot.py
Results: experiments/results/pass_screen_pilot_2026_10_23/
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import hashlib
import json
import platform
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import numpy as np                                   # noqa: E402
import scipy                                         # noqa: E402
from scipy.optimize import linprog                   # noqa: E402

from risley_lattice import (battery_cases, vec2pat, RG, LO, HI, NAMES,  # noqa: E402
                            N_PAR, DT, truth_margins)
from risley_lattice.certify_det2 import (_core2, _box_K, beta_weighted,  # noqa: E402
                                         certify_eta_max2)
from risley_lattice.ivx import U, _up, MarginError    # noqa: E402
from risley_lattice.fmodel import forward_iv, forward_point  # noqa: E402
from risley_lattice.spectral import extract_speeds   # noqa: E402
from risley_lattice.angles import angle_init, nominal_rest, proj_phases  # noqa: E402

OUT_DIR = os.path.join(HERE, 'results', 'pass_screen_pilot_2026_10_23')

# ------------------------------------------------------------- class symbols
CLASS = {'g': 0.1,        # pairwise SIGNED speed separation (Hz), both signs
         'nu': 0.15,      # |N_i| >= nu (Hz)
         'a_min': 2.0,    # |ax_i| >= a_min (deg)
         'm_tir': 0.0}    # TIR margin > m_tir (certified, every phase)
SPEED_RG = float(RG[0])

# ------------------------------------------------------------- scan grids
FRACS_TASK = [0.005, 0.01, 0.02, 0.04]
FRACS_UNIFORM = [1e-8, 3e-8, 1e-7, 3e-7, 1e-6, 3e-6, 1e-5, 3e-5, 1e-4,
                 3e-4, 1e-3] + FRACS_TASK
SIGMAS = [1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 3e-2]
S_SCAN = [0.25, 0.5, 1.0, 2.0, 4.0]
WIDEN_BASE_SIGMA = 1e-4
WIDEN_MULT = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
              10000, 20000, 50000, 100000]
WIDEN_S = [0.25, 1.0, 4.0]
JOINT_LAMBDAS = [1.0, 0.5, 0.25, 0.125, 1 / 16, 1 / 32, 1 / 64, 1 / 128,
                 1 / 256, 1 / 512, 1 / 1024]
ETA_LADDER = [1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3]
TORUS_CELL_DEG = 15.0
TORUS_MAX_DEPTH = 3
N_READOUT = 200
READOUT_SEED = 20261023
N_RANDOM_SIGNS = 2
N_WORKERS = max(1, min(14, (os.cpu_count() or 2) - 2))

_CORE = None          # per-worker certificate core at the center
_XC = None


def log(msg, fh=None):
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + '\n')
        fh.flush()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def flist(a):
    return [float(v) for v in np.asarray(a, dtype=np.float64).reshape(-1)]


# ------------------------------------------------------------- center choice
def choose_center(cases, det2_rows):
    """Deterministic rule. Candidates: battery cases whose second-order
    point certificate closed (eta*_2 >= 1e-4, the median order) and whose
    class margins hold with the 0.5 percent box included: signed pair
    separation >= g + 2w, |N_i| >= nu + w, |ax_i| >= a_min + w_ax, record
    TIR margin at the center >= 0.3 (w = 0.5 percent of range). Pick the
    largest pair separation."""
    w_n = 0.005 * SPEED_RG
    w_ax = 0.005 * float(RG[3])
    table = []
    for i, c in enumerate(cases):
        tm = truth_margins(c)
        try:
            _, _, m = forward_point(c)
            tir = float(m['tir'])
        except MarginError:
            tir = float('nan')
        row = det2_rows.get(i + 1, {})
        eta2 = row.get('eta_star2')
        ok = (eta2 is not None and eta2 >= 1e-4
              and tm['pair_sep'] >= CLASS['g'] + 2 * w_n
              and float(np.min(np.abs(c[:3]))) >= CLASS['nu'] + w_n
              and tm['ax_min'] >= CLASS['a_min'] + w_ax
              and tir == tir and tir >= 0.3)
        table.append({'case': i + 1, 'eta_star2_battery': eta2,
                      'pair_sep': tm['pair_sep'], 'ax_min': tm['ax_min'],
                      'n_min': float(np.min(np.abs(c[:3]))),
                      'tir_center_record': tir, 'candidate': bool(ok)})
    cands = [t for t in table if t['candidate']]
    best = max(cands, key=lambda t: t['pair_sep'])
    return best['case'] - 1, table


def box_radii(xc, frac):
    """Scaled half-widths of the box at a fraction of range, shrunk per
    coordinate so the (still centered) box stays inside the prior."""
    native = np.minimum(frac * RG, np.minimum(HI - xc, xc - LO))
    clipped = [NAMES[j] for j in range(N_PAR) if native[j] < frac * RG[j]]
    return native / RG, clipped


def class_interval_checks(xc, rho_scaled):
    """Closed-form interval checks of the speed and wedge class margins
    over the whole box (TIR is handled by the torus sweep)."""
    rn = rho_scaled[:3] * RG[:3]
    n = xc[:3]
    pair = min(min(abs(n[i] - n[j]), abs(n[i] + n[j])) - (rn[i] + rn[j])
               for i in range(3) for j in range(i + 1, 3))
    nmin = min(abs(n[i]) - rn[i] for i in range(3))
    ra = rho_scaled[3:6] * RG[3:6]
    axmin = min(abs(xc[3 + i]) - ra[i] for i in range(3))
    return {'pair_sep_min': float(pair), 'pair_ok': bool(pair >= CLASS['g']),
            'n_abs_min': float(nmin), 'n_ok': bool(nmin >= CLASS['nu']),
            'ax_abs_min': float(axmin),
            'ax_ok': bool(axmin >= CLASS['a_min'])}


# ------------------------------------------------------------- region cert
def _init_worker(xc):
    global _CORE, _XC
    _XC = np.asarray(xc, dtype=np.float64)
    _CORE = _core2(_XC, vec2pat(_XC), np.ones(len(vec2pat(_XC)), bool))


def certified_eta(Kmat, r, l1C):
    """Largest eta with K r + eta l1C <= r, outward-rounded; None if the
    ball is not a self-map at eta = 0 (i.e. K r >= r somewhere)."""
    Kr = _up((Kmat @ r) * (1.0 + 80.0 * U))
    slack = r - Kr
    if not np.all(slack > 0.0):
        return None, slack
    eta = float(np.min(slack / l1C) * (1.0 - 16.0 * U))
    # final re-check of (*) at the returned eta
    lhs = _up(Kr + _up(eta * l1C) * (1.0 + 8.0 * U))
    if not np.all(lhs <= r):
        return None, slack
    return eta, slack


def fixed_point_bound(Kmat, r, eta, l1C, iters=200):
    """Downward iteration d <- eta l1C + K d from the valid start d = r."""
    d = r.copy()
    num = _up(eta * l1C)
    for _ in range(iters):
        d_new = _up((num + (Kmat @ d) * (1.0 + 80.0 * U)) * (1.0 + 8.0 * U))
        d_new = np.minimum(d, d_new)
        if np.all(d_new >= d * (1.0 - 1e-9)):
            return d_new
        d = d_new
    return d


def lp_ball(Kmat, l1C, rmax):
    """Best Newton ball r <= rmax for the given K (valid on any sub-box of
    the evaluated region): maximize eta s.t. K r - r + eta l1C <= 0.
    Scaled to O(1) variables; the returned (r, eta) is re-verified."""
    n = len(rmax)
    D = np.diag(rmax)
    eta_scale = float(np.min(rmax / l1C))
    A = np.hstack([(Kmat @ D) / rmax[:, None] - np.eye(n),
                   (eta_scale * l1C / rmax)[:, None]])
    res = linprog(c=np.r_[np.zeros(n), -1.0], A_ub=A, b_ub=np.zeros(n),
                  bounds=[(0.0, 1.0)] * n + [(0.0, None)], method='highs',
                  options={'primal_feasibility_tolerance': 1e-10,
                           'dual_feasibility_tolerance': 1e-10})
    if res.status != 0 or res.x[n] <= 0.0:
        return None, None
    r = np.minimum(np.maximum(res.x[:n], 0.0), 1.0) * rmax
    if not np.all(r > 0.0):
        return None, None
    eta, _ = certified_eta(Kmat, r, l1C)
    if eta is None or eta <= 0.0:
        return None, None
    return r, eta


def region_eval(task):
    """One region evaluation at the worker's center. task = (tag, rho, s,
    keep_K). Returns a JSON-ready dict."""
    tag, rho, s, keep_K = task
    rho = np.asarray(rho, dtype=np.float64)
    core = _CORE
    l1C = core['l1C']
    R = rho * (1.0 + s)
    t0 = time.time()
    out = {'tag': tag, 'rho_scaled': flist(rho), 's': float(s),
           'R_scaled': flist(R)}
    try:
        Kmat, beta_R, _, marg = _box_K(core, R)
    except MarginError as e:
        out.update({'ok': False, 'fail': 'margin', 'margin_name': e.name,
                    'margin_bound': float(e.value),
                    'proved_violation': bool(getattr(e, 'proved_violation',
                                                     False)),
                    'time': time.time() - t0})
        return out
    r_cell = s * rho
    eta_cell, slack = certified_eta(Kmat, r_cell, l1C)
    Kr_over_r = (Kmat @ r_cell) / r_cell
    worst = int(np.argmax(Kr_over_r))
    out.update({'ok': True, 'margins': {k: float(v) for k, v in marg.items()},
                'beta_region': float(beta_R),
                'beta_cell': float(beta_weighted(Kmat, r_cell)),
                'eta_cell': eta_cell,
                'Kr_over_r_max': float(Kr_over_r[worst]),
                'worst_row': NAMES[worst],
                'Kr_over_r': flist(Kr_over_r)})
    r_lp, eta_lp = lp_ball(Kmat, l1C, r_cell)
    if r_lp is not None:
        out['eta_lp'] = eta_lp
        out['r_lp_scaled'] = flist(r_lp)
        out['beta_lp'] = float(beta_weighted(Kmat, r_lp))
        out['b_lp_scaled'] = flist(fixed_point_bound(Kmat, r_lp, eta_lp, l1C))
    else:
        out['eta_lp'] = None
    best = max([v for v in (eta_cell, out['eta_lp']) if v is not None],
               default=None)
    out['eta_best'] = best
    out['closes'] = bool(best is not None and best > 0.0)
    if keep_K:
        out['K'] = [flist(row) for row in Kmat]
    out['time'] = time.time() - t0
    return out


# ------------------------------------------------------------- torus sweep
def _torus_cell(xc, rad_native, center_deg, half_deg, depth, max_depth):
    """Certified margins over one phase cell (all three rotation phases in
    center +- half_deg, all other box coordinates at their radii), refined
    recursively when inconclusive. Speeds carry radius 0 and the time is
    t = 0, so the phases are exactly the ay coordinates."""
    th = xc.copy()
    th[6:9] = center_deg
    rad = rad_native.copy()
    rad[:3] = 0.0
    rad[6:9] = half_deg
    try:
        _, _, _, _, m = forward_iv(th, rad, n_points=1, time_limit=DT)
        return {'leaves': 1, 'unresolved': 0, 'violations': 0,
                'min': {k: float(v) for k, v in m.items()}, 'witness': []}
    except MarginError as e:
        if getattr(e, 'proved_violation', False):
            return {'leaves': 1, 'unresolved': 0, 'violations': 1,
                    'min': {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf},
                    'witness': [{'phase_deg': flist(center_deg),
                                 'half_deg': float(half_deg),
                                 'margin': e.name,
                                 'certified_upper': float(
                                     getattr(e, 'certified_upper',
                                             float('nan')))}]}
        if depth >= max_depth:
            return {'leaves': 1, 'unresolved': 1, 'violations': 0,
                    'min': {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf},
                    'witness': [{'phase_deg': flist(center_deg),
                                 'half_deg': float(half_deg),
                                 'margin': e.name, 'unresolved': True,
                                 'certified_lower': float(e.value)}]}
        agg = {'leaves': 0, 'unresolved': 0, 'violations': 0,
               'min': {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf},
               'witness': []}
        h = half_deg / 2.0
        for da in (-h, h):
            for db in (-h, h):
                for dc in (-h, h):
                    sub = _torus_cell(xc, rad_native,
                                      np.asarray(center_deg) + [da, db, dc],
                                      h, depth + 1, max_depth)
                    agg['leaves'] += sub['leaves']
                    agg['unresolved'] += sub['unresolved']
                    agg['violations'] += sub['violations']
                    for k in agg['min']:
                        agg['min'][k] = min(agg['min'][k], sub['min'][k])
                    agg['witness'] += sub['witness'][:2]
        agg['witness'] = agg['witness'][:4]
        return agg


def torus_task(task):
    xc, rad_native, centers, half_deg, max_depth = task
    xc = np.asarray(xc)
    rad_native = np.asarray(rad_native)
    agg = {'leaves': 0, 'unresolved': 0, 'violations': 0,
           'min': {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf},
           'witness': [], 'top_cells': len(centers),
           'top_inconclusive': 0}
    for c in centers:
        res = _torus_cell(xc, rad_native, np.asarray(c, float), half_deg,
                          0, max_depth)
        if res['leaves'] > 1 or res['unresolved'] or res['violations']:
            agg['top_inconclusive'] += 1
        agg['leaves'] += res['leaves']
        agg['unresolved'] += res['unresolved']
        agg['violations'] += res['violations']
        for k in agg['min']:
            agg['min'][k] = min(agg['min'][k], res['min'][k])
        agg['witness'] += res['witness'][:2]
    agg['witness'] = agg['witness'][:6]
    return agg


def torus_sweep(pool, xc, rho_scaled, cell_deg, max_depth):
    rad_native = rho_scaled * RG
    ncell = int(round(360.0 / cell_deg))
    grid = -180.0 + cell_deg * (np.arange(ncell) + 0.5)
    centers = [(a, b, c) for a in grid for b in grid for c in grid]
    chunk = max(1, len(centers) // (8 * N_WORKERS))
    tasks = [(xc.tolist(), rad_native.tolist(), centers[i:i + chunk],
              cell_deg / 2.0, max_depth)
             for i in range(0, len(centers), chunk)]
    t0 = time.time()
    agg = {'leaves': 0, 'unresolved': 0, 'violations': 0,
           'min': {'tir': np.inf, 'fwd': np.inf, 'graze': np.inf},
           'witness': [], 'top_cells': 0, 'top_inconclusive': 0}
    for res in pool.imap(torus_task, tasks):
        for k in ('leaves', 'unresolved', 'violations', 'top_cells',
                  'top_inconclusive'):
            agg[k] += res[k]
        for k in agg['min']:
            agg['min'][k] = min(agg['min'][k], res['min'][k])
        agg['witness'] += res['witness']
    agg['witness'] = agg['witness'][:8]
    agg['cell_deg'] = cell_deg
    agg['max_depth'] = max_depth
    agg['time'] = time.time() - t0
    for k in agg['min']:
        if not np.isfinite(agg['min'][k]):
            agg['min'][k] = None
    agg['certified_class_tir'] = bool(agg['unresolved'] == 0
                                      and agg['violations'] == 0
                                      and agg['min']['tir'] is not None
                                      and agg['min']['tir'] > CLASS['m_tir'])
    return agg


# ------------------------------------------------------------- readout
def _fd_jacobian(theta, h_scaled=1e-6):
    base = vec2pat(theta).reshape(-1)
    J = np.empty((base.size, N_PAR))
    for k in range(N_PAR):
        h = h_scaled * RG[k]
        tp = theta.copy(); tp[k] += h
        tm = theta.copy(); tm[k] -= h
        J[:, k] = (vec2pat(tp).reshape(-1) - vec2pat(tm).reshape(-1)) / (2 * h)
    return J


def _readout(y):
    """The pipeline's blind first stage: returns x0 (18) or None, plus
    diagnostics."""
    N, info = extract_speeds(y, DT)
    if N is None:
        return None, {'fail': info.get('fail', 'no-speeds')}
    if 'phases' not in info:
        info['phases'], info['amps'] = proj_phases(y, N)
    rest = nominal_rest(y)
    ax, ay, amb = angle_init(N, info['phases'], info['amps'], rest)
    x0 = np.concatenate([N, ax, ay, rest])
    return x0, {'ambiguous': [int(i) for i in amb],
                'res_clean': float(info.get('res_clean', np.nan))}


def readout_task(task):
    idx, truth, etas, r0_native, seed = task
    truth = np.asarray(truth, dtype=np.float64)
    r0_native = np.asarray(r0_native, dtype=np.float64)
    rng = np.random.default_rng([seed, idx])
    pat = vec2pat(truth)
    m = pat.size
    J = _fd_jacobian(truth)
    Js = J * RG[None, :]
    pinv = np.linalg.pinv(Js)
    _, _, Vt = np.linalg.svd(Js, full_matrices=False)
    patterns = [('coord_' + NAMES[j], np.sign(pinv[j])) for j in range(N_PAR)]
    patterns.append(('weakest_dir', np.sign(pinv.T @ Vt[-1])))
    for q in range(N_RANDOM_SIGNS):
        patterns.append((f'random_{q}', rng.choice([-1.0, 1.0], size=m)))
    patterns = [(n, np.where(sg == 0.0, 1.0, sg)) for n, sg in patterns]
    out = {'idx': idx, 'truth': flist(truth), 'levels': {}}
    levels = [0.0] + list(etas)
    for eta in levels:
        pats = [('none', np.zeros(m))] if eta == 0.0 else patterns
        worst_abs = np.zeros(N_PAR)
        worst_ratio = np.zeros(N_PAR)
        n_fail = 0
        n_lattice_bad = 0
        worst_by = [''] * N_PAR
        for name, sg in pats:
            y = pat + (eta * sg).reshape(pat.shape)
            x0, diag = _readout(y)
            if x0 is None:
                n_fail += 1
                continue
            err = np.abs(x0 - truth)
            if np.max(np.abs(x0[:3] - truth[:3])) > 0.01:
                n_lattice_bad += 1
            ratio = err / r0_native
            upd = err > worst_abs
            worst_abs = np.where(upd, err, worst_abs)
            worst_ratio = np.maximum(worst_ratio, ratio)
            for j in np.where(upd)[0]:
                worst_by[j] = name
        out['levels'][repr(float(eta))] = {
            'n_patterns': len(pats), 'n_fail': n_fail,
            'n_lattice_bad': n_lattice_bad,
            'worst_abs': flist(worst_abs), 'worst_ratio': flist(worst_ratio),
            'worst_by': worst_by}
    return out


def point_eta_star_task(xc):
    xc = np.asarray(xc)
    t0 = time.time()
    eta, cert = certify_eta_max2(xc, vec2pat(xc))
    return {'eta_star2': eta, 'beta': cert.get('beta'),
            'r_x_scaled': flist(cert['r_x']) if cert.get('r_x') is not None
            else None,
            'b_scaled': flist(cert['b_scaled']),
            'margins': {k: float(v) for k, v in cert['margins'].items()},
            'time': time.time() - t0}


# ------------------------------------------------------------- main
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fh = open(os.path.join(OUT_DIR, 'pilot.log'), 'w', encoding='utf-8')
    T0 = time.time()
    log('=' * 90, fh)
    log('PASS-SCREEN PILOT: region certificate over a class box '
        '(independent-axis model, 200 samples at 20 Hz)', fh)
    log('=' * 90, fh)

    cases = battery_cases()
    det2_rows = {}
    f_det2 = os.path.join(HERE, 'results', 'certify_det2.jsonl')
    if os.path.exists(f_det2):
        for line in open(f_det2, encoding='utf-8'):
            row = json.loads(line)
            det2_rows[row['case']] = row
    ci, table = choose_center(cases, det2_rows)
    xc = cases[ci]
    log(f'center: battery case {ci + 1} (seed 2026)  '
        f'pair_sep={table[ci]["pair_sep"]:.3f} Hz  ax_min={table[ci]["ax_min"]:.2f} deg  '
        f'|N|min={table[ci]["n_min"]:.3f} Hz  TIR(record)={table[ci]["tir_center_record"]:.3f}  '
        f'battery eta*_2={table[ci]["eta_star2_battery"]:.3e}', fh)
    log('  x_c = ' + ', '.join(f'{n}={v:.6g}' for n, v in zip(NAMES, xc)), fh)

    results = {
        'date': '2026-10-23', 'model': 'independent-axis core (vec2pat)',
        'record': {'n_points': 200, 'dt': DT, 'T_obs': 10.0},
        'class_symbols': CLASS, 'center_case': ci + 1,
        'center_x': flist(xc), 'names': NAMES, 'prior_lo': flist(LO),
        'prior_hi': flist(HI), 'range': flist(RG),
        'center_selection_table': table,
        'n_workers': N_WORKERS,
    }

    # ---- point-level constants at the center
    pool = Pool(N_WORKERS, initializer=_init_worker, initargs=(xc,))
    core = _core2(xc, vec2pat(xc), np.ones(200, bool))
    l1C = core['l1C']
    u = l1C / l1C.max()
    _, _, Jm, _, marg_pt = forward_iv(xc, np.zeros(N_PAR))
    Js = Jm * RG[None, :]
    A = Js.T @ Js
    gersh = float(min(2 * A[j, j] - np.sum(np.abs(A[j])) for j in range(N_PAR)))
    sv = np.linalg.svd(Js, compute_uv=False)
    results['center_constants'] = {
        'l1C': flist(l1C), 'sensitivity_shape_u': flist(u),
        'E0_rowsum_max': float(np.abs(core['E0']).sum(1).max()),
        'scaled_singular_values': flist(sv),
        'kappa_scaled': float(sv[0] / sv[-1]),
        'gershgorin_lower_bound_lambda_min_JtJ': gersh,
        'true_lambda_min_JtJ': float(sv[-1] ** 2),
        'record_margins_center': {k: float(v) for k, v in marg_pt.items()},
    }
    log(f'  l1C range {l1C.min():.3e} .. {l1C.max():.3e}; scaled kappa {sv[0]/sv[-1]:.3e}; '
        f'Gershgorin lower bound on lambda_min(JsTJs) {gersh:.3e} (true {sv[-1]**2:.3e})', fh)

    # point eta* in the background of the pool
    eta_star_async = pool.apply_async(point_eta_star_task, (xc.tolist(),))

    # ---- part 1: boxes, class interval checks
    boxes = {}
    for f in FRACS_TASK:
        rho, clipped = box_radii(xc, f)
        chk = class_interval_checks(xc, rho)
        boxes[repr(f)] = {'frac': f, 'rho_scaled': flist(rho),
                          'rho_native': flist(rho * RG), 'clipped': clipped,
                          'interval_checks': chk}
        log(f'  box {100*f:g}%: clipped={clipped}  pair_sep_min={chk["pair_sep_min"]:.3f} '
            f'({chk["pair_ok"]})  |N|min={chk["n_abs_min"]:.3f} ({chk["n_ok"]})  '
            f'|ax|min={chk["ax_abs_min"]:.2f} ({chk["ax_ok"]})', fh)
    results['boxes'] = boxes

    # ---- part 2: region scans (all evaluations through the pool)
    tasks = []
    for f in FRACS_UNIFORM:
        rho, _ = box_radii(xc, f)
        for s in S_SCAN:
            tasks.append((f'uniform:{f!r}', rho.tolist(), s, False))
    for sg in SIGMAS:
        for s in S_SCAN:
            tasks.append((f'sens:{sg!r}', (sg * u).tolist(), s, True))
    base = WIDEN_BASE_SIGMA * u
    rho_cap, _ = box_radii(xc, FRACS_TASK[-1])
    for j in range(N_PAR):
        for mlt in WIDEN_MULT:
            rho = base.copy()
            rho[j] = min(base[j] * mlt, rho_cap[j])
            if mlt > 1 and rho[j] <= base[j] * WIDEN_MULT[WIDEN_MULT.index(mlt) - 1]:
                continue           # already capped at the previous step
            for s in WIDEN_S:
                tasks.append((f'widen:{NAMES[j]}:{mlt}', rho.tolist(), s, False))
    log(f'  region evaluations queued: {len(tasks)}', fh)
    t0 = time.time()
    evals = list(pool.imap(region_eval, tasks, chunksize=2))
    log(f'  region evaluations done in {time.time()-t0:.0f}s', fh)

    def pick(tag, prefix=False):
        if prefix:
            return [e for e in evals if e['tag'].startswith(tag)]
        return [e for e in evals if e['tag'] == tag]

    # uniform family summary
    uni = {}
    for f in FRACS_UNIFORM:
        rows = pick(f'uniform:{f!r}')
        closing = [r for r in rows if r['ok'] and r['closes']]
        best = max(closing, key=lambda r: r['eta_best']) if closing else None
        fails = [r for r in rows if not r['ok']]
        uni[repr(f)] = {
            'frac': f, 'rows': rows,
            'evaluates': bool(any(r['ok'] for r in rows)),
            'closes': bool(best is not None),
            'eta_best': best['eta_best'] if best else None,
            's_best': best['s'] if best else None,
            'beta_at_best': (best['beta_lp'] if best and best.get('eta_lp') == best['eta_best']
                             else (best['beta_cell'] if best else None)),
            'min_beta_cell': min((r['beta_cell'] for r in rows if r['ok']), default=None),
            'margin_failures': [{'s': r['s'], 'margin': r['margin_name'],
                                 'bound': r['margin_bound']} for r in fails]}
        e = uni[repr(f)]
        log(f'  uniform f={f:g}: evaluates={e["evaluates"]} closes={e["closes"]} '
            f'eta_best={e["eta_best"]} s={e["s_best"]} min beta_cell={e["min_beta_cell"]} '
            f'margin failures={len(fails)}', fh)
    results['uniform_family'] = uni

    # sensitivity family summary + eta ladder at the best cell
    sens = {}
    best_cell = None
    for sg in SIGMAS:
        rows = pick(f'sens:{sg!r}')
        closing = [r for r in rows if r['ok'] and r['closes']]
        best = max(closing, key=lambda r: r['eta_best']) if closing else None
        sens[repr(sg)] = {
            'sigma': sg, 'rho_scaled': flist(sg * u),
            'rho_native': flist(sg * u * RG),
            'speed_half_width_hz': float(sg * u[0] * SPEED_RG),
            'rows': [{k: v for k, v in r.items() if k != 'K'} for r in rows],
            'closes': bool(best is not None),
            'eta_best': best['eta_best'] if best else None,
            's_best': best['s'] if best else None,
            'beta_cell_by_s': {repr(r['s']): (r['beta_cell'] if r['ok'] else None) for r in rows},
            'eta_cell_by_s': {repr(r['s']): (r.get('eta_cell') if r['ok'] else None) for r in rows},
            'eta_lp_by_s': {repr(r['s']): (r.get('eta_lp') if r['ok'] else None) for r in rows},
        }
        if best is not None and (best_cell is None or best['eta_best'] > best_cell['eta_best']):
            best_cell = best
        e = sens[repr(sg)]
        log(f'  sens sigma={sg:g} (dN={e["speed_half_width_hz"]:.2e} Hz): closes={e["closes"]} '
            f'eta_best={e["eta_best"]} s={e["s_best"]}  beta_cell by s: '
            + ', '.join(f'{k}:{(v if v is None else round(v,3))}' for k, v in e['beta_cell_by_s'].items()), fh)
    results['sensitivity_family'] = sens

    ladder = None
    if best_cell is not None:
        Kb = np.array(best_cell['K'])
        rho_b = np.array(best_cell['rho_scaled'])
        ladder = {'tag': best_cell['tag'], 's': best_cell['s'],
                  'rho_scaled': flist(rho_b), 'rho_native': flist(rho_b * RG),
                  'eta_best': best_cell['eta_best'],
                  'r_lp_scaled': best_cell.get('r_lp_scaled'),
                  'r_lp_native': (flist(np.array(best_cell['r_lp_scaled']) * RG)
                                  if best_cell.get('r_lp_scaled') else None),
                  'beta_lp': best_cell.get('beta_lp'),
                  'b_lp_scaled': best_cell.get('b_lp_scaled'),
                  'b_lp_native': (flist(np.array(best_cell['b_lp_scaled']) * RG)
                                  if best_cell.get('b_lp_scaled') else None),
                  'by_eta': {}}
        # radius as a function of eta: the s-range of closing cell-shaped
        # balls for the cell rho_b, using each s's own K
        rows_b = pick(best_cell['tag'])
        for eta in ETA_LADDER:
            closing_s = []
            b_at = None
            for r in sorted(rows_b, key=lambda r: r['s']):
                if not r['ok']:
                    continue
                K = np.array(r['K'])
                r_cell = r['s'] * rho_b
                ok = np.all(_up((K @ r_cell) * (1.0 + 80.0 * U) + _up(eta * l1C) * (1.0 + 8.0 * U)) <= r_cell)
                if ok:
                    closing_s.append(r['s'])
                    if b_at is None:
                        b_at = flist(fixed_point_bound(K, r_cell, eta, l1C) * RG)
            ladder['by_eta'][repr(eta)] = {'closing_s': closing_s,
                                           's_min': min(closing_s) if closing_s else None,
                                           's_max': max(closing_s) if closing_s else None,
                                           'b_native_at_s_min': b_at}
        log(f'  best cell {best_cell["tag"]} s={best_cell["s"]}: eta_best={best_cell["eta_best"]:.3e} '
            f'beta_lp={best_cell.get("beta_lp")}', fh)
        for eta, v in ladder['by_eta'].items():
            log(f'    eta={float(eta):.1e}: closing s in {v["closing_s"]}', fh)
    results['best_cell_ladder'] = ladder

    # widening scan: per coordinate, the largest half-width (others at the
    # base cell) at which the certificate still closes
    widen = {}
    for j in range(N_PAR):
        rows = pick(f'widen:{NAMES[j]}:', prefix=True)
        by_m = {}
        for r in rows:
            mlt = int(r['tag'].split(':')[2])
            by_m.setdefault(mlt, []).append(r)
        entries = []
        for mlt in sorted(by_m):
            rs = by_m[mlt]
            closing = [r for r in rs if r['ok'] and r['closes']]
            eta_best = max((r['eta_best'] for r in closing), default=None)
            entries.append({'mult': mlt, 'half_width_scaled': rs[0]['rho_scaled'][j],
                            'half_width_native': rs[0]['rho_scaled'][j] * float(RG[j]),
                            'evaluates': bool(any(r['ok'] for r in rs)),
                            'closes': bool(closing), 'eta_best': eta_best,
                            'min_beta_cell': min((r['beta_cell'] for r in rs if r['ok']), default=None),
                            'fail_margin': next((r['margin_name'] for r in rs if not r['ok']), None)})
        w_any = max((e['half_width_scaled'] for e in entries if e['closes']), default=None)
        widen[NAMES[j]] = {'base_half_width_scaled': float(base[j]),
                           'entries': entries, 'w_max_scaled_eta_pos': w_any,
                           'w_max_native_eta_pos': (w_any * float(RG[j])) if w_any else None}
        log(f'  widen {NAMES[j]:6s}: base {base[j]:.2e} -> max closing half-width '
            f'{w_any if w_any is None else format(w_any, ".3e")} scaled '
            f'({(w_any * RG[j]) if w_any else float("nan"):.3e} native)', fh)
    results['widening_scan'] = widen

    # cell-count bounds for the task boxes
    eta_star_info = eta_star_async.get()
    results['point_certificate_at_center'] = eta_star_info
    eta_star = eta_star_info['eta_star2']
    log(f'  point certificate at the center: eta*_2 = {eta_star:.4e} (beta {eta_star_info["beta"]:.3f}, '
        f'{eta_star_info["time"]:.0f}s)', fh)
    floors = {'eta_pos': 0.0, 'eta_ge_star_over_100': eta_star / 100.0}
    counts = {}
    for fname, floor in floors.items():
        w = np.zeros(N_PAR)
        for j in range(N_PAR):
            ws = [e['half_width_scaled'] for e in widen[NAMES[j]]['entries']
                  if e['closes'] and e['eta_best'] is not None and e['eta_best'] >= floor
                  and e['eta_best'] > 0.0]
            w[j] = max(ws) if ws else np.nan
        per_box = {}
        for f in FRACS_TASK:
            rho0 = np.array(boxes[repr(f)]['rho_scaled'])
            if np.any(np.isnan(w)):
                per_box[repr(f)] = {'cells_lower_bound_log10': None, 'per_axis': None}
                continue
            per_axis = np.ceil(rho0 / w)
            per_box[repr(f)] = {'per_axis': [int(v) for v in per_axis],
                                'cells_lower_bound_log10': float(np.sum(np.log10(per_axis)))}
        counts[fname] = {'floor': floor, 'w_scaled': flist(w), 'per_box': per_box}
        log(f'  cell-count LOWER bound ({fname}, floor {floor:.2e}): '
            + '; '.join(f'{100*float(k):g}% -> 10^{v["cells_lower_bound_log10"]:.1f}'
                        if v['cells_lower_bound_log10'] is not None else f'{100*float(k):g}% -> n/a'
                        for k, v in per_box.items()), fh)
    results['cell_count_lower_bounds'] = counts

    # joint cell: all coordinates at their alone-maximal widths, shrunk by a
    # common factor until the certificate closes
    w_joint = np.array(counts['eta_pos']['w_scaled'])
    joint = {'lambdas': []}
    joint_best = None
    if not np.any(np.isnan(w_joint)):
        jt = [(f'joint:{lam!r}', (lam * w_joint).tolist(), s, False)
              for lam in JOINT_LAMBDAS for s in WIDEN_S]
        jev = list(pool.imap(region_eval, jt, chunksize=1))
        for lam in JOINT_LAMBDAS:
            rows = [e for e in jev if e['tag'] == f'joint:{lam!r}']
            closing = [r for r in rows if r['ok'] and r['closes']]
            eta_best = max((r['eta_best'] for r in closing), default=None)
            entry = {'lambda': lam, 'closes': bool(closing), 'eta_best': eta_best,
                     'min_beta_cell': min((r['beta_cell'] for r in rows if r['ok']), default=None),
                     'fail_margin': next((r['margin_name'] for r in rows if not r['ok']), None)}
            joint['lambdas'].append(entry)
            if closing and joint_best is None:
                joint_best = lam
        joint['lambda_first_closing'] = joint_best
        if joint_best is not None:
            per_box = {}
            for f in FRACS_TASK:
                rho0 = np.array(boxes[repr(f)]['rho_scaled'])
                per_axis = np.ceil(rho0 / (joint_best * w_joint))
                per_box[repr(f)] = {'per_axis': [int(v) for v in per_axis],
                                    'cells_estimate_log10': float(np.sum(np.log10(per_axis)))}
            joint['per_box'] = per_box
            log(f'  joint cell closes first at lambda={joint_best:g}; cell-count estimates: '
                + '; '.join(f'{100*float(k):g}% -> 10^{v["cells_estimate_log10"]:.1f}' for k, v in per_box.items()), fh)
        else:
            log('  joint cell: no lambda in the scan closes', fh)
    results['joint_cell'] = joint

    # ---- part 1b: certified torus sweep of the branch margins over the boxes
    torus = {}
    for f in FRACS_TASK:
        rho = np.array(boxes[repr(f)]['rho_scaled'])
        res = torus_sweep(pool, xc, rho, TORUS_CELL_DEG, TORUS_MAX_DEPTH)
        torus[repr(f)] = res
        log(f'  torus sweep {100*f:g}%: certified min tir={res["min"]["tir"]} fwd={res["min"]["fwd"]} '
            f'graze={res["min"]["graze"]}  leaves={res["leaves"]} unresolved={res["unresolved"]} '
            f'violations={res["violations"]}  class TIR certified={res["certified_class_tir"]} '
            f'[{res["time"]:.0f}s]', fh)
        boxes[repr(f)]['in_class'] = bool(res['certified_class_tir']
                                          and boxes[repr(f)]['interval_checks']['pair_ok']
                                          and boxes[repr(f)]['interval_checks']['n_ok']
                                          and boxes[repr(f)]['interval_checks']['ax_ok'])
    results['torus_margins'] = torus

    # ---- part 3: readout measurement on the 0.5 percent box
    rho0 = np.array(boxes[repr(FRACS_TASK[0])]['rho_scaled'])
    if ladder is not None and ladder.get('r_lp_native'):
        r0_native = np.array(ladder['r_lp_native'])
        r0_source = 'LP Newton ball of the best closing sensitivity cell'
    elif best_cell is not None:
        r0_native = best_cell['s'] * np.array(best_cell['rho_scaled']) * RG
        r0_source = 'cell-shaped Newton ball of the best closing sensitivity cell'
    else:
        r0_native = 1e-3 * u * RG
        r0_source = 'fallback: 1e-3 * sensitivity shape (no cell closed)'
    eta_region = best_cell['eta_best'] if best_cell is not None else 1e-5
    etas = sorted(set([eta_region, 1e-5, 1e-6, 1e-4]))
    rng = np.random.default_rng(READOUT_SEED)
    truths = xc[None, :] + (2.0 * rng.random((N_READOUT, N_PAR)) - 1.0) * (rho0 * RG)[None, :]
    rtasks = [(i, truths[i].tolist(), etas, r0_native.tolist(), READOUT_SEED)
              for i in range(N_READOUT)]
    t0 = time.time()
    rres = list(pool.imap(readout_task, rtasks, chunksize=2))
    log(f'  readout measurement: {N_READOUT} truths x {len(etas)} eta levels in {time.time()-t0:.0f}s', fh)
    summary = {'r0_native': flist(r0_native), 'r0_source': r0_source,
               'etas': etas, 'eta_region': eta_region, 'n_truths': N_READOUT,
               'box_frac': FRACS_TASK[0], 'levels': {}}
    for eta in [0.0] + etas:
        key = repr(float(eta))
        W = np.array([r['levels'][key]['worst_abs'] for r in rres])
        Rt = np.array([r['levels'][key]['worst_ratio'] for r in rres])
        nf = sum(r['levels'][key]['n_fail'] for r in rres)
        nb = sum(r['levels'][key]['n_lattice_bad'] for r in rres)
        npat = sum(r['levels'][key]['n_patterns'] for r in rres)
        summary['levels'][key] = {
            'n_runs': npat, 'n_extract_fail': nf, 'n_lattice_bad': nb,
            'max_abs_err_native': flist(W.max(0)),
            'median_abs_err_native': flist(np.median(W, 0)),
            'max_ratio_to_r0': flist(Rt.max(0)),
            'median_ratio_to_r0': flist(np.median(Rt, 0)),
            'max_ratio_overall': float(Rt.max()),
            'max_ratio_spectral9': float(Rt[:, :9].max()),
            'frac_truths_inside_r0_all18': float(np.mean(Rt.max(1) <= 1.0)),
            'frac_truths_inside_r0_spectral9': float(np.mean(Rt[:, :9].max(1) <= 1.0)),
        }
        s = summary['levels'][key]
        log(f'  readout eta={eta:.1e}: runs={npat} extract-fail={nf} lattice-bad={nb}  '
            f'max ratio to r0: all18 {s["max_ratio_overall"]:.3g}, spectral9 {s["max_ratio_spectral9"]:.3g}; '
            f'inside r0: all18 {100*s["frac_truths_inside_r0_all18"]:.0f}%, spectral9 '
            f'{100*s["frac_truths_inside_r0_spectral9"]:.0f}%', fh)
        log('      max |err| by coord: ' + ', '.join(f'{n}={v:.3g}' for n, v in zip(NAMES, W.max(0))), fh)
    results['readout_measurement'] = summary
    with open(os.path.join(OUT_DIR, 'readout_per_truth.json'), 'w', encoding='utf-8') as f:
        json.dump(rres, f)

    pool.close()
    pool.join()

    # ---- verdict numbers
    task_box = uni[repr(FRACS_TASK[0])]
    verdict = {
        'point_eta_star2_center': eta_star,
        'task_box_0p5pct_evaluates': task_box['evaluates'],
        'task_box_0p5pct_closes': task_box['closes'],
        'task_box_0p5pct_eta': task_box['eta_best'],
        'largest_uniform_frac_closing': max((float(k) for k, v in uni.items() if v['closes']), default=None),
        'largest_uniform_frac_evaluating': max((float(k) for k, v in uni.items() if v['evaluates']), default=None),
        'best_cell_eta': best_cell['eta_best'] if best_cell else None,
        'best_cell_tag': best_cell['tag'] if best_cell else None,
        'best_cell_over_point_eta_star': (best_cell['eta_best'] / eta_star) if best_cell else None,
        'within_two_orders_at_task_box': bool(task_box['closes'] and task_box['eta_best'] >= eta_star / 100.0),
        'within_two_orders_at_best_cell': bool(best_cell is not None and best_cell['eta_best'] >= eta_star / 100.0),
    }
    results['verdict'] = verdict
    log('VERDICT: ' + json.dumps(verdict), fh)

    # ---- hashes, environment
    files = ['experiments/pass_screen_pilot.py',
             'risley_lattice/certify_det2.py', 'risley_lattice/ivx.py',
             'risley_lattice/ivx2.py', 'risley_lattice/fmodel.py',
             'risley_lattice/model.py', 'risley_lattice/spectral.py',
             'risley_lattice/angles.py', 'risley_lattice/lattice.py',
             'reverse_problem_v2/core.py']
    results['hashes'] = {f: sha256_file(os.path.join(ROOT, f)) for f in files}
    results['environment'] = {'python': sys.version, 'numpy': np.__version__,
                              'scipy': scipy.__version__,
                              'platform': platform.platform(),
                              'machine': platform.machine()}
    results['grids'] = {'FRACS_TASK': FRACS_TASK, 'FRACS_UNIFORM': FRACS_UNIFORM,
                        'SIGMAS': SIGMAS, 'S_SCAN': S_SCAN,
                        'WIDEN_BASE_SIGMA': WIDEN_BASE_SIGMA,
                        'WIDEN_MULT': WIDEN_MULT, 'WIDEN_S': WIDEN_S,
                        'JOINT_LAMBDAS': JOINT_LAMBDAS, 'ETA_LADDER': ETA_LADDER,
                        'TORUS_CELL_DEG': TORUS_CELL_DEG,
                        'TORUS_MAX_DEPTH': TORUS_MAX_DEPTH,
                        'N_READOUT': N_READOUT, 'READOUT_SEED': READOUT_SEED,
                        'N_RANDOM_SIGNS': N_RANDOM_SIGNS}
    results['total_time_s'] = time.time() - T0
    with open(os.path.join(OUT_DIR, 'pass_screen_pilot.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=1)
    log(f'total {time.time()-T0:.0f}s; results -> {OUT_DIR}', fh)
    fh.close()


if __name__ == '__main__':
    main()
