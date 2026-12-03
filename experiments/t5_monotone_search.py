"""T5 global search with exact monotone ranges: executed search and its
measured obstruction (2026-09-17).

Target T5 (paper/FINISH_LINE.md), criterion unchanged: globally account for
every full18 system compatible with the finite scan.  This script runs the
first executed global branch-and-bound over the full 18-parameter prior on
synthetic battery scans (no archive input, no recovery campaign) and records
the quantities that decide whether box methods can finish T5:

  validate  point parity of risley_lattice.monotone with core, and Monte
            Carlo containment of the exact direction ranges and interval
            position coefficients over random boxes.
  search    branch-and-bound over the full prior (and a TIR-free sub-prior,
            and two oracle variants with speeds / speeds+phases fixed) using
            per-sample exact ranges + an affine LP; bounded box budget.
  radius    smallest single-coordinate offset (in box widths) at which the
            per-sample test excludes a box, per coordinate and box width.
  mvlp      exclusion power of the joint mean-value LP built on the
            certified interval Jacobian (fmodel.forward_iv): refusals and
            exclusions versus box width and offset.

Run from the repo root:  python experiments/t5_monotone_search.py [mode ...]
Results: experiments/results/t5_monotone_2026_09_17/<mode>.json
Pinned BLAS threads (see header) for reproducibility.
"""
import os
import sys
import json
import time

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                      # noqa: E402
from scipy.optimize import linprog      # noqa: E402

from risley_lattice.model import (battery_cases, vec2pat, LO, HI, RG,   # noqa: E402
                                  NAMES)
from risley_lattice import monotone as mono                             # noqa: E402
from risley_lattice.fmodel import forward_iv, forward_point             # noqa: E402
from risley_lattice.ivx import MarginError                              # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 't5_monotone_2026_09_17')
K = np.arange(200)
NK = 200
AFF = [12, 13, 16, 17]
NONLIN = [j for j in range(18) if j not in AFF]
DEG = mono.DEG
OMEGA_K = mono.OMEGA_K
ETA = 1e-5


# ------------------------------------------------------------ relaxation
def relax_rows(co, y, eta, lo_a, hi_a, axis):
    """Linear relaxation rows over the affine box for one axis."""
    ip = 2 if axis == 'x' else 3
    C = [co['Cd'], co['Cg'], co['Cp']]
    cols = [0, 1, ip]
    m = len(y)
    A_lo = np.zeros((m, 4)); b_lo = co['C0'].lo.copy()
    A_hi = np.zeros((m, 4)); b_hi = co['C0'].hi.copy()
    for c, col in zip(C, cols):
        vlo, vhi = lo_a[col], hi_a[col]
        if vlo >= 0:
            A_lo[:, col] = c.lo; A_hi[:, col] = c.hi
        elif vhi <= 0:
            A_lo[:, col] = c.hi; A_hi[:, col] = c.lo
        else:
            vmax = max(abs(vlo), abs(vhi))
            mid = 0.5 * (c.lo + c.hi); half = 0.5 * (c.hi - c.lo)
            A_lo[:, col] = mid; b_lo = b_lo - half * vmax
            A_hi[:, col] = mid; b_hi = b_hi + half * vmax
    A_ub = np.vstack([A_lo, -A_hi])
    b_ub = np.concatenate([y + eta - b_lo, -(y - eta - b_hi)])
    vb = np.stack([lo_a, hi_a])
    pred_min = b_lo + np.where(A_lo >= 0, A_lo * vb[0], A_lo * vb[1]).sum(1)
    pred_max = b_hi + np.where(A_hi >= 0, A_hi * vb[1], A_hi * vb[0]).sum(1)
    return A_ub, b_ub, pred_min, pred_max


def test_box(lo, hi, ydat, eta):
    """Per-sample exact-range pre-test, then affine LP.  Returns
    ('excluded'|'undecided', info)."""
    R = mono.box_ranges((lo, hi), K)
    lo_a, hi_a = lo[AFF], hi[AFF]
    rows = []
    slack = np.full((2, NK), np.inf)
    clipany = np.zeros((2, NK), bool)
    for ai, axis in enumerate(('x', 'y')):
        cl, ch, co = R[axis]
        A_ub, b_ub, pmin, pmax = relax_rows(co, ydat[:, ai], eta, lo_a, hi_a, axis)
        clipany[ai] = cl['clip'] | ch['clip']
        slack[ai] = np.minimum(pmax - (ydat[:, ai] - eta), (ydat[:, ai] + eta) - pmin)
        if (slack[ai] < 0).any():
            return 'excluded', {'by': 'pretest'}
        ok = (np.isfinite(b_ub) & np.isfinite(A_ub).all(1)
              & (np.abs(A_ub).max(1) < 1e8) & (np.abs(b_ub) < 1e8))
        rows.append((A_ub[ok], b_ub[ok]))
    A = np.vstack([r[0] for r in rows]); b = np.concatenate([r[1] for r in rows])
    if len(b):
        res = linprog(np.zeros(4), A_ub=A, b_ub=b, bounds=list(zip(lo_a, hi_a)),
                      method='highs')
        if res.status == 2:
            return 'excluded', {'by': 'lp'}
    return 'undecided', {'slack': slack, 'clip': clipany}


def choose_split(lo, hi, tol_scaled):
    """Largest (width x midpoint sensitivity on unwrapped samples)."""
    scaled_w = (hi - lo) / RG
    cands = [j for j in NONLIN if scaled_w[j] > tol_scaled]
    if not cands:
        return None
    w = hi - lo
    spread = np.zeros(NK)
    for i in range(3):
        spread = np.maximum(spread, (w[6 + i] * DEG) + OMEGA_K * K * w[i])
    kmax = max(int(np.sum(spread < np.pi / 2)), 3)
    ks = K[:kmax]
    mid = 0.5 * (lo + hi)
    x0, y0 = mono.point_pattern(mid, ks)
    score = np.zeros(18)
    for j in cands:
        h = 1e-6 * max(w[j], 1e-9)
        p = mid.copy(); p[j] += h
        x1, y1 = mono.point_pattern(p, ks)
        score[j] = max(np.abs(x1 - x0).max(), np.abs(y1 - y0).max()) / h * w[j]
    return int(np.argmax(score))


def bb(truth, lo0, hi0, eta=ETA, tol_scaled=1e-2, max_boxes=5000):
    ydat = vec2pat(truth)
    stack = [(lo0.copy(), hi0.copy(), 0)]
    n_proc = n_excl = 0; survivors = []; t0 = time.time()
    by = {'pretest': 0, 'lp': 0}; maxdepth = 0; n_truth = 0
    while stack:
        lo, hi, d = stack.pop()
        n_proc += 1; maxdepth = max(maxdepth, d)
        if np.all((truth >= lo - 1e-12) & (truth <= hi + 1e-12)):
            n_truth += 1
        st, info = test_box(lo, hi, ydat, eta)
        if st == 'excluded':
            n_excl += 1; by[info['by']] += 1
            continue
        j = choose_split(lo, hi, tol_scaled)
        if j is None:
            survivors.append((lo, hi)); continue
        m = 0.5 * (lo[j] + hi[j])
        lo2 = lo.copy(); lo2[j] = m; hi1 = hi.copy(); hi1[j] = m
        stack.append((lo, hi1, d + 1)); stack.append((lo2, hi, d + 1))
        if n_proc >= max_boxes:
            break
    W = np.array([(h - l) / RG for l, h, _ in stack]) if stack else np.zeros((0, 18))
    return {'processed': n_proc, 'excluded': n_excl, 'by': by,
            'survivors': len(survivors), 'pending': len(stack),
            'max_depth': maxdepth, 'truth_boxes_seen': n_truth,
            'pending_median_scaled_width': (np.median(W, 0).round(4).tolist() if len(W) else None),
            'time_s': round(time.time() - t0, 1)}


# ----------------------------------------------------------------- modes
def mode_validate():
    rng = np.random.default_rng(11)
    cases = battery_cases()
    worst = 0.0
    for c in cases:
        pat = vec2pat(c); x, y = mono.point_pattern(c, K)
        worst = max(worst, np.abs(x - pat[:, 0]).max(), np.abs(y - pat[:, 1]).max())
    out = {'point_parity_max_abs': worst, 'boxes': []}

    def tilts(p, axis):
        s = []
        for i in range(3):
            g = p[6 + i] * DEG + OMEGA_K * K * p[i]
            trig = np.cos(g) if axis == 'x' else np.sin(g)
            s.append(np.sin(p[3 + i] * DEG) * trig)
        return s
    tot = dv = pv = 0
    for frac in [1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0]:
        nt = 0; d_v = p_v = 0
        for trial in range(10):
            c = cases[rng.integers(30)]
            rad = frac * RG / 2
            lo = np.maximum(LO, c - rad); hi = np.minimum(HI, c + rad)
            R = mono.box_ranges((lo, hi), K)
            P = lo + (hi - lo) * rng.random((300, 18))
            for axis in ('x', 'y'):
                cl, ch, co = R[axis]
                ib, ip = (14, 16) if axis == 'x' else (15, 17)
                tlo = np.minimum(cl['t6'], ch['t6']); thi = np.maximum(cl['t6'], ch['t6'])
                for p in P:
                    cc = mono.chain(p[ib] * DEG, tilts(p, axis), list(p[9:12]))
                    ok = ~cc['clip']
                    if not ok.any():
                        continue
                    nt += 1
                    if (np.maximum(tlo - cc['t6'], cc['t6'] - thi)[ok] > 1e-12).any():
                        d_v += 1
                    x, y = mono.point_pattern(p, K)
                    val = x if axis == 'x' else y
                    iv = co['Cp'] * p[ip] + co['Cg'] * p[13] + co['Cd'] * p[12] + co['C0']
                    if (np.maximum(iv.lo - val, val - iv.hi)[ok] > 1e-9).any():
                        p_v += 1
        out['boxes'].append({'fraction': frac, 'tests': nt, 'direction_violations': d_v,
                             'position_violations': p_v})
        tot += nt; dv += d_v; pv += p_v
    out['total_tests'] = tot; out['direction_violations'] = dv; out['position_violations'] = pv
    return out


def mode_search(max_boxes=5000):
    c = battery_cases()[0]
    runs = {}
    lo = LO.copy(); hi = HI.copy()
    runs['full_prior'] = bb(c, lo, hi, max_boxes=max_boxes)
    lo2 = LO.copy(); hi2 = HI.copy(); lo2[3:6] = -11; hi2[3:6] = 11; lo2[14:16] = -17; hi2[14:16] = 17
    runs['tir_free_subprior'] = bb(c, lo2, hi2, max_boxes=max_boxes)
    lo3 = LO.copy(); hi3 = HI.copy(); lo3[:3] = c[:3]; hi3[:3] = c[:3]
    runs['oracle_speeds_fixed'] = bb(c, lo3, hi3, max_boxes=max_boxes)
    lo4 = lo3.copy(); hi4 = hi3.copy(); lo4[6:9] = c[6:9]; hi4[6:9] = c[6:9]
    runs['oracle_speeds_phases_fixed'] = bb(c, lo4, hi4, max_boxes=max_boxes)
    return {'case': 0, 'eta': ETA, 'tol_scaled': 1e-2, 'max_boxes': max_boxes, 'runs': runs}


def mode_radius():
    c = battery_cases()[0]; ydat = vec2pat(c)
    offs = [1, 2, 4, 8, 16, 32]
    out = {'case': 0, 'eta': ETA, 'offsets_tested': offs, 'tables': {}}
    for mode in ['all_free', 'speeds_fixed']:
        tab = {}
        for w in [0.03, 0.01, 0.003]:
            row = {}
            for j in NONLIN:
                found = None
                for d in offs:
                    radii = 0.5 * w * RG
                    if mode == 'speeds_fixed':
                        radii[:3] = 0
                    if radii[j] == 0:
                        found = 'fixed'; break
                    center = c.copy()
                    center[j] += d * 2 * radii[j] * (1 if c[j] < 0.5 * (LO[j] + HI[j]) else -1)
                    lo = np.clip(center - radii, LO, HI); hi = np.clip(center + radii, LO, HI)
                    st, _ = test_box(lo, hi, ydat, ETA)
                    if st == 'excluded':
                        found = d; break
                row[NAMES[j]] = found if found is not None else '>32'
            tab[str(w)] = row
        out['tables'][mode] = tab
    return out


def mv_lp(center, radii, ydat, eta):
    try:
        Fm, Fr, Jm, Jr, margins = forward_iv(center, radii)
    except MarginError as e:
        return 'refused', {'margin': e.name}
    fm, fr, _ = forward_point(center)
    y = ydat.reshape(-1)
    slack = eta + fr + Jr @ radii
    res = linprog(np.zeros(18), A_ub=np.vstack([Jm, -Jm]),
                  b_ub=np.concatenate([y + slack - fm, -(y - slack - fm)]),
                  bounds=list(zip(-radii, radii)), method='highs')
    return ('excluded' if res.status == 2 else 'undecided'), {'slack_median': float(np.median(slack))}


def mode_mvlp():
    c = battery_cases()[0]; ydat = vec2pat(c)
    rng = np.random.default_rng(5)
    out = {'case': 0, 'eta': ETA, 'pattern_scale': float(np.abs(ydat).max()), 'tables': {}}
    for mode in ['all_free', 'speeds_fixed', 'speeds_phases_fixed']:
        rows = []
        for w in [0.5, 0.25, 0.125, 0.0625, 0.03, 0.01]:
            for off in [0, 1, 2, 4]:
                cnt = {'excluded': 0, 'undecided': 0, 'refused': 0}; sl = []
                for t in range(6):
                    radii = 0.5 * w * RG
                    if mode != 'all_free':
                        radii[:3] = 0
                    if mode == 'speeds_phases_fixed':
                        radii[6:9] = 0
                    d = rng.standard_normal(18); d /= np.linalg.norm(d); d[radii == 0] = 0
                    center = c + off * 2 * radii * d + (rng.random(18) - 0.5) * 0.4 * radii * (radii > 0)
                    center = np.clip(center, LO + radii, HI - radii)
                    st, info = mv_lp(center, radii, ydat, ETA)
                    cnt[st] += 1
                    if st != 'refused':
                        sl.append(info['slack_median'])
                rows.append({'width': w, 'offset_boxes': off, **cnt,
                             'slack_median': (float(np.median(sl)) if sl else None)})
        out['tables'][mode] = rows
        # single-coordinate radius at widths where the model is not refused
        rad = {}
        for w in [0.03, 0.01]:
            row = {}
            for j in NONLIN:
                found = None
                for d in [1, 2, 4, 8, 16, 32]:
                    radii = 0.5 * w * RG
                    if mode != 'all_free':
                        radii[:3] = 0
                    if mode == 'speeds_phases_fixed':
                        radii[6:9] = 0
                    if radii[j] == 0:
                        found = 'fixed'; break
                    center = c.copy()
                    center[j] += d * 2 * radii[j] * (1 if c[j] < 0.5 * (LO[j] + HI[j]) else -1)
                    center = np.clip(center, LO + radii, HI - radii)
                    st, _ = mv_lp(center, radii, ydat, ETA)
                    if st == 'refused':
                        found = 'refused'; break
                    if st == 'excluded':
                        found = d; break
                row[NAMES[j]] = found if found is not None else '>32'
            rad[str(w)] = row
        out['tables'][mode + '_single_coordinate_radius'] = rad
    return out


if __name__ == '__main__':
    modes = sys.argv[1:] or ['validate', 'search', 'radius', 'mvlp']
    os.makedirs(OUT, exist_ok=True)
    for m in modes:
        t0 = time.time()
        fn = {'validate': mode_validate, 'search': mode_search,
              'radius': mode_radius, 'mvlp': mode_mvlp}[m]
        res = fn()
        res['_mode'] = m; res['_time_s'] = round(time.time() - t0, 1)
        with open(os.path.join(OUT, m + '.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1, default=float)
        print(m, 'done in %.0fs' % (time.time() - t0), flush=True)
        if m == 'validate':
            print('  parity %.2e  tests %d  dir_viol %d  pos_viol %d' % (
                res['point_parity_max_abs'], res['total_tests'],
                res['direction_violations'], res['position_violations']))
        elif m == 'search':
            for k, r in res['runs'].items():
                print('  %-28s processed %d excluded %d %s survivors %d pending %d depth %d' % (
                    k, r['processed'], r['excluded'], r['by'], r['survivors'], r['pending'], r['max_depth']))
        elif m == 'radius':
            for k, tab in res['tables'].items():
                print('  ', k)
                for w, row in tab.items():
                    print('    w=%s ' % w, ' '.join('%s:%s' % (n, v) for n, v in row.items()))
        elif m == 'mvlp':
            for k, tab in res['tables'].items():
                print('  ', k)
                if isinstance(tab, list):
                    for r in tab:
                        print('    w=%-6g off=%d  excl %d undec %d refused %d slack %s' % (
                            r['width'], r['offset_boxes'], r['excluded'], r['undecided'], r['refused'], r['slack_median']))
                else:
                    for w, row in tab.items():
                        print('    w=%s ' % w, ' '.join('%s:%s' % (n, v) for n, v in row.items()))
