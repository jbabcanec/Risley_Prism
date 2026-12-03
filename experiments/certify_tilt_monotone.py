"""Per-instance certificate of Assumption T (the workpiece position is
increasing in every tilt sine at every rotor state) for a given parameter
vector, 2026-09-18.  Layer 1 of paper/IDENTIFIABILITY_THEORY_2026_09_18.md
needs it only at the true system, so it is checked there: the torus of
rotor phases is covered by phase cells, and on every cell the exact-range
Jacobian (risley_lattice/chainjac.py, valid enclosure) of the position
with respect to each tilt sine is bounded below.  A positive lower bound on
every cell certifies the assumption for that instance; a cell whose bound
is not positive is refined up to a depth limit and otherwise reported.
No search over parameters; the parameter vector is fixed.
"""
import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                            # noqa: E402
from risley_lattice.model import battery_cases                # noqa: E402
from risley_lattice import monotone as mono, chainjac         # noqa: E402
from risley_lattice.monotone import Iv                        # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')


def tilt_gain_bounds(theta, axis, s_lo, s_hi):
    """Lower/upper bounds of d(position)/d s_i, i = 1..3, over the tilt
    boxes [s_lo, s_hi] (arrays over cells), at the fixed shape theta."""
    lo = theta.copy(); hi = theta.copy()
    sr = [(s_lo[:, i], s_hi[:, i]) for i in range(3)]
    C = chainjac.coeff_jac((lo, hi), axis, np.zeros(len(s_lo), int), sr=sr)
    ip = 16 if axis == 'x' else 17
    dW = Iv(np.full(len(s_lo), theta[12]), np.full(len(s_lo), theta[12]))
    gap = Iv(np.full(len(s_lo), theta[13]), np.full(len(s_lo), theta[13]))
    pv = Iv(np.full(len(s_lo), theta[ip]), np.full(len(s_lo), theta[ip]))
    out = []
    for i in range(3):
        prim = 's%d' % (i + 1); G = None
        for key, wgt in (('Cd', dW), ('Cg', gap), ('Cp', pv), ('C0', None)):
            D = C[key][1].get(prim)
            if D is None:
                continue
            term = D * wgt if wgt is not None else D
            G = term if G is None else G + term
        out.append((G.lo, G.hi))
    return out, C['clip']


def certify(theta, cells=48, max_depth=3):
    """Cover the phase torus by cells^3 boxes; certify positivity of every
    tilt gain on both axes, refining failing cells."""
    A = np.sin(theta[3:6] * mono.DEG)
    edges = np.linspace(0, 2 * np.pi, cells + 1)
    report = {'cells': cells, 'axes': {}}
    for axis in ('x', 'y'):
        trig_lo, trig_hi = (mono.cos_range, mono.sin_range)[axis == 'y'], None
        rng_fn = mono.cos_range if axis == 'x' else mono.sin_range
        # initial cells
        g = np.array(np.meshgrid(np.arange(cells), np.arange(cells), np.arange(cells), indexing='ij')).reshape(3, -1).T
        boxes = [(edges[g[:, i]], edges[g[:, i] + 1]) for i in range(3)]
        pending = [np.stack([b[0] for b in boxes], 1), np.stack([b[1] for b in boxes], 1)]
        depth = 0; min_bound = np.inf; n_checked = 0; unresolved = 0; clipped = 0
        while pending[0].shape[0] and depth <= max_depth:
            glo, ghi = pending
            s_lo = np.zeros_like(glo); s_hi = np.zeros_like(ghi)
            for i in range(3):
                clo, chi = rng_fn(glo[:, i], ghi[:, i])
                lo_i, hi_i = mono.mul_range(np.full(len(clo), A[i]), np.full(len(clo), A[i]), clo, chi)
                s_lo[:, i], s_hi[:, i] = lo_i, hi_i
            bounds, clip = tilt_gain_bounds(theta, axis, s_lo, s_hi)
            n_checked += len(glo)
            lo_all = np.min(np.stack([b[0] for b in bounds]), 0)
            ok = (lo_all > 0) & ~clip
            min_bound = min(min_bound, float(lo_all[ok].min()) if ok.any() else np.inf)
            bad = ~ok
            clipped += int((clip & bad).sum())
            if not bad.any():
                pending = [np.zeros((0, 3)), np.zeros((0, 3))]; break
            # refine failing cells (bisect every phase)
            blo, bhi = glo[bad], ghi[bad]
            mids = 0.5 * (blo + bhi)
            new_lo = []; new_hi = []
            for corner in np.array(np.meshgrid([0, 1], [0, 1], [0, 1], indexing='ij')).reshape(3, -1).T:
                l = np.where(corner == 1, mids, blo); h = np.where(corner == 1, bhi, mids)
                new_lo.append(l); new_hi.append(h)
            pending = [np.concatenate(new_lo), np.concatenate(new_hi)]
            depth += 1
        unresolved = int(pending[0].shape[0])
        report['axes'][axis] = {'cells_checked': n_checked, 'depth_used': depth, 'unresolved_cells': unresolved,
                                'min_certified_lower_bound': (min_bound if np.isfinite(min_bound) else None),
                                'certified': unresolved == 0}
    report['certified'] = all(report['axes'][a]['certified'] for a in ('x', 'y'))
    return report


if __name__ == '__main__':
    cases = [int(a) for a in sys.argv[1:]] or list(range(30))
    os.makedirs(OUT, exist_ok=True)
    results = {}
    t0 = time.time()
    for ci in cases:
        c = battery_cases()[ci]
        r = certify(c)
        results['case%d' % ci] = r
        print('case %2d: certified=%s  x: min bound %s unresolved %d  y: min bound %s unresolved %d  (%.0fs)' % (
            ci, r['certified'], r['axes']['x']['min_certified_lower_bound'], r['axes']['x']['unresolved_cells'],
            r['axes']['y']['min_certified_lower_bound'], r['axes']['y']['unresolved_cells'], time.time() - t0), flush=True)
    json.dump(results, open(os.path.join(OUT, 'tilt_monotone_certificates.json'), 'w'), indent=1, default=float)
