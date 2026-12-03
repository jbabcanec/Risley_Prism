"""Global stage of the proof search (TARGET.md): where can the speeds of a 50 um fit be?

Model used here. For every setting of the class whose three tones are at most AMAX in size,
    spot(t) = c + sum_j A_j exp(i 2 pi f_j (t - tc)) + T(t),     |T(t)| <= RHO,
with c the flat spot and A_j the first-order tones. A 50 um fit therefore satisfies, in each
coordinate of each sample,
    |y_k - c - sum_j A_j exp(i 2 pi f_j t'_k)| <= RHO + EPS.
In this file RHO is the MEASURED value (largest rest over 300 random settings, rounded up), not
yet a proved bound: the stage is run first to see whether it localises the speeds at all.

Speeds are searched in cells f_j in [fc_j - w_j, fc_j + w_j], f1 <= f2 <= f3 (the tone model does
not know which element is which). In a cell, with delta = f_j - fc_j,
    A_j exp(i 2 pi f_j t') = exp(i 2 pi fc_j t') sum_{m < M} B_jm t'^m + R_j,
    B_jm = A_j (i 2 pi delta)^m / m!,  |B_jm| <= AMAX (2 pi w_j)^m / m!,
    |R_j| <= AMAX (2 pi w_j |t'|)^M / M!,
so the cell is empty of fits when the linear program in (c, B) with those bounds is infeasible.

    python -B global_stage.py
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from itertools import product
import json
from math import factorial
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import checkpoint_region as cr                          # noqa: E402

EPS = 0.050
AMAX = 2.5
RHO = 0.35                     # measured, not proved (see the docstring)
FMAX = 3.5
T = cr.blind_fit.TIMES - cr.TC
Y = cr.DATA[:, 0] + 1j * cr.DATA[:, 1]
SIDES = 8                      # |z| <= a enforced by the 8 half planes Re(z e^{-i k pi/4}) <= a


def _carrier(f):
    """exp(i 2 pi f t') at the sample times: midpoint (complex doubles) and an upper bound on the
    distance to the exact value (interval cosine and sine of rigor.py)."""
    import taylor                                       # noqa: F401  (outward rounding)
    from rigor import Iv, cis, PIO2
    theta = (PIO2 * 4.0) * Iv(float(f)) * (Iv(cr.blind_fit.TIMES) - float(cr.TC))
    c, s = cis(theta)
    rad = np.maximum(c.hi - c.lo, s.hi - s.lo)
    return c.mid() + 1j * s.mid(), rad


def cell_lp(fc, w, order, amax=AMAX, rho=RHO, want_ranges=False, rigorous=False):
    """Feasibility of the tone model in the speed cell. Returns (slack v*, ranges or None).
    v* > 0 means no fit in the cell (in this model). With rigorous=True the returned value is a
    lower bound on v* from the multipliers, in interval arithmetic: > 0 is then a proof."""
    n = len(T)
    noise = rho + EPS + sum(amax * (2 * np.pi * wj * np.abs(T)) ** order / factorial(order) for wj in w)
    noise = noise * (1 + 1e-12) + 1e-9          # rounding of the remainder terms, and of the columns (below)
    cols, bounds = [], []
    # c (2 real): a fit has |c - y_k| <= sum |A_j| + RHO + sqrt(2) EPS < 3 AMAX + 1 for every k
    reach = 3 * amax + 1.0
    cols.append(np.r_[np.ones(n), np.zeros(n)])
    cols.append(np.r_[np.zeros(n), np.ones(n)])
    bounds += [(Y[0].real - reach, Y[0].real + reach), (Y[0].imag - reach, Y[0].imag + reach)]
    caps = []
    tmax = float(np.max(np.abs(T)))
    tau = T / tmax                                              # in [-1, 1]: well scaled columns
    col_error = 0.0
    for j in range(3):
        carrier, rad = _carrier(fc[j])
        col_error = col_error + 2 * rad * amax * np.exp(2 * np.pi * w[j] * tmax)   # error of the columns times sum of caps
        for m in range(order):
            basis = carrier * tau ** m                          # B_jm t'^m = (B_jm tmax^m) tau^m
            cols.append(np.r_[basis.real, basis.imag])          # Re B
            cols.append(np.r_[-basis.imag, basis.real])         # Im B
            cap = amax * (2 * np.pi * w[j] * tmax) ** m / factorial(m)
            caps.append((len(cols) - 2, cap))
            bounds += [(-cap, cap), (-cap, cap)]
    a = np.column_stack(cols)
    nv = a.shape[1]
    rows, rhs = [], []
    y = np.r_[Y.real, Y.imag]
    noise = noise + col_error + 1e-12
    nz = np.r_[noise, noise]
    # |y - a x| <= nz + v
    rows.append(np.column_stack([a, -np.ones(2 * n)]))
    rhs.append(y + nz)
    rows.append(np.column_stack([-a, -np.ones(2 * n)]))
    rhs.append(nz - y)
    for idx, cap in caps:                                       # octagon caps on each complex B
        for k in range(SIDES):
            row = np.zeros(nv + 1)
            row[idx], row[idx + 1] = np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)
            rows.append(row[None, :])
            rhs.append(np.array([cap * (1 + 1e-12)]))         # the octagon contains the disk
    a_ub = np.vstack(rows)
    b_ub = np.concatenate(rhs)
    obj = np.zeros(nv + 1)
    obj[-1] = 1.0
    res = linprog(obj, A_ub=a_ub, b_ub=b_ub, bounds=bounds + [(0, None)], method="highs", options={"time_limit": 20.0})
    if not res.success:
        return None, None
    if rigorous:
        from rigor import Iv
        lam = np.maximum(-res.ineqlin.marginals, 0.0)
        g = (Iv(a_ub[:, :nv]) * Iv(lam[:, None])).sum(axis=0)
        lo_b = np.array([b[0] for b in bounds], dtype=float)
        hi_b = np.array([b[1] for b in bounds], dtype=float)
        # min over the box of g.x, enclosed: each term min(g_i l_i, g_i u_i) with g_i an interval
        t1, t2, t3, t4 = g.lo * lo_b, g.lo * hi_b, g.hi * lo_b, g.hi * hi_b
        term = Iv(np.minimum(np.minimum(t1, t2), np.minimum(t3, t4)))
        term = Iv(term.lo - np.abs(term.lo) * 4e-16 - 1e-300, term.lo)
        box_min = term.sum()
        lb = (Iv(lam) * Iv(b_ub)).sum()
        ndata = 4 * n
        total = Iv(lam[:ndata]).sum()
        if total.lo <= 0:
            return 0.0, None
        value = (box_min - lb) / total
        return float(value.lo), None
    if not want_ranges or res.fun > 1e-9:
        return res.fun, None
    ranges = []
    for idx in [0, 1] + [caps[j * order][0] + s for j in range(3) for s in (0, 1)]:
        lohi = []
        for sign in (1.0, -1.0):
            o = np.zeros(nv + 1)
            o[idx] = sign
            r2 = linprog(o, A_ub=np.vstack([a_ub, np.r_[np.zeros(nv), 1.0][None, :]]), b_ub=np.r_[b_ub, 0.0],
                         bounds=bounds + [(0, None)], method="highs", options={"time_limit": 20.0})
            lohi.append(sign * r2.fun if r2.success else np.nan)
        ranges.append(lohi)
    return res.fun, ranges


def main():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    start = time.perf_counter()
    width = 0.25
    order = 10
    edges = np.arange(-FMAX, FMAX + 1e-12, width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    cells = [c for c in product(range(len(centres)), repeat=3) if c[0] <= c[1] <= c[2]]
    print("level 0: %d cells of width %.3f, order %d" % (len(cells), width, order), flush=True)
    alive = []
    for k, c in enumerate(cells):
        fc = centres[list(c)]
        v, _ = cell_lp(fc, [width / 2] * 3, order)
        if v is None or v <= 1e-9:
            alive.append((fc, np.array([width / 2] * 3)))
        if k % 500 == 499:
            print("  %d / %d examined, %d alive (%.0f s)" % (k + 1, len(cells), len(alive), time.perf_counter() - start), flush=True)
    print("level 0 done: %d of %d cells alive (%.0f s)" % (len(alive), len(cells), time.perf_counter() - start), flush=True)
    summary = dict(level0=dict(cells=len(cells), alive=len(alive)))
    # refine the alive cells: halve every speed whose half width is above 0.01, order 6
    level = 1
    while True:
        new = []
        refine = False
        for fc, w in alive:
            if np.all(w <= 0.01):
                new.append((fc, w))
                continue
            refine = True
            splits = [[(fc[j] - w[j] / 2, w[j] / 2), (fc[j] + w[j] / 2, w[j] / 2)] if w[j] > 0.01 else [(fc[j], w[j])] for j in range(3)]
            for choice in product(*splits):
                f2 = np.array([p[0] for p in choice])
                w2 = np.array([p[1] for p in choice])
                if not (f2[0] - w2[0] <= f2[1] + w2[1] and f2[1] - w2[1] <= f2[2] + w2[2]):
                    continue
                v, _ = cell_lp(f2, w2, 6)
                if v is None or v <= 1e-9:
                    new.append((f2, w2))
        alive = new
        print("level %d: %d cells alive (%.0f s)" % (level, len(alive), time.perf_counter() - start), flush=True)
        summary["level%d" % level] = len(alive)
        level += 1
        if not refine or len(alive) > 20000:
            break
    # describe what is left: speeds of the alive cells, grouped
    fs = np.array([fc for fc, _ in alive]) if alive else np.zeros((0, 3))
    summary["alive_cells"] = len(alive)
    if len(fs):
        summary["speed_ranges"] = [[float(fs[:, j].min()), float(fs[:, j].max())] for j in range(3)]
    print(json.dumps(summary, indent=1), flush=True)
    (HERE / "global_stage_results.json").write_text(json.dumps(dict(summary=summary, cells=[[fc.tolist(), w.tolist()] for fc, w in alive]), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
