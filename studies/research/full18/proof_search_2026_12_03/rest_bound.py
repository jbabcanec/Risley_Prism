"""Proved bound on the rest beyond the three first-order tones (global stage, TARGET.md).

Statement. For every setting of the class of TARGET.md whose three tones
a_j = (n_j - 1) r_j L_j are at most AMAX (mm), and for every rotor angle,
    | spot - flat spot - sum_j a_j exp(i phi_j) | <= RHO_TARGET.
Here r_j is the wedge slope (tangent of the wedge angle), L_j the lever of element j
(L1 = d + 2g + 3/n2 + 3/n3, L2 = d + g + 3/n3, L3 = d), the flat spot is the spot with every wedge
flat, b + t (6 + 2g + d) + q sum_j 3 / sqrt(n_j^2 - |q|^2), and phi_j the angle of the wedge of
element j at that instant. The spot is the trace of blind_fit.forward_batch at one instant.

Proof method. The rotor angles and the static numbers are covered by boxes. On each box the rest is
enclosed by second-order Taylor models with outward-rounded interval coefficients (taylor.py);
a box is closed when the enclosure is within RHO_TARGET, or when its tones are all above AMAX for
some element (outside the band). Boxes are split until every box is closed. The union of the boxes
is the whole class, so the statement holds.

    python -B rest_bound.py [rho_target_mm] [amax_mm]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import taylor                                            # noqa: E402  (installs the outward rounding)
from taylor import TM, Iv, up                            # noqa: E402
import rigor                                             # noqa: E402

NAMES = ["r1", "r2", "r3", "phi1", "phi2", "phi3", "n1", "n2", "n3", "screen", "gap", "tx", "ty", "bx", "by"]
DIM = 15
TAN18 = float(np.tan(np.deg2rad(18)))
TAN2 = float(np.tan(np.deg2rad(2)))
LO = np.array([0, 0, 0, 0, 0, 0, 1.0, 1.0, 1.0, 20.0, 0.5, -TAN2, -TAN2, -5.0, -5.0])
HI = np.array([TAN18, TAN18, TAN18, 2 * np.pi, 2 * np.pi, 2 * np.pi, 1.55, 1.55, 1.55, 200.0, 15.0, TAN2, TAN2, 5.0, 5.0])


def rest_models(lo, hi):
    """Taylor models of the two coordinates of the rest on a batch of boxes (rows)."""
    y0 = 0.5 * (lo + hi)
    w = up(np.maximum(up(y0 - lo), up(hi - y0)))
    n_rows = lo.shape[0]
    v = [TM.variable(i, y0, w, n_rows) for i in range(DIM)]
    r, phi, n = v[0:3], v[3:6], v[6:9]
    d, g, tx, ty, bx, by = v[9:15]
    z0 = (tx * tx + ty * ty + 1.0).sqrt().recip()
    qx, qy = z0 * tx, z0 * ty
    q2 = qx * qx + qy * qy
    x = bx + tx * 6.0
    y = by + ty * 6.0
    cs = [p.cis() for p in phi]
    lever = [d + g * 2.0 + 3.0 / n[1] + 3.0 / n[2], d + g + 3.0 / n[2], d]
    kx, ky = qx, qy
    for j in range(3):
        cos, sin = cs[j]
        ux, uy = r[j] * cos, r[j] * sin
        nn = n[j] * n[j]
        h = (nn - kx * kx - ky * ky).sqrt()
        en = h - ux * kx - uy * ky
        discr = en * en - (r[j] * r[j] + 1.0) * (nn - 1.0)
        jump = (nn - 1.0) / (en + discr.sqrt())
        dx, dy = kx + jump * ux, ky + jump * uy
        dz = h - jump
        internal = h * (ux * x + uy * y + 3.0) / en
        gap = d if j == 2 else g
        remaining = (gap + 3.0) - internal
        x = x + internal * kx / h + remaining * dx / dz
        y = y + internal * ky / h + remaining * dy / dz
        kx, ky = dx, dy
    path = d + g * 2.0 + 6.0
    k = 3.0 / (n[0] * n[0] - q2).sqrt() + 3.0 / (n[1] * n[1] - q2).sqrt() + 3.0 / (n[2] * n[2] - q2).sqrt()
    rx = x - (bx + tx * path + qx * k)
    ry = y - (by + ty * path + qy * k)
    for j in range(3):
        a = (n[j] - 1.0) * r[j] * lever[j]
        rx = rx - a * cs[j][0]
        ry = ry - a * cs[j][1]
    return rx, ry, w


def tone_lower(lo, hi):
    """Lower bound of each tone (n_j - 1) r_j L_j on each box (rows x 3), outward rounded."""
    n_lo = Iv(lo[:, 6:9])
    lev_lo = [lo[:, 9] + 2 * lo[:, 10] + 3 / hi[:, 7] + 3 / hi[:, 8], lo[:, 9] + lo[:, 10] + 3 / hi[:, 8], lo[:, 9]]
    lev = Iv(np.stack(lev_lo, axis=1) * (1 - 1e-12))
    lev = Iv(rigor.down(lev.lo), lev.lo)
    return ((n_lo - 1.0) * Iv(lo[:, 0:3]) * lev).lo


def main():
    rho_target = float(sys.argv[1]) if len(sys.argv) > 1 else 0.40
    amax = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    start = time.perf_counter()
    # initial cover: the angles in quarters, everything else whole
    grid = np.linspace(0, 2 * np.pi, 5)
    boxes_lo, boxes_hi = [], []
    for a in range(4):
        for b in range(4):
            for c in range(4):
                lo, hi = LO.copy(), HI.copy()
                lo[3:6] = grid[[a, b, c]]
                hi[3:6] = grid[[a + 1, b + 1, c + 1]]
                boxes_lo.append(lo)
                boxes_hi.append(hi)
    queue_lo, queue_hi = np.array(boxes_lo), np.array(boxes_hi)
    closed = dict(bound=0, band=0)
    worst_closed = 0.0
    examined = 0
    batch = 256
    last = start
    while len(queue_lo):
        lo, hi = queue_lo[:batch], queue_hi[:batch]
        queue_lo, queue_hi = queue_lo[batch:], queue_hi[batch:]
        examined += len(lo)
        out_band = np.any(tone_lower(lo, hi) > amax, axis=1)
        closed["band"] += int(out_band.sum())
        lo, hi = lo[~out_band], hi[~out_band]
        if not len(lo):
            continue
        try:
            rx, ry, w = rest_models(lo, hi)
            mx, my = rx.range().mag(), ry.range().mag()
            bound = up(np.sqrt(up(up(mx * mx) + up(my * my))))
            contrib = np.maximum(rx.l.mag() * w + (rx.q.mag() * w[:, None, :]).sum(axis=2) * w,
                                 ry.l.mag() * w + (ry.q.mag() * w[:, None, :]).sum(axis=2) * w)
        except ArithmeticError:
            bound = np.full(len(lo), np.inf)
            contrib = (hi - lo) / (HI - LO)
        bound[~np.isfinite(bound)] = np.inf
        done = bound <= rho_target
        closed["bound"] += int(done.sum())
        if done.any():
            worst_closed = max(worst_closed, float(np.max(bound[done])))
        lo, hi, contrib = lo[~done], hi[~done], contrib[~done]
        contrib[~np.isfinite(contrib)] = np.inf
        if len(lo):
            i = np.argmax(contrib, axis=1)
            mid = 0.5 * (lo[np.arange(len(lo)), i] + hi[np.arange(len(lo)), i])
            left_hi, right_lo = hi.copy(), lo.copy()
            left_hi[np.arange(len(lo)), i] = mid
            right_lo[np.arange(len(lo)), i] = mid
            queue_lo = np.vstack([queue_lo, lo, right_lo]) if len(queue_lo) else np.vstack([lo, right_lo])
            queue_hi = np.vstack([queue_hi, left_hi, hi]) if len(queue_hi) else np.vstack([left_hi, hi])
        if time.perf_counter() - last > 30:
            last = time.perf_counter()
            print("%6.0f s  examined %8d  closed by bound %8d  outside band %8d  queue %8d" %
                  (last - start, examined, closed["bound"], closed["band"], len(queue_lo)), flush=True)
    result = dict(rho_target_mm=rho_target, amax_mm=amax, examined=examined, closed_by_bound=closed["bound"],
                  closed_outside_band=closed["band"], largest_closed_bound_mm=worst_closed,
                  seconds=round(time.perf_counter() - start, 1), proved=True)
    print(json.dumps(result, indent=1), flush=True)
    (HERE / ("rest_bound_%g_%g.json" % (rho_target, amax))).write_text(json.dumps(result, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
