"""Worst-case enclosure of the spots and their derivatives over a box, for the proof search of
TARGET.md (branch: elements 1 and 3 carry tones, element 2 is a plate).

Arithmetic: the outward-rounded intervals of guarantee_2026_11_30/rigor.py (only the five IEEE
operations; cosine and sine from Taylor polynomials in interval arithmetic). The derivatives are
carried forward with the same intervals (rigor.Dual), so the derivative enclosure over a box
contains the derivative at every point of the box.

Box coordinates, in this order:
    f1, f3            speeds of elements 1 and 3 (turns per second)
    ReA1, ImA1        tone of element 1: (n1 - 1) r1 L1 exp(i angle at mid time), L1 its lever
    ReA3, ImA3        tone of element 3: (n3 - 1) r3 L3 exp(i angle at mid time), L3 = screen
    cx, cy            spot of the beam with every wedge flat
    n1, n2, n3        indices (element 2 is a plate)
    screen, gap       distances
    tx, ty            launch slopes

Model: the trace of blind_fit.forward_batch (= practical_2026_11_18/timed_trace) written with the
wedge vector u_j = A_j exp(i 2 pi f_j (t - tc)) / ((n_j - 1) L_j) instead of r_j and the start
angle, and the source offset b = c - (flat spot without offset). These are the same numbers in
other coordinates; check_against_forward() compares them.

Linearisation of a box (Lemma used by the search). With centre y0, M the midpoint of the
derivative enclosure over the box, and fhat_k, rho_k the midpoint and radius of the spot
enclosure at y0: for every y in the box and every coordinate k,
    |spot_k(y) - fhat_k - M_k (y - y0)| <= S_k,
    S_k = rho_k + sum_i max|J_ki(box) - M_ki| |y_i - y0_i|max.
Proof: mean value theorem for the real function spot_k on the segment from y0 to y; its
derivative at the intermediate point lies in the enclosure J_k(box).
"""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "guarantee_2026_11_30"))
import rigor                                            # noqa: E402
from rigor import Iv, Dual, cis, up, down               # noqa: E402

TWO_PI = rigor.PIO2 * 4.0
DIM = 15


def tau_of(times, tc):
    return Iv(np.asarray(times, dtype=float)) - float(tc)


def cis_dual(theta):
    c, s = cis(theta.v)
    return Dual(c, -(theta.d * s)), Dual(s, theta.d * c)


def variables(lo, hi):
    out = []
    for i in range(len(lo)):
        d = np.zeros((len(lo), 1))
        d[i, 0] = 1.0
        out.append(Dual(Iv(np.array([lo[i]], dtype=float), np.array([hi[i]], dtype=float)), Iv(d, d.copy())))
    return out


def trace(lo, hi, tau):
    """Spot (x, y) as Duals over the box [lo, hi] at the times tau (Iv, t - tc)."""
    return _trace(variables(lo, hi), tau, cis_dual)


def taylor_trace(lo, hi, tau):
    """Spot (x, y) as second-order Taylor models over the box [lo, hi] (taylor.TM)."""
    import taylor
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    y0 = 0.5 * (lo + hi)
    w = up(np.maximum(up(y0 - lo), up(hi - y0)))
    n = tau.lo.shape[0]
    return _trace([taylor.TM.variable(i, y0, w, n) for i in range(len(lo))], tau, lambda t: t.cis()), y0, w


def taylor_linearise(lo, hi, tau):
    """(centre y0, fhat, M, S) with |spot_k(y) - fhat_k - M_k (y - y0)| <= S_k on the box, from
    second-order Taylor models (S keeps the cancellations up to second order)."""
    import taylor
    (x, y), y0, w = taylor_trace(lo, hi, tau)
    out = []
    for t in (x, y):
        fhat, jac = t.c.mid(), t.l.mid()
        out.append((fhat, jac, taylor.deviation_bound(t, fhat, jac)))
    fhat = np.stack([out[0][0], out[1][0]], axis=1).ravel()
    m = np.stack([out[0][1], out[1][1]], axis=1).reshape(len(fhat), -1)
    s = np.stack([out[0][2], out[1][2]], axis=1).ravel()
    return y0, fhat, m, s


def _trace(v, tau, cis_of):
    f1, f3, a1r, a1i, a3r, a3i, cx, cy, n1, n2, n3, d, g, tx, ty = v
    n = (n1, n2, n3)
    tones = {0: (a1r, a1i, f1), 2: (a3r, a3i, f3)}
    lever = {0: d + g * 2.0 + 3.0 / n2 + 3.0 / n3, 2: d}
    z0 = 1.0 / (1.0 + tx * tx + ty * ty).sqrt()
    qx, qy = z0 * tx, z0 * ty
    q2 = qx * qx + qy * qy
    path = d + g * 2.0 + 6.0
    glass = [3.0 / (nj * nj - q2).sqrt() for nj in n]
    k = glass[0] + glass[1] + glass[2]
    x = cx - (tx * path + qx * k) + tx * 6.0
    y = cy - (ty * path + qy * k) + ty * 6.0
    for j in range(3):
        nn = n[j] * n[j]
        h = (nn - qx * qx - qy * qy).sqrt()
        if j in tones:
            ar, ai, f = tones[j]
            c, s = cis_of(f * (TWO_PI * tau))
            # v = (n - 1) u = A exp(i theta) / L. The kick jump u is written as (n + 1) v / (en + root),
            # the same number as (n^2 - 1) u / (en + root), so that the factor n - 1 cancels in the
            # formula instead of in the enclosure.
            inv_lever = 1.0 / lever[j]
            vx = (ar * c - ai * s) * inv_lever
            vy = (ar * s + ai * c) * inv_lever
            inv = 1.0 / (n[j] - 1.0)
            ux, uy = vx * inv, vy * inv
            en = h - ux * qx - uy * qy
            discr = en * en - (1.0 + ux * ux + uy * uy) * (nn - 1.0)
            denom = 1.0 / (en + discr.sqrt())
            kick = (n[j] + 1.0) * denom
            jump = (nn - 1.0) * denom
            dx, dy = qx + kick * vx, qy + kick * vy
            internal = h * (3.0 + ux * x + uy * y) / en
        else:
            discr = 1.0 - qx * qx - qy * qy
            jump = (nn - 1.0) / (h + discr.sqrt())
            dx, dy = qx, qy
            internal = None
        dz = h - jump
        gap = d if j == 2 else g
        if internal is None:                                   # plate: the path inside is 3
            x = x + qx * (3.0 / h) + dx * (gap / dz)
            y = y + qy * (3.0 / h) + dy * (gap / dz)
        else:
            remaining = (gap + 3.0) - internal
            x = x + internal * qx / h + remaining * dx / dz
            y = y + internal * qy / h + remaining * dy / dz
        qx, qy = dx, dy
    return x, y


def spot_and_jacobian(lo, hi, tau):
    """Enclosures: spot values (Iv, shape 2N, x and y interleaved) and derivatives (Iv, 2N x 15)."""
    x, y = trace(lo, hi, tau)
    n = x.v.lo.shape[0]
    f = Iv(np.stack([x.v.lo, y.v.lo], axis=1).ravel(), np.stack([x.v.hi, y.v.hi], axis=1).ravel())
    jl = np.stack([x.d.lo.T, y.d.lo.T], axis=1).reshape(2 * n, -1)
    jh = np.stack([x.d.hi.T, y.d.hi.T], axis=1).reshape(2 * n, -1)
    return f, Iv(jl, jh)


def linearise(lo, hi, tau):
    """(centre y0, fhat, M, S) with |spot_k(y) - fhat_k - M_k (y - y0)| <= S_k on the box."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    y0 = 0.5 * (lo + hi)
    half = up(np.maximum(up(y0 - lo), up(hi - y0)))             # at least the true half widths
    fc, _ = spot_and_jacobian(y0, y0, tau)
    _, jb = spot_and_jacobian(lo, hi, tau)
    m = jb.mid()
    dev = (jb - Iv(m)).mag()                                     # max |J(box) - M| per entry
    s = (Iv(dev) * Iv(np.broadcast_to(half, dev.shape))).sum(axis=1).hi
    fhat, rho = fc.split()
    return y0, fhat, m, up(s + rho)


def lower_bound(data, fhat, m, s, half, lam1, lam2):
    """Worst-case lower bound on the largest coordinate error of every setting in the box, from any
    multipliers lam1, lam2 >= 0 of the program min v, |r - M d| <= v + S, |d_i| <= half_i.
    For a setting with error e: (d, e) is feasible, and
        (lam2 - lam1).(M d) - (sum lam) e <= lam1.(S - r) + lam2.(S + r),
    so e >= (-sum_i |(M^T (lam2 - lam1))_i| half_i - lam1.(S - r) - lam2.(S + r)) / sum lam."""
    lam1 = np.maximum(np.asarray(lam1, float), 0.0)
    lam2 = np.maximum(np.asarray(lam2, float), 0.0)
    total = Iv(np.r_[lam1, lam2]).sum()
    if total.lo <= 0:
        return 0.0
    r = Iv(np.asarray(data, float)) - Iv(fhat)
    mu = Iv(lam2) - Iv(lam1)
    g = (Iv(m) * Iv(mu.lo[:, None], mu.hi[:, None])).sum(axis=0)          # M^T mu
    slack = (Iv(g.mag()) * Iv(np.asarray(half, float))).sum()
    rest = (Iv(lam1) * (Iv(s) - r)).sum() + (Iv(lam2) * (Iv(s) + r)).sum()
    value = (-(slack + rest)) / total
    return max(0.0, float(value.lo))


def check_against_forward(raw_of, spot_of, y, tau):
    """Largest difference between the enclosure midpoint at y and the double precision forward
    model at the same setting (they are the same function in two coordinate systems)."""
    f, _ = spot_and_jacobian(y, y, tau)
    return float(np.max(np.abs(f.mid() - spot_of(y)))), float(np.max(f.hi - f.lo))
