"""Exploration (not a proof): radial rim game with a one-coordinate beam.

Beam: depth y = p^2, second derivative of p bounded by G, first by Wcap.
Target: depth x >= 0, acceleration bounded by A, speed by V, and its outward
speed never exceeds sqrt(2 A x) (it must be able to stop before the rim).
State (p, w, e, r): e = p^2 - x in [-eps, eps], r = de/dt = 2 p w - dx/dt.
Value W(s) = worst-case future margin; the controller wins from s iff W(s) > 0.
"""
import sys
import time
import lowprio  # noqa: F401

import numpy as np
from numba import njit, prange


@njit(cache=True)
def interp(Wk, ip, fp, iw, fw, ie, fe, ir, fr):
    acc = 0.0
    for a in range(2):
        ca = fp if a else 1.0 - fp
        for b in range(2):
            cb = fw if b else 1.0 - fw
            for c in range(2):
                cc = fe if c else 1.0 - fe
                for d in range(2):
                    cd = fr if d else 1.0 - fr
                    acc += ca * cb * cc * cd * Wk[ip + a, iw + b, ie + c, ir + d]
    return acc


@njit(cache=True)
def successor(Wk, pg, wg, eg, rg, p, w, x, v, a, u, G, Wcap, A, V, eps, dt):
    """Return (code, value): code 0 = adversary move not allowed, 1 = controller move not allowed, 2 = ok."""
    npp, nw, ne, nr = Wk.shape
    dp, dw, de, dr = pg[1] - pg[0], wg[1] - wg[0], eg[1] - eg[0], rg[1] - rg[0]
    v2 = v + a * dt
    x2 = x + v * dt + 0.5 * a * dt * dt
    if abs(v2) > V + 1e-9 or x2 < 0.0 or v2 < -np.sqrt(2 * A * max(x2, 0.0)) - 1e-9:
        return 0, 0.0
    w2 = w + u * dt
    if abs(w2) > Wcap + 1e-9:
        return 1, 0.0
    p2 = p + w * dt + 0.5 * u * dt * dt
    if p2 < 0.0:
        p2 = -p2
        w2 = -w2
    e2 = p2 * p2 - x2
    r2 = 2 * p2 * w2 - v2
    if abs(e2) > eps:
        return 2, eps - abs(e2)
    if p2 >= pg[-1]:
        m = 2 * p2 * G - A - 2 * w2 * w2
        if m <= 0:
            return 2, -1.0
        stop = e2 + r2 * abs(r2) / (2 * m)
        return 2, min(eps - abs(e2), eps - abs(stop))
    if abs(r2) >= rg[-1]:
        return 2, -1.0
    fp = p2 / dp
    ip = int(fp)
    fp -= ip
    fw = (w2 - wg[0]) / dw
    iw = int(fw)
    fw -= iw
    fe = (e2 - eg[0]) / de
    ie = int(fe)
    fe -= ie
    fr = (r2 - rg[0]) / dr
    ir = int(fr)
    fr -= ir
    if ip >= npp - 1:
        ip = npp - 2
        fp = 1.0
    if iw >= nw - 1:
        iw = nw - 2
        fw = 1.0
    if iw < 0:
        iw = 0
        fw = 0.0
    if ie >= ne - 1:
        ie = ne - 2
        fe = 1.0
    if ir >= nr - 1:
        ir = nr - 2
        fr = 1.0
    return 2, interp(Wk, ip, fp, iw, fw, ie, fe, ir, fr)


@njit(parallel=True, cache=True)
def sweep(Wk, Wn, pg, wg, eg, rg, G, Wcap, A, V, eps, dt, na, nu):
    """One step of  W <- min(margin, min_a max_u W(next)).  Adversary moves first (controller sees a)."""
    npp, nw, ne, nr = Wk.shape
    chg = np.zeros(npp)
    for i in prange(npp):
        p = pg[i]
        loc = 0.0
        for j in range(nw):
            w = wg[j]
            for k in range(ne):
                e = eg[k]
                x = p * p - e
                margin = eps - abs(e)
                for l in range(nr):
                    r = rg[l]
                    v = 2 * p * w - r
                    old = Wk[i, j, k, l]
                    if x < 0.0 or abs(v) > V + 1e-9 or v < -np.sqrt(2 * A * max(x, 0.0)) - 1e-9:
                        Wn[i, j, k, l] = margin
                        continue
                    worst = 1e9
                    any_a = False
                    for ia in range(na):
                        a = -A + 2 * A * ia / (na - 1)
                        best = -1e9
                        legal = True
                        for iu in range(nu):
                            u = -G + 2 * G * iu / (nu - 1)
                            code, val = successor(Wk, pg, wg, eg, rg, p, w, x, v, a, u, G, Wcap, A, V, eps, dt)
                            if code == 0:
                                legal = False
                                break
                            if code == 1:
                                continue
                            if val > best:
                                best = val
                        if not legal:
                            continue
                        any_a = True
                        if best < worst:
                            worst = best
                    new = margin if not any_a else min(margin, worst)
                    Wn[i, j, k, l] = new
                    d = abs(new - old)
                    if d > loc:
                        loc = d
        chg[i] = loc
    return chg.max()


def solve(G, V, A=1.0, eps=0.01, ratio=0.4, pmax=0.9, npp=121, nw=41, ne=17, nr=31, rmax=0.4,
          dt=0.01, iters=500, na=3, nu=3, tol=5e-6, verbose=False):
    Wcap = ratio * G
    pg = np.linspace(0, pmax, npp)
    wg = np.linspace(-Wcap, Wcap, nw)
    eg = np.linspace(-eps, eps, ne)
    rg = np.linspace(-rmax, rmax, nr)
    Wk = np.empty((npp, nw, ne, nr), np.float32)
    Wk[:] = (eps - np.abs(eg))[None, None, :, None]
    Wn = Wk.copy()
    for it in range(iters):
        ch = sweep(Wk, Wn, pg, wg, eg, rg, G, Wcap, A, V, eps, dt, na, nu)
        Wk, Wn = Wn, Wk
        if verbose and it % 50 == 0:
            print(it, ch, flush=True)
        if ch < tol:
            break
    return Wk, pg, wg, eg, rg, it


def start_value(Wk, pg, wg, eg, rg, eps):
    """min over resting target depth x0 of max over resting beam p of W(p, 0, p^2 - x0, 0)."""
    j0 = len(wg) // 2
    l0 = len(rg) // 2
    worst, where = 1e9, None
    for x0 in np.linspace(0, 0.6 * pg[-1] ** 2, 400):
        best = -1e9
        for i, p in enumerate(pg):
            e = p * p - x0
            if abs(e) > eps:
                continue
            fe = (e - eg[0]) / (eg[1] - eg[0])
            ie = min(int(fe), len(eg) - 2)
            fe -= ie
            val = (1 - fe) * Wk[i, j0, ie, l0] + fe * Wk[i, j0, ie + 1, l0]
            best = max(best, val)
        if best < worst:
            worst, where = best, x0
    return worst, where


if __name__ == "__main__":
    G = float(sys.argv[1]) if len(sys.argv) > 1 else 2.197
    Vs = [float(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.1, 0.3, 1.0]
    for V in Vs:
        t = time.time()
        Wk, pg, wg, eg, rg, it = solve(G, V)
        sv = start_value(Wk, pg, wg, eg, rg, 0.01)
        print(f"G={G} V={V}: start value {sv[0]:.5f} (worst rest depth {sv[1]:.4f}) iters={it} [{time.time() - t:.0f}s]",
              flush=True)
