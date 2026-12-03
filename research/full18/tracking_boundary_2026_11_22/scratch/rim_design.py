"""Float design study (not a proof) of a memoryless rim map on the true optics.

Outer section: shafts at (theta - beta(tau)) + tau*u, u = (1, -1, -k1k2 balance), tau = T(x),
x = target depth below the native rim.  The beam sits at depth x + e(x), so the radial
error is e(x) by construction.  This script picks e(x) from the local model and reports
the shaft rate and acceleration the true optics then demand, as a function of depth.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optics

A, OMEGA, GAMMA, EPS = 1.0, 0.4, 1.0, 0.01


class Family:
    def __init__(self, n=6001, tau_max=1.9):
        self.R = optics.trace(np.zeros(3))[0]
        k = optics.jac(np.zeros(3))[1]
        self.u = np.array([1.0, -1.0, -(k[0] - k[1]) / k[2]])
        self.tau = np.linspace(0.0, tau_max, n)
        z = optics.trace(self.tau[:, None] * self.u[None, :])
        self.rho = np.hypot(z[:, 0], z[:, 1])
        self.beta = np.unwrap(np.arctan2(z[:, 1], z[:, 0]))
        self.depth = self.R - self.rho
        d = self.tau[1] - self.tau[0]
        self.dy = np.gradient(self.depth, d)
        self.ddy = np.gradient(self.dy, d)
        self.db = np.gradient(self.beta, d)
        self.ddb = np.gradient(self.db, d)

    def at_depth(self, y):
        """tau, y', y'', beta', beta'' at beam depth y (interpolated)."""
        tau = np.interp(y, self.depth, self.tau)
        f = lambda arr: np.interp(tau, self.tau, arr)
        return tau, f(self.dy), f(self.ddy), f(self.db), f(self.ddb)


def profile(e0, gd, c, Vd, kappa, n=200001, xmax=13.0):
    """Radial error profile e(x) from the local model depth = kappa * tau^2, psi = sqrt(kappa)*tau."""
    x = np.concatenate([np.linspace(0, 1.0, n), np.linspace(1.0, xmax, 4001)[1:]])
    xv, L = Vd * Vd / (2 * A), Vd * Vd / A
    h = np.where(x <= xv, c * np.sqrt(x / xv), c * np.exp(np.minimum((x - xv) / L, 50.0)))
    h = np.minimum(h, gd)
    slope = gd - h
    psi = np.sqrt(e0) + np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(x))])
    e = psi ** 2 - x
    de = 2 * psi * slope - 1
    i1 = np.argmax(de > 0)
    if de[i1] <= 0:
        return None
    rest = de[i1:] <= 0
    if not rest.any():
        return None
    i2 = i1 + np.argmax(rest)
    e[i2:] = e[i2]
    # relax the constant offset back to zero between 1.5 and 5 mm depth
    s = np.clip((x - 1.5) / 3.5, 0, 1)
    e = np.where(x > 1.5, e[i2] * (1 - (3 * s * s - 2 * s ** 3)), e)
    return x, e, x[i2]


def demands(fam, x, e, V):
    """Worst-case shaft rate and acceleration at each depth for target speed cap V."""
    de = np.gradient(e, x)
    dde = np.gradient(de, x)
    tau, dy, ddy, db, ddb = fam.at_depth(x + e)
    Tp = (1 + de) / dy
    Tpp = dde / dy - (1 + de) ** 2 * ddy / dy ** 3
    r = fam.R - x
    v2 = np.minimum(V * V, 2 * A * x)
    out_rate, out_acc = np.zeros_like(x), np.zeros_like(x)
    for uj in fam.u:
        w = np.abs(uj - db)
        acc = (np.sqrt(w ** 2 * Tp ** 2 + 1 / r ** 2) * A + w * (np.abs(Tp) * V * V / r + np.abs(Tpp) * v2)
               + np.abs(ddb) * Tp ** 2 * v2 + 2 * np.sqrt(v2) * V / r ** 2)
        rate = V / r + w * np.abs(Tp) * np.sqrt(v2)
        out_rate, out_acc = np.maximum(out_rate, rate), np.maximum(out_acc, acc)
    return out_rate, out_acc


if __name__ == "__main__":
    fam = Family()
    kappa = fam.depth[20] / fam.tau[20] ** 2
    print("u =", fam.u, " local depth coefficient kappa =", kappa, " g =", np.sqrt(kappa))
    best = None
    for Vd in (0.16, 0.18, 0.20, 0.22, 0.24):
        for gd in np.sqrt(kappa) * np.array([0.90, 0.93, 0.96, 0.985]):
            for lc in np.linspace(-9, 0, 37):
                for e0 in (0.0085, 0.0095):
                    pr = profile(e0, gd, np.exp(lc), Vd, kappa)
                    if pr is None:
                        continue
                    x, e, xJ = pr
                    if e.min() < -0.0097 or e.max() > 0.0097:
                        continue
                    sel = x < 12.0
                    rate, acc = demands(fam, x[sel], e[sel], Vd)
                    if acc[1:].max() <= 0.985 and rate.max() <= 0.39:
                        cand = (Vd, gd, lc, e0, xJ, e.min(), e.max(), acc[1:].max(), rate.max())
                        if best is None or cand[0] > best[0] or (cand[0] == best[0] and cand[7] < best[7]):
                            best = cand
        print("design speed", Vd, "best so far", best, flush=True)
