"""Exploration (float, not a proof): the window-exit obstruction.

In the frame of shaft 1 the reachable spots form a fixed set S.  Its extent in the
direction opposite shaft 1 is b1 = 3.847 mm; within angle mu of that direction it
reaches at most reach(mu).  A spot at radius r therefore needs shaft 1 at least
mu(r) away from the direction opposite its bearing.

Adversary: circle at radius rc with angular rate above the shaft cap, then leave on a
turning path.  If the path reaches radius r2 after time tau with
    Omega*tau - Omega^2/(2*Gamma) + iota < mu(r2 - sqrt(2)*eps),
shaft 1 cannot leave the forbidden sector in time, whatever the controller does.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import optics

OMEGA, GAMMA, A, EPS = 0.4, 1.0, 1.0, 0.01


def frame_boundary(n=1201):
    """Outer boundary of S near the back direction: image of the fold q3 ~ q2."""
    out = []
    for t in np.linspace(np.pi - 1.7, np.pi + 1.7, n):
        def det(d):
            J = optics.jac(np.array([0.0, t + d, t - d]))
            return J[0, 1] * J[1, 2] - J[0, 2] * J[1, 1]
        try:
            d = brentq(det, -0.2, 0.2, xtol=1e-12)
        except ValueError:
            continue
        z = optics.trace(np.array([0.0, t + d, t - d]))
        out.append((np.arctan2(z[1], z[0]), np.hypot(z[0], z[1])))
    out = np.array(out)
    return np.mod(out[:, 0], 2 * np.pi) - np.pi, out[:, 1]


def build_mu():
    dev, rho = frame_boundary()
    order = np.argsort(dev)
    dev, rho = dev[order], rho[order]
    pos = dev >= 0
    grid = np.linspace(0, 1.6, 3201)
    rp = np.interp(grid, dev[pos], rho[pos])
    rn = np.interp(grid, -dev[~pos][::-1], rho[~pos][::-1])
    reach = np.maximum.accumulate(np.maximum(rp, rn))
    return grid, reach


def simulate(V, rc, t_turn, dt=0.004, tmax=7.0):
    """Vectorised over (rc, t_turn).  Speed V on the circle; full sideways acceleration
    away from the centre for t_turn, then straight.  Returns times and radii."""
    rc = np.asarray(rc, float)
    t_turn = np.asarray(t_turn, float)
    pos = np.stack([rc, np.zeros_like(rc)], -1)
    vel = np.stack([np.zeros_like(rc), np.full_like(rc, V)], -1)
    steps = int(tmax / dt)
    radii = np.empty((steps,) + rc.shape)
    for k in range(steps):
        t = k * dt
        tang = vel / np.linalg.norm(vel, axis=-1, keepdims=True)
        outward = np.stack([tang[..., 1], -tang[..., 0]], -1)
        acc = np.where((t < t_turn)[..., None], A * outward, 0.0)
        vel = vel + acc * dt
        vel *= (V / np.linalg.norm(vel, axis=-1, keepdims=True))
        pos = pos + vel * dt
        radii[k] = np.linalg.norm(pos, axis=-1)
    return (np.arange(steps) + 1) * dt, radii


def best_margin(V, grid, reach, Rfield):
    r0 = V / OMEGA
    lo = V * V / A * 1.02
    if lo >= r0:
        return -9.0, None
    rc, tt = np.meshgrid(np.linspace(lo, r0 * 0.999, 40), np.linspace(0, 3.0, 61), indexing="ij")
    t, r = simulate(V, rc, tt)
    usable = r < Rfield - 0.3
    rr = r - np.sqrt(2) * EPS
    idx = np.clip(np.searchsorted(reach, rr) - 1, 0, len(grid) - 1)
    mu = np.where(rr > reach[0], grid[idx], 0.0)
    tt3 = t[:, None, None]
    half = np.where(tt3 <= OMEGA / GAMMA, GAMMA * tt3 ** 2 / 2, OMEGA * tt3 - OMEGA ** 2 / (2 * GAMMA))
    need = half + np.arcsin(np.sqrt(2) * EPS / np.maximum(r, 1.0))
    m = np.where(usable & (mu > 0), mu - need, -9.0)
    k = np.unravel_index(np.argmax(m), m.shape)
    return m[k], dict(rc=rc[k[1], k[2]], t_turn=tt[k[1], k[2]], tau=t[k[0]], r2=r[k])


if __name__ == "__main__":
    Rfield = optics.trace(np.zeros(3))[0]
    grid, reach = build_mu()
    print("reach in the back direction (b1):", reach[0])
    for mu in (0.1, 0.3, 0.6, 1.0, 1.4):
        print(f"  reach within {mu} rad of the back direction: {np.interp(mu, grid, reach):.4f}")
    for V in (0.9, 0.95, 1.0, 1.02, 1.04, 1.06, 1.08, 1.1, 1.15, 1.2):
        m, info = best_margin(V, grid, reach, Rfield)
        print(f"V={V}: adversary margin {m:+.4f} rad  {info}")
