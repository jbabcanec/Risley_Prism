"""Exploration (float): best memoryless radial rim map in the one-coordinate local model.

h = g - psi' may change at most at log-rate rho(x) = A / min(V^2, 2 A x).  The best map
lets h grow at the full rate until psi' meets the band slope a second time, then follows
the band.  One free constant c.  Returns the smallest tolerance that map needs.
"""
import numpy as np

def worst_error(g, V, eps, A=1.0, ratio=0.4, n=40001, xmax=2.0):
    x = np.linspace(0.0, xmax, n)
    dx = x[1] - x[0]
    xv = V * V / (2 * A)
    # cumulative integral of rho from a reference point (use log form)
    logw = np.where(x <= xv, 0.5 * np.log(np.maximum(x, 1e-300) / max(xv, 1e-300)), (x - xv) / (V * V) * A)
    best = (9.0, None)
    G = g * A
    for lc in np.linspace(-12, 3, 600):
        h = np.exp(lc + logw)
        h = np.minimum(h, g)
        slope = g - h
        psi = np.empty(n); e = np.empty(n)
        psi[0] = np.sqrt(eps)
        # integrate psi' = slope  (trapezoid)
        psi[1:] = psi[0] + np.cumsum(0.5 * (slope[1:] + slope[:-1]) * dx)
        e = psi * psi - x
        band_slope = 1.0 / (2.0 * np.maximum(psi, 1e-9))
        d = slope - band_slope
        i1 = np.argmax(d > 0)
        if d[i1] <= 0:
            continue
        rest = d[i1:] <= 0
        if not rest.any():
            continue
        i2 = i1 + np.argmax(rest)
        # after i2 follow the band exactly; check that this is admissible from there on
        xs = x[i2:]
        hb = g - 1.0 / (2.0 * np.sqrt(xs + e[i2]))
        growth = np.gradient(np.log(np.maximum(hb, 1e-12)), xs)
        rho = A / np.minimum(V * V, 2 * A * np.maximum(xs, 1e-12))
        admissible = np.all(np.abs(growth[1:]) <= rho[1:] * 1.001)
        vmax = np.sqrt(np.minimum(V * V, 2 * A * x[: i2 + 1]))
        rate_ok = np.all(slope[: i2 + 1] * vmax <= ratio * G * 1.0001)
        if not (admissible and rate_ok):
            continue
        w = max(-e[: i2 + 1].min(), e[: i2 + 1].max() if e[: i2 + 1].max() > eps + 1e-12 else eps)
        w = max(-e[: i2 + 1].min(), e[: i2 + 1].max())
        if w < best[0]:
            best = (w, (lc, x[i1], x[i2], e[: i2 + 1].min(), e[i2]))
    return best

if __name__ == "__main__":
    eps = 0.01
    for g in (2.196,):
        for V in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0, 5.0):
            w, info = worst_error(g, V, eps)
            print(f"g={g} V={V}: tolerance needed {w*1000:.2f} um   {'OK' if w <= eps*1.0001 else 'fails'}  {info}")
