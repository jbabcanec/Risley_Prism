"""Float optimisation of the window-exit path (circle, outward arc, straight line).

Used only to choose rational parameters for the interval certificate in ../escape_upper.py.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from escape_explore import build_mu, OMEGA, GAMMA, A, EPS


def path_end(s, rc, psi, ell):
    rho = s * s / A
    x = rc + rho * (1 - np.cos(psi)) + ell * np.sin(psi)
    y = rho * np.sin(psi) + ell * np.cos(psi)
    return np.hypot(x, y), (rho * psi + ell) / s


def margin(s, rc, psi, ell, grid, reach):
    if not (s / rc > OMEGA and s * s / rc < A and psi >= 0 and ell >= 0):
        return -9.0
    r2, tau = path_end(s, rc, psi, ell)
    if tau < OMEGA / GAMMA:
        return -9.0
    need = OMEGA * tau - OMEGA ** 2 / (2 * GAMMA) + np.arcsin(np.sqrt(2) * EPS / r2)
    rr = r2 - np.sqrt(2) * EPS
    if rr <= reach[0]:
        return -9.0
    mu = np.interp(rr, reach, grid)      # reach is nondecreasing in mu
    return mu - need


if __name__ == "__main__":
    grid, reach = build_mu()
    for s in (1.06, 1.07, 1.075, 1.08, 1.09, 1.10):
        best = (-9, None)
        for rc0 in (0.9, 0.95, 0.99, 0.998):
            for psi0 in (1.0, 1.25, 1.5):
                for ell0 in (1.0, 1.5, 2.0):
                    f = lambda p: -margin(s, p[0], p[1], p[2], grid, reach)
                    res = minimize(f, [rc0 * s / OMEGA, psi0, ell0], method="Nelder-Mead",
                                   options=dict(xatol=1e-5, fatol=1e-7, maxiter=4000))
                    if -res.fun > best[0]:
                        best = (-res.fun, res.x)
        rc, psi, ell = best[1]
        r2, tau = path_end(s, rc, psi, ell)
        print(f"s={s}: margin {best[0]:+.5f} rad at rc={rc:.5f} (rate ratio {s/rc/OMEGA:.5f}) psi={psi:.5f} ell={ell:.5f} "
              f"tau={tau:.4f} r2={r2:.5f}")
