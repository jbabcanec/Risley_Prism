"""The working coordinates ("chart") of the guarantee note, and the exact model in them.

X = [W1 W2 W3 | Re a1 a2 a3 | Im a1 a2 a3 | cx cy | qx qy | g d]      (15 real numbers)

    W_j   rotor speed as phase advance over half the record (radians): W = 2 pi f * half
    a_j   paraxial tone of rotor j at the record centre: a_j = (n-1) r_j L_j exp(i p_j)
          with levers L = (d + 2 g + 6/n, d + g + 3/n, d); a_j = 0 is a flat plate
    c     screen position of the undeviated ray: c = b + q ((6 + 2 g + d)/zeta0 + 9/h0)
    q     launch transverse momentum, q = t / sqrt(1 + |t|^2) for launch slopes t
    g, d  gap and screen distance (mm)

In these coordinates the screen position is  c + sum_j a_j exp(i W_j tau) + (small terms),
tau in [-1, 1], exactly affine in (c, g, d) at fixed optics and linear in a_j to first order.
"""
import numpy as np

import model

N = model.INDEX
KAPPA0 = N - 1
DOWN = np.array([2.0, 1.0, 0.0])
NAMES = ("W1", "W2", "W3", "a1r", "a2r", "a3r", "a1i", "a2i", "a3i", "cx", "cy", "qx", "qy", "g", "d")


def levers(g, d):
    """kappa0 * L_j, shape (3,) + broadcast."""
    return [KAPPA0 * (d + k * (g + 3 / N)) for k in DOWN]


def trace(X, tau):
    """Screen positions, shape (len(tau), 2) + X.shape[1:]. Real-analytic in X."""
    X = np.asarray(X)
    lead = X.shape[1:]
    tau = np.asarray(tau, dtype=float).reshape((-1,) + (1,) * len(lead))
    W, ar, ai = X[0:3], X[3:6], X[6:9]
    cx, cy, qx, qy, g, d = X[9], X[10], X[11], X[12], X[13], X[14]
    n2 = N * N
    qq = qx * qx + qy * qy
    zeta0, h0 = np.sqrt(1 - qq), np.sqrt(n2 - qq)
    reach = (2 * g + d) / zeta0 + 9 / h0
    x = cx - qx * reach + 0 * tau
    y = cy - qy * reach + 0 * tau
    ell = levers(g, d)
    for j in range(3):
        cs, sn = np.cos(W[j] * tau), np.sin(W[j] * tau)
        ux = (ar[j] * cs - ai[j] * sn) / ell[j]
        uy = (ar[j] * sn + ai[j] * cs) / ell[j]
        uu = (ar[j] * ar[j] + ai[j] * ai[j]) / (ell[j] * ell[j])
        h = np.sqrt(n2 - qx * qx - qy * qy)
        inc = h - ux * qx - uy * qy
        kick = (n2 - 1) / (inc + np.sqrt(inc * inc - (1 + uu) * (n2 - 1)))
        zout = h - kick
        glass = (3 + ux * x + uy * y) / inc
        x, y = x + glass * qx, y + glass * qy
        air = ((d if j == 2 else g) - ux * x - uy * y) / zout
        qx, qy = qx + kick * ux, qy + kick * uy
        x, y = x + air * qx, y + air * qy
    return np.stack((x, y), axis=1)


def jacobian(X, tau, cols=None):
    """Complex-step Jacobian, shape (len(tau), 2, len(cols))."""
    X = np.asarray(X, dtype=float)
    cols = np.arange(15) if cols is None else np.asarray(cols)
    step = 1e-30
    return trace(X[:, None] + 1j * step * np.eye(15)[:, cols], tau).imag / step


def to_native(X, half, tc):
    """Native theta of model.py (speeds in Hz, phases at tc, slopes, launch slopes, b, g, d)."""
    X = np.asarray(X, dtype=float)
    a = X[3:6] + 1j * X[6:9]
    g, d = X[13], X[14]
    q = X[11] + 1j * X[12]
    zeta0, h0 = np.sqrt(1 - abs(q) ** 2), np.sqrt(N * N - abs(q) ** 2)
    b = (X[9] + 1j * X[10]) - q * ((6 + 2 * g + d) / zeta0 + 9 / h0)
    t = q / zeta0
    ell = np.array(levers(g, d))
    return np.r_[X[0:3] / (2 * np.pi * half), np.angle(a), abs(a) / ell, t.real, t.imag, b.real, b.imag, g, d]


def from_native(theta, half):
    theta = np.asarray(theta, dtype=float)
    g, d = theta[13], theta[14]
    t = theta[9] + 1j * theta[10]
    q = t / np.sqrt(1 + abs(t) ** 2)
    zeta0, h0 = np.sqrt(1 - abs(q) ** 2), np.sqrt(N * N - abs(q) ** 2)
    c = (theta[11] + 1j * theta[12]) + q * ((6 + 2 * g + d) / zeta0 + 9 / h0)
    a = theta[6:9] * np.array(levers(g, d)) * np.exp(1j * theta[3:6])
    return np.r_[2 * np.pi * theta[0:3] * half, a.real, a.imag, c.real, c.imag, q.real, q.imag, g, d]


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(200):
        t = np.sort(rng.uniform(0, 20, 40))
        tc, half = 0.5 * (t[0] + t[-1]), 0.5 * (t[-1] - t[0])
        th = np.r_[rng.uniform(-2, 2, 3), rng.uniform(-3.1, 3.1, 3), rng.uniform(0.0675, 0.0681, 3),
                   rng.uniform(-.006, .006, 2), rng.uniform(-.7, .7, 2), rng.uniform(6, 11), rng.uniform(100, 150)]
        X = from_native(th, half)
        worst = max(worst, np.max(abs(trace(X, (t - tc) / half) - model.trace(th, t, tc))),
                    np.max(abs(to_native(X, half, tc) - th)))
    print("chart trace vs native trace, and round trip: max difference", worst)
