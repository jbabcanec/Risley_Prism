"""Reference implementation (floating point) of the controller certified in whole_field.py.

It takes the present target position at a fixed time step and returns the three shaft
angles.  It keeps one memory: the history of the raw director over the averaging window.
This file is a numerical implementation for simulation and bench use.  The guarantee
itself is the interval certificate; nothing here is part of that proof.
"""
import math

import numpy as np

INDEX, SLOPE, GAP, DIST, THICK = 1.51509, 0.0679, 8.0, 120.0, 3.0
NU = 397 / 5000
U = (1.0, -1.0, -NU)


def spot(q1, q2, q3):
    """Screen spot of the centred bench for shaft angles q1, q2, q3 (float Snell trace)."""
    x = y = px = py = 0.0
    n2 = INDEX * INDEX
    for j, q in enumerate((q1, q2, q3)):
        ux, uy = math.cos(q) * SLOPE, math.sin(q) * SLOPE
        h = math.sqrt(n2 - px * px - py * py)
        inc = h - px * ux - py * uy
        kick = (n2 - 1) / (inc + math.sqrt(inc * inc - (1 + SLOPE * SLOPE) * (n2 - 1)))
        glass = (THICK + x * ux + y * uy) / inc
        x += glass * px
        y += glass * py
        air = ((DIST if j == 2 else GAP) - (x * ux + y * uy)) / (h - kick)
        px += kick * ux
        py += kick * uy
        x += air * px
        y += air * py
    return x, y


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Controller:
    def __init__(self, V, omega_r, window, hyst, r_cmin, r_t1, r_t2, profile, dt=2e-3, **_):
        self.V, self.omega_r, self.hyst, self.dt = float(V), float(omega_r), float(hyst), dt
        self.r_cmin, self.r_t1, self.r_t2 = float(r_cmin), float(r_t1), float(r_t2)
        self.nwin = max(1, int(round(float(window) / dt)))
        self.prof = {k: float(v) for k, v in profile.items()}
        # outer family table: depth and bearing against tau
        self.tau = np.linspace(0.0, 1.9, 38001)
        pts = np.array([spot(U[0] * t, U[1] * t, U[2] * t) for t in self.tau])
        self.rho = np.hypot(pts[:, 0], pts[:, 1])
        self.R = self.rho[0]
        self.depth = self.R - self.rho
        self.beta = np.arctan2(pts[:, 1], pts[:, 0])
        h = 1e-5
        self.c0 = self._c_family(self.r_cmin)
        self.c1 = (self._c_family(self.r_cmin + h) - self._c_family(self.r_cmin - h)) / (2 * h)

    # rim compression: beam depth for target depth x
    def beam_depth(self, x):
        p = self.prof
        psi = lambda v: p["p0"] + p["gd"] * v - p["c0"] * p["L"] * (math.exp(v / p["L"]) - 1)
        xJ, d = p["xJ"], p["d"]
        if x <= xJ:
            return psi(x) ** 2
        eJ = psi(xJ) ** 2 - xJ
        sJ = 2 * psi(xJ) * (p["gd"] - p["c0"] * math.exp(xJ / p["L"])) - 1
        flat = eJ + sJ * d / 2
        if x <= xJ + d:
            t = x - xJ
            return x + eJ + sJ * (t - t * t / (2 * d))
        if x <= p["x1"]:
            return x + flat
        if x <= p["x2"]:
            s = (x - p["x1"]) / (p["x2"] - p["x1"])
            return x + flat * (1 - (3 * s * s - 2 * s ** 3))
        return x

    def _tau_beta(self, beam_depth):
        tau = float(np.interp(beam_depth, self.depth, self.tau))
        return tau, float(np.interp(tau, self.tau, self.beta))

    def _c_family(self, r):
        tau, beta = self._tau_beta(self.beam_depth(self.R - r))
        return tau - beta

    def offset(self, r):
        """Angle of shaft 1 ahead of the target bearing on the reference section."""
        return self._c_family(r) if r >= self.r_cmin else self.c0 + self.c1 * (r - self.r_cmin)

    def _pair(self, g, a, b, zx, zy):
        for _ in range(40):
            fx, fy = spot(g, g + a, g + b)
            rx, ry = fx - zx, fy - zy
            if rx * rx + ry * ry < 1e-26:
                break
            h = 1e-7
            ax1, ay1 = spot(g, g + a + h, g + b); ax0, ay0 = spot(g, g + a - h, g + b)
            bx1, by1 = spot(g, g + a, g + b + h); bx0, by0 = spot(g, g + a, g + b - h)
            j11, j21 = (ax1 - ax0) / (2 * h), (ay1 - ay0) / (2 * h)
            j12, j22 = (bx1 - bx0) / (2 * h), (by1 - by0) / (2 * h)
            det = j11 * j22 - j12 * j21
            a -= (j22 * rx - j12 * ry) / det
            b -= (-j21 * rx + j11 * ry) / det
        return a, b

    def reset(self, z):
        r = math.hypot(z[0], z[1])
        self.theta = math.atan2(z[1], z[0]) if r > 1e-12 else 0.0
        G = self.theta + self.offset(r)
        self.gamma0, self.dir = G, 1
        self.buf = np.full(self.nwin, G)
        self.bi, self.bsum = 0, G * self.nwin
        tau, _ = self._tau_beta(self.R - max(r, 0.6))
        self.pair = [(U[1] - U[0]) * tau, (U[2] - U[0]) * tau]
        if r <= self.r_t2:
            self.pair = list(self._pair(G, self.pair[0], self.pair[1], z[0], z[1]))
        return self.step(z)

    def step(self, z):
        dt = self.dt
        r = math.hypot(z[0], z[1])
        if r > 1e-12:
            self.theta += wrap(math.atan2(z[1], z[0]) - self.theta)
        G = self.theta + self.offset(r)
        # raw director: rate-limited pursuit with direction hysteresis
        ed = (G - self.gamma0) % (2 * math.pi) if self.dir > 0 else (self.gamma0 - G) % (2 * math.pi)
        if ed > math.pi + self.hyst:
            self.dir, ed = -self.dir, 2 * math.pi - ed
        step = min(self.omega_r * dt, ed)
        self.gamma0 += self.dir * step
        if ed - step < 1e-12:
            self.dir = 1 if wrap(G - self.gamma0) >= 0 else -1
        self.bsum += self.gamma0 - self.buf[self.bi]
        self.buf[self.bi] = self.gamma0
        self.bi = (self.bi + 1) % self.nwin
        g = self.bsum / self.nwin
        Glift = g + wrap(G - g)
        self.misalign = Glift - g
        if r <= self.r_t2:
            s = min(max((r - self.r_t1) / (self.r_t2 - self.r_t1), 0.0), 1.0)
            gc = g + (3 * s * s - 2 * s ** 3) * (Glift - g)
            a, b = self._pair(gc, self.pair[0], self.pair[1], z[0], z[1])
            self.pair = [a, b]
            return np.array([gc, gc + a, gc + b])
        tau, beta = self._tau_beta(self.beam_depth(self.R - r))
        q1 = Glift                                     # equals theta - beta + tau up to a full turn
        base = q1 - U[0] * tau
        q = np.array([base + U[0] * tau, base + U[1] * tau, base + U[2] * tau])
        self.pair = [q[1] - q[0], q[2] - q[0]]
        return q
