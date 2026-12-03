"""Float prototype (not a proof) of the redesigned whole-field controller.

Inner zone  : shaft 1 is a rate-limited, smoothed "director"; shafts 2 and 3 solve the
              exact two-shaft inverse for the current target.
Outer zone  : memoryless section  q = (theta - beta(tau)) + tau*u,  tau = T(depth), with
              the rim compression profile e(x) (beam sits at depth x + e(x)).
Taper       : the director is blended onto the outer section's shaft-1 angle.

Run a scenario and report the largest shaft rate, shaft acceleration and spot error.
Single thread; used to choose constants before any interval certificate.
"""
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rim_design import Family, profile

INDEX, SLOPE, GAP, DIST, THICK = 1.51509, 0.0679, 8.0, 120.0, 3.0
A, OMEGA, GAMMA, EPS = 1.0, 0.4, 1.0, 0.01


@njit(cache=True)
def spot(q1, q2, q3):
    x = 0.0; y = 0.0; px = 0.0; py = 0.0
    n2 = INDEX * INDEX
    qs = (q1, q2, q3)
    for j in range(3):
        ux = np.cos(qs[j]) * SLOPE; uy = np.sin(qs[j]) * SLOPE
        h = np.sqrt(n2 - px * px - py * py)
        inc = h - px * ux - py * uy
        disc = inc * inc - (1 + SLOPE * SLOPE) * (n2 - 1)
        kick = (n2 - 1) / (inc + np.sqrt(disc))
        axial = h - kick
        glass = (THICK + x * ux + y * uy) / inc
        x += glass * px; y += glass * py
        tilt = x * ux + y * uy
        air = ((DIST if j == 2 else GAP) - tilt) / axial
        px += kick * ux; py += kick * uy
        x += air * px; y += air * py
    return x, y


@njit(cache=True)
def pair_solve(g, a, b, zx, zy):
    """Newton: shafts (g, g+a, g+b) hit (zx, zy).  Start from (a, b)."""
    for _ in range(30):
        fx, fy = spot(g, g + a, g + b)
        rx, ry = fx - zx, fy - zy
        if rx * rx + ry * ry < 1e-26:
            break
        h = 1e-7
        ax1, ay1 = spot(g, g + a + h, g + b); ax0, ay0 = spot(g, g + a - h, g + b)
        bx1, by1 = spot(g, g + a, g + b + h); bx0, by0 = spot(g, g + a, g + b - h)
        j11 = (ax1 - ax0) / (2 * h); j21 = (ay1 - ay0) / (2 * h)
        j12 = (bx1 - bx0) / (2 * h); j22 = (by1 - by0) / (2 * h)
        det = j11 * j22 - j12 * j21
        da = (j22 * rx - j12 * ry) / det
        db = (-j21 * rx + j11 * ry) / det
        a -= da; b -= db
    return a, b


def wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


class Controller:
    def __init__(self, V, omega_r=0.22, window=1.5, hyst=0.3, r_t1=3.4, r_t2=4.2, r_cmin=2.6, dt=2e-3,
                 design=None):
        self.fam = Family()
        f = self.fam
        self.kappa = f.depth[20] / f.tau[20] ** 2
        design = design or dict(e0=0.0098, gf=0.975, lc=-3.4, Vd=0.2)
        x, e, _ = profile(design["e0"], design["gf"] * np.sqrt(self.kappa), np.exp(design["lc"]), design["Vd"], self.kappa,
                          n=60001)
        self.px, self.pe = x, e
        self.V, self.omega_r, self.hyst, self.dt = V, omega_r, hyst, dt
        self.r_t1, self.r_t2, self.r_cmin = r_t1, r_t2, r_cmin
        self.nwin = max(1, int(round(window / dt)))
        # reference offset c(r) = tau(r) - beta(tau(r)), affine below r_cmin
        self.c_at = lambda r: self._c(r)
        h = 1e-4
        self.c0 = self._c_raw(r_cmin)
        self.c1 = (self._c_raw(r_cmin + h) - self._c_raw(r_cmin - h)) / (2 * h)

    def _tau_of_radius(self, r):
        f = self.fam
        return np.interp(f.R - r, f.depth, f.tau)

    def _c_raw(self, r):
        f = self.fam
        tau = self._tau_of_radius(r)
        return tau - np.interp(tau, f.tau, f.beta)

    def _c(self, r):
        return self._c_raw(r) if r >= self.r_cmin else self.c0 + self.c1 * (r - self.r_cmin)

    def static_tau_beta(self, r):
        f = self.fam
        x = f.R - r
        yb = x + np.interp(x, self.px, self.pe)
        tau = np.interp(yb, f.depth, f.tau)
        return tau, np.interp(tau, f.tau, f.beta)

    def reset(self, z):
        r = np.hypot(*z)
        th = np.arctan2(z[1], z[0]) if r > 1e-9 else 0.0
        self.theta = th
        G = th + self._c(r)
        self.gamma0 = G
        self.dir = 1
        self.buf = np.full(self.nwin, G)
        self.bi = 0
        self.bsum = G * self.nwin
        tau = self._tau_of_radius(max(r, 0.45))
        u = self.fam.u
        self.pair = np.array([(u[1] - u[0]) * tau, (u[2] - u[0]) * tau])
        if r <= self.r_t2:
            self.pair[:] = pair_solve(G, self.pair[0], self.pair[1], z[0], z[1])
        self.q1 = G
        return self.step(z)

    def step(self, z):
        dt = self.dt
        r = np.hypot(*z)
        if r > 1e-9:
            self.theta += wrap(np.arctan2(z[1], z[0]) - self.theta)
        G = self.theta + self._c(r)
        # rate-limited pursuit with direction hysteresis
        ed = (G - self.gamma0) % (2 * np.pi) if self.dir > 0 else (self.gamma0 - G) % (2 * np.pi)
        if ed > np.pi + self.hyst:
            self.dir = -self.dir
            ed = 2 * np.pi - ed
        step = min(self.omega_r * dt, ed)
        self.gamma0 += self.dir * step
        if ed - step < 1e-12:                      # locked: allow either direction next time
            err = wrap(G - self.gamma0)
            self.dir = 1 if err >= 0 else -1
        # trailing average
        self.bsum += self.gamma0 - self.buf[self.bi]
        self.buf[self.bi] = self.gamma0
        self.bi = (self.bi + 1) % self.nwin
        g = self.bsum / self.nwin
        Glift = g + wrap(G - g)
        self.misalign = Glift - g
        if r <= self.r_t2:
            s = min(max((r - self.r_t1) / (self.r_t2 - self.r_t1), 0.0), 1.0)
            chi = 3 * s * s - 2 * s ** 3
            gc = g + chi * (Glift - g)
            a, b = pair_solve(gc, self.pair[0], self.pair[1], z[0], z[1])
            self.pair[0], self.pair[1] = a, b
            q = np.array([gc, gc + a, gc + b])
        else:
            tau, beta = self.static_tau_beta(r)
            u = self.fam.u
            base = self.theta - beta
            q = base + tau * u
            q += (Glift - (self.theta + self._c(r)))          # same lift as the director reference
            self.pair[0], self.pair[1] = q[1] - q[0], q[2] - q[0]
        return q


def run(ctrl, path, record_every=1):
    """path: iterable of target positions at the controller's dt.  Returns stats."""
    qs, errs, mis = [], [], []
    first = True
    for z in path:
        q = ctrl.reset(z) if first else ctrl.step(z)
        first = False
        fx, fy = spot(q[0], q[1], q[2])
        qs.append(q.copy()); errs.append(np.hypot(fx - z[0], fy - z[1])); mis.append(abs(ctrl.misalign))
    qs = np.array(qs)
    dt = ctrl.dt
    rate = np.abs(np.diff(qs, axis=0)) / dt
    # accelerations from a short smoothed second difference (Newton noise is ~1e-13)
    acc = np.abs(qs[4:] - 2 * qs[2:-2] + qs[:-4]) / (2 * dt) ** 2
    return dict(max_rate=rate.max(axis=0), max_acc=acc.max(axis=0), max_err=float(np.max(errs)),
                max_misalign=float(np.max(mis)), qs=qs, errs=np.array(errs))


class Target:
    """Point mass with |a| <= A, speed <= V, kept inside the native disk."""
    def __init__(self, z0, V, R, dt):
        self.z = np.array(z0, float); self.v = np.zeros(2); self.V, self.R, self.dt = V, R, dt

    def push(self, a):
        a = np.array(a, float)
        n = np.hypot(*a)
        if n > A:
            a *= A / n
        # safety: brake radially if the stopping distance to the rim is short
        r = np.hypot(*self.z)
        if r > 1e-9:
            er = self.z / r
            vr = self.v @ er
            depth = self.R - r
            if vr > 0 and vr * vr / (2 * 0.9 * A) >= depth - 2e-3 * self.V - 1e-6:
                vt_vec = self.v - vr * er
                vt = np.hypot(*vt_vec)
                at = 0.0
                a = -0.98 * A * er * np.sqrt(max(0.0, 1 - at * at))
                if vt > 1e-9:                       # centripetal need is small; keep some for it
                    pass
        v = self.v + a * self.dt
        sp = np.hypot(*v)
        if sp > self.V:
            v *= self.V / sp
        self.v = v
        self.z = self.z + self.v * self.dt
        r = np.hypot(*self.z)
        if r > self.R:
            self.z *= self.R / r
            er = self.z / self.R
            self.v -= max(0.0, self.v @ er) * er
        return self.z.copy()
