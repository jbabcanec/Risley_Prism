"""Numerical cross-check (not a proof) of the certified controller.

Drives controller.py with admissible targets (speed <= V, acceleration <= 1 mm/s^2, inside
the native disk, starting at rest) and reports the largest shaft rate, shaft acceleration
and spot error it sees.  Every number must stay below the certified bound for its zone.
Single thread.

    python -B research/full18/tracking_boundary_2026_11_22/sim_check.py [seconds]
"""
import math
import sys

import numpy as np

from controller import Controller, spot
from outer_zone import PROFILE
from whole_field import DESIGN

A = 1.0


def unit(v):
    n = math.hypot(v[0], v[1])
    return v / n if n > 1e-12 else np.zeros(2)


class Target:
    """Point mass with |a| <= A and speed <= V.  Near the rim it takes over the radial
    acceleration early enough to stop exactly at the rim, so the path stays admissible."""

    def __init__(self, z0, V, R, dt):
        self.z, self.v, self.V, self.R, self.dt = np.array(z0, float), np.zeros(2), V, R, dt

    def push(self, a):
        a = np.array(a, float)
        n = math.hypot(a[0], a[1])
        if n > A:
            a *= A / n
        r = math.hypot(self.z[0], self.z[1])
        if r > 1e-9:
            er = self.z / r
            vr = float(self.v @ er)
            vt = self.v - vr * er
            depth = self.R - r
            want_r = float(a @ er) + (vt @ vt) / r            # resulting second derivative of r
            need = vr * vr / (2 * max(depth, 1e-12)) if vr > 0 else 0.0
            if need >= 0.8 * A or (depth < 1e-9 and want_r > 0):
                rdd = -min(need, 0.98 * A) if vr > 0 else min(want_r, 0.0)
                ar = rdd - (vt @ vt) / r
                at = a - float(a @ er) * er
                room = math.sqrt(max(A * A - ar * ar, 0.0))
                nt = math.hypot(at[0], at[1])
                if nt > room:
                    at *= room / nt
                a = ar * er + at
        v = self.v + a * self.dt
        sp = math.hypot(v[0], v[1])
        if sp > self.V:
            v *= self.V / sp
        self.v = v
        self.z = self.z + self.v * self.dt
        r = math.hypot(self.z[0], self.z[1])
        if r > self.R:                       # rounding guard, a few 1e-9 mm at most
            self.z *= self.R / r
            er = self.z / self.R
            self.v -= max(0.0, float(self.v @ er)) * er
        return self.z.copy()


def tour(ctrl, seconds, rng):
    R, V, dt = ctrl.R, ctrl.V, ctrl.dt
    start = rng.uniform(0, 2 * math.pi)
    tgt = Target(6.0 * np.array([math.cos(start), math.sin(start)]), V, R, dt)
    wp = None
    for _ in range(int(seconds / dt)):
        if wp is None or math.hypot(*(wp - tgt.z)) < 0.03 or rng.random() < dt / 40:
            kind = rng.random()
            rr = R * math.sqrt(rng.random()) if kind < 0.4 else (R * (1 - 0.003 * rng.random()) if kind < 0.7 else 5.0 * rng.random())
            an = rng.uniform(0, 2 * math.pi)
            wp = rr * np.array([math.cos(an), math.sin(an)])
        vdes = V * unit(wp - tgt.z) * min(1.0, math.hypot(*(wp - tgt.z)) / 0.02)
        dv = vdes - tgt.v
        yield tgt.push(A * unit(dv) * min(1.0, math.hypot(*dv) / (A * dt)))


def trapezoid(dist, vcap, acc):
    """Rest-to-rest displacement profile with speed <= vcap and acceleration <= acc."""
    D, sgn = abs(dist), (1.0 if dist >= 0 else -1.0)
    if D == 0:
        return 0.0, (lambda t: 0.0)
    if D <= vcap * vcap / acc:
        t1 = math.sqrt(D / acc)
        T = 2 * t1
        return T, (lambda t: sgn * (0.5 * acc * t * t if t <= t1 else D - 0.5 * acc * (T - t) ** 2))
    t1 = vcap / acc
    tc = (D - vcap * vcap / acc) / vcap
    T = 2 * t1 + tc
    def f(t):
        if t <= t1:
            return sgn * 0.5 * acc * t * t
        if t <= t1 + tc:
            return sgn * (0.5 * acc * t1 * t1 + vcap * (t - t1))
        return sgn * (D - 0.5 * acc * (T - t) ** 2)
    return T, f


def _moves(rng, pick, vcap, acc, start):
    """Endless rest-to-rest moves between random values, with random holds (possibly none)."""
    pos, t0 = start, 0.0
    T, f, base = 0.0, (lambda t: 0.0), start
    hold = 0.0
    def value(t):
        nonlocal pos, t0, T, f, base, hold
        while t - t0 > T + hold:
            t0 += T + hold
            base = pos
            nxt = pick(rng)
            T, f = trapezoid(nxt - base, vcap, acc)
            pos = nxt
            hold = rng.choice([0.0, 0.0, 0.1, 0.5, 2.0]) * rng.random()
        return base + f(min(t - t0, T))
    return value


def rim_games(ctrl, seconds, rng):
    """Admissible rim runs: depth moves rest to rest between the rim and random depths
    (acceleration 0.9 A, speed 0.9 V), with a slow independent slide along the rim."""
    R, V, dt = ctrl.R, ctrl.V, ctrl.dt
    def pick_depth(r):
        k = r.random()
        return 0.0 if k < 0.45 else (r.uniform(0.0, 0.03) if k < 0.6 else (r.uniform(0.03, 0.4) if k < 0.85 else r.uniform(0.4, 2.0)))
    depth = _moves(rng, pick_depth, 0.9 * V, 0.9 * A, 0.2)
    angle = _moves(rng, lambda r: r.uniform(-0.5, 0.5), 0.4 * V / R, 0.25 * A / R, 0.0)
    for k in range(int(seconds / dt)):
        t = k * dt
        r, th = R - depth(t), angle(t)
        yield np.array([r * math.cos(th), r * math.sin(th)])


def centre_games(ctrl, seconds, rng, rc=0.35):
    """Circle near the axis faster than the director turns; break away when it is worst aligned."""
    R, V, dt = ctrl.R, ctrl.V, ctrl.dt
    tgt = Target([rc, 0.0], V, R, dt)
    mode, timer, sense, swirl = "circle", 3.0, 1.0, 0.0
    for _ in range(int(seconds / dt)):
        r = math.hypot(*tgt.z)
        er = tgt.z / max(r, 1e-9)
        et = sense * np.array([-er[1], er[0]])
        timer -= dt
        if mode == "circle":
            vdes = V * et + 2.0 * (rc - r) * er
            a = (vdes - tgt.v) / (5 * dt)
            if timer <= 0 and (abs(getattr(ctrl, "misalign", 0.0)) > 2.7 or rng.random() < dt / 15):
                mode, timer = "dash", rng.uniform(15.0, 45.0)
                swirl = rng.choice([0.0, 0.0, 1.0, -1.0, 0.5, -0.5])
        elif mode == "dash":
            want = unit(er + swirl * et * (r < 4.5))
            a = A * unit(V * want - tgt.v)
            if timer <= 0 or r > 6.0:
                mode = "home"
        else:
            a = A * unit(V * unit(-tgt.z + rc * er) - tgt.v)
            if r < rc * 1.2:
                mode, timer, sense = "circle", rng.uniform(1.0, 8.0), rng.choice([-1.0, 1.0])
        yield tgt.push(a)


def run(ctrl, path):
    qs, errs, radii = [], [], []
    first = True
    path = np.array(list(path))
    ctrl.path_acc = float((np.linalg.norm(path[2:] - 2 * path[1:-1] + path[:-2], axis=1) / ctrl.dt ** 2).max())
    ctrl.path_speed = float((np.linalg.norm(path[1:] - path[:-1], axis=1) / ctrl.dt).max())
    for z in path:
        q = ctrl.reset(z) if first else ctrl.step(z)
        first = False
        fx, fy = spot(q[0], q[1], q[2])
        qs.append(q)
        errs.append(max(abs(fx - z[0]), abs(fy - z[1])))
        radii.append(math.hypot(z[0], z[1]))
    qs, radii = np.array(qs), np.array(radii)
    dt = ctrl.dt
    rate = np.abs(qs[2:] - qs[:-2]) / (2 * dt)
    acc = np.abs(qs[4:] - 2 * qs[2:-2] + qs[:-4]) / (2 * dt) ** 2
    zone = lambda lo, hi, arr, off: float(arr[(radii[off:len(arr) + off] >= lo) & (radii[off:len(arr) + off] < hi)].max(initial=0.0))
    cuts = [("director zone", 0.0, ctrl.r_t1), ("taper", ctrl.r_t1, ctrl.r_t2), ("outer zone", ctrl.r_t2, 99.0)]
    return {name: dict(rate=zone(lo, hi, rate, 1), acc=zone(lo, hi, acc, 2)) for name, lo, hi in cuts}, float(np.max(errs))


if __name__ == "__main__":
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 400.0
    params = {k: float(v) for k, v in DESIGN.items()}
    total = {}
    worst_err = 0.0
    for name, gen in (("tour", tour), ("rim", rim_games), ("centre", centre_games)):
        ctrl = Controller(profile=PROFILE, **params)
        zones, err = run(ctrl, gen(ctrl, seconds, np.random.default_rng(20261122)))
        worst_err = max(worst_err, err)
        print(f"{name:7s}", {z: {k: round(v, 4) for k, v in d.items()} for z, d in zones.items()},
              f"max coordinate error {err * 1000:.3f} um | target speed {ctrl.path_speed:.4f} accel {ctrl.path_acc:.4f}", flush=True)
        for z, d in zones.items():
            t = total.setdefault(z, dict(rate=0.0, acc=0.0))
            t["rate"], t["acc"] = max(t["rate"], d["rate"]), max(t["acc"], d["acc"])
    print("largest seen per zone:", {z: {k: round(v, 4) for k, v in d.items()} for z, d in total.items()},
          f"error {worst_err * 1000:.3f} um")
