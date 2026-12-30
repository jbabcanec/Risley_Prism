"""Scenarios for the float prototype controller (proto.py).  Single thread."""
import sys

import numpy as np

from proto import A, Controller, Target, run, wrap


def unit(v):
    n = np.hypot(*v)
    return v / n if n > 1e-12 else np.zeros(2)


def tour(ctrl, seconds, seed):
    rng = np.random.default_rng(seed)
    R, V, dt = ctrl.fam.R, ctrl.V, ctrl.dt
    tgt = Target(rng.uniform(-3, 3, 2), V, R, dt)
    wp = None
    for k in range(int(seconds / dt)):
        if wp is None or np.hypot(*(wp - tgt.z)) < 0.05 or rng.random() < dt / 25:
            rr = R * np.sqrt(rng.random()) if rng.random() < 0.6 else R * (1 - 0.02 * rng.random())
            if rng.random() < 0.25:
                rr = 4.0 * rng.random()
            an = rng.uniform(0, 2 * np.pi)
            wp = rr * np.array([np.cos(an), np.sin(an)])
        vdes = V * unit(wp - tgt.z) * min(1.0, np.hypot(*(wp - tgt.z)) / 0.05)
        yield tgt.push(A * unit(vdes - tgt.v) * min(1.0, np.hypot(*(vdes - tgt.v)) / (A * dt)))


def rim_games(ctrl, seconds, seed):
    """Radial runs at the rim: approach, stop, wait, dive, with random timing and some sliding."""
    rng = np.random.default_rng(seed)
    R, V, dt = ctrl.fam.R, ctrl.V, ctrl.dt
    tgt = Target([R - 0.3, 0.0], V, R, dt)
    mode, timer, slide = "out", 0.0, 0.0
    for k in range(int(seconds / dt)):
        r = np.hypot(*tgt.z)
        er = tgt.z / r
        et = np.array([-er[1], er[0]])
        timer -= dt
        if mode == "out":
            a = A * er + slide * et
            if R - r < 1e-4 and tgt.v @ er <= 1e-9:
                mode, timer = "hold", rng.choice([0.0, 0.05, 0.2, 0.6, 2.0]) * rng.random()
        elif mode == "hold":
            a = -(tgt.v @ er) / dt * er + slide * et
            if timer <= 0:
                mode, timer = "in", rng.uniform(0.05, 2.5)
        else:
            a = -A * er + slide * et
            if timer <= 0:
                mode = "out"
                slide = rng.choice([0.0, 0.0, 0.3, -0.3, 0.8]) * A
        yield tgt.push(a)


def centre_games(ctrl, seconds, seed, rc=0.5):
    """Circle near the axis faster than the director can turn; dash out when it is most misaligned."""
    rng = np.random.default_rng(seed)
    R, V, dt = ctrl.fam.R, ctrl.V, ctrl.dt
    tgt = Target([rc, 0.0], V, R, dt)
    mode, timer, sense = "circle", 3.0, 1.0
    for k in range(int(seconds / dt)):
        r = np.hypot(*tgt.z)
        er = tgt.z / max(r, 1e-9)
        et = sense * np.array([-er[1], er[0]])
        timer -= dt
        if mode == "circle":
            vdes = V * et + 2.0 * (rc - r) * er
            a = (vdes - tgt.v) / (5 * dt)
            mis = abs(getattr(ctrl, "misalign", 0.0))
            if timer <= 0 and (mis > 2.6 or rng.random() < dt / 20):
                mode, timer = "dash", (R - rc) / V * rng.uniform(0.3, 1.0)
                swirl = rng.choice([0.0, 0.0, 1.0, -1.0])
        elif mode == "dash":
            # heading: radial, optionally swirling with/against the circle sense
            want = unit(er + 0.6 * swirl * et * (r < 4.5))
            a = A * unit(V * want - tgt.v)
            if timer <= 0 or r > R - 0.5:
                mode, timer = "home", 0.0
        else:
            vdes = V * unit(-tgt.z + rc * er)
            a = A * unit(vdes - tgt.v)
            if r < rc * 1.2:
                mode, timer, sense = "circle", rng.uniform(1.0, 6.0), rng.choice([-1.0, 1.0])
        yield tgt.push(a)


if __name__ == "__main__":
    V = float(sys.argv[1]) if len(sys.argv) > 1 else 0.18
    omega_r = float(sys.argv[2]) if len(sys.argv) > 2 else 0.22
    window = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    seconds = float(sys.argv[4]) if len(sys.argv) > 4 else 200.0
    for name, gen in (("tour", tour), ("rim", rim_games), ("centre", centre_games)):
        ctrl = Controller(V, omega_r=omega_r, window=window)
        st = run(ctrl, gen(ctrl, seconds, 7))
        print(f"{name:7s} V={V} omega_r={omega_r} window={window}: max rate {np.round(st['max_rate'], 4)} "
              f"max acc {np.round(st['max_acc'], 4)} max err {st['max_err'] * 1000:.3f} um "
              f"max misalign {st['max_misalign']:.3f}", flush=True)
