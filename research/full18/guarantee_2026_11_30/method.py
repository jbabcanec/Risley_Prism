"""Spectrum, then a few linear programs: the method the guarantee note is about.

Stage A  windowed spectrum of the timed spots -> rotor speeds, phases, tone sizes
Stage B  successive linear programs on the exact coupled model inside a shrinking box
The returned setting is only a proposal. Acceptance is always the exact replay
(yes_guarantee_2026_11_18/stock.stock_result). Nothing here reads a generating setup.
"""
import numpy as np
from scipy.optimize import linprog

import model

KAPPA0 = model.INDEX - 1
R_NOM = np.tan(np.deg2rad(3 + 53 / 60))
R_TOL = (np.tan(np.deg2rad(3 + 53 / 60 - 30 / 3600)), np.tan(np.deg2rad(3 + 53 / 60 + 30 / 3600)))
BENCH = dict(t=np.tan(np.deg2rad(0.35)), b=0.7, g=(6.0, 11.0), d=(100.0, 150.0))
STOCK = dict(t=np.tan(np.deg2rad(25.0)), b=5.0, g=(2.0, 15.0), d=(50.0, 200.0))


def hann(tau):
    return 0.5 * (1 + np.cos(np.pi * np.clip(tau, -1, 1)))


def blackman(tau):
    x = np.pi * np.clip(tau, -1, 1)
    return 0.42 + 0.5 * np.cos(x) + 0.08 * np.cos(2 * x)


class Clock:
    """Sample times mapped to tau in [-1, 1]; normalized frequency nu = 2 pi f * half span."""

    def __init__(self, times, window=hann):
        self.t = np.asarray(times, dtype=float)
        self.tc = 0.5 * (self.t[0] + self.t[-1])
        self.half = 0.5 * (self.t[-1] - self.t[0])
        self.tau = (self.t - self.tc) / self.half
        w = window(self.tau) * np.gradient(self.tau)
        self.w = w / w.sum()

    def nu(self, f):
        return 2 * np.pi * np.asarray(f) * self.half

    def hz(self, nu):
        return np.asarray(nu) / (2 * np.pi * self.half)

    def kernel(self, delta, power=0):
        delta = np.atleast_1d(delta)
        return (self.w * self.tau ** power * np.exp(1j * delta[:, None] * self.tau)).sum(axis=1)

    def spectrum(self, z, nu, power=0):
        nu = np.atleast_1d(nu)
        return (self.w * self.tau ** power * z * np.exp(-1j * nu[:, None] * self.tau)).sum(axis=1)


def stage_a(clock, z, count, nu_max, mask, step=0.05, refine=3):
    """Speeds (normalized), complex tone sizes at tc and the constant term, from the spots alone."""
    zc = z - (clock.w * z).sum()
    grid = np.arange(-nu_max, nu_max + step, step)
    power = abs(clock.spectrum(zc, grid))
    power[abs(grid) < mask] = 0
    found = []
    for _ in range(count):
        k = int(np.argmax(power))
        if power[k] <= 0:
            return None
        nu = grid[k]
        for _ in range(refine):
            ratio = clock.spectrum(zc, nu, 1)[0] / clock.spectrum(zc, nu, 0)[0]
            delta = 0.0
            for _ in range(8):
                k0, k1, k2 = (clock.kernel(delta, q)[0] for q in (0, 1, 2))
                value = (k1 / k0 - ratio).imag
                slope = (1j * k2 / k0 - 1j * k1 * k1 / (k0 * k0)).imag
                delta -= value / slope
            nu += delta
        found.append(nu)
        power[abs(grid - nu) < mask] = 0
    nus = np.array(found)
    design = np.exp(1j * clock.tau[:, None] * np.r_[0.0, nus])
    coeff = np.linalg.lstsq(design, z, rcond=None)[0]
    return nus, coeff[1:], coeff[0]


def source_lever(gap, dist):
    return model.SOURCE + 9 / model.INDEX + 2 * gap + dist


def seed(clock, nus, amps, const, slots, box):
    """A full parameter vector from the tones: wedges at nominal, launch on axis when possible."""
    order = np.argsort(-abs(amps))
    theta = np.zeros(15)
    levers = abs(amps[order]) / (KAPPA0 * R_NOM)
    down = 2 - np.asarray(slots, dtype=float)
    width = np.polyfit(down, levers, 1)[0] if len(slots) > 1 else 0.0
    gap = float(np.clip(width - 3 / model.INDEX, *box["g"]))
    dist = float(np.clip(np.mean(levers - down * (gap + 3 / model.INDEX)), *box["d"]))
    for k, slot in zip(order, slots):
        theta[slot] = clock.hz(nus[k])
        theta[3 + slot] = np.angle(amps[k])
        theta[6 + slot] = R_NOM
    centre = np.array([const.real, const.imag])
    b = np.clip(centre, -box["b"], box["b"])
    theta[9:11] = np.clip((centre - b) / source_lever(gap, dist), -box["t"], box["t"])
    theta[11:13] = b
    theta[13], theta[14] = gap, dist
    return theta


def limits(theta, slots, box, clock, trust):
    """Bounds for the linear program: the trust box cut by the class box."""
    lo, hi = np.zeros(15), np.zeros(15)
    for j in range(3):
        if j in slots:
            lo[j], hi[j] = theta[j] - clock.hz(trust["nu"]), theta[j] + clock.hz(trust["nu"])
            lo[3 + j], hi[3 + j] = theta[3 + j] - trust["p"], theta[3 + j] + trust["p"]
            lo[6 + j], hi[6 + j] = R_TOL
        else:
            lo[j] = hi[j] = theta[j]
            lo[3 + j] = hi[3 + j] = theta[3 + j]
    lo[9:11], hi[9:11] = -box["t"], box["t"]
    lo[11:13], hi[11:13] = -box["b"], box["b"]
    lo[13], hi[13] = max(box["g"][0], theta[13] - trust["g"]), min(box["g"][1], theta[13] + trust["g"])
    lo[14], hi[14] = max(box["d"][0], theta[14] - trust["d"]), min(box["d"][1], theta[14] + trust["d"])
    return lo, hi


def lp_step(theta, clock, data, lo, hi):
    """Minimize the largest linearized coordinate error over the box. Returns (theta, lp value)."""
    resid = (data - model.trace(theta, clock.t, clock.tc)).ravel()
    jac = model.jacobian(theta, clock.t, clock.tc).reshape(-1, 15)
    free = np.flatnonzero(hi > lo)
    scale = hi[free] - lo[free]
    a = jac[:, free] * scale
    ones = np.ones((len(a), 1))
    rows = np.vstack([np.hstack([a, -ones]), np.hstack([-a, -ones])])
    rhs = np.r_[resid, -resid]
    bounds = [((l - x) / s, (h - x) / s) for l, h, x, s in zip(lo[free], hi[free], theta[free], scale)]
    res = linprog(np.r_[np.zeros(len(free)), 1.0], A_ub=rows, b_ub=rhs, bounds=bounds + [(0, None)], method="highs")
    if not res.success:
        return None, np.inf
    new = theta.copy()
    new[free] = np.clip(theta[free] + res.x[:-1] * scale, lo[free], hi[free])
    return new, float(res.x[-1])


def worst(theta, clock, data):
    return float(np.max(abs(model.trace(theta, clock.t, clock.tc) - data)))


def solve(times, data, eps, slots=(0, 1, 2), box=BENCH, mask=6.0, rounds=6):
    """Return (theta or None, info). data has shape (N, 2), eps in mm."""
    clock = Clock(times)
    z = data[:, 0] + 1j * data[:, 1]
    cap_hz = 2.0 if len(slots) == 3 else 5 / 72
    tones = stage_a(clock, z, len(slots), clock.nu(cap_hz) + 2, mask)
    info = dict(lps=0, history=[], clock=clock)
    if tones is None:
        return None, info
    theta = seed(clock, *tones, slots, box)
    err = worst(theta, clock, data)
    info["seed_error"] = err
    trust = dict(nu=0.25, p=0.25, g=3.0, d=3.0)
    for _ in range(rounds):
        if err <= eps:
            break
        lo, hi = limits(theta, slots, box, clock, trust)
        new, value = lp_step(theta, clock, data, lo, hi)
        info["lps"] += 1
        if new is None:
            break
        new_err = worst(new, clock, data)
        info["history"].append((value, new_err))
        if new_err < err:
            theta, err = new, new_err
            size = max(2 * err, 1e-4)
            trust = dict(nu=min(trust["nu"], size), p=min(trust["p"], size), g=trust["g"], d=trust["d"])
        else:
            trust = dict(nu=trust["nu"] / 3, p=trust["p"] / 3, g=trust["g"], d=trust["d"])
    info["error"] = err
    return (theta if err <= eps else None), info
