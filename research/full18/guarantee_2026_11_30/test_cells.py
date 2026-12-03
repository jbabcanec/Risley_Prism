"""Check of the cell tests of the joint stage (Lemmas 13, 14, 16) against errors of full size.

For random bench settings with close speeds, the spots are traced exactly and an error of exactly
+-eps is added to every coordinate (no rounding, so the generating setting fits with nothing to
spare). The signs are first random, then chosen against the test: aligned with the trial vector
that came closest to dropping the cell, three times over. At every cell size used by the stage,
the cell that contains the generating setting must survive both tests, its tone disks must contain
the true total tones, and its constant disk the true constant.

    python -B test_cells.py [COUNT]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys

import numpy as np

import certified
import chart
import joint
import model
from evidence_close import draw_close
from test_modes import torus

EPS = 0.010
CLS = certified.BENCH


def total_tones(truth):
    """c_tot and the three total tones of a chart point, by quadrature on the rotor torus."""
    vals, _ = torus(truth, 12)
    coeff = np.fft.fftn(vals) / 12 ** 3
    return coeff[0, 0, 0], np.array([coeff[1, 0, 0], coeff[0, 1, 0], coeff[0, 0, 1]])


def worst_vector(stage, cols, noise):
    """The trial vector with the largest value of the test, for one cell."""
    z, n = stage.z, stage.n
    conj = cols.conj()
    gram = conj @ cols.transpose(0, 2, 1) / n
    rhs = conj @ z / n
    best, pick = -np.inf, None
    for ridge in joint.RIDGES:
        lam = np.full(cols.shape[1], ridge * noise * noise)
        lam[list(joint.FREE)] = 1e-11
        x = np.linalg.solve(gram + np.diag(lam)[None], rhs[..., None])
        r = z[None, :] - (x.transpose(0, 2, 1) @ cols)[:, 0, :]
        value = float(abs(r.conj() @ z)[0] / n - abs(conj @ r[:, :, None])[0, :, 0].sum() / n - noise * abs(r).mean())
        if value > best:
            best, pick = value, r[0]
    return best, pick


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    rng = np.random.default_rng(20261204)
    checks = dropped = disk_miss = 0
    closest = -np.inf
    for trial in range(count):
        t, _, th, gap, kind = draw_close(rng)
        clock = certified.Clock(t)
        truth = chart.from_native(th, clock.half)
        exact = model.trace(th, t, clock.tc)
        clean = exact[:, 0] + 1j * exact[:, 1]
        c_tot, alpha = total_tones(truth)
        order = np.argsort(truth[:3])
        speeds = truth[:3][order]
        err = EPS * (rng.choice([-1.0, 1.0], len(t)) + 1j * rng.choice([-1.0, 1.0], len(t)))
        for attack in range(4):
            stage = joint.Joint(clock, clean + err, EPS, CLS)
            target = None
            for level in range(joint.LEVELS + 1):
                h = joint.H0 / 2 ** level
                key = np.round(speeds / (2 * h)) * 2 if level == 0 else 2 * np.floor(speeds / (2 * h)) + 1
                cell = key[None, :].astype(int)
                assert np.all(abs(cell[0] * h - speeds) <= h + 1e-12)
                for sharp in (False, True):
                    cols, noise = stage.columns(cell * h, h, sharp)
                    value, r = worst_vector(stage, cols, noise)
                    checks += 1
                    closest = max(closest, value)
                    if value > 0:
                        dropped += 1
                        print("DROPPED", trial, attack, level, sharp, value)
                    ok, centre, radius = stage.admissible(cols, noise)
                    want = np.r_[c_tot, alpha[order]]
                    if not ok[0] or np.any(abs(centre[0] - want) > radius[0] + 1e-12):
                        disk_miss += 1
                        print("DISK", trial, attack, level, sharp, abs(centre[0] - want), radius[0])
                    if sharp and level == joint.LEVELS:
                        target = r
            # next attack: errors of full size aligned with the last trial vector
            err = EPS * (np.sign(target.real) + 1j * np.sign(target.imag))
            err[err.real == 0] += EPS
            err[err.imag == 0] += 1j * EPS
    print(count, "settings, 4 error patterns each:", checks, "cell tests;", dropped, "true cells dropped;",
          disk_miss, "disks missing the true tone; largest test value %.3e (must be <= 0)" % closest)
