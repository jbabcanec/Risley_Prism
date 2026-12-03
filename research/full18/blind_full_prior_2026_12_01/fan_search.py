"""Speeds and start angles from the fan law alone, with a proof and without any optics.

The fan law (fan_law.py): at every exposure the spot, seen from the beam offset b, lies in the
fan spanned by the launch direction and the three wedge directions. A fan narrower than half a
turn that does not contain the measured direction is impossible, whatever the wedge angles, the
glass and the distances are.

A cell is a box of wedge speeds, wedge directions at time zero and launch direction:
    f1 <= f2 <= f3 (turns per second), th1, th2, th3 (direction of each wedge's thick side at
    t = 0, radians), psi (direction of the launch tilt).
For a cell every wedge direction at exposure k is known up to a half width, so the fan of every
setting in the cell lies inside an outer fan. If at one exposure the outer fan is narrower than
half a turn and the measured spot is outside it by more than the slack, NO setting with speeds
and directions in the cell fits the scan, for any optics. The slack covers the unknown offset
(up to 5 mm per coordinate) and the tolerance: a spot at distance R from the origin is known in
direction to within asin(sqrt(2)(5 + eps)/R).

The search starts from cells that cover the whole prior, throws out every cell that fails at
some exposure, halves the rest and repeats. What is left at the end is a proved statement:
every setting of the prior that fits the scan has its speeds in one of the remaining cells.

    python -B fan_search.py [seed] [index]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import itertools
import sys
import time

import numpy as np

TWO_PI = 2 * np.pi
TIMES = np.arange(200) / 20
OFFSET = 5.0                    # prior limit of the beam offset per coordinate, mm
CAP = 6_000_000                 # more cells than this: give up, nothing is claimed


def excluded(cells, times, beta, gamma, block=12, chunk=40000):
    """True for every cell that some exposure rules out. cells = (fc, fw, tc, tw, pc, pw):
    centres and half widths of speeds (M,3), wedge directions (M,3) and launch direction (M,)."""
    fc, fw, tc, tw, pc, pw = cells
    m = len(pc)
    out = np.zeros(m, bool)
    for lo in range(0, m, chunk):
        idx = np.arange(lo, min(lo + chunk, m))
        for k0 in range(0, len(times), block):
            if len(idx) == 0:
                break
            t = times[k0:k0 + block]
            centre = np.empty((len(idx), len(t), 4))
            half = np.empty_like(centre)
            centre[:, :, :3] = tc[idx][:, None, :] + TWO_PI * fc[idx][:, None, :] * t[None, :, None]
            half[:, :, :3] = tw[idx][:, None, :] + TWO_PI * fw[idx][:, None, :] * abs(t)[None, :, None]
            centre[:, :, 3] = pc[idx][:, None]
            half[:, :, 3] = pw[idx][:, None]
            start = centre - half
            # smallest arc that contains the four arcs: it begins at the start of one of them
            rel = np.mod(start[:, :, None, :] - start[:, :, :, None], TWO_PI) + 2 * half[:, :, None, :]
            length = rel.max(axis=3)                                   # arc beginning at start j
            j = length.argmin(axis=2)
            arc = np.take_along_axis(length, j[:, :, None], axis=2)[:, :, 0]
            begin = np.take_along_axis(start, j[:, :, None], axis=2)[:, :, 0]
            g = gamma[k0:k0 + block][None, :]
            informative = (arc + 2 * g < np.pi - 1e-9) & np.isfinite(g)
            off = np.mod(beta[k0:k0 + block][None, :] - (begin - g), TWO_PI)
            bad = informative & (off > arc + 2 * g + 1e-9)
            hit = bad.any(axis=1)
            out[idx[hit]] = True
            idx = idx[~hit]
    return out


def first_cells(any_start=False):
    """Cells covering the whole prior: speeds in sorted order."""
    fgrid = -3.25 + 0.5 * np.arange(14)
    trios = np.array(list(itertools.combinations_with_replacement(fgrid, 3)))
    if any_start:
        tgrid = (np.arange(16) + 0.5) * TWO_PI / 16
        thalf = TWO_PI / 32
    else:                                   # the original prior: within 18 degrees of the x axis, either sign of the wedge
        tgrid = np.deg2rad([-9.0, 9.0, 171.0, 189.0])
        thalf = np.deg2rad(9.0)
    thetas = np.array(list(itertools.product(tgrid, repeat=3)))
    pgrid = (np.arange(16) + 0.5) * TWO_PI / 16
    a, b, c = np.meshgrid(np.arange(len(trios)), np.arange(len(thetas)), np.arange(len(pgrid)), indexing="ij")
    a, b, c = a.ravel(), b.ravel(), c.ravel()
    m = len(a)
    return (trios[a], np.full((m, 3), 0.25), thetas[b], np.full((m, 3), thalf), pgrid[c], np.full(m, TWO_PI / 32))


def split(cells, speeds=True, angles=False, launch=False):
    fc, fw, tc, tw, pc, pw = cells
    if speeds:
        parts = []
        for s in itertools.product((-0.5, 0.5), repeat=3):
            nf = fc + np.array(s) * fw
            parts.append((nf, fw / 2, tc, tw, pc, pw))
        fc, fw, tc, tw, pc, pw = (np.concatenate([p[i] for p in parts]) for i in range(6))
        keep = (fc[:, 0] - fw[:, 0] <= fc[:, 1] + fw[:, 1]) & (fc[:, 1] - fw[:, 1] <= fc[:, 2] + fw[:, 2])
        fc, fw, tc, tw, pc, pw = fc[keep], fw[keep], tc[keep], tw[keep], pc[keep], pw[keep]
    if angles:
        parts = []
        for s in itertools.product((-0.5, 0.5), repeat=3):
            parts.append((fc, fw, tc + np.array(s) * tw, tw / 2, pc, pw))
        fc, fw, tc, tw, pc, pw = (np.concatenate([p[i] for p in parts]) for i in range(6))
    if launch:
        fc, fw, tc, tw = (np.concatenate([v, v]) for v in (fc, fw, tc, tw))
        pc, pw = np.concatenate([pc - pw / 2, pc + pw / 2]), np.concatenate([pw / 2, pw / 2])
    return fc, fw, tc, tw, pc, pw


def search(data, eps=0.010, any_start=False, say=None, truth=None, levels=9):
    """data: N x 2 spots in mm on the clock TIMES. Returns (cells or None, report).
    truth = (speeds, wedge directions at t = 0, launch direction) is used only to check, in
    tests, that the cell of the true setting is never thrown out."""
    z = data[:, 0] + 1j * data[:, 1]
    radius = abs(z)
    slack = np.sqrt(2) * (OFFSET + eps)
    beta = np.angle(z)
    gamma = np.where(radius > slack * 1.0001, np.arcsin(np.minimum(1.0, slack / np.maximum(radius, 1e-12))), np.inf)
    cells = first_cells(any_start)
    report = dict(levels=[], informative_exposures=int(np.isfinite(gamma).sum()))
    start = time.perf_counter()
    for level in range(levels):
        fw = float(cells[1].max())
        window = TIMES <= max(0.3, 0.5 / (TWO_PI * fw))
        bad = excluded(cells, TIMES[window], beta[window], gamma[window])
        cells = tuple(c[~bad] for c in cells)
        if truth is not None:
            inside = np.ones(len(cells[4]), bool)
            order = np.argsort(truth[0])
            for i in range(3):
                inside &= abs(cells[0][:, i] - truth[0][order[i]]) <= cells[1][:, i] + 1e-12
                inside &= abs(np.angle(np.exp(1j * (cells[2][:, i] - truth[1][order[i]])))) <= cells[3][:, i] + 1e-12
            if truth[2] is not None:
                inside &= abs(np.angle(np.exp(1j * (cells[4] - truth[2])))) <= cells[5] + 1e-12
            report["truth_kept"] = bool(inside.any())
            if not inside.any():
                report["truth_lost_at_level"] = level
        info = dict(level=level, speed_half_width=fw, exposures=int(window.sum()), tested=int(len(bad)), kept=int((~bad).sum()),
                    seconds=round(time.perf_counter() - start, 1))
        report["levels"].append(info)
        if say:
            say(info)
        if len(cells[4]) == 0:
            return cells, report
        if level == levels - 1:
            break
        grow = 8 * (8 if level % 2 == 1 else 1) * (2 if level % 2 == 0 else 1)
        if len(cells[4]) * grow > CAP:
            report["stopped"] = "too many cells (%d); nothing is claimed" % len(cells[4])
            return None, report
        cells = split(cells, speeds=True, angles=level % 2 == 1, launch=level % 2 == 0)
    return cells, report


def clusters(cells, tol=0.02):
    """Groups of remaining cells whose speed boxes are close: (centre speeds, number of cells)."""
    fc = cells[0]
    groups = []
    for row in fc:
        for g in groups:
            if np.all(abs(g[0] - row) < tol):
                g[1].append(row)
                break
        else:
            groups.append([row, [row]])
    return [(np.mean(g[1], axis=0), len(g[1])) for g in groups]


if __name__ == "__main__":
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from diagnose import scans
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261203
    want = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for index, native, x, data in scans(seed, want + 1):
        if index != want:
            continue
        sign = np.where(native[3:6] < 0, np.pi, 0.0)
        truth = (native[:3], np.deg2rad(native[6:9]) + sign, float(np.arctan2(native[15], native[14])))
        print("true speeds", np.round(np.sort(native[:3]), 4), "wedges", np.round(native[3:6], 1), "tilt", np.round(native[14:16], 1))
        cells, rep = search(data, say=print, truth=truth)
        print("truth kept:", rep.get("truth_kept"), rep.get("stopped", ""))
        if cells is not None:
            for centre, count in clusters(cells)[:12]:
                print("   remaining speeds near", np.round(centre, 4), "cells", count)
