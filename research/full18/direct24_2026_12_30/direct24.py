"""Direct solver for three general wedges in the coordinates the scan can see.

cubic_theory.md shows that a scan carries the 24 numbers in three groups:

    11 big ones      three speeds, three arrows A_j (6), center c (2)            millimetres
    10 middle ones   three shape numbers (6), screen distance, gap g, offset p (2)    about 100 um
     3 faint ones    the three glass indices                                      a few um or less

The solver uses those 24 numbers as its unknowns in place of the slopes. The lines of the middle
group are, to third order, linear in kappa_j / L_j and in 1 / d^2, so the shape numbers are kept as
100 kappa_j / L_j and the distance as (100 / d)^2. The map to the setup is explicit (to_setup
below). Then:

    1. The three strongest lines of the scan give speeds, arrows and center (read_speeds).
    2. For each of the six prism orders, one start: arrows and center as read, each prism symmetric
       (its wedge shared equally by the two faces), gap and glass at mid-range, offset zero, and
       the screen at the far end of its range. Far means the prisms need the least bend to draw
       the same circles, so the light passes at the start whatever the scan. Newton steps on the
       11 big numbers, then on the 21 visible ones, with the glass held at mid-range.
    3. The order with the smallest misfit is kept. The other five are reported with theirs.
    4. The glass is released and the Newton steps continue on all 24 numbers.

No other starts, no random numbers. Every step solves one linear least-squares problem.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import itertools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "recover24_2026_12_29"))
import model24                                           # noqa: E402

H, L0 = model24.H, model24.L0
NAMES = (["N1", "N2", "N3"] + ["A%d%s" % (j, c) for j in (1, 2, 3) for c in "xy"] + ["cx", "cy"]
         + ["shape%d%s" % (j, c) for j in (1, 2, 3) for c in "xy"] + ["(100/d)^2", "g", "px", "py", "n1", "n2", "n3"])
BIG, MIDDLE, GLASS = list(range(0, 11)), list(range(11, 21)), [21, 22, 23]
BEGIN = dict(far=(100 / 200) ** 2, g=8.5, n=1.5)           # far screen, middle gap, middle glass


def to_setup(y):
    """The 24 setup numbers of model24 from the 24 visible coordinates. Works on complex steps."""
    y = np.asarray(y)
    x = np.zeros(y.shape, dtype=y.dtype)
    d, g, n = 100 / np.sqrt(y[..., 17]), y[..., 18], [y[..., 21], y[..., 22], y[..., 23]]
    lever = [d + 2 * g + H / n[1] + H / n[2], d + g + H / n[2], d]
    straight = L0 + H / n[0] + lever[0]                   # length that carries the incident slope
    x[..., 0:3] = y[..., 0:3]
    for j in range(3):
        for c in (0, 1):
            arrow, kappa = y[..., 3 + 2 * j + c], y[..., 11 + 2 * j + c] * lever[j] / 100
            wedge = (arrow / (n[j] - 1) + H * kappa / (n[j] + 1)) / (lever[j] + H / (n[j] + 1))
            entrance = (kappa - wedge) * n[j] / (n[j] + 1)
            x[..., 3 + 2 * j + c], x[..., 9 + 2 * j + c] = entrance, entrance + wedge
    x[..., 15], x[..., 16], x[..., 17] = n
    x[..., 18], x[..., 19] = d, g
    for c in (0, 1):
        x[..., 20 + c] = (y[..., 9 + c] - y[..., 19 + c]) / straight
        x[..., 22 + c] = y[..., 19 + c]
    return x


def from_setup(x):
    """The visible coordinates of a setup, by the first-order formulas (inverse of to_setup)."""
    x = np.asarray(x, float)
    y = np.zeros(24)
    n, d, g = x[15:18], x[18], x[19]
    lever = np.array([d + 2 * g + H / n[1] + H / n[2], d + g + H / n[2], d])
    y[0:3] = x[0:3]
    for j in range(3):
        a, w = x[3 + 2 * j: 5 + 2 * j], x[9 + 2 * j: 11 + 2 * j] - x[3 + 2 * j: 5 + 2 * j]
        y[3 + 2 * j: 5 + 2 * j] = (n[j] - 1) * (lever[j] * w - H / n[j] * a)
        y[11 + 2 * j: 13 + 2 * j] = (w + (1 + 1 / n[j]) * a) * 100 / lever[j]
    y[9:11] = x[22:24] + (L0 + H / n[0] + lever[0]) * x[20:22]
    y[17], y[18], y[19:21], y[21:24] = (100 / d) ** 2, g, x[22:24], n
    return y


def spots(y):
    return model24.forward_batch(to_setup(np.asarray(y)[None, :]))[:, 0]


def jacobian(y):
    return model24.forward_batch(to_setup(np.asarray(y, float) + 1e-22j * np.eye(24))).imag / 1e-22


def rms(r):
    return 1000 * float(np.sqrt(np.mean(r ** 2)))


def newton(y, target, free, steps=40, stop=1e-3, trail=None):
    """Newton steps (linear least squares on the ray trace) in the chosen coordinates.
    A step is halved while it does not lower the misfit. Stops when a step gains less than `stop`."""
    y = np.asarray(y, float).copy()
    r = spots(y) - target
    size = rms(r)
    if trail is not None:
        trail.append((size, y.copy()))
    for _ in range(steps):
        J = jacobian(y)[:, free]
        cols = np.linalg.norm(J, axis=0)
        step = -np.linalg.lstsq(J / cols, r, rcond=1e-14)[0] / cols
        done = True
        for half in range(12):
            trial = y.copy()
            trial[free] += step * 0.5 ** half
            new = spots(trial) - target
            value = rms(new) if np.isfinite(new).all() else np.inf
            if value < size:
                gain = 1 - value / size
                y, r, size, done = trial, new, value, gain < stop
                break
        if trail is not None and not done:
            trail.append((size, y.copy()))
        if done:
            break
    return y, size


def read_speeds(z, count=3):
    """The `count` strongest lines of the scan. Each new line is found as the highest peak of what
    is left (Hann window), then all speeds found so far are refined together by Newton steps on
    the sum-of-circles model."""
    t = model24.TIMES
    grid = np.fft.fftfreq(8192, 0.05)
    window = np.hanning(len(z))
    speeds, left = np.zeros(0), z - z.mean()
    for _ in range(count):
        speeds = np.r_[speeds, grid[np.argmax(abs(np.fft.fft(left * window, 8192)))]]
        for _ in range(12):
            basis = np.exp(2j * np.pi * t[:, None] * np.r_[0.0, speeds])
            w = np.linalg.lstsq(basis, z, rcond=1e-10)[0]
            left = z - basis @ w
            move = np.c_[basis, 2j * np.pi * t[:, None] * basis[:, 1:] * w[1:]]
            real = np.block([[move.real, -move.imag], [move.imag, move.real]])
            k, m = len(speeds), move.shape[1]
            keep = list(range(m)) + list(range(m, m + k + 1))   # speeds are real: drop their imaginary parts
            step = np.linalg.lstsq(real[:, keep], np.r_[left.real, left.imag], rcond=1e-10)[0][k + 1: m]
            speeds = speeds + step
            if np.max(abs(step)) < 1e-10:
                break
    return speeds


def read_main_lines(z, speeds):
    """Center and the three arrows at the given speeds, by linear least squares."""
    basis = np.exp(2j * np.pi * model24.TIMES[:, None] * np.r_[0.0, speeds])
    w = np.linalg.lstsq(basis, z, rcond=1e-10)[0]
    return w[0], w[1:4]


def start(center, speeds, arrows, order):
    j = list(order)
    y = np.zeros(24)
    y[0:3] = np.asarray(speeds)[j]
    y[3:9] = np.c_[arrows[j].real, arrows[j].imag].ravel()
    y[9:11] = center.real, center.imag
    n = BEGIN["n"]
    y[17], y[18], y[21:24] = BEGIN["far"], BEGIN["g"], n
    lever = 100 / np.sqrt(BEGIN["far"]) + np.array([2, 1, 0]) * (BEGIN["g"] + H / n)
    wedge = arrows[j] / ((n - 1) * (lever + H / (2 * n)))
    shape = (wedge - (1 + 1 / n) * wedge / 2) * 100 / lever         # entrance slope = minus half the wedge
    y[11:17] = np.c_[shape.real, shape.imag].ravel()
    return y


def solve(data, speeds, trails=None):
    """Everything after the speeds. Returns the order table, the 21-number answer and the 24-number answer."""
    data = np.asarray(data, float)
    target, z = data.ravel(), data[:, 0] + 1j * data[:, 1]
    center, arrows = read_main_lines(z, speeds)
    table = []
    with np.errstate(all="ignore"):
        for order in itertools.permutations(range(3)):
            trail = []
            y, size = newton(start(center, speeds, arrows, order), target, BIG, stop=0.3, trail=trail)
            y, size = newton(y, target, BIG + MIDDLE, trail=trail)
            table.append((size, order, y, trail))
        table.sort(key=lambda row: row[0])
        trail = []
        y24, size24 = newton(table[0][2], target, BIG + MIDDLE + GLASS, stop=1e-3, trail=trail)
    if trails is not None:
        trails.append(trail)
    return table, (y24, size24)
