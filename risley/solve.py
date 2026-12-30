"""From spots to setup.

A scan carries the 24 numbers in three layers (docs/method.md):

    11 large     three speeds, three arrows, the center of the pattern
    10 small     how each wedge is shared by its two faces, screen distance, gap, beam position
     3 faint     the three glass indices

The solver uses these as its unknowns in place of the face slopes and reads them in this order.
Every step is one linear least-squares problem on the exact ray trace. There are no random numbers
and one starting point per prism order.
"""
import itertools
from dataclasses import dataclass, field

import numpy as np

from .model import LAUNCH, light_passes, trace

LARGE, SMALL, GLASS = list(range(0, 11)), list(range(11, 21)), [21, 22, 23]


# ------------------------------------------------------------ the numbers a scan shows
#
#   0-2    speeds            3-8    arrows A_j              9-10   center
#   11-16  shapes / lever    17     1 / screen distance^2   18     gap     19-20  beam position
#   21-23  glass

def _levers(n, d, g):
    """Distance from each prism to the screen, glass counted with 1 / index."""
    return [d + 2 * g + 1 / n[1] + 1 / n[2], d + g + 1 / n[2], d]


def to_setup(y):
    """The 24 numbers of model.py from the 24 visible ones. Works on complex steps."""
    y = np.asarray(y)
    x = np.zeros(y.shape, dtype=y.dtype)
    d, g, n = 1 / np.sqrt(y[..., 17]), y[..., 18], [y[..., 21], y[..., 22], y[..., 23]]
    lever = _levers(n, d, g)
    x[..., 0:3] = y[..., 0:3]
    for j in range(3):
        for c in (0, 1):
            arrow, shape = y[..., 3 + 2 * j + c], y[..., 11 + 2 * j + c] * lever[j]
            wedge = (arrow / (n[j] - 1) + shape / (n[j] + 1)) / (lever[j] + 1 / (n[j] + 1))
            entrance = (shape - wedge) * n[j] / (n[j] + 1)
            x[..., 3 + 2 * j + c], x[..., 9 + 2 * j + c] = entrance, entrance + wedge
    x[..., 15], x[..., 16], x[..., 17] = n
    x[..., 18], x[..., 19] = d, g
    for c in (0, 1):
        x[..., 20 + c] = (y[..., 9 + c] - y[..., 19 + c]) / (LAUNCH + 1 / n[0] + lever[0])
        x[..., 22 + c] = y[..., 19 + c]
    return x


def to_visible(x):
    """Inverse of to_setup."""
    x = np.asarray(x, float)
    y = np.zeros(24)
    n, d, g = x[15:18], x[18], x[19]
    lever = _levers(n, d, g)
    y[0:3] = x[0:3]
    for j in range(3):
        entrance = x[3 + 2 * j: 5 + 2 * j]
        wedge = x[9 + 2 * j: 11 + 2 * j] - entrance
        y[3 + 2 * j: 5 + 2 * j] = (n[j] - 1) * (lever[j] * wedge - entrance / n[j])
        y[11 + 2 * j: 13 + 2 * j] = (wedge + (1 + 1 / n[j]) * entrance) / lever[j]
    y[9:11] = x[22:24] + (LAUNCH + 1 / n[0] + lever[0]) * x[20:22]
    y[17], y[18], y[19:21], y[21:24] = 1 / d ** 2, g, x[22:24], n
    return y


class Scan:
    """The spots, one per exposure, with the ray trace in the visible numbers."""

    def __init__(self, points):
        self.points = np.asarray(points, float)
        self.target = self.points.ravel()
        self.times = np.arange(len(self.points))

    def miss(self, y):
        return trace(to_setup(np.asarray(y)[None, :]), self.times)[0][:, 0] - self.target

    def derivative(self, y):
        return trace(to_setup(np.asarray(y, float) + 1e-22j * np.eye(24)), self.times)[0].imag / 1e-22


# ------------------------------------------------------------ reading the large numbers

def read_speeds(points, count=3):
    """The strongest lines of the spectrum: signed speeds in turns per exposure.

    Each new line is the highest peak of what is left. All lines found so far are then refined
    together as a sum of circles. A prism so weak that its circle is smaller than the small lines
    of the other two is not found this way.
    """
    z = points[:, 0] + 1j * points[:, 1]
    t = np.arange(len(z))
    size = max(8192, 8 * len(z))
    grid, window = np.fft.fftfreq(size), np.hanning(len(z))
    speeds, left = np.zeros(0), z - z.mean()
    for _ in range(count):
        speeds = np.r_[speeds, grid[np.argmax(abs(np.fft.fft(left * window, size)))]]
        for _ in range(12):
            circles = np.exp(2j * np.pi * t[:, None] * np.r_[0.0, speeds])
            w = np.linalg.lstsq(circles, z, rcond=1e-10)[0]
            left = z - circles @ w
            move = np.c_[circles, 2j * np.pi * t[:, None] * circles[:, 1:] * w[1:]]
            real = np.block([[move.real, -move.imag], [move.imag, move.real]])
            k, m = len(speeds), move.shape[1]
            keep = list(range(m)) + list(range(m, m + k + 1))        # a speed is real
            step = np.linalg.lstsq(real[:, keep], np.r_[left.real, left.imag], rcond=1e-10)[0][k + 1: m]
            speeds = speeds + step
            if np.max(abs(step)) < 1e-12:
                break
    return speeds


def _start(points, speeds, order, far, gap, glass):
    """Circles as read, symmetric prisms, middle gap and glass, and the screen at its far end.
    Far means the prisms need the least bend to draw the same circles, so the light passes."""
    z = points[:, 0] + 1j * points[:, 1]
    circles = np.exp(2j * np.pi * np.arange(len(z))[:, None] * np.r_[0.0, speeds])
    w = np.linalg.lstsq(circles, z, rcond=1e-10)[0]
    center, arrow = w[0], w[1:4][list(order)]
    y = np.zeros(24)
    y[0:3] = np.asarray(speeds)[list(order)]
    y[3:9] = np.c_[arrow.real, arrow.imag].ravel()
    y[9:11] = center.real, center.imag
    y[17], y[18], y[21:24] = 1 / far ** 2, gap, glass
    lever = far + np.array([2, 1, 0]) * (gap + 1 / glass)
    wedge = arrow / ((glass - 1) * (lever + 1 / (2 * glass)))
    shape = wedge * (1 - (1 + 1 / glass) / 2) / lever
    y[11:17] = np.c_[shape.real, shape.imag].ravel()
    return y


# ------------------------------------------------------------ Newton steps

def rms(r):
    return float(np.sqrt(np.mean(r ** 2)))


def newton(scan, y, free, stop=1e-3, steps=40):
    """Least-squares Newton steps on the numbers listed in `free`. A step is halved while it does
    not lower the misfit. Ends when a step gains less than `stop`. Returns the numbers, the RMS
    misfit and the misfit after every step."""
    y = np.asarray(y, float).copy()
    r = scan.miss(y)
    trail = [rms(r)]
    for _ in range(steps):
        J = scan.derivative(y)[:, free]
        size = np.linalg.norm(J, axis=0)
        step = -np.linalg.lstsq(J / size, r, rcond=1e-14)[0] / size
        for half in range(12):
            trial = y.copy()
            trial[free] += step * 0.5 ** half
            new = scan.miss(trial)
            value = rms(new) if np.isfinite(new).all() else np.inf
            if value < trail[-1]:
                break
        else:
            break
        gain = 1 - value / trail[-1]
        y, r = trial, new
        trail.append(value)
        if gain < stop:
            break
    return y, trail[-1], trail


@dataclass
class Solution:
    setup: np.ndarray                 # the 24 numbers of model.py
    misfit: float                     # RMS over all coordinates
    light_passes: bool
    steps: list                       # RMS misfit after each step in the order that won
    orders: list                      # (misfit with the glass held, speeds in beam order), best first
    visible: np.ndarray = field(repr=False, default=None)


def solve(points, speeds=None, far=200 / 3, gap=17 / 6, glass=1.5):
    """Find the setup that drew the points, one point per exposure.

    points   array of shape (exposures, 2), in prism thicknesses. A hundred or more is comfortable.
    speeds   three signed speeds in any order, if they are already known.
    far, gap, glass   where the search starts. They are not assumed to be right.
    """
    scan = Scan(points)
    if speeds is None:
        speeds = read_speeds(scan.points)
    found = []
    with np.errstate(all="ignore"):
        for order in itertools.permutations(range(3)):
            y = _start(scan.points, speeds, order, far, gap, glass)
            y, _, first = newton(scan, y, LARGE, stop=0.3)
            y, size, second = newton(scan, y, LARGE + SMALL)
            found.append((size, order, y, first + second[1:]))
        found.sort(key=lambda item: item[0])
        _, _, y, trail = found[0]
        y, size, third = newton(scan, y, LARGE + SMALL + GLASS)
    setup = to_setup(y)
    return Solution(setup=setup, misfit=size, light_passes=light_passes(setup, scan.times), steps=trail + third[1:],
                    orders=[(item[0], tuple(float(v) for v in item[2][0:3])) for item in found], visible=y)
