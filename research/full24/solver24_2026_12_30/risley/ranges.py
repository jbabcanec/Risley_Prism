"""What a scan with errors really fixes.

If every coordinate of every spot is only known to within a tolerance, the answer to a scan is a
set of setups. For each number of interest this module walks to both ends of that set. Each end is
an explicit setup that redraws every spot within the tolerance, so the true range is at least as
wide as the one returned. That it is not wider is not proved.
"""
import numpy as np
from scipy.optimize import linprog

from .model import NAMES
from .solve import GLASS, LARGE, SMALL, Scan, newton, to_setup, to_visible

# largest move per step in the visible numbers of solve.py, as a share of their typical size
_REACH = np.array([1e-4] * 3 + [0.03] * 6 + [0.03] * 2 + [0.0015] * 6 + [4.5e-5, 0.7, 0.17, 0.17] + [0.05] * 3)
_LOW = np.array([-0.5] * 3 + [-2.0] * 12 + [1.0] * 3 + [0.01, 0.0] + [-2.0] * 2 + [-1e3] * 2)
_HIGH = np.array([0.5] * 3 + [2.0] * 12 + [3.0] * 3 + [1e6, 1e6] + [2.0] * 2 + [1e3] * 2)


def _setup_derivative(y):
    return to_setup(np.asarray(y, float) + 1e-22j * np.eye(24)).imag.T / 1e-22


def _lp(cost, rows, room, bounds):
    return linprog(cost, A_ub=rows, b_ub=room, bounds=bounds, method="highs", options={"time_limit": 20})


def closest(scan, y, low, high):
    """The setup with the smallest largest error near y, inside the limits."""
    y, reach = np.asarray(y, float).copy(), _REACH.copy()
    best = np.max(abs(scan.miss(y)))
    if not np.all((to_setup(y) >= low) & (to_setup(y) <= high)):
        best = np.inf
    for _ in range(40):
        r, J = scan.miss(y), scan.derivative(y) * reach
        x, X = to_setup(y), _setup_derivative(y) * reach
        rows = np.column_stack([np.vstack([J, -J, X, -X]), np.r_[-np.ones(2 * len(r)), np.zeros(48)]])
        lp = _lp(np.r_[np.zeros(24), 1.0], rows, np.r_[-r, r, high - x, x - low], [(-1, 1)] * 24 + [(0, None)])
        if not lp.success:
            reach = reach * 0.5
            continue
        new = y + lp.x[:24] * reach
        worst = np.max(abs(scan.miss(new)))
        if worst < best * (1 - 1e-6):
            y, best = new, worst
        else:
            reach = reach * 0.5
            if reach[17] < 1e-12:
                break
    return y, float(best)


def walk(scan, y, tolerance, gradient, low, high, steps=60):
    """Increase the quantity with this gradient as far as the spots allow. Each step is a linear
    program on the straight-line version of the ray trace at the current setup."""
    first = np.asarray(y, float).copy()
    y, reach = first.copy(), _REACH.copy()
    aim = tolerance * (1 - 1e-7)                           # leaves room for the rounding of the linear programs
    for _ in range(steps):
        r, J = scan.miss(y), scan.derivative(y) * reach
        x, X = to_setup(y), _setup_derivative(y) * reach
        c = gradient(y) * reach
        c = c / np.max(abs(c))
        rows = np.vstack([np.vstack([J, -J]) / aim, X, -X])
        give = np.r_[-np.ones(2 * len(r)), np.zeros(48)]
        lp = _lp(np.r_[1e-6 - c, 1e-6 + c, 1e4], np.column_stack([rows, -rows, give]),
                 np.r_[(aim - r) / aim, (aim + r) / aim, high - x, x - low],
                 [(0, 1)] * 48 + [(0, None)])
        if not lp.success:
            reach = reach * 0.5
            continue
        move = (lp.x[:24] - lp.x[24:48]) * reach
        worst = np.max(abs(scan.miss(y + move)))
        if worst > 1.2 * tolerance:                        # the straight line went too far
            reach = reach * 0.5
            continue
        y = y + move
        if np.max(abs(move / _REACH)) < 1e-6 and worst <= tolerance:
            break
    # if a spot is still outside, move back toward the starting setup by the smallest step that helps
    back = 0.0
    while np.max(abs(scan.miss(y + back * (first - y)))) > tolerance and back < 1:
        back = min(1.0, max(1e-12, 2 * back))
    return y + back * (first - y)


def _wedge(j):
    return lambda x: np.sqrt((x[9 + 2 * j] - x[3 + 2 * j]) ** 2 + (x[10 + 2 * j] - x[4 + 2 * j]) ** 2)


HEADLINE = [("speed %d" % (j + 1), j) for j in range(3)] + [("wedge %d (slope)" % (j + 1), _wedge(j)) for j in range(3)] \
    + [("glass %d" % (j + 1), 15 + j) for j in range(3)] + [("screen distance", 18), ("gap", 19)]
EVERYTHING = HEADLINE[:3] + [(NAMES[i], i) for i in range(3, 24)]


def ranges(points, tolerance, setup, glass=(1.45, 1.55), what=HEADLINE):
    """Both ends of each quantity in `what`, with every coordinate within the tolerance.

    setup    where to start, for example Solution.setup.
    glass    limits for the three indices. Without limits a scan often cannot hold them.
    Returns a list of (name, lowest, highest, setup at the lowest end, setup at the highest end).
    """
    scan = Scan(points)
    low, high = _LOW.copy(), _HIGH.copy()
    low[15:18], high[15:18] = glass[0] + 1e-6, glass[1] - 1e-6
    x = np.clip(np.asarray(setup, float), low, high)
    x[15:18] = np.clip(x[15:18], glass[0] + 0.1 * (glass[1] - glass[0]), glass[1] - 0.1 * (glass[1] - glass[0]))
    with np.errstate(all="ignore"):
        y, _, _ = newton(scan, to_visible(x), LARGE + SMALL)
        y, worst = closest(scan, y, low, high)
        if worst > tolerance:
            raise ValueError("No setup found within the tolerance. The best one found is off by %.3g thicknesses." % worst)
        out = []
        for name, item in what:
            if callable(item):
                value = item
                gradient = lambda y, f=item: np.array([f(to_setup(np.asarray(y, float) + 1e-22j * e)).imag / 1e-22 for e in np.eye(24)])
            else:
                value = lambda x, i=item: x[i]
                gradient = lambda y, i=item: _setup_derivative(y)[i]
            ends = [to_setup(walk(scan, y, tolerance, lambda v, s=s: s * gradient(v), low, high)) for s in (-1, 1)]
            out.append((name, float(value(ends[0])), float(value(ends[1])), ends[0], ends[1]))
    return out


__all__ = ["ranges", "HEADLINE", "EVERYTHING", "GLASS"]
