"""What a scan with bounded errors fixes: for each number, how far it can go.

Every spot coordinate is known to within epsilon. The answer to such a scan is the whole set of
setups that stay within epsilon of all 400 coordinates. For each number of interest this file walks
to both ends of that set: a sequence of linear programs in the visible coordinates of direct24.py,
each one a straight-line version of the ray trace at the current setup.

What the result means: each end is an explicit setup, so the true range is at least this wide.
That part can be checked exactly (checker24). That it is not wider is not proved here.
"""
import numpy as np
from scipy.optimize import linprog

import direct24
import finder24
import model24

DEG = np.tan(np.deg2rad(1.0))
TRUST = np.array([2e-3] * 3 + [0.1] * 6 + [0.1] * 2 + [0.05] * 6 + [0.05, 2.0, 0.5, 0.5] + [0.05] * 3)
MARGIN = np.array([0.0] * 15 + [1e-6] * 3 + [0.0] * 6)     # keeps an end at a glass limit inside it after rounding
LOW, HIGH = finder24.LOW + MARGIN, finder24.HIGH - MARGIN  # limits of the search class (slightly inside)


def setup_jacobian(y):
    return direct24.to_setup(np.asarray(y, float) + 1e-22j * np.eye(24)).imag.T / 1e-22


def walk(y, target, epsilon, gradient, low=LOW, high=HIGH, steps=60):
    """Increase the quantity with the given gradient (a function of y) as far as the scan allows.

    Unknowns of each linear program: the step split into its positive and negative parts, and an
    allowance t for spots that are still outside after the last step. A small cost on the size of
    the step keeps the setup still once the quantity cannot grow any more. If a spot is still
    outside at the end, the setup is moved back toward the starting one until none is."""
    first = np.asarray(y, float).copy()
    y = first.copy()
    trust = TRUST.copy()
    for _ in range(steps):
        r = direct24.spots(y) - target
        x, X = direct24.to_setup(y), setup_jacobian(y) * trust
        J = direct24.jacobian(y) * trust
        c = gradient(y) * trust
        size = np.max(abs(c))
        rows = np.vstack([np.vstack([J, -J]) / epsilon, X, -X])
        give = np.r_[-np.ones(2 * len(r)), np.zeros(48)]
        lp = linprog(np.r_[-c / size + 1e-6, c / size + 1e-6, 1e4], A_ub=np.column_stack([rows, -rows, give]),
                     b_ub=np.r_[(epsilon - r) / epsilon, (epsilon + r) / epsilon, high - x, x - low],
                     bounds=[(0, 1)] * 48 + [(0, None)], method="highs", options={"time_limit": 20})
        if not lp.success:
            trust = trust * 0.5
            continue
        move = (lp.x[:24] - lp.x[24:48]) * trust
        new = y + move
        worst = np.max(abs(direct24.spots(new) - target))
        if worst > epsilon * 1.2:                          # the straight line went too far: shorten it
            trust = trust * 0.5
            continue
        y = new
        if np.max(abs(move / TRUST)) < 1e-6 and worst <= epsilon * (1 + 1e-6):
            break
    miss = lambda u: np.max(abs(direct24.spots(first + u * (y - first)) - target)) - epsilon * (1 + 1e-6)
    if miss(1.0) > 0:
        lo, hi = 0.0, 1.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if miss(mid) <= 0 else (lo, mid)
        y = first + lo * (y - first)
    return y, float(np.max(abs(direct24.spots(y) - target)))


def start_inside(y, target, epsilon, low=LOW, high=HIGH):
    """A setup that satisfies all bounds, by minimizing the largest error in the same way."""
    y = np.asarray(y, float).copy()
    trust = TRUST.copy()
    best = np.max(abs(direct24.spots(y) - target))
    for _ in range(30):
        r = direct24.spots(y) - target
        J = direct24.jacobian(y) * trust
        x, X = direct24.to_setup(y), setup_jacobian(y) * trust
        lp = linprog(np.r_[np.zeros(24), 1.0],
                     A_ub=np.column_stack([np.vstack([J, -J, X, -X]), np.r_[-np.ones(2 * len(r)), np.zeros(48)]]),
                     b_ub=np.r_[-r, r, high - x, x - low], bounds=[(-1, 1)] * 24 + [(0, None)], method="highs",
                     options={"time_limit": 20})
        if not lp.success:
            trust = trust * 0.5
            continue
        new = y + lp.x[:24] * trust
        worst = np.max(abs(direct24.spots(new) - target))
        if worst < best * (1 - 1e-6):
            y, best = new, worst
        else:
            trust = trust * 0.5
            if trust[17] < 1e-6:
                break
    return y, float(best)


def quantity(index=None, function=None):
    """Gradient of a setup number (by its place in the 24) or of any smooth function of the setup."""
    if index is not None:
        return lambda y: setup_jacobian(y)[index]
    return lambda y: np.array([function(direct24.to_setup(np.asarray(y, float) + 1e-22j * e)).imag / 1e-22 for e in np.eye(24)])
