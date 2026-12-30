"""Blind matrix-pencil proposals, including traces slower than one revolution.

Estimate signed frequencies, phases and powers from the observed screen
positions. Fit the exact coupled ray equations at several distances across
the prior. The selected geometric settings are trial values for an existence
witness. Only the caller's independent physical trace can accept a proposal.
"""

from fractions import Fraction
from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares
from blind_fit import HIGH, LOW, TIMES, chart, forward, jacobian, starting_point, threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] /
                       "continuation_2026_10_13" / "broad_inverse"))
from invert_scan import pencil_proposal


def propose(observations, epsilon):
    """Return one unchecked rational chart, or None if no trial fits."""
    if len(observations) != 200 or any(len(row) != 2 for row in observations):
        raise ValueError("expected 200 planar spots")
    if isinstance(epsilon, bool) or any(isinstance(v, bool) for row in observations for v in row):
        raise ValueError("expected numeric spot coordinates and allowance")
    tol = float(Fraction(epsilon))
    data = np.array([[float(Fraction(v)) for v in row] for row in observations])
    if not np.isfinite(data).all() or not np.isfinite(tol) or tol < 0:
        raise ValueError("expected 200 finite planar spots and nonnegative error")
    if np.all(data == data[0]):
        return None
    target = data.ravel()
    free = [*range(9), 14, 15]  # speeds, wedge slopes, phases and incident slopes
    distance_fractions = (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875)
    with (threadpool_limits(limits=1) if threadpool_limits else nullcontext()):
        try:
            with np.errstate(invalid="raise", divide="raise", over="raise"):
                freq, amplitudes, dc, _ = pencil_proposal(TIMES, data)
        except (np.linalg.LinAlgError, FloatingPointError):
            return None
        if len(freq) != 3:
            return None
        for fraction in distance_fractions:
            distance = LOW[12] + fraction * (HIGH[12] - LOW[12])
            for order in permutations(range(3)):
                params = starting_point(dc, freq, amplitudes, order)
                # Update the initial amplitudes and DC slope to reflect the
                # new distance. All eleven fitted coordinates remain free.
                initial = params[12]
                params[3:6] *= initial / distance
                params[14:16] *= (initial+20) / (distance+20)
                params[12] = distance
                params = np.clip(params, LOW+1e-10, HIGH-1e-10)

                def at(values):
                    candidate = params.copy()
                    candidate[free] = values
                    return candidate

                try:
                    result = least_squares(
                        lambda v: forward(at(v))-target, params[free],
                        jac=lambda v: jacobian(at(v))[:, free],
                        bounds=(LOW[free], HIGH[free]), x_scale="jac",
                        ftol=1e-13, gtol=1e-13, xtol=1e-13, max_nfev=65,
                    )
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
                if np.max(np.abs(result.fun)) <= tol:
                    return chart(at(result.x))
    return None
