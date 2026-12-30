"""Numerical inversion of timed records, with no imposed instrument lengths."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, linprog

from .model import LENGTH_NAMES, PhysicalError, affine_design, trace


def _settings(directions):
    v = np.asarray(directions, dtype=float)
    if v.shape != (14,) or not np.isfinite(v).all():
        raise ValueError("expected 14 finite direction settings")
    return np.r_[v[:12], np.nan, np.nan, v[12:], np.nan, np.nan]


def _length_map(thicknesses):
    # lengths = W @ linear_unknowns + fixed. With h1 free, the observable
    # transverse coordinates are w = p0 + h1*r1, not p0 and h1 separately.
    if isinstance(thicknesses, str):
        if thicknesses == "free":
            return np.eye(7), np.zeros(7)
        if thicknesses == "common":
            W = np.eye(7, 5)
            W[4:, 4] = 1
            return W, np.zeros(7)
        raise ValueError("unknown thickness mode")
    h = np.asarray(thicknesses, dtype=float)
    if h.ndim == 0:
        h = np.full(3, h.item())
    if h.shape != (3,) or not np.isfinite(h).all() or np.min(h) <= 0:
        raise ValueError("use 'free', 'common', one positive thickness or a positive triple")
    return np.eye(7, 4), np.r_[np.zeros(4), h]


def _bounds(box):
    boxes = np.tile([-np.inf, np.inf], (7, 1))
    if box is None:
        return boxes
    if not isinstance(box, dict) or set(box).difference(LENGTH_NAMES):
        raise ValueError("invalid length bounds")
    for key, pair in box.items():
        row = np.asarray(pair, dtype=float)
        if row.shape != (2,) or not np.isfinite(row).all() or row[0] > row[1]:
            raise ValueError("expected ordered finite [lower,upper] bounds for "+key)
        boxes[LENGTH_NAMES.index(key)] = row
    return boxes


def _family(p, lengths, design, L, bounds):
    s = np.tan(p[14:16])
    q = s / np.sqrt(1 + s @ s)
    r = q / np.sqrt(p[9]**2 - q @ q)
    w = lengths[:2] + L * s + lengths[4] * r
    # All first-glass axial travels increase by delta. All downstream
    # positions and travel tests stay fixed under the simultaneous shift.
    strict_lower = max(0., lengths[4] - design.travel(lengths)[:, 0].min())
    lower, upper = bounds[4].copy()
    for k in range(2):
        if r[k] != 0:
            limits = (w[k] - L*s[k] - bounds[k]) / r[k]
            lower, upper = max(lower, limits.min()), min(upper, limits.max())
    return {
        "w_mm": w.tolist(), "first_glass_slope": r.tolist(),
        "launch_slope": s.tolist(), "reported_plane_mm_upstream": float(L),
        "offset_rule": "b = w - h1 * first_glass_slope - launch_distance * launch_slope",
        "h1_lower_mm": float(max(strict_lower, lower)),
        "h1_lower_inclusive": bool(lower > strict_lower),
        "h1_upper_mm": float(upper) if np.isfinite(upper) else None,
        "h1_upper_inclusive": bool(np.isfinite(upper)),
        "scope": "Vary h1 and the offset at these directions and other lengths. Further solutions may exist."
    }


def solve(directions, times, observations, epsilon_mm, *, launch_distance=0,
          thicknesses="free", bounds_mm=None, direction_bounds=None, max_nfev=300):
    """Fit a timed record in mm. Directions are fixed unless given search bounds.

    Supply [rates(3), wedges(3), initial phases(3), indices(3), launch tilts(2)].
    Only a numerical fit is reported. An unsuccessful search stays unresolved.
    """
    p = _settings(directions)
    times = np.asarray(times, dtype=float)
    obs = np.asarray(observations, dtype=float)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("times must be a nonempty finite vector")
    if obs.shape != (times.size, 2) or not np.isfinite(obs).all():
        raise ValueError("observations must have two finite coordinates per time")
    eps = float(epsilon_mm)
    if not np.isfinite(eps) or eps < 0:
        raise ValueError("epsilon_mm must be nonnegative and finite")
    L = float(launch_distance)
    if not np.isfinite(L) or L < 0:
        raise ValueError("launch distance must be nonnegative and finite")
    W, fixed = _length_map(thicknesses)
    bounds = _bounds(bounds_mm)
    data_scale = max(np.abs(obs).max(), eps, np.abs(fixed).max())
    if not data_scale:
        # A cap on the auxiliary LP slack only, never a bound on a length.
        data_scale = 1.
    trials = [p]
    search = "fixed directions"
    if direction_bounds is not None:
        ranges = np.asarray(direction_bounds, dtype=float)
        x = np.array(directions, dtype=float)
        if (ranges.shape != (14, 2) or not np.isfinite(ranges).all()
                or (x < ranges[:, 0]).any() or (x > ranges[:, 1]).any()):
            raise ValueError("each seed needs a finite enclosing interval")
        varied = ranges[:, 0] < ranges[:, 1]
        if varied.any():
            search = "local direction refinement and conditional length fit"
            def unpack(v):
                u = x.copy()
                u[varied] = v
                return _settings(u)

            def residual(v):
                try:
                    q = affine_design(unpack(v), times, L)
                    # Omit the redundant first thickness column. With free
                    # offset it lies in the span of the two offset columns.
                    B = W[:, [0, 1, 2, 3, 5, 6]] if W.shape[1] == 7 else W
                    A = (q.matrix @ B).reshape(-1, B.shape[1])
                    rhs = (obs - q.predict(fixed)).ravel()
                    return (A @ np.linalg.lstsq(A, rhs, rcond=None)[0] - rhs) / data_scale
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    return np.full(obs.size, 1e6)

            fit = least_squares(residual, x[varied], bounds=ranges[varied].T,
                                max_nfev=max_nfev, x_scale="jac", ftol=1e-13,
                                gtol=1e-13, xtol=1e-13)
            trials.insert(0, unpack(fit.x))

    best = None
    for params in trials:
        try:
            design = affine_design(params, times, L)
        except PhysicalError:
            continue
        # At each proposal the data inequalities are closed. Maximize a
        # capped common positive slack for nominal and actual axial travel.
        A = design.matrix.reshape(-1, 7)
        rhs = (obs - design.predict(fixed)).ravel()
        T = np.vstack((design.travel_matrix.reshape(-1, 7), np.eye(7)[2:]))
        t = np.r_[design.travel(fixed).ravel(), fixed[2:]]
        lhs = np.vstack((A @ W, -A @ W, W, -W))
        cap = np.r_[eps + rhs, eps - rhs, bounds[:, 1]-fixed, fixed-bounds[:, 0]]
        keep = np.isfinite(cap)
        K = np.vstack((np.c_[lhs[keep], np.zeros(keep.sum())], np.c_[-T @ W, np.ones(len(T))]))
        b = np.r_[cap[keep], t]
        n = W.shape[1]
        options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
        unconstrained = [(None, None)] * n
        lp = linprog(np.r_[np.zeros(n), -1], A_ub=K, b_ub=b,
                     bounds=unconstrained + [(0, data_scale)], method="highs", options=options)
        if not lp.success or lp.x[-1] <= 0:
            continue
        # Refine the witness within the specified tolerance, retaining a
        # strictly positive fraction of the achieved clearance.
        K2 = K.copy()
        K2[:, -1] = 0.
        K2[:2*obs.size, -1] = -1.
        b2 = b.copy()
        b2[:2*obs.size] -= eps
        b2[-len(T):] -= min(lp.x[-1] * .5, data_scale * np.sqrt(np.finfo(float).eps))
        polish = linprog(np.r_[np.zeros(n), 1], A_ub=K2, b_ub=b2,
                         bounds=unconstrained + [(0, eps)], method="highs", options=options)
        for res in (polish, lp):
            if not res.success:
                continue
            lengths = W @ res.x[:-1] + fixed
            if (lengths < bounds[:, 0]).any() or (lengths > bounds[:, 1]).any():
                continue
            params[12:14] = lengths[[3, 2]]
            params[16:18] = lengths[:2]
            try:
                design.require_physical(lengths)
                predicted = trace(params, times, lengths[4:], L)
            except PhysicalError:
                continue
            error = float(np.max(np.abs(predicted - obs)))
            if error > eps or (best and best["max_error_mm"] <= error):
                continue
            best = dict(status="NUMERICAL_FIT", search=search, max_error_mm=error,
                        parameters=params.tolist(), launch_distance=L,
                        representative_mm=dict(zip(LENGTH_NAMES, lengths.tolist())),
                        minimum_axial_travel_mm=float(design.travel(lengths).min()),
                        unique_claimed=False)
            if n == 7:
                best["equivalent_settings"] = _family(params, lengths, design, L, bounds)
    return best or dict(status="UNRESOLVED", search=search, unique_claimed=False)


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    try:
        data = json.loads(args.input.read_text("utf-8-sig"))
        if data.get("action") == "trace":
            data.pop("action")
            result = {"positions_mm": trace(**data).tolist()}
        else:
            result = solve(**data)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 3 if result.get("status") == "UNRESOLVED" else 0
    except (ValueError, TypeError, OSError, FloatingPointError, AttributeError) as exc:
        parser.error(str(exc))

