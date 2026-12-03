"""Experimental linear speed-relation fitting for candidate initialization.

The relation is a hypothesis, not an identifiability assumption. Fit on the
lower-dimensional hypothesis first, then release it in the full-model solver.
All selection is observation-based; no simulation truth is accepted here.
"""
import numpy as np
from scipy.optimize import least_squares

from .model import DT, LO, HI, RG, vec2pat
from .separable import NONLINEAR, ProjectedResidual, trf_separable


class RelationResidual:
    """Variable projection composed with a linear map from generators to speeds."""
    def __init__(self, x0, pattern, speed_map, mask=None):
        y = np.asarray(pattern, float)
        B = np.asarray(speed_map, float)
        if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
            raise ValueError('Expected finite ordered 2D observations')
        if B.ndim != 2 or B.shape[0] != 3 or not 1 <= B.shape[1] <= 3:
            raise ValueError('Expected a 3-by-r speed map')
        # This bounded implementation supports signed repetition only. General
        # integer relations require explicit coupled physical speed constraints.
        if not np.all(np.isin(B, [-1., 0., 1.])) or not np.all(np.sum(abs(B), axis=1) == 1):
            raise ValueError('Each prism must select one signed generator')
        if np.linalg.matrix_rank(B) != B.shape[1]:
            raise ValueError('Speed map must have independent columns')
        keep = np.ones(len(y), bool) if mask is None else np.asarray(mask, bool)
        if keep.shape != (len(y),) or not keep.any():
            raise ValueError('Expected a nonempty sample mask')
        x = np.asarray(x0, float)
        if x.shape != (18,) or not np.isfinite(x).all():
            raise ValueError('Expected a finite parameter vector')
        self.base = ProjectedResidual(np.clip(x, LO, HI), y.ravel(),
            np.repeat(keep, 2), len(y), len(y)*DT)
        r = B.shape[1]
        self.map = np.zeros((len(NONLINEAR), r+len(NONLINEAR)-3))
        self.map[:3, :r] = B
        self.map[3:, r:] = np.eye(len(NONLINEAR)-3)
        generators = np.linalg.lstsq(B, x[:3], rcond=None)[0]
        self.lo = np.r_[np.full(r, -3.5), LO[NONLINEAR[3:]]]
        self.hi = np.r_[np.full(r, 3.5), HI[NONLINEAR[3:]]]
        self.scale = np.r_[np.full(r, 7.), RG[NONLINEAR[3:]]]
        self.q0 = np.clip(np.r_[generators, x[NONLINEAR[3:]]], self.lo, self.hi)

    def fun(self, q):
        return self.base.fun(self.map @ q)

    def jac(self, q):
        return self.base.jac(self.map @ q) @ self.map


def fit_speed_relation(x0, pattern, speed_map, *, mask=None, max_nfev=100):
    """Numerical fit under a signed repeated-generator hypothesis."""
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    residual = RelationResidual(x0, pattern, speed_map, mask)
    fit = least_squares(residual.fun, residual.q0, jac=residual.jac,
        bounds=(residual.lo, residual.hi), x_scale=residual.scale,
        max_nfev=max_nfev, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    residual.fun(fit.x)
    x = residual.base.v.copy()
    y = np.asarray(pattern)
    keep = np.ones(len(y), bool) if mask is None else np.asarray(mask, bool)
    delta = vec2pat(x, len(y), len(y)*DT)[keep]-y[keep]
    return x, float(np.mean(delta**2)), dict(nfev=fit.nfev, optimality=float(fit.optimality))


def repeated_speed_maps(selected):
    """Enumerate repetitions, relative signs and BOTH physical tied orders.

    Ordering changes the forward model. Stable magnitude sorting only chooses
    a starting convention; it cannot remove the opposite-sign tied permutation.
    """
    selected = np.asarray(selected, float)
    if selected.shape != (2,) or not np.isfinite(selected).all() or np.any(selected == 0):
        raise ValueError('Expected two finite nonzero observed generators')
    for repeat in (1, 0):
        for sign in (1., -1.):
            raw_map = np.array([[1., 0.], [0., 1.], [0., 0.]])
            raw_map[2, repeat] = sign
            raw = raw_map @ selected
            order = np.argsort(-abs(raw), kind='stable')
            B = raw_map[order]
            pair = np.flatnonzero(B[:, repeat])
            yield B, pair, f'repeat{repeat}/sign{sign}/order0'
            if sign == -1:
                alt = B.copy()
                alt[pair] = alt[pair[::-1]]
                yield alt, pair, f'repeat{repeat}/sign{sign}/order1'


def solve18_relations(pattern, *, max_nfev=100, mse_stop=1e-20):
    """Blind repeated-speed initialization, relation fit, then unrestricted fit.

    Residual stopping is numerical only. Return the best candidate and complete
    attempted-hypothesis diagnostics; a deterministic certificate is separate.
    """
    from .spectral import extract_speeds, is_novel
    from .angles import nominal_rest, proj_phases, angle_init
    y = np.asarray(pattern, float)
    if y.ndim != 2 or y.shape[1] != 2 or len(y) < 200 or not np.isfinite(y).all():
        raise ValueError('Expected at least 200 finite ordered samples at 20 Hz')
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    if np.ndim(mse_stop) != 0 or not np.isfinite(mse_stop) or mse_stop < 0:
        raise ValueError('mse_stop must be finite and nonnegative')
    _, info = extract_speeds(y, DT, frontend='fft')
    lines = np.asarray(info['lines'])
    amps = np.asarray(info['line_amplitudes'])
    selected = []
    for i in np.argsort(-amps):
        if .1 <= abs(lines[i]) <= 3.5 and is_novel(lines[i], selected):
            selected.append(float(lines[i]))
        if len(selected) == 2:
            break
    if len(selected) != 2:
        return None, np.inf, 'relations/no-two-generators', info
    mask = np.asarray(info.get('mask', np.ones(len(y), bool)), bool)
    yp, mp = y[:200], mask[:200]
    if not mp.any():
        return None, np.inf, 'relations/no-prefix-data', info
    rest = nominal_rest(yp)
    best = (None, np.inf, 'relations/no-fit')
    trials = []
    for B, pair, route in repeated_speed_maps(selected):
        speeds = B @ selected
        phase, amplitude = proj_phases(yp, speeds)
        ax, ay, _ = angle_init(speeds, phase, amplitude, rest)
        # Both repeated contributions may differ substantially; screen several
        # positive amplitude allocations. Opposite tilts are a later extension.
        for scale, share in [(1., .25), (1., .75), (2., .5), (1., .5)]:
            tilts = ax.copy()
            tilts[pair[0]] *= scale*share
            tilts[pair[1]] *= scale*(1-share)
            x0 = np.clip(np.r_[speeds, tilts, ay, rest], LO, HI)
            tag = f'relations/{route}/scale{scale}/share{share}'
            try:
                x, prefix_mse, fit_info = fit_speed_relation(x0, yp, B,
                    mask=mp, max_nfev=max_nfev)
                if prefix_mse < 1e-8:
                    x, _, _ = fit_speed_relation(x, y, B, mask=mask,
                        max_nfev=min(max_nfev, 100))
                x, mse = trf_separable(x, y.ravel(), np.repeat(mask, 2), LO, HI,
                    max_nfev=min(max_nfev, 60), n_pts=len(y), time_limit=len(y)*DT)
                trials.append(dict(route=tag, prefix_mse=prefix_mse,
                    full_mse=mse, relation_fit=fit_info))
                if mse < best[1]:
                    best = (x, mse, tag)
                if best[1] < mse_stop:
                    return *best, dict(info, generators=selected, trials=trials,
                        accepted_numerically=True, accuracy_certified=False)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                trials.append(dict(route=tag, error=str(exc)))
    return *best, dict(info, generators=selected, trials=trials,
        accepted_numerically=bool(best[1] < mse_stop), accuracy_certified=False)
