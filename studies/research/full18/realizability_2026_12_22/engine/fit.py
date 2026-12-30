"""Floating-point witness proposals for coupled three-wedge scans.

Coordinates are signed Hz, wedge tangents, phases in turns, indices,
screen distance, gap, launch slopes, and source x,y. Times are seconds
from the phase origin. All input rows matter, including repeated times.

These routines are a search accelerator. A caller must independently
verify a proposal on the original input before reporting feasibility.
Failure to find a proposal gives no information about impossibility.
"""
from itertools import permutations
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares


_TAU = 2 * np.pi


def _rays(x, t, derivative):
    """Positive transmitted branch and optional forward sensitivities.

    Use the implicit quadratic for the kick derivative. Guard violations
    are retained even when an out-of-domain optimizer trial needs a clipped
    square root to finish evaluating. Public functions mask invalid rows.
    """
    tx, ty = x[14:16]
    z = 1 / np.sqrt(1 + tx*tx + ty*ty)
    q, w = tx*z, ty*z
    a, b = x[16] + 6*tx, x[17] + 6*ty
    if derivative:
        e = np.eye(18)[:, :, None]
        dz = -z**3 * (tx*e[14] + ty*e[15])
        dq, dw = z*e[14] + tx*dz, z*e[15] + ty*dz
        da, db = e[16] + 6*e[14], e[17] + 6*e[15]
        dviol = np.zeros((18, t.size))

    valid = np.ones(t.size, dtype=bool)
    viol = np.zeros_like(t)
    for j in range(3):
        r, n = x[3+j], x[9+j]
        gi = 12 if j == 2 else 13
        arg = _TAU * (x[6+j] + t*x[j])
        c, s = np.cos(arg), np.sin(arg)
        u, v = r*c, r*s
        h2 = n*n - q*q - w*w
        h = np.sqrt(np.maximum(h2, 0.))
        p = h - u*q - v*w
        nu = n*n - 1
        disc = p*p - (1 + r*r)*nu
        root = np.sqrt(np.maximum(disc, 0.))
        k = nu / (p + root)
        Q, W, Z = q + k*u, w + k*v, h - k
        length = h * (3 + u*a + v*b) / p
        rest = 3 + x[gi] - length
        valid &= (h2 > 0) & (p > 0) & (disc > 0) & (Z > 0) & (length > 0) & (rest > 0)
        # One aggregate penalty per sample, zero everywhere in the
        # interior except for a 1e-9 buffer on strict traversal.
        viol += np.minimum(length-1e-9, 0) + np.minimum(rest-1e-9, 0) + np.minimum(disc, 0)
        if derivative:
            dr, dn = e[3+j], e[9+j]
            dtheta = _TAU * (e[6+j] + t*e[j])
            du, dv = c*dr - v*dtheta, s*dr + u*dtheta
            dh = (n*dn - q*dq - w*dw) / h
            dp = dh - u*dq - v*dw - q*du - w*dv
            dk = (-k*dp + r*k*k*dr + n*dn) / np.maximum(root, 1e-30)
            if np.any(disc <= 0):
                # Outside transmission only the search uses sqrt(max(D,0)).
                alt = (2*n*dn - k*dp) / (p + root)
                dk = np.where(disc <= 0, alt, dk)
                dd = 2*(p*dp - r*nu*dr - (1+r*r)*n*dn)
                dviol += np.where(disc <= 0, dd, 0)
            dQ, dW, dZ = dq + k*du + u*dk, dw + k*dv + v*dk, dh - dk
            dl = length*(dh/h - dp/p) + h/p*(a*du + b*dv + u*da + v*db)
            ds = e[gi] - dl
            dviol += np.where(length < 1e-9, dl, 0) + np.where(rest < 1e-9, ds, 0)
            di, do = (dl - length*dh/h)/h, (ds - rest*dZ/Z)/Z
            da = da + q*di + dq*(length/h) + Q*do + dQ*(rest/Z)
            db = db + w*di + dw*(length/h) + W*do + dW*(rest/Z)
            dq, dw = dQ, dW
        a = a + q*(length/h) + Q*(rest/Z)
        b = b + w*(length/h) + W*(rest/Z)
        q, w = Q, W
    out = np.column_stack((a, b))
    J = np.stack((da.T, db.T), axis=1) if derivative else None
    return out, valid, J, viol, dviol.T if derivative else None


def _evaluate(x, times, derivative):
    x, t = np.asarray(x, dtype=float), np.asarray(times, dtype=float)
    if x.shape != (18,) or t.ndim != 1:
        raise ValueError("expected an 18-vector and a one-dimensional time array")
    with np.errstate(all="ignore"):
        spots, valid, jac, _, _ = _rays(x, t, derivative)
    result = jac if derivative else spots
    result[~valid] = np.nan
    return result


def forward(x, times):
    """Return (m,2) screen coordinates. Invalid rays give NaN rows.

    This evaluates optics only. The caller checks the hardware prior.
    """
    return _evaluate(x, times, False)


def jacobian(x, times):
    """Return d forward/d x as (m,2,18), with NaNs for invalid rays."""
    return _evaluate(x, times, True)


class _Deadline(Exception):
    pass


def _check(stop):
    if perf_counter() >= stop:
        raise _Deadline


def _limits(prior):
    if prior not in ("october", "december"):
        raise ValueError("prior must be 'december' or 'october'")
    octo = prior == "october"
    r = np.tan(np.deg2rad(18))
    t = np.tan(np.deg2rad(25 if octo else 2))
    # Full phases are optimized at the time midpoint and wrapped on output.
    lo = np.array([-3.5]*3 + [-r if octo else 0.]*3 + [-.05 if octo else -2.]*3
                  + [1.3 if octo else 1.]*3 + [50 if octo else 20, 2 if octo else .5,
                                                -t, -t, -5., -5.])
    hi = np.array([3.5]*3 + [r]*3 + [.05 if octo else 2.]*3
                  + [1.8 if octo else 1.55]*3 + [200, 15, t, t, 5., 5.])
    return lo, hi


def _periodogram_peak(t, residual, exclude, span):
    """Scatter onto a fine uniform grid for the FFT seed only.

    Linear interpolation permits uneven times. The subsequent least
    squares calculations use the original times without interpolation.
    """
    width = min(65536, max(128, int(min(span, 1024.) * 64)))
    dt = span / width
    j = (t-t.min())/dt
    idx = np.minimum(j.astype(int), width-1)
    frac = j-idx
    nfft = 1 << (8*width - 1).bit_length()
    signal = np.zeros(nfft, dtype=complex)
    np.add.at(signal, idx, (1-frac)*residual)
    np.add.at(signal, idx+1, frac*residual)
    freq = np.fft.fftfreq(nfft, dt)
    amp = abs(np.fft.fft(signal))
    amp[abs(freq) > 3.5] = 0
    for f in exclude:
        amp[abs(freq-f)*span < .25] = 0
    return float(freq[np.argmax(amp)]) if np.any(amp) else 0.


def _lines(t, z, count, stop):
    """Orthogonal matching pursuit and variable projection of signed tones."""
    center = .5*t.min() + .5*t.max()
    tau = t-center
    span = np.ptp(tau)
    f = np.empty(0)
    coef, residual = np.array([z.mean()]), z-z.mean()

    def project(freq):
        _check(stop)
        basis = np.exp(1j*_TAU*tau[:, None] * np.r_[0., freq])
        weights = np.linalg.lstsq(basis, z, rcond=1e-9)[0]
        return basis, weights, z-basis@weights

    for _ in range(count):
        if span < 1e-10 or np.max(abs(residual)) < 1e-12:
            break
        peak = _periodogram_peak(tau, residual, np.r_[0., f], span)
        if not peak:
            break
        f = np.r_[f, peak]
        basis, coef, residual = project(f)
        for _ in range(9):
            # Eliminate the linear complex coefficients in each real
            # Gauss-Newton step, leaving only the frequencies to update.
            jac = (1j*_TAU*tau[:, None])*basis[:, 1:]*coef[1:]
            jac -= basis@np.linalg.lstsq(basis, jac, rcond=1e-9)[0]
            step = np.linalg.lstsq(np.vstack((jac.real, jac.imag)),
                                   np.r_[residual.real, residual.imag], rcond=1e-9)[0]
            step /= max(1., 2.5*span*np.max(abs(step)))
            if np.max(abs(step))*span < 1e-10:
                break
            trial = np.clip(f+step, -3.5, 3.5)
            a, b, r = project(trial)
            if np.vdot(r,r).real >= np.vdot(residual,residual).real:
                break
            f, basis, coef, residual = trial, a, b, r
    # Return coefficients referred to the supplied time origin.
    return f, coef[0], coef[1:]*np.exp(-1j*_TAU*f*center), residual


def _seeds(f, dc, amp, lo, hi, distance):
    """Small-angle estimates, retaining all physical orders of the rotors."""
    octo = lo[3] < 0
    n = 1.55 if octo else 1.46
    g = 8.
    d = min(197., max(distance, np.max(abs(amp), initial=0.)/(.28*(n-1))))
    d = max(d, abs(dc)/hi[14] - (6+9/n+2*g))
    d = min(d, 197.)
    n = min(hi[9]-.01, max(n, 1 + np.max(abs(amp), initial=0.)/(.30*d)))
    lever = d + (g+3/n)*np.array([2,1,0])
    beam = np.array([dc.real, dc.imag])/(d+2*g+6+9/n)
    base = np.r_[np.zeros(9), [n]*3, d, g, beam, 0., 0.]
    sign = np.where(amp.real < 0, -1., 1.) if octo else np.ones(len(f))
    phase = np.angle(sign*amp)/_TAU
    for order in permutations(range(3), len(f)):
        x = base.copy()
        j = np.array(order, dtype=int)
        x[j], x[6+j] = f, phase
        x[3+j] = sign*abs(amp)/((n-1)*lever[j])
        yield np.clip(x, lo+1e-9, hi-1e-9)


class _FitFound(Exception):
    pass


def _refine(x, t, y, epsilon, lo, hi, stop, iterations, band=0.):
    """Bounded trust-region steps with a dead band for minimax polishing."""
    best, best_err = x, np.inf
    span = max(1., np.max(abs(t)))
    scale = np.array([.15/span]*3 + [.1]*3 + [.08]*3 + [.1]*3
                     + [45., 5., .04, .04, 2., 2.])

    def fun(p):
        nonlocal best, best_err
        _check(stop)
        a, valid, _, v, _ = _rays(p, t, False)
        r = a-y
        error = max(np.max(abs(r)), -20*v.min())
        if np.isfinite(error) and error < best_err:
            best, best_err = p.copy(), error
            if valid.all() and error <= max(epsilon*(1-1e-7), 2e-12):
                raise _FitFound
        if band:
            r = r - np.clip(r, -band, band)
        return np.concatenate((r.ravel(), 20*v))

    def jac(p):
        _check(stop)
        a, _, j, _, dv = _rays(p, t, True)
        if band:
            j[abs(a-y) <= band] = 0.
        return np.vstack((j.reshape(-1, 18), 20*dv))

    try:
        with np.errstate(all="ignore"):
            least_squares(fun, x, jac=jac, bounds=(lo, hi), x_scale=scale,
                          max_nfev=iterations, ftol=1e-12, gtol=1e-13, xtol=1e-13)
    except (_FitFound, np.linalg.LinAlgError, ValueError, FloatingPointError):
        pass
    return best, best_err


def _work_rows(times, y):
    """Intersect repeated-time bands by retaining their coordinate extrema."""
    t, start = np.unique(times, return_index=True)
    low = np.minimum.reduceat(y, start, axis=0)
    high = np.maximum.reduceat(y, start, axis=0)
    return t, .5*low + .5*high, np.max(high-low)


def _search(points, epsilon, times, prior, stop, near):
    _check(stop)
    lo, hi = _limits(prior)
    order = np.argsort(times)
    times, points = times[order], points[order]
    origin = 0. if prior == "october" else .5*times[0] + .5*times[-1]
    t = times-origin
    distinct, means, spread = _work_rows(t, points)
    if not near and spread > 2*epsilon + 1e-12:
        return
    # The grid limits seed costs only. Every proposed scanner goes through
    # a whole-record test including every repeated measurement.
    if len(distinct) > 2048:
        take = np.linspace(0, len(distinct)-1, 2048, dtype=int)
        distinct, means = distinct[take], means[take]
    z = means[:, 0] + 1j*means[:, 1]
    f, dc, amp, _ = _lines(distinct, z, min(3,len(z)-1), stop)
    active = np.linspace(0, len(t)-1, min(len(t), 240), dtype=int)

    def export(x):
        x = x.copy()
        if origin or prior == "december":
            x[6:9] = (x[6:9] - origin*x[:3] + .5) % 1. - .5
        return x

    threshold = max(epsilon, 3e-12)

    def finish(x):
        """Add actual worst rows when a reduced fit misses a held-out band."""
        rows = active
        for _ in range(4):
            _check(stop)
            r = abs(forward(export(x), times) - points).max(axis=1)
            if np.all(r <= threshold):
                return export(x)
            if rows.size < t.size:
                count = min(len(r), 32)
                add = np.argpartition(np.nan_to_num(r, nan=np.inf), -count)[-count:]
                rows = np.union1d(rows, add)
            # Reducing the sum of squares alone can leave isolated misses.
            for frac in (.85, .997, .999999):
                x, error = _refine(x, t[rows], points[rows], epsilon,
                                   lo, hi, stop, 22, frac*epsilon)
                if error <= threshold:
                    break
            if rows.size == t.size:
                break
        result = export(x)
        if np.all(abs(forward(result, times)-points) <= threshold):
            return result
        return None

    # Briefly screen different orders before allocating more iterations to
    # weakly determined parameters. No permutation is used as a symmetry.
    record = np.inf
    for distance in (125., 70., 190.):
        shortlist = []
        for seed in _seeds(f, dc, amp, lo, hi, distance):
            x, err = _refine(seed, t[active], points[active], epsilon, lo, hi, stop, 12)
            if err <= threshold:
                candidate = finish(x)
                if candidate is not None:
                    yield candidate
                    continue
            if near:
                score = np.max(abs(forward(export(x), times) - points))
                if score < record:
                    record = score
                    yield export(x)
            shortlist.append((err, x))
        for _, seed in sorted(shortlist, key=lambda a: a[0]):
            x, err = _refine(seed, t[active], points[active], epsilon, lo, hi, stop, 100)
            if err <= max(8*threshold, 5e-9):
                candidate = finish(x)
                if candidate is not None:
                    yield candidate
                    continue
            if near:
                score = np.max(abs(forward(export(x), times) - points))
                if score < record:
                    record = score
                    yield export(x)


def proposals(points, epsilon, times, prior, stop, *, near=False):
    """Yield candidate 18-vectors up to absolute time.perf_counter() deadline.

    The deadline is cooperative between evaluations. No solver configuration,
    environment variable or global thread limit is modified. Poorly resolved
    frequencies, very sparse/long records and active constraints may stall
    discovery. A zero-tolerance fit near floating precision still needs an
    exact certificate. With near=True also yield improving near misses,
    useful as warm starts when the observation times will be optimized.
    """
    y, t = np.asarray(points, dtype=float), np.asarray(times, dtype=float)
    if t.ndim != 1 or not t.size or y.shape != (t.size, 2):
        raise ValueError("expected m nonempty timestamps and m pairs")
    if not (np.isfinite(t).all() and np.isfinite(y).all()
            and np.isfinite(epsilon) and epsilon >= 0):
        raise ValueError("expected finite observations and nonnegative tolerance")
    try:
        yield from _search(y, float(epsilon), t, prior, stop, near)
    except (_Deadline, np.linalg.LinAlgError, FloatingPointError, OverflowError):
        return
