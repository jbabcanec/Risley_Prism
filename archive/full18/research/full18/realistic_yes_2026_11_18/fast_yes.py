"""Blind small-wedge proposals for the coupled three-slot Risley model.

The first-order screen pattern consists of signed circular tones. A matched
crown-glass stack supplies a scale for an initial geometry, after which the
actual coupled-vector tracer fits the observed bands. Only the independent
timed verifier can turn the returned rational chart into a YES.
"""

from contextlib import nullcontext
from fractions import Fraction
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, lsq_linear

FULL18 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(FULL18 / "practical_2026_11_18"), str(FULL18 / "feasibility_2026_11_18")]
from blind_fit import HIGH, LOW, chart, forward_batch, threadpool_limits
from boundary_fit import minimax


# Nominal N-BK7 at 632.8 nm and an example stock wedge of 3 degrees 53 minutes.
# These are proposal values. The scored pattern always comes from forward_batch.
INDEX = 1.51509
STOCK_SLOPE = np.tan(np.deg2rad(3 + 53 / 60))


@lru_cache(maxsize=1)
def stock_slope_bounds():
    """Rational inner bounds for tan(3°53′ ± 30″), rounded toward the interior."""
    from timed_trace import DyadicContext
    ctx = DyadicContext(96)
    lower_angle = Fraction(3) + Fraction(53, 60) - Fraction(30, 3600)
    upper_angle = lower_angle + Fraction(60, 3600)
    sl, cl = ctx.sincos_turns(lower_angle / 360)
    su, cu = ctx.sincos_turns(upper_angle / 360)
    return (sl/cl).upper, (su/cu).lower


def stock_wedges(candidate):
    """Check exact chart wedge values against the catalog-angle allowance."""
    lower, upper = stock_slope_bounds()
    slopes = [abs(Fraction(candidate[f"r{j}"])) for j in (1, 2, 3)]
    return sum(v != 0 for v in slopes) in (2, 3) and all(
        v == 0 or lower <= v <= upper for v in slopes)


def _floats(values):
    try:
        return np.asarray(values, dtype=float)
    except ValueError:
        # Fractions written as "a/b" are allowed by the public workpiece API.
        return np.vectorize(lambda v: float(Fraction(v)), otypes=[float])(values)


def _spread(count, limit):
    if count <= limit:
        return np.arange(count)
    # Vary the offset within each consecutive bin. Constant-stride sampling
    # can exactly alias the different rotor frequencies in a long record.
    edges = np.linspace(0, count, limit + 1, dtype=int)
    generator = np.random.default_rng(719)
    rows = generator.integers(edges[:-1], edges[1:])
    rows[0], rows[-1] = 0, count - 1
    return rows


def _modes(z, times, band, tolerance):
    """Estimate signed frequencies, refitting at each model order on the real clock."""
    elapsed = times - times[0]
    span = elapsed[-1]
    count = int(np.clip(np.ceil(12 * band * span), 101, 8193))
    grid = np.linspace(-band, band, count)
    atoms = np.exp(2j*np.pi*elapsed[:, None]*grid)
    atoms -= atoms.mean(axis=0)
    norms = np.maximum(np.linalg.norm(atoms, axis=0), 1e-20)
    residual = z - z.mean()
    spread = np.linalg.norm(residual)
    rates = []
    def regress(f):
        design = np.exp(2j*np.pi*elapsed[:, None]*np.r_[0., f])
        coeff = np.linalg.lstsq(design, z, rcond=1e-11)[0]
        return z - design @ coeff, coeff
    def objective(f):
        error, _ = regress(f)
        return np.r_[error.real, error.imag]
    for order in (1, 2, 3):
        corr = abs(residual.conj() @ atoms) / norms
        corr[abs(grid)*span < .025] = 0
        for rate in rates:
            corr[abs(grid-rate)*span < .5] = 0
        if not np.any(corr > 0):
            return
        guess = [*rates, grid[np.argmax(corr)]]
        rates = least_squares(objective, guess, bounds=(-band, band), max_nfev=30).x
        residual, coeff = regress(rates)
        # A two-line stack can generate weak combination tones via Snell
        # refraction. Fit two physical wedges directly before adding a third.
        if order == 3 or (order == 2 and np.linalg.norm(residual) <=
                          max(.08*spread, 2*tolerance*np.sqrt(len(z)))):
            amp = coeff[1:] * np.exp(-2j*np.pi*times[0]*rates)
            yield coeff[0], rates, amp


def _seeds(modes):
    dc, freq, amp = modes
    sign = np.where(amp.real < 0, -1., 1.)
    magnitudes = abs(amp)
    phases = np.angle(sign * amp)
    for slots in permutations(range(3), len(freq)):
        slots = np.asarray(slots)
        downstream = 2 - slots
        # First-order kick lever at slot j is d + (2-j)*(gap + 3/n).
        # Fit the intercept and slope from the tone magnitudes; this
        # supplies approximate geometry without using a generating chart.
        levers = magnitudes / ((INDEX - 1) * STOCK_SLOPE)
        width = np.dot(downstream - downstream.mean(), levers - levers.mean())
        width /= np.sum((downstream - downstream.mean())**2)
        gap = np.clip(width - 3 / INDEX, LOW[13], HIGH[13])
        width = gap + 3 / INDEX
        distance = np.clip(np.mean(levers - downstream * width), LOW[12], HIGH[12])
        seed = np.zeros(18)
        seed[slots] = freq
        seed[slots + 3] = sign * magnitudes / ((INDEX - 1) * (distance + downstream * width))
        seed[slots + 6] = phases
        seed[9:12] = INDEX
        seed[12:14] = distance, gap
        seed[14:16] = np.array([dc.real, dc.imag]) / (6 + 9 / INDEX + 2 * gap + distance)
        yield np.clip(seed, LOW, HIGH), slots


def _worst(x, times, data):
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        hits = forward_batch(x[None, :], times=times)[:, 0].reshape(-1, 2)
    return float(np.max(np.abs(hits - data))) if np.isfinite(hits).all() else float("inf")


def _correct(x, free, times, data, tolerance, iterations):
    """Fit resolved tones and beam alignment using the coupled Snell Jacobian."""
    error = _worst(x, times, data)
    # Screen rays for every complex-step derivative in one vectorized trace.
    offsets = np.eye(18, dtype=complex)[free] * 1e-22j
    for _ in range(iterations):
        if error <= tolerance:
            break
        hits = forward_batch(x + offsets, times=times)
        residual = hits[:, 0].real - data.ravel()
        jac = hits.imag / 1e-22
        if not np.isfinite(hits).all():
            break
        norms = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        step = np.linalg.lstsq(jac / norms, -residual, rcond=2e-7)[0] / norms
        for fraction in (1., .5, .125):
            candidate = x.copy()
            candidate[free] = np.clip(x[free] + fraction * step, LOW[free], HIGH[free])
            next_error = _worst(candidate, times, data)
            if next_error < error:
                x, error = candidate, next_error
                break
        else:
            break
    return x


def _tolerance_fit(x, times, data, target):
    """Bounded Gauss–Newton in the manufacturer's independent wedge tolerances."""
    slots = np.flatnonzero(x[3:6])
    free = np.r_[slots, slots + 3, slots + 6, 12, 13, 14, 15, 16, 17]
    lo, hi = LOW.copy(), HIGH.copy()
    lower, upper = stock_slope_bounds()
    positive = np.nextafter(float(lower), np.inf), np.nextafter(float(upper), -np.inf)
    for j in slots + 3:
        lo[j], hi[j] = positive if x[j] > 0 else (-positive[1], -positive[0])
    offsets = np.eye(18, dtype=complex)[free] * 1e-22j
    error = _worst(x, times, data)
    for _ in range(8):
        if error <= target:
            break
        hits = forward_batch(x + offsets, times=times)
        if not np.isfinite(hits).all():
            break
        residual = hits[:, 0].real - data.ravel()
        jac = hits.imag / 1e-22
        norms = np.maximum(np.linalg.norm(jac, axis=0), 1e-12)
        # BVLS handles a step starting exactly on a wedge or hardware limit.
        bounds = (lo[free] - x[free])*norms, (hi[free] - x[free])*norms
        step = lsq_linear(jac/norms, -residual, bounds=bounds, method="bvls").x/norms
        for fraction in (1., .5, .125):
            trial = x.copy()
            trial[free] = np.clip(x[free] + fraction * step, lo[free], hi[free])
            next_error = _worst(trial, times, data)
            if next_error < error:
                x, error = trial, next_error
                break
        else:
            break
    return x


def _search(times, data, tol, stock_only):
    if len(times) < 8 or tol <= 0:
        return None
    order = np.argsort(times, kind="stable")
    times, data = times[order], data[order]
    unique, first = np.unique(times, return_index=True)
    if len(unique) < 8:
        return None
    # Intersect the equal-timestamp bands per coordinate for the numerical
    # fit. The independent acceptance still checks all original readings.
    low = np.minimum.reduceat(data, first, axis=0)
    high = np.maximum.reduceat(data, first, axis=0)
    if np.any(high - low > 2 * tol):
        return None
    midpoint = .5 * (low + high)
    if np.max(np.ptp(midpoint, axis=0)) == 0:
        return None
    spectral = _spread(len(unique), 384)
    train = _spread(len(unique), 96)
    ft, observed = unique[train], midpoint[train]
    z = midpoint[spectral, 0] + 1j * midpoint[spectral, 1]
    baseband = min(3.5, .5 / np.median(np.diff(unique)))
    # Try the median-cadence baseband first. On a jittered clock apparent
    # aliases differ physically, so also try the whole speed prior on a miss.
    for band in dict.fromkeys((baseband, 3.5)):
        for modes in _modes(z, unique[spectral], band, tol):
            result = _fit_modes(modes, ft, observed, times, data, tol, stock_only)
            if result is not None:
                return result
    return None


def _fit_modes(modes, ft, observed, times, data, tol, stock_only):
    starts = list(_seeds(modes))
    stock = []
    for i, (seed, slots) in enumerate(starts):
        fixed = seed.copy()
        fixed[slots + 3] = np.sign(seed[slots + 3]) * STOCK_SLOPE
        # With specified optics the tone magnitudes inform d and g. Keep the
        # model glass and active stock wedges fixed in this search.
        free = np.r_[slots, slots + 6, 12, 13, 14, 15, 16, 17]
        stock.append((_worst(fixed, ft, observed), i, fixed, free))
    ranked = sorted(((_worst(x, ft, observed), i, x, np.r_[slots, slots+3, slots+6, 14, 15])
                     for i, (x, slots) in enumerate(starts)),
                    key=lambda item: item[:2])
    target = tol * (1 - 1e-8)

    def witness(x):
        hits, allowed = forward_batch(x[None, :], check_physical=True, times=times)
        if allowed[0] and np.max(abs(hits[:, 0] - data.ravel())) <= target:
            candidate = chart(x)
            for j in range(3):
                if x[j+9] == INDEX:
                    candidate[f"n{j+1}"] = "1.51509"
            return candidate
        return None

    nominal = []
    for _, i, seed, free in sorted(stock, key=lambda item: item[:2])[:4]:
        x = _correct(seed, free, ft, observed, target * .8, 5)
        if (candidate := witness(x)) is not None:
            return candidate
        nominal.append((_worst(x, ft, observed), i, x))
    if stock_only:
        return None
    for _, _, x in sorted(nominal, key=lambda item: item[:2])[:2]:
        # Fit on dispersed rows plus those closest to violating the bands.
        # All original observations remain in the acceptance test.
        missed = np.max(abs(forward_batch(x[None, :], times=times)[:, 0].reshape(-1, 2) - data), axis=1)
        worst = np.argsort(-missed, kind="stable")[:24]
        rows = np.union1d(_spread(len(times), 128), worst)
        trial = _tolerance_fit(x, times[rows], data[rows], target * .8)
        candidate = witness(trial)
        if candidate is not None and stock_wedges(candidate):
            return candidate
    finalists = []
    for _, i, seed, free in ranked:
        if (candidate := witness(seed)) is not None:
            return candidate
        x = _correct(seed, free, ft, observed, target * .8, 4)
        if (candidate := witness(x)) is not None:
            return candidate
        finalists.append((_worst(x, ft, observed), i, x, free))
    for _, _, x, free in sorted(finalists, key=lambda item: item[:2])[:3]:
        # Geometry/launch ambiguity is harmless: allow all four geometric
        # settings to move when the short correction did not meet the bands.
        free = np.r_[free, 12, 13, 16, 17]
        x = _correct(x, free, ft, observed, target * .8, 10)
        if (candidate := witness(x)) is not None:
            return candidate
        if len(times) >= 9 and len(times) <= 2048 and _worst(x, times, data) < 5 * tol:
            trial = minimax(x, data.ravel(), target=target, steps=6, times=times)
            if (candidate := witness(trial)) is not None:
                return candidate
    return None


def propose(times, pairs, epsilon, *, stock_only=False):
    """Return an unchecked rational chart or None from the supplied readings alone.

    Supports any-length finite records; this spectral heuristic attempts a fit
    for at least eight distinct times and a positive epsilon. The complete
    workpiece decision and exact validation remain applicable independently.
    Set stock_only=True to try only nominal N-BK7 / 3°53′ moving wedges
    (two or three optically active slots) with fitted rates and bench geometry.
    """
    times, data = _floats(times), _floats(pairs)
    tol = float(Fraction(epsilon) if isinstance(epsilon, str) else epsilon)
    if data.size == 0:
        data = data.reshape(0, 2)
    if (times.ndim != 1 or data.shape != (len(times), 2) or not np.isfinite(times).all()
            or not np.isfinite(data).all() or not np.isfinite(tol) or tol < 0):
        raise ValueError("expected finite timestamps, planar readings and nonnegative epsilon")
    threads = threadpool_limits(limits=1) if threadpool_limits else nullcontext()
    with threads, np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        try:
            return _search(times, data, tol, stock_only)
        except (FloatingPointError, np.linalg.LinAlgError):
            return None
