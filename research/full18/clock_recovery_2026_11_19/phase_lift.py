"""Observation-only scanner proposals in coordinates adapted to a sparse clock.

Write t_i - epoch = P n_i + u_i with exact rational P and u_i. A rotor with
speed f Hz produces exactly n_i a + u_i f turns, modulo one, for a=fP mod 1.
Relax these two coefficients independently, fit the coupled optics, and project
back by rounding one winding per rotor. The relax-and-round step is a proposal.
All physical outputs still require independent replay on the original times.
"""

from contextlib import nullcontext
from fractions import Fraction as Q
from math import lcm
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, lsq_linear

STOCK = Path(__file__).resolve().parents[1] / "yes_guarantee_2026_11_18"
sys.path.insert(0, str(STOCK))
import full_phase_proposals as bench
import blind_fit

if __package__:
    from . import clock_theory, offset_spectrum
else:
    import clock_theory
    import offset_spectrum


def clock_coordinates(clock):
    """Use nearest-integer gap multiples, then fit an exact centered cadence."""
    clock = tuple(map(Q, clock))
    gaps = [b - a for a, b in zip(clock, clock[1:])]
    if not gaps or min(gaps) <= 0:
        raise ValueError("need at least two strictly increasing timestamps")
    typical = sorted(gaps)[len(gaps) // 2]
    stamps = [0]
    for gap in gaps:
        stamps.append(stamps[-1] + max(1, round(gap / typical)))
    middle = len(clock) // 2
    indices = [n - stamps[middle] for n in stamps]
    times = [t - clock[middle] for t in clock]
    end_period = (clock[-1] - clock[0]) / stamps[-1]
    if all(t == n * end_period for n, t in zip(indices, times)):
        return end_period, indices, [Q(0)] * len(clock), clock[middle]
    denominator = 1
    for t in times:
        denominator = lcm(denominator, t.denominator)
        if denominator.bit_length() > 2048:
            # Any rational cadence gives the exact decomposition below. A
            # common dyadic quantum avoids building the product of thousands
            # of unrelated timestamp denominators just to estimate cadence.
            unit = 2**96
            rounded = sum(n * round(unit * t) for n, t in zip(indices, times))
            period = Q(rounded, unit * sum(n * n for n in indices))
            break
    else:
        period = sum(n * t for n, t in zip(indices, times)) / sum(n * n for n in indices)
    residual = [t - n * period for t, n in zip(times, indices)]
    return period, indices, residual, clock[middle]


def _floor_sum(count, slope, intercept):
    """Sum floor(slope*j + intercept) for j in range(count), by Euclid."""
    denominator = lcm(slope.denominator, intercept.denominator)
    a, b = int(slope * denominator), int(intercept * denominator)
    total = 0
    while True:
        qa, a = divmod(a, denominator)
        qb, b = divmod(b, denominator)
        total += count * (count - 1) // 2 * qa + count * qb
        quotient, remainder = divmod(a * count + b, denominator)
        if quotient == 0:
            return total
        count, b, a, denominator = quotient, remainder, denominator, a


def _winding(a, fine, period, cap, *, origin_phase=None):
    """Nearest bounded winding, optionally honoring the original phase prior.

    A signed wedge makes the legal time-zero phase periodic in half turns.
    For fixed k, the test is distance(2*(phase_at_epoch - epoch*(a+k)/P),
    Z) <= 1/10. Exact floor sums count the legal k in a whole interval,
    allowing a nearest-point search without stepping through winding values.
    """
    lo, hi = (-cap * period - a).__ceil__(), (cap * period - a).__floor__()
    if lo > hi:
        return None
    center = period * fine - a
    best = min(hi, max(lo, round(center)))
    if origin_phase is None:
        return best
    phase, epoch = origin_phase
    slope = -2 * epoch / period
    intercept = 2 * phase + slope * a
    halfwidth = Q(1, 10)

    def legal(k):
        value = intercept + slope * k
        return abs(value - round(value)) <= halfwidth

    if legal(best):
        return best

    def count(first, last):
        size = last - first + 1
        at_first = intercept + slope * first
        return (
            size
            + _floor_sum(size, slope, halfwidth + at_first)
            + _floor_sum(size, -slope, halfwidth - at_first)
        )

    if not count(lo, hi):
        # A fitted phase may be just outside the native interval. Return a
        # proposal for the explicitly bounded original-clock polish below.
        return best
    near, far = 0, max(best - lo, hi - best)
    while far - near > 1:
        radius = (near + far) // 2
        if count(max(lo, best - radius), min(hi, best + radius)):
            far = radius
        else:
            near = radius
    endpoints = [k for k in (best - far, best + far) if lo <= k <= hi and legal(k)]
    return min(endpoints, key=lambda k: abs(k - center))


def _all_bands(times, pairs, eps):
    groups = {}
    for t, row in zip(times, pairs, strict=True):
        t = Q(t)
        band = tuple((Q(y) - eps, Q(y) + eps) for y in row)
        if t in groups:
            band = tuple(
                (max(lo, l), min(hi, h)) for (lo, hi), (l, h) in zip(groups[t], band, strict=True)
            )
        if any(lo > hi for lo, hi in band):
            return [], None, None
        groups[t] = band
    clock = sorted(groups)
    targets = np.asarray([[float((lo + hi) / 2) for lo, hi in groups[t]] for t in clock])
    widths = np.asarray([[float((hi - lo) / 2) for lo, hi in groups[t]] for t in clock])
    return clock, targets, widths


def _tone_fit(modes, n, u, data, cap):
    """Separate coarse and residual frequencies by variable projection."""
    _, rates, _ = modes
    order = len(rates)
    z = data[:, 0] + 1j * data[:, 1]

    def coefficients(x):
        phase = n[:, None] * x[:order] + u[:, None] * x[order:]
        basis = np.column_stack([np.ones(len(n)), np.exp(2j * np.pi * phase)])
        amplitude = np.linalg.lstsq(basis, z, rcond=1e-12)[0]
        return basis @ amplitude - z, amplitude

    def residual(x):
        r, _ = coefficients(x)
        return np.r_[r.real, r.imag]

    radius = min(0.12, 1.5 / np.ptp(n))
    guess = np.r_[rates, np.zeros(order)]
    bound = (np.r_[rates - radius, np.full(order, -cap)], np.r_[rates + radius, np.full(order, cap)])
    fit = least_squares(residual, guess, bounds=bound, x_scale="jac", max_nfev=48)
    _, amp = coefficients(fit.x)
    return (amp[0], fit.x[:order], amp[1:]), fit.x[order:]


def _narrow_modes(n, u, data, capacity, cap, epsilon, widths, full):
    values = data[:, 0] + 1j * data[:, 1]
    starts = bench._modes(n, values, capacity, 0.5, epsilon)
    scored = []
    for mode in starts:
        if not len(mode[1]):
            continue
        fitted, fine = _tone_fit(mode, n, u, data, cap)
        if full:
            dc, coarse, amplitudes = fitted
            phase = n[:, None] * coarse + u[:, None] * fine
            error = values - dc - np.exp(2j * np.pi * phase) @ amplitudes
            scored.append((offset_spectrum.order_score(error, widths, len(fine)), fitted, fine))
        else:
            yield fitted, fine
    for _, mode, fine in sorted(scored, key=lambda item: item[0]):
        yield mode, fine


def _screen(parameters, n, u):
    """Use the original coupled forward kernel at a batch of per-row phases."""
    points = np.atleast_2d(parameters)
    count, samples = len(points), len(n)
    native = np.broadcast_to(points[:, None, :18], (count, samples, 18)).copy()
    native[:, :, 6:9] += (
        2
        * np.pi
        * (points[:, None, :3] * n[None, :, None] + points[:, None, 18:21] * u[None, :, None])
    )
    native[:, :, :3] = 0
    return bench.forward_batch(native.reshape(-1, 18), times=np.zeros(1)).T.reshape(
        count, samples * 2
    )


def _lift_fit(seed, slots, tied, n, u, target, cap, *, iterations, wedge=False, full=False):
    columns = [
        *tied,
        *[[j + 18 for j in group] for group in tied],
        *[[j + 6] for j in slots],
        *[[j] for j in range(12, 18)],
    ]
    if wedge:
        columns.extend([[j + 3] for j in slots])
    if wedge and full:
        columns.extend([[j + 9] for j in slots])
    if not np.any(u):
        columns = [c for c in columns if c[0] < 18]
    axes = [c[0] for c in columns]
    lo = np.r_[
        [-1.0] * 3,
        [np.tan(np.deg2rad(float(bench.bounds.WEDGE_DEGREES - bench.bounds.WEDGE_TOLERANCE)))] * 3,
        [-8 * np.pi] * 3,
        [bench.N] * 3,
        [50.0, 2.0, -bench.BEAM, -bench.BEAM, -5.0, -5.0],
        [-cap] * 3,
    ]
    hi = np.r_[
        [1.0] * 3,
        [np.tan(np.deg2rad(float(bench.bounds.WEDGE_DEGREES + bench.bounds.WEDGE_TOLERANCE)))] * 3,
        [8 * np.pi] * 3,
        [bench.N] * 3,
        [200.0, 15.0, bench.BEAM, bench.BEAM, 5.0, 5.0],
        [cap] * 3,
    ]
    if full:
        lo[3:6], hi[3:6] = 0, blind_fit.SLOPE
        lo[9:12], hi[9:12] = 1.3, 1.8
    base = seed.copy()
    step = np.zeros((len(axes), len(seed)))
    for i, col in enumerate(columns):
        step[i, col] = 1
        base[col] = 0

    def residual(x):
        return _screen(base + x @ step, n, u)[0] - target

    def jac(x):
        return _screen(base + x @ step + 1e-22j * step, n, u).imag.T / 1e-22

    fit = least_squares(
        residual,
        np.clip(seed[axes], lo[axes], hi[axes]),
        bounds=(lo[axes], hi[axes]),
        jac=jac,
        x_scale="jac",
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
        max_nfev=iterations,
    )
    return base + fit.x @ step


def _full_polish(seed, epoch, elapsed, target, widths):
    """Enforce the native wedge/phase prior at time zero, with all indices free."""
    phase = np.remainder(seed[6:9] - 2 * np.pi * float(epoch) * seed[:3] + np.pi, 2 * np.pi) - np.pi
    signs = np.where(np.cos(phase) >= 0, 1.0, -1.0)
    point = seed.copy()
    point[3:6] *= signs
    point[6:9] = np.angle(signs * np.exp(1j * phase))
    point = np.clip(point, blind_fit.LOW, blind_fit.HIGH)
    yield blind_fit.chart(point)
    # Optimize small frequency increments on the actual clock. Constraining
    # phase at epoch zero preserves the older full18 prior exactly on replay.
    original = elapsed + float(epoch)
    goal = target.ravel()
    geo = np.array([12, 13, 16, 17])  # d, g, bx, by enter affinely
    optics = np.array([*range(12), 14, 15])
    low, high = blind_fit.LOW, blind_fit.HIGH
    mid = (low[geo] + high[geo]) / 2
    radius = (high[geo] - low[geo]) / 2
    probes = np.broadcast_to(point, (5, 18)).copy()
    probes[:, geo] = mid
    probes[1:, geo] += np.diag(radius)
    # Profiling the four affine coordinates reduces the nonlinear system
    # to 14 variables, removes the almost parallel beam and translation
    # columns and uses all measured rows to choose geometry.
    saved = {}

    def profiled(y):
        if np.array_equal(y, saved.get("y")):
            return saved["value"]
        probes[:, optics] = y
        hits = blind_fit.forward_batch(probes, times=original)
        affine = hits[:, 1:] - hits[:, [0]]
        rhs = goal - hits[:, 0]
        geometry = np.linalg.lstsq(affine, rhs, rcond=None)[0]
        free = np.ones(len(geo), dtype=bool)
        if np.any(abs(geometry) > 1):
            bounded = lsq_linear(affine, rhs, bounds=(-1, 1), method="bvls")
            geometry = bounded.x
            free = bounded.active_mask == 0
        native = point.copy()
        native[optics], native[geo] = y, mid + radius * geometry
        error = affine @ geometry - rhs
        value = (native, error, affine[:, free])
        saved.update(y=y.copy(), value=value)
        return value

    def residual(y):
        return profiled(y)[1]

    def jacobian(y):
        native, _, affine = profiled(y)
        step = np.eye(18)[optics] * 1e-22j
        fixed = blind_fit.forward_batch(native + step, times=original).imag / 1e-22
        # Kaufman's projected Gauss-Newton Jacobian has the exact gradient
        # on each stable geometry active set, and is exact at zero residual.
        return fixed - affine @ np.linalg.lstsq(affine, fixed, rcond=None)[0]

    estimate = least_squares(
        residual,
        point[optics],
        jac=jacobian,
        x_scale="jac",
        bounds=(low[optics], high[optics]),
        ftol=1e-13,
        xtol=1e-13,
        gtol=1e-13,
        max_nfev=350,
    )
    native, error, _ = profiled(estimate.x)
    yield blind_fit.chart(native)
    # Center fitting can lose a valid spectrum with unequal margins. In the
    # original coordinates, fit the closed bands with a reserve for replay.
    widths = 0.9 * widths.ravel()
    if np.any(abs(error) > widths) and np.any(widths > 0):

        def band_residual(x):
            diff = blind_fit.forward_batch(x[None, :], times=original)[:, 0] - goal
            return np.sign(diff) * np.maximum(abs(diff) - widths, 0)

        def band_jacobian(x):
            value = blind_fit.forward_batch(x + np.eye(18) * 1e-22j, times=original)
            return value.imag / 1e-22 * (abs(value[:, [0]].real - goal[:, None]) > widths[:, None])

        band = least_squares(
            band_residual,
            native,
            jac=band_jacobian,
            x_scale="jac",
            bounds=(low, high),
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=70,
        )
        yield blind_fit.chart(band.x)


def _proposal_stream(times, pairs, eps, profile, diagnostics, wide):
    full = profile == "full18"
    capacity, capq = {
        "pair": (2, bench.bounds.SLOW_CAP),
        "triple": (3, bench.bounds.FAST_CAP),
        "full18": (3, Q(7, 2)),
    }[profile]
    cap = float(capq)
    clock, data, widths = _all_bands(times, pairs, Q(eps))
    if len(clock) < 2 * capacity + 4:
        return
    p, indices, offsets, epoch = clock_coordinates(clock)
    # The accelerator assumes a coarse sampling interval and bounded jitter.
    drift = capq * (max(offsets) - min(offsets))
    time_radius = max(abs(clock[0]), abs(clock[-1]))
    if (
        capq * p <= Q(1, 2)
        or (wide and drift == 0)
        or (not wide and drift > 1)
        or max(abs(i) for i in indices) > 2**45
        or (full and time_radius > 2**51)
        or max(map(abs, offsets)) > 2**45
    ):
        return
    n, u = np.asarray(indices, dtype=float), np.asarray(offsets, dtype=float)
    elapsed = (
        np.asarray([float(t - epoch) for t in clock])
        if full or max(abs(clock[0] - epoch), abs(clock[-1] - epoch)) <= 2**51
        else None
    )
    if diagnostics is not None:
        diagnostics.update(
            phase_lift_period=str(p),
            phase_lift_offset_span_s=float(np.ptp(u)),
            phase_lift_order_screens=0,
            phase_lift_relaxed_fits=0,
            phase_lift_projections=0,
        )
    sample = bench._spread(len(clock), 200)
    if wide:
        spectral = offset_spectrum.proposed_modes(
            n[sample], u[sample], data[sample], cap, capacity, widths[sample], diagnostics
        )
    else:
        spectral = _narrow_modes(
            n[sample], u[sample], data[sample], capacity, cap, float(eps), widths[sample], full
        )
    for mode, speeds in spectral:
        # Stage assignment uses unique labels; two modes with the same coarse
        # phase can still be separated by their slope on irregular offsets.
        labels = np.arange(1.0, len(speeds) + 1)
        labeled = mode[0], labels, mode[2]
        configs = []
        for x, slots, tied in bench._seeds(labeled, capacity):
            fitted = np.r_[x, np.zeros(3)]
            for group in tied:
                j = int(x[group[0]]) - 1
                members = np.asarray(group)
                fitted[members] = mode[1][j]
                fitted[members + 18] = speeds[j]
                if full and len(group) == 1:
                    lever = fitted[12] + (2 - members[0]) * (fitted[13] + 3 / bench.N)
                    fitted[members + 3] = min(
                        blind_fit.SLOPE, abs(mode[2][j]) / ((bench.N - 1) * lever)
                    )
            configs.append((fitted, slots, tied))
        if not configs:
            continue
        # In the unrestricted prior, first-order amplitudes cannot identify
        # optical stage order. Use the nonlinear mixed-angle terms to compare
        # the six bijections before full-data physical polishing. Each order
        # uses the same three measured coarse modes.
        compare_orders = full and len(mode[1]) == capacity
        if compare_orders:
            short = sample[bench._spread(len(sample), 48)]
            for i, (x, slots, tied) in enumerate(configs):
                x = _lift_fit(
                    x,
                    slots,
                    tied,
                    n[short],
                    u[short],
                    data[short].ravel(),
                    cap,
                    iterations=32,
                    wedge=True,
                    full=True,
                )
                configs[i] = x, slots, tied
            if diagnostics is not None:
                diagnostics["phase_lift_order_screens"] += len(configs)
        values = _screen(np.array([x for x, _, _ in configs]), n[sample], u[sample])
        ranked = np.argsort(np.max(abs(values - data[sample].ravel()), axis=1), kind="stable")
        retained = ranked if compare_orders else ranked[:4]
        for i in retained:
            x, slots, tied = configs[i]
            if diagnostics is not None:
                diagnostics["phase_lift_relaxed_fits"] += 1
            for free_wedge in ((True,) if compare_orders else (False, True)):
                x = _lift_fit(
                    x,
                    slots,
                    tied,
                    n[sample],
                    u[sample],
                    data[sample].ravel(),
                    cap,
                    iterations=55 if not free_wedge else 85,
                    wedge=free_wedge,
                    full=full,
                )
                physical = x[:18].copy()
                rates = {}
                for j in slots:
                    a = Q.from_float(x[j])
                    original = (Q.from_float(x[j + 6] / (2 * np.pi)), epoch) if full else None
                    winding = _winding(a, Q.from_float(x[18 + j]), p, capq, origin_phase=original)
                    if winding is None:
                        break
                    rates[j] = (a + winding) / p
                    physical[j] = float(rates[j])
                else:
                    if diagnostics is not None:
                        diagnostics["phase_lift_projections"] += 1
                    if full:
                        yield from _full_polish(physical, epoch, elapsed, data, widths)
                    else:
                        yield clock_theory.native_chart_at_zero(
                            physical, slots, rates, epoch, time_radius, capq
                        )
                        if elapsed is None or time_radius > 2**51:
                            continue
                        physical = bench._fit(
                            physical,
                            slots,
                            tied,
                            elapsed,
                            data,
                            cap,
                            tolerances=0.85 * widths,
                            iterations=45,
                        )
                        yield bench._chart(physical, slots, float(epoch), capq)


def _charts(times, pairs, eps, profile, diagnostics, wide):
    stream = _proposal_stream(times, pairs, eps, profile, diagnostics, wide)
    try:
        while True:
            with (
                bench.threadpool_limits(limits=1, user_api="blas")
                if bench.threadpool_limits
                else nullcontext()
            ):
                try:
                    result = next(stream)
                except StopIteration:
                    return
            yield result
    finally:
        stream.close()


def proposed_charts(times, pairs, eps, profile, *, diagnostics=None):
    """Fast one-dimensional initialization on clocks with narrow residual drift."""
    yield from _charts(times, pairs, eps, profile, diagnostics, False)


def proposed_wide(times, pairs, eps, profile, *, diagnostics=None):
    """Two-dimensional search with real residual drift, including coarse collisions."""
    yield from _charts(times, pairs, eps, profile, diagnostics, True)
