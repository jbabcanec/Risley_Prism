"""Vectorized candidate generator for the centered disk construction.

proposals(points, epsilon, deadline, ordered, stop) yields (x, times).
points is an m by 2 array in mm, epsilon a positive coordinate tolerance
in mm, deadline a duration in seconds or None, and stop an absolute
perf_counter() limit. Times are returned in input-row order, even for an
unordered pattern. The 18-vector consists of Hz, wedge slopes, initial
phases in turns, indices, distance, gap, launch slopes and source offsets.

All arithmetic here is approximate. A proposal needs independent replay.
Exhausting the iterator says nothing about infeasibility or optimal time.
"""

from math import ceil, pi, sqrt, tau
from time import perf_counter

import numpy as np


_N, _V = 1.55, 3.5
_NU = _N * _N - 1.0


def _bench(slope):
    """Flat first plate, then two active prisms. Null the opposite-phase ray."""
    k = _NU / (_N + sqrt(1 - _NU * slope**2))
    q = k * slope
    p = .5 * q / (_N - k)
    h = sqrt(_N**2 - q*q)
    lo, hi = slope, min(.317, 1.2*slope)
    # Bracket the zero using the axial-plane exit intersection. At small
    # slope the center condition requires a slightly larger final wedge.
    for _ in range(48):
        w = (lo + hi) * .5
        b = h + w*q
        c = _NU / (b + sqrt(b*b - _NU*(1 + w*w)))
        e = p + q * (3 - w*p) / b
        if e + (200 + w*e) * (q - c*w) / (h - c) > 0:
            lo = w
        else:
            hi = w
    return slope, (lo + hi)*.5, p, q, h


def _base(bench, u, derivative=False):
    """Complex spot and optional last-rotor derivative per radian."""
    _, w, p, q, h = bench
    b = h - u.real*q
    disc = np.sqrt(b*b - _NU*(1 + w*w))
    k = _NU / (b + disc)
    z = h - k
    length = (3 + u.real*p) * h / b
    out = (q + k*u) / z
    spot = p + length*(q/h) + (203 - length)*out
    if not derivative:
        return spot
    dk = -k * q * u.imag / disc
    dl = -u.imag * (p*h + 3*q)*h / (b*b)
    return spot, dl * (q/h - out) + (203 - length) * ((u + out)*dk + 1j*k*u) / z


def _inverse(bench, targets, stop):
    # Radius depends only on relative phase. Opposite signs of that angle
    # produce the two possible handednesses. The bracket only needs continuity.
    radius = np.abs(targets)
    w = bench[1]
    lo, hi = np.zeros_like(radius), np.full_like(radius, pi)
    for j in range(48):
        if j % 8 == 0 and perf_counter() >= stop:
            return None
        d = (lo + hi) * .5
        outward = np.abs(_base(bench, w*(np.cos(d) + 1j*np.sin(d)))) > radius
        lo = np.where(outward, d, lo)
        hi = np.where(outward, hi, d)
    d = np.where(radius == 0, pi, .5*(lo + hi))
    delta = np.stack((d, -d))
    pos, vel = _base(bench, w*np.exp(1j*delta), True)
    a = np.angle(targets) - np.angle(pos)
    a = np.where(radius == 0, 0., a)
    rotation = np.exp(1j*a)
    j3 = tau * rotation * vel
    j2 = 1j*tau * rotation * pos - j3
    return a / tau, (a + delta) / tau, j2, j3, rotation*pos - targets


def _ordered(x, period):
    """Shortest lift of the given two residues per row, trying both starts."""
    low, high = np.sort(x, axis=0).tolist()
    best = None
    for first in (low[0], high[0]):
        if first >= period:
            continue
        pos, previous, base = [first], first, 0.
        for a, b in zip(low[1:], high[1:]):
            if a >= previous:
                previous = a
            elif previous <= b < period:
                previous = b
            else:
                base += period
                previous = a
            pos.append(base + previous)
        if best is None or pos[-1] - first < best[-1] - best[0]:
            best = pos
    return best[0], np.asarray(best) - best[0]


def _unordered(x, period):
    """Shortest circular interval containing an available hit for every row."""
    n = x.shape[1]
    ids = np.flatnonzero(np.isfinite(x.ravel()))
    values = x.ravel()[ids]
    order = np.argsort(values)
    values, labels = values[order], (ids[order] % n).tolist()
    cycle = np.concatenate((values, values + period)).tolist()
    rows = labels + labels
    counts = [0]*n
    begin, end, covered, width = 0, 0, 0, np.inf
    for left in range(len(labels)):
        while covered < n:
            row = rows[end]
            if counts[row] == 0:
                covered += 1
            counts[row] += 1
            end += 1
        if cycle[end - 1] - cycle[left] < width:
            begin, width = left, cycle[end - 1] - cycle[left]
        row = rows[left]
        counts[row] -= 1
        if counts[row] == 0:
            covered -= 1
    first = cycle[begin]
    with np.errstate(invalid="ignore"):
        relative = np.where(np.isfinite(x), (x - first) % period, np.inf)
    return first, np.min(relative, axis=0)


def _schedule(hits, period, ordered):
    best = None
    for sign in ((1, -1) if ordered else (1,)):
        if sign < 0:
            with np.errstate(invalid="ignore"):
                x = np.where(np.isfinite(hits), (-hits) % period, np.inf)
                x = np.where(x == period, 0., x)
        else:
            x = hits
        start, elapsed = (_ordered if ordered else _unordered)(x, period)
        duration = elapsed.max()
        if best is None or duration < best[0]:
            best = duration, sign, sign*start, elapsed
    _, sign, start, elapsed = best
    times = elapsed / _V
    ids = np.arange(len(times)) if ordered else np.argsort(times)
    # Coincident targets may share an approximate hit. Separate exposures
    # in machine time, leaving any resulting residual for the replay checker.
    if np.any(np.diff(times[ids]) <= 0):
        for i, j in zip(ids[:-1], ids[1:]):
            if times[j] <= times[i]:
                times[j] = max(times[i]+1.e-14, np.nextafter(times[i], np.inf))
    return sign, start, times


def _vector(bench, sign, ratio, start, offset):
    phases = (np.array([start, start*ratio + offset]) + .5) % 1 - .5
    return np.array([0., sign*_V, sign*_V*ratio, 0., *bench[:2],
                     0., *phases, _N, _N, _N, 200., .5, 0., 0., 0., 0.])


def _pitch(bench, targets, inv, period, h, shift, epsilon):
    """Project onto the closed phase line (x, (h x + shift)/period).

    For x=a+k, the integer residue of h*k nearest period*b-h*a-shift
    gives a last-phase error at most half a pitch. Slide x continuously
    to minimize the linearized largest coordinate error, then replay.
    """
    a, b, j2, j3, residual = inv
    ratio = h/period
    r = period*b - h*a - shift
    j = np.rint(r)
    mismatch = (j - r) / period
    velocity = j2 + ratio*j3
    error = residual + j3*mismatch
    correction = -(np.sign(velocity.real)*error.real + np.sign(velocity.imag)*error.imag)
    correction /= np.maximum(1.e-15, np.abs(velocity.real) + np.abs(velocity.imag))
    correction = np.clip(correction, -2./period, 2./period)
    # Compare two slides, including the unrefined phase from the disk theorem.
    delta = b - a + mismatch
    best = np.full_like(a, np.inf)
    slide = np.zeros_like(a)
    for dx in (correction, 0.):
        u = bench[1]*np.exp(1j*tau*(delta + (ratio - 1)*dx))
        err = _base(bench, u)*np.exp(1j*tau*(a + dx)) - targets
        norm = np.maximum(np.abs(err.real), np.abs(err.imag))
        slide = np.where(norm < best, dx, slide)
        best = np.minimum(best, norm)
    if np.any(np.min(best, axis=0) >= epsilon):
        return None
    # All pitches used here have h = ±1 modulo period.
    k = j if h in (1, 1 - period) else -j
    phase = (a + k + slide) % period
    return np.where(best < epsilon, np.where(phase == period, 0., phase), np.inf)


def proposals(points, epsilon, deadline, ordered, stop):
    """Yield approximate scanner/time pairs. No decision is made here."""
    if epsilon <= 0 or not np.isfinite(epsilon) or perf_counter() >= stop:
        return
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points):
        return
    if not np.isfinite(points).all():
        return
    limit = np.inf if deadline is None else float(deadline)
    if limit < 0 or (len(points) > 1 and limit == 0):
        return
    if np.max(np.abs(points)) < epsilon:
        yield _vector((0., 0.), 0, 0., 0., 0.), np.arange(len(points))*(
            min(limit, 1.) / len(points))
        return
    targets = points[:, 0] + 1j*points[:, 1]
    radii = np.abs(targets)
    radius = radii.max()
    if not np.isfinite(radius) or radius > 78.2 + 1.42*epsilon:
        return
    # Scale to the occupied radius to reduce pitch. The last bench is the
    # original, unscaled disk. Only it uses the global theorem constants.
    adaptive = min(.30, radius/218.)
    for slope in dict.fromkeys((adaptive, .30)):
        if perf_counter() >= stop:
            return
        bench = _bench(slope)
        inv = _inverse(bench, targets, stop)
        if inv is None:
            return
        _, _, j2, j3, _ = inv
        candidates = []
        if radii.max() - radii.min() < 1.99*epsilon:
            # A common relative phase produces an exact circular trace.
            mid = .5*(radii.min() + radii.max())
            z = _inverse(bench, np.array([mid + 0j]), stop)
            if z is None:
                return
            phase = (np.angle(targets)/tau + z[0][0, 0]) % 1
            direction, start, times = _schedule(np.stack((phase, phase)), 1, ordered)
            if times.max() <= limit:
                yield _vector(bench, direction, 1., start, z[1][0, 0]-z[0][0, 0]), times

        # At ideal phases, project the pitch mismatch onto the normal to the
        # velocity. This estimates the required integer spacing for three
        # different motor directions, without a grid of unknown timestamps.
        determinant = np.abs(j2.real*j3.imag - j2.imag*j3.real)
        pitches = []
        for sense in (0, -1, 1):
            v = j2 + sense*j3
            sensitivity = determinant / np.maximum(1.e-14, np.abs(v.real) + np.abs(v.imag))
            cost = float(np.max(np.min(sensitivity, axis=0))) / (2*epsilon)
            for factor in (.84, 1.04, 1.33):
                D = max(2, ceil(factor * min(cost, 2.**48)))
                pitches.append((D, sense*(D-1) if sense else 1))
        pitches.extend([(max(2, ceil(min(2.**48, 2.4*float(radius)/epsilon))), 1),
                        (max(1, ceil(min(2.**48, 200./epsilon))), 1)])
        seen = set()
        for D, h in sorted(pitches):
            if perf_counter() >= stop:
                break
            if (D, h) in seen:
                continue
            seen.add((D, h))
            before = perf_counter()
            hits = _pitch(bench, targets, inv, D, h, 0., epsilon)
            if hits is None:
                continue
            direction, start, times = _schedule(hits, D, ordered)
            if times.max() <= limit:
                candidates.append((times.max(), _vector(bench, direction, h/D, start, 0.), times))
                if len(points) >= 8192 or perf_counter() + 3*(perf_counter()-before) >= stop:
                    break
        for _, x, times in sorted(candidates, key=lambda entry: entry[0]):
            if perf_counter() >= stop:
                return
            yield x, times
