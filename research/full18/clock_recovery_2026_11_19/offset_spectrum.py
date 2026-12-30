"""Sparse two-dimensional frequency proposals on real, irregular clock offsets."""

import numpy as np
from scipy.fft import fft, next_fast_len
from scipy.optimize import least_squares


def order_score(diff, widths, order):
    """Rank proposals by penalized residual, with a floor at observed precision."""
    count = 2 * len(diff)
    resolution = max(1e-12, float(np.median(widths)))
    rms2 = np.vdot(diff, diff).real / count
    return count * np.log(max(resolution**2, rms2)) + (4 * order + 2) * np.log(count)


def _strength(correlation, dc, samples):
    norms = samples - abs(dc) ** 2 / samples
    usable = norms > samples * 1e-10
    norms[~usable] = 1
    value = abs(correlation) ** 2 / norms
    value[~usable] = -np.inf
    return value


def _fft_correlate(integer, phasors, values, length):
    """Correlate on alpha=k/length-1/2, including repeated or negative indices."""
    locations = integer % length
    signed = (1 - 2 * (integer % 2)) * values
    samples = phasors * signed[:, None]
    array = np.zeros((phasors.shape[1], length), dtype=complex)
    if len(np.unique(locations)) == len(locations):
        array[:, locations] = samples.T
    else:
        np.add.at(array.T, locations, samples)
    return fft(array, axis=1, overwrite_x=True, workers=1).T


def _fft_peak(integer, u, fine_grid, length, diff):
    # Each transform and its scratch space use a bounded block. Recomputing
    # the DC norm per block avoids storing the full coarse/fine grid.
    width = max(1, 131_072 // max(length, len(u)))
    best = (-np.inf, 0, 0)
    for start in range(0, len(fine_grid), width):
        fine = fine_grid[start : start + width]
        phasors = np.exp(-2j * np.pi * u[:, None] * fine)
        dc = _fft_correlate(integer, phasors, np.ones(len(integer)), length)
        value = _fft_correlate(integer, phasors, diff, length)
        strength = _strength(value, dc, len(integer))
        i, j = np.unravel_index(np.argmax(strength), strength.shape)
        candidate = (strength[i, j], -int(i), -int(start + j))
        best = max(best, candidate)
    return -best[1], -best[2]


def _least_squares_tones(n, u, values, coarse, fine, cap):
    order = len(coarse)

    def regress(parameters):
        turns = n[:, None] * parameters[:order] + u[:, None] * parameters[order:]
        atoms = np.column_stack((np.ones(len(n)), np.exp(2j * np.pi * turns)))
        weights = np.linalg.lstsq(atoms, values, rcond=1e-12)[0]
        return values - atoms @ weights, weights

    def residual(parameters):
        diff, _ = regress(parameters)
        return np.r_[diff.real, diff.imag]

    # Coarse frequencies are periodic in one turn. Allow a peak straddling
    # the Fourier seam to move continuously during refinement.
    radius = 2 / max(1, np.ptp(n))
    low = np.r_[coarse - radius, np.full(order, -cap)]
    high = np.r_[coarse + radius, np.full(order, cap)]
    fit = least_squares(residual, np.r_[coarse, fine], bounds=(low, high), x_scale="jac", max_nfev=50)
    diff, weights = regress(fit.x)
    coarse = (fit.x[:order] + 0.5) % 1 - 0.5
    return (weights[0], coarse, weights[1:]), fit.x[order:], diff


def proposed_modes(n, u, data, cap, capacity, widths, diagnostics):
    """Matched-filter pursuit and joint continuous refinement of each model order.

    Grid sizes follow the two observed apertures. Conjugate Fourier factors
    give every correlation in one complex matrix product per pursuit step.
    The second grid is one real slope per atom, common to all observations.
    """
    samples = len(n)
    count_a = max(16, int(np.ceil(6 * np.ptp(n))))
    count_f = max(3, 1 + int(np.ceil(6 * 2 * cap * np.ptp(u))))
    cells = count_a * count_f
    dense = cells <= 700_000 and cells * samples <= 30_000_000
    if not dense:
        count_a = next_fast_len(count_a)
        cells = count_a * count_f
    factor = max(1, (int(count_a) - 1).bit_length())
    fft_work = 2 * capacity * cells * factor
    if diagnostics is not None:
        diagnostics.update(
            phase_lift_wide_shape=[count_a, count_f],
            phase_lift_wide_samples=samples,
            phase_lift_wide_transform="dense" if dense else "blocked_fft",
        )
        if dense:
            diagnostics["phase_lift_wide_complex_macs"] = (capacity + 1) * cells * samples
        else:
            diagnostics["phase_lift_wide_fft_work"] = fft_work
    # The large-grid route scales as M*L*log(M) at fixed pursuit order, with
    # bounded buffers, independently of the number of measured rows in each
    # coarse bin. This is an explicit compute budget for an accelerator.
    if not dense and (fft_work > 180_000_000 or count_a > 131_072):
        if diagnostics is not None:
            diagnostics["phase_lift_wide_skipped"] = "matched filter exceeds budget"
        return
    coarse_grid = np.linspace(-0.5, 0.5, count_a, endpoint=False)
    fine_grid = np.linspace(-cap, cap, count_f)
    if dense:
        left = np.exp(-2j * np.pi * coarse_grid[:, None] * n)
        right = np.exp(-2j * np.pi * u[:, None] * fine_grid)
        dc = left @ right
    else:
        integer = n.astype(np.int64)
    values = data[:, 0] + 1j * data[:, 1]
    diff = values - values.mean()
    coarse = fine = np.empty(0)
    proposals = []
    for order in range(1, capacity + 1):
        if dense:
            strength = _strength((left * diff) @ right, dc, samples)
            row, col = np.unravel_index(np.argmax(strength), strength.shape)
        else:
            row, col = _fft_peak(integer, u, fine_grid, count_a, diff)
        coarse = np.r_[coarse, coarse_grid[row]]
        fine = np.r_[fine, fine_grid[col]]
        mode, fine, diff = _least_squares_tones(n, u, values, coarse, fine, cap)
        coarse = mode[1]
        proposals.append((order_score(diff, widths, order), mode, fine))
    for _, mode, fine in sorted(proposals, key=lambda item: item[0]):
        yield mode, fine
