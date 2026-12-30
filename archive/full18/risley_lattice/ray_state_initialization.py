"""Scan-only proposals for the inverse ray-state multiple-shooting problem.

This module does not trace rays or call an optical forward/inverse solver.
It combines a greedy ellipse fit with a joint sparse spectrum, retains several
primitive-frequency explanations, and uses their circular parts to distribute
small-angle direction increments between ordered prisms. Material, beam and
geometry values below are starting guesses, never calibrated quantities or
constraints on the subsequent solve.

The proposals are heuristic. Harmonics can replace fundamentals, nearby lines
can merge, and a weak or stationary prism can be invisible. No true physical
parameters are supplied to this initializer.
"""

from itertools import combinations, permutations, product
import time

import numpy as np


# Primary methodological sources (these give no optical recovery guarantee):
# O'Leary and Rust, Variable Projection for Nonlinear Least Squares Problems,
# sections 2.2--2.3, https://www.cs.umd.edu/~oleary/software/varpro/varpro.pdf
# Bourguignon, Carfantan and Bohm, SparSpec, A&A 462 (2007), sections 3--5,
# https://doi.org/10.1051/0004-6361:20065452


class _InitializationStopped(RuntimeError):
    pass


def _stop_requested(deadline, stop):
    return ((deadline is not None and time.monotonic() >= deadline)
            or (stop is not None and bool(stop())))


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name + " must be a positive integer")
    return int(value)


def _inputs(observed, times, starts, wedge_limit_deg, speed_limit):
    if np.iscomplexobj(observed) or np.iscomplexobj(times):
        raise ValueError("Two real observation axes and real timestamps are required")
    scan = np.asarray(observed, dtype=float)
    clock = np.asarray(times, dtype=float)
    if scan.ndim != 2 or scan.shape[1] != 2 or len(scan) < 4:
        raise ValueError("observed must have shape (N, 2), with N >= 4")
    if clock.shape != (len(scan),):
        raise ValueError("times must contain one timestamp for every observed row")
    if not np.isfinite(scan).all() or not np.isfinite(clock).all():
        raise ValueError("Observations and timestamps must all be finite")
    if np.any(np.diff(clock) <= 0):
        raise ValueError("Supplied timestamps must be strictly increasing")
    if not np.isfinite(clock[-1] - clock[0]):
        raise ValueError("The timestamp span must be finite")
    count = _positive_integer(starts, "starts")
    wedge = float(wedge_limit_deg)
    speed = float(speed_limit)
    if not np.isfinite(wedge) or not 0 < wedge <= 18:
        raise ValueError("wedge_limit_deg must lie in (0, 18]")
    if not np.isfinite(speed) or not 0 < speed <= 3.5:
        raise ValueError("speed_limit must lie in (0, 3.5]")
    return scan.copy(), clock.copy(), count, wedge, speed


def _ellipse_fit(scan, times, frequencies):
    """Joint linear fit on the supplied clock; every observation is retained."""
    columns = [np.ones(len(times))]
    for frequency in frequencies:
        argument = 2 * np.pi * frequency * times
        columns.extend((np.cos(argument), np.sin(argument)))
    design = np.column_stack(columns)
    coefficients = np.linalg.lstsq(design, scan, rcond=None)[0]
    residual = scan - design @ coefficients
    return coefficients, residual


def _refine_frequencies(scan, times, frequencies, maximum, *, deadline=None, stop=None):
    """Local data-only variable projection, including both Jacobian terms.

    The residual derivative is -P D c - (Phi^+)^T D^T r. Using only the
    first term can be a poor approximation during initialization. The SVD
    avoids normal equations; a changing/truncated rank aborts this optional
    refinement rather than claiming the full-rank derivative remains valid.
    """
    from scipy.optimize import least_squares

    initial = np.asarray(frequencies, dtype=float)
    if _stop_requested(deadline, stop):
        return initial, "initialization_budget_reached"
    if not len(initial):
        return initial, "no_nonzero_lines"
    span = times[-1] - times[0]
    radius = 0.4 / span
    lower = np.maximum(initial - radius, min(1e-7 / span, maximum / 100))
    upper = np.minimum(initial + radius, maximum)
    if np.any(lower >= upper) or np.any(initial < lower) or np.any(initial > upper):
        return initial, "degenerate_frequency_bounds"
    cache = {}

    def state(frequencies):
        if _stop_requested(deadline, stop):
            raise _InitializationStopped()
        if "frequencies" in cache and np.array_equal(frequencies, cache["frequencies"]):
            return cache
        argument = 2 * np.pi * times[:, None] * frequencies[None, :]
        cosine, sine = np.cos(argument), np.sin(argument)
        design = np.column_stack((np.ones(len(times)),
                                  np.stack((cosine, sine), axis=-1).reshape(len(times), -1)))
        u, singular, vh = np.linalg.svd(design, full_matrices=False)
        if (len(singular) != design.shape[1] or
                singular[-1] <= 1e-9 * singular[0]):
            raise ArithmeticError("frequency_design_rank_loss")
        pinverse = (vh.T / singular) @ u.T
        coefficients = pinverse @ scan
        residual = scan - design @ coefficients
        derivatives = []
        for j in range(len(frequencies)):
            d = np.column_stack((-2 * np.pi * times * sine[:, j],
                                 2 * np.pi * times * cosine[:, j]))
            columns = slice(1 + 2 * j, 3 + 2 * j)
            direct = d @ coefficients[columns]
            projected = direct - u @ (u.T @ direct)
            residual_term = pinverse[columns].T @ (d.T @ residual)
            derivatives.append((-projected - residual_term).ravel())
        cache.clear()
        cache.update(frequencies=np.array(frequencies, copy=True), residual=residual.ravel(),
                     jacobian=np.column_stack(derivatives))
        return cache

    try:
        result = least_squares(lambda f: state(f)["residual"], initial,
                               jac=lambda f: state(f)["jacobian"],
                               bounds=(lower, upper), max_nfev=24,
                               ftol=1e-7, xtol=1e-8, gtol=1e-8)
        return result.x, "joint_variable_projection"
    except _InitializationStopped:
        return initial, "initialization_budget_reached"
    except (ArithmeticError, np.linalg.LinAlgError):
        return initial, "rank_loss_retained_unrefined_lines"


def _components_from_frequencies(scan, times, frequencies, *, sort=True):
    coefficients, residual = _ellipse_fit(scan, times, frequencies)
    components = []
    for index, frequency in enumerate(frequencies):
        cosine_coefficient, sine_coefficient = coefficients[1 + 2 * index:3 + 2 * index]
        cx, cy = cosine_coefficient
        sx, sy = sine_coefficient
        positive = complex(cx + sy, cy - sx) / 2
        negative = complex(cx - sy, cy + sx) / 2
        if abs(positive) >= abs(negative):
            speed, circular, conjugate = frequency, positive, negative
        else:
            speed, circular, conjugate = -frequency, negative, positive
        raw_phase = float(np.angle(circular))
        sign = 1.0 if np.cos(raw_phase) >= 0 else -1.0
        signed_phase = float(np.angle(sign * circular))
        components.append(dict(
            speed=speed, screen_amplitude=sign * float(abs(circular)),
            phase_rad=signed_phase, unclipped_phase_rad=signed_phase,
            conjugate_amplitude=float(abs(conjugate)),
            cosine_coefficient=cosine_coefficient.copy(),
            sine_coefficient=sine_coefficient.copy(), unresolved=False,
        ))
    if sort:
        components.sort(key=lambda item: -abs(item["screen_amplitude"]))
    return components, residual


def _sparse_frequency_pool(scan, times, speed_limit, *, deadline=None, stop=None):
    """Independent joint complex-l1 spectrum proposal, not sequential CLEAN.

    A bounded proximal-gradient run jointly adjusts the whole frequency grid.
    Its regularization levels and peak grouping are heuristics. In particular,
    finite termination here is not a proof that the convex optimum was reached.
    Amplitudes are subsequently refit without the l1 shrinkage, as recommended
    in SparSpec. Actual timestamps enter every dictionary column.
    """
    if _stop_requested(deadline, stop):
        return [], dict(method="joint_complex_l1", reason="initialization_budget_reached")
    z = scan[:, 0] + 1j * scan[:, 1]
    z = z - z.mean()
    energy = float(np.vdot(z, z).real)
    if energy <= (64 * np.finfo(float).eps) ** 2 * max(float(np.sum(scan * scan)), 1):
        return [], dict(method="joint_complex_l1", reason="no_resolved_variation")
    span = times[-1] - times[0]
    # The larger range is for nuisance harmonics; generator candidates still
    # obey the physical speed prior. This is a proposal bandwidth, not a claim
    # of an exact Nyquist cutoff for an irregular clock.
    line_limit = min(3 * speed_limit, 0.48 / np.median(np.diff(times)))
    bins = min(768, max(64, int(np.ceil(8 * span * line_limit))))
    positive = np.linspace(line_limit / bins, line_limit, bins)
    grid = np.concatenate((-positive[::-1], positive))
    dictionary = np.exp(2j * np.pi * np.outer(times, grid))
    dictionary -= dictionary.mean(axis=0)
    norms = np.sqrt(np.sum(np.abs(dictionary) ** 2, axis=0))
    dictionary /= np.maximum(norms, 1e-100)
    adjoint = dictionary.conj().T
    maximum_correlation = float(np.max(np.abs(adjoint @ z)))
    coefficient = np.zeros(len(grid), dtype=complex)
    lipschitz = 1.0
    for fraction in (0.06, 0.008, 0.001):
        if _stop_requested(deadline, stop):
            return [], dict(method="joint_complex_l1", reason="initialization_budget_reached")
        penalty = fraction * maximum_correlation
        for _ in range(64):
            if _stop_requested(deadline, stop):
                return [], dict(method="joint_complex_l1", reason="initialization_budget_reached")
            residual = dictionary @ coefficient - z
            gradient = adjoint @ residual
            old_smooth = 0.5 * float(np.vdot(residual, residual).real)
            for _ in range(24):
                if _stop_requested(deadline, stop):
                    return [], dict(method="joint_complex_l1", reason="initialization_budget_reached")
                trial = coefficient - gradient / lipschitz
                magnitude = np.abs(trial)
                trial *= np.maximum(0, 1 - penalty / (lipschitz * np.maximum(magnitude, 1e-300)))
                difference = trial - coefficient
                trial_residual = dictionary @ trial - z
                new_smooth = 0.5 * float(np.vdot(trial_residual, trial_residual).real)
                majorant = (old_smooth + float(np.vdot(gradient, difference).real)
                            + 0.5 * lipschitz * float(np.vdot(difference, difference).real))
                if new_smooth <= majorant + 1e-12 * max(energy, 1):
                    break
                lipschitz *= 2
            else:
                return [], dict(method="joint_complex_l1", reason="backtracking_resource_limit")
            coefficient = trial
    magnitude = np.abs(coefficient / np.maximum(norms, 1e-100))
    strength = magnitude[bins:] + magnitude[:bins][::-1]
    candidates = [j for j in range(bins)
                  if strength[j] > 0.0005 * np.max(strength)
                  and (j == 0 or strength[j] >= strength[j - 1])
                  and (j == bins - 1 or strength[j] >= strength[j + 1])]
    candidates.sort(key=lambda j: -strength[j])
    peaks = []
    for j in candidates:
        neighborhood = slice(max(0, j - 1), min(bins, j + 2))
        mass = np.sum(strength[neighborhood])
        frequency = float(np.sum(positive[neighborhood] * strength[neighborhood]) / mass)
        if all(abs(frequency - f) > 1.5 * line_limit / bins for f in peaks):
            peaks.append(frequency)
        if len(peaks) == 8:
            break
    if peaks:
        peaks, refinement = _refine_frequencies(scan, times, peaks, line_limit,
                                               deadline=deadline, stop=stop)
        components, _ = _components_from_frequencies(scan, times, peaks)
    else:
        components, refinement = [], "no_sparse_peak"
    return components, dict(method="joint_complex_l1", line_count=len(components),
                            grid_count=2 * bins, proposal_bandwidth=line_limit,
                            amplitude_debiased=True, frequency_refinement=refinement,
                            finite_iteration_proposal_only=True)


def _basis_hypotheses(scan, times, baseline, speed_limit, *, deadline=None, stop=None):
    """Retain different primitive-generator explanations before prism ordering."""
    pool, sparse_information = _sparse_frequency_pool(scan, times, speed_limit,
                                                      deadline=deadline, stop=stop)
    hypotheses = [(baseline, dict(basis_method="greedy_three_lines"))]
    if not pool:
        return hypotheses, sparse_information
    span = times[-1] - times[0]
    frequencies = np.asarray([abs(item["speed"]) for item in pool])
    strengths = np.asarray([abs(item["screen_amplitude"]) for item in pool])
    weights = strengths / max(float(np.sum(strengths)), 1e-300)
    candidates = []
    for frequency in frequencies:
        if frequency <= speed_limit and all(abs(frequency - v) > 0.08 / span for v in candidates):
            candidates.append(float(frequency))
    # A strong observed line can itself be a second/third harmonic. These are
    # explicit alternative hypotheses, not automatically accepted subharmonics.
    for frequency in frequencies[:3]:
        for divisor in (2, 3):
            value = float(frequency / divisor)
            if value <= speed_limit and all(abs(value - v) > 0.08 / span for v in candidates):
                candidates.append(value)
    candidates = candidates[:12]
    lattice = np.asarray([k for k in product(range(-3, 4), repeat=3)
                          if 0 < sum(abs(value) for value in k) <= 3], dtype=float)
    orders = np.sum(np.abs(lattice), axis=1)
    scored = []
    for triple in combinations(candidates, 3):
        if _stop_requested(deadline, stop):
            return hypotheses, dict(sparse_information, basis_search_truncated=True)
        generated = np.abs(lattice @ np.asarray(triple))
        discrepancy = np.abs(frequencies[:, None] - generated[None, :])
        matched = discrepancy <= 0.45 / span
        costs = np.min(np.where(matched, orders[None, :], 100), axis=1)
        explained = costs < 100
        score = float(np.sum(weights * explained) - 0.015 * np.sum(weights * np.minimum(costs, 4)))
        scored.append((score, triple))
    scored.sort(key=lambda item: -item[0])
    for score, triple in scored:
        if _stop_requested(deadline, stop):
            break
        if any(np.max(np.abs(np.sort(triple) - np.sort([abs(item["speed"]) for item in previous])))
               <= 0.15 / span for previous, _ in hypotheses):
            continue
        refined, method = _refine_frequencies(scan, times, triple, speed_limit,
                                             deadline=deadline, stop=stop)
        components, _ = _components_from_frequencies(scan, times, refined)
        hypotheses.append((components, dict(basis_method="joint_sparse_primitive_coverage",
                                            heuristic_lattice_coverage_score=score,
                                            frequency_refinement=method)))
        if len(hypotheses) == 4:
            break
    return hypotheses, sparse_information


def _three_ellipses(scan, times, speed_limit, *, deadline=None, stop=None):
    """Three-line matching pursuit, with a joint two-axis ellipse refit.

    Frequency projection uses actual timestamps. The finite proposal grid and
    line-separation rule are numerical heuristics, not sampling theorems or
    exclusions of slow/colliding physical speeds. Missing components receive
    zero-frequency placeholders and remain free in the inverse solve.
    """
    if _stop_requested(deadline, stop):
        unresolved = [dict(speed=0.0, screen_amplitude=0.0, phase_rad=0.0,
                           unclipped_phase_rad=0.0, conjugate_amplitude=0.0,
                           cosine_coefficient=np.zeros(2), sine_coefficient=np.zeros(2),
                           unresolved=True) for _ in range(3)]
        return unresolved, dict(method="unresolved_components", fitted_line_count=0,
                                reason="initialization_budget_reached",
                                exact_uniform_clock_assumed=False)
    span = times[-1] - times[0]
    # Sixteen bins per inverse-record-length keeps this a small data-only step.
    bins = min(8192, max(32, int(np.ceil(16 * span * speed_limit))))
    grid = np.linspace(speed_limit / bins, speed_limit, bins)
    arguments = 2 * np.pi * np.outer(times, grid)
    cosine = np.cos(arguments)
    sine = np.sin(arguments)
    cosine -= cosine.mean(axis=0)
    sine -= sine.mean(axis=0)
    cc = np.sum(cosine * cosine, axis=0)
    ss = np.sum(sine * sine, axis=0)
    cs = np.sum(cosine * sine, axis=0)
    determinant = cc * ss - cs * cs
    usable = determinant > 1e-12 * np.maximum((cc + ss) ** 2, 1)
    denominator = np.where(usable, determinant, 1.0)
    centered = scan - scan.mean(axis=0)
    total_energy = float(np.sum(centered * centered))
    scale = max(float(np.sum(scan * scan)), 1.0)
    # Energy is squared amplitude. Using eps*DC_energy here would discard
    # observable weak lines at roughly sqrt(eps) relative to a large offset.
    detection_floor = max((64 * np.finfo(float).eps) ** 2 * scale, 1e-14 * total_energy)
    residual = centered.copy()
    frequencies = []
    coefficients = scan.mean(axis=0)[None, :]
    for _ in range(3):
        if _stop_requested(deadline, stop):
            break
        if float(np.sum(residual * residual)) <= detection_floor:
            break
        cr = cosine.T @ residual
        sr = sine.T @ residual
        score = np.sum(
            ss[:, None] * cr * cr + cc[:, None] * sr * sr
            - 2 * cs[:, None] * cr * sr, axis=1
        ) / denominator
        eligible = usable.copy()
        for frequency in frequencies:
            eligible &= np.abs(grid - frequency) > 0.25 / span
        score[~eligible] = -np.inf
        best = int(np.argmax(score))
        if not np.isfinite(score[best]) or score[best] <= detection_floor:
            break
        # A quadratic score interpolation is only a frequency proposal. The
        # accepted coefficients below are recomputed on the exact input clock.
        frequency = float(grid[best])
        if 0 < best < len(grid) - 1 and eligible[best - 1] and eligible[best + 1]:
            curvature = score[best - 1] - 2 * score[best] + score[best + 1]
            if curvature < 0:
                offset = 0.5 * (score[best - 1] - score[best + 1]) / curvature
                frequency += float(np.clip(offset, -0.5, 0.5)) * (grid[1] - grid[0])
        frequencies.append(float(np.clip(frequency, 0, speed_limit)))
        coefficients, residual = _ellipse_fit(scan, times, frequencies)

    components = []
    for index, frequency in enumerate(frequencies):
        cosine_coefficient, sine_coefficient = coefficients[1 + 2 * index:3 + 2 * index]
        cx, cy = cosine_coefficient
        sx, sy = sine_coefficient
        # x+i*y = positive*exp(i*w*t) + negative*exp(-i*w*t).
        positive = complex(cx + sy, cy - sx) / 2
        negative = complex(cx - sy, cy + sx) / 2
        if abs(positive) >= abs(negative):
            speed, circular, conjugate = frequency, positive, negative
        else:
            speed, circular, conjugate = -frequency, negative, positive
        raw_phase = float(np.angle(circular))
        sign = 1.0 if np.cos(raw_phase) >= 0 else -1.0
        signed_phase = float(np.angle(sign * circular))
        components.append(dict(
            speed=speed, screen_amplitude=sign * float(abs(circular)),
            phase_rad=signed_phase, unclipped_phase_rad=signed_phase,
            conjugate_amplitude=float(abs(conjugate)),
            cosine_coefficient=cosine_coefficient.copy(),
            sine_coefficient=sine_coefficient.copy(), unresolved=False,
        ))
    components.sort(key=lambda item: -abs(item["screen_amplitude"]))
    while len(components) < 3:
        components.append(dict(
            speed=0.0, screen_amplitude=0.0, phase_rad=0.0,
            unclipped_phase_rad=0.0, conjugate_amplitude=0.0,
            cosine_coefficient=np.zeros(2), sine_coefficient=np.zeros(2),
            unresolved=True,
        ))
    information = dict(
        method="three paired-axis harmonic ellipses on supplied timestamps",
        fitted_line_count=len(frequencies),
        relative_spectral_residual=(float(np.linalg.norm(residual)) /
                                    max(float(np.linalg.norm(centered)), 1e-300)),
        frequency_grid_count=bins, frequency_grid_step=float(speed_limit / bins),
        heuristic_line_separation=float(0.25 / span),
        solver_must_retain_zero_and_colliding_speeds=True,
        all_observation_rows_used=True, exact_uniform_clock_assumed=False,
    )
    return components, information


def initialize_ray_states(observed, times, *, starts=12, wedge_limit_deg=18.0,
                          speed_limit=3.5, seed=None, deadline=None, stop=None):
    """Return scan-only initial states for a full18 inverse ray-state solve.

    Each proposal is a dictionary with:

    * ``globals8``: ``[n1,n2,n3,beam_x_deg,beam_y_deg,N1,N2,N3]``;
    * ``outgoing_directions``: horizontal unit-air components, shape ``(N,3,2)``;
    * ``affine4``: ``[d_W,gap,source_x,source_y]``;
    * ``diagnostics``: the proposal's unverified assumptions and limitations.

    Independent spectral-basis hypotheses are interleaved with physical prism
    orders and nominal geometry/material scales. A wrong harmonic assignment
    therefore does not automatically persist through every default start.
    Every supplied coordinate is subsequently free.
    ``seed`` only permutes this deterministic proposal schedule; it never
    introduces hidden truth or calls a forward model.

    ``deadline`` is an absolute ``time.monotonic()`` deadline for spectral
    work, not a duration. Checks occur between numerical operations; an
    individual array/linear-algebra call cannot be interrupted here. If the
    deadline is reached, already available baseline components still produce
    inexpensive initial states. A zero-argument ``stop`` callable returning
    true cancels further work, including state construction; the result can
    then be empty or contain only the proposals already constructed. A caller
    with an overall solve budget should reserve only a small part for this
    initializer so the first inverse-state start can actually run.

    ``wedge_limit_deg`` caps guessed direction increments, not the eventual
    solver domain. Phase clipping, circular projection, weak-component seeding
    and small-angle propagation may disagree substantially with the data.
    A proposal is neither a feasible optical state nor a recovered parameter
    vector. In particular, it does not prove the inverse-Snell guards.
    """
    if deadline is not None and (not np.isfinite(deadline) or isinstance(deadline, bool)):
        raise ValueError("deadline must be a finite absolute time.monotonic value or None")
    if stop is not None and not callable(stop):
        raise ValueError("stop must be a zero-argument callable or None")
    scan, clock, count, wedge_limit, speed_limit = _inputs(
        observed, times, starts, wedge_limit_deg, speed_limit)
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise ValueError("seed must be an integer or None")
    if stop is not None and bool(stop()):
        return []
    components, spectral = _three_ellipses(scan, clock, speed_limit,
                                          deadline=deadline, stop=stop)
    hypotheses, sparse_information = _basis_hypotheses(scan, clock, components, speed_limit,
                                                       deadline=deadline, stop=stop)
    orders = tuple(permutations(range(3)))
    variants = (
        (125.0, 8.5, (1.55, 1.55, 1.55)),
        (90.0, 5.0, (1.45, 1.60, 1.70)),
        (165.0, 12.0, (1.70, 1.50, 1.40)),
        (60.0, 8.5, (1.75, 1.65, 1.45)),
        (190.0, 8.5, (1.35, 1.45, 1.65)),
    )
    schedule = []
    for cycle in range(len(variants) * len(hypotheses)):
        for order_index, order in enumerate(orders):
            basis = (cycle + order_index) % len(hypotheses)
            variant = (cycle // len(hypotheses) + basis + order_index // 2) % len(variants)
            schedule.append((order, variant, basis))
    if seed is not None:
        generator = np.random.default_rng(int(seed))
        generator.shuffle(schedule)
    phase_limit = np.deg2rad(18.0)
    sine_limit = np.sin(np.deg2rad(wedge_limit))
    proposals = []
    for proposal_index in range(count):
        if stop is not None and bool(stop()):
            break
        order, variant_index, basis_index = schedule[proposal_index % len(schedule)]
        distance, gap, glass_values = variants[variant_index]
        indices = np.asarray(glass_values, dtype=float)
        basis_components, basis_information = hypotheses[basis_index]
        selected = [dict(basis_components[j]) for j in order]
        shared_component = np.zeros(3, dtype=bool)
        # Missing lines may mean coincident physical speeds rather than a flat
        # prism. One scale family distributes a visible line among those
        # unresolved prisms. This is explicitly a competing initialization,
        # not a claim that the data detected the additional components.
        missing = [j for j, item in enumerate(selected) if item["unresolved"]]
        if variant_index == 1 and missing and len(missing) < 3:
            strongest = max(range(3), key=lambda j: abs(selected[j]["screen_amplitude"]))
            amplitude = selected[strongest]["screen_amplitude"] / (1 + len(missing))
            selected[strongest]["screen_amplitude"] = amplitude
            for j in missing:
                selected[j]["speed"] = selected[strongest]["speed"]
                selected[j]["phase_rad"] = selected[strongest]["phase_rad"]
                selected[j]["screen_amplitude"] = amplitude
                shared_component[j] = True
        speeds = np.asarray([item["speed"] for item in selected], dtype=float)
        phases = np.clip([item["phase_rad"] for item in selected], -phase_limit, phase_limit)
        # These lever arms are the first-order flat-configuration formula.
        # They initialize latent directions; they are never accepted as the
        # actual physical propagation coefficients.
        lever = np.asarray([
            distance + (2 - j) * gap + 3 * np.sum(1 / indices[j + 1:])
            for j in range(3)
        ])
        screen_amplitudes = np.asarray([item["screen_amplitude"] for item in selected])
        effective_amplitudes = screen_amplitudes / (lever * (indices - 1))
        effective_amplitudes = np.clip(effective_amplitudes, -sine_limit, sine_limit)
        unresolved = np.asarray([item["unresolved"] for item in selected], dtype=bool)
        # An exactly flat hidden prism has no first-order speed signal. A small
        # nonzero guess avoids silently freezing that direction. Its speed is
        # still zero here; later variants also seed a slow moving alternative.
        weak_amplitude = min(1e-3, sine_limit / 10)
        weak = unresolved & ~shared_component
        effective_amplitudes[weak] = weak_amplitude
        if variant_index % 2:
            for j in np.flatnonzero(weak):
                speeds[j] = min(speed_limit, (j + 1) / (clock[-1] - clock[0]))
        argument = 2 * np.pi * clock[:, None] * speeds[None, :] + phases[None, :]
        rotor_components = np.stack((np.cos(argument), np.sin(argument)), axis=-1)
        angular_increments = rotor_components * ((indices - 1) * effective_amplitudes)[None, :, None]
        mean_rotor_displacement = np.sum(lever[:, None] * angular_increments.mean(axis=0), axis=0)
        total_nominal_path = 6 + distance + 2 * gap + 3 * np.sum(1 / indices)
        beam_degrees = np.rad2deg(np.arctan((scan.mean(axis=0) - mean_rotor_displacement)
                                           / total_nominal_path))
        beam_degrees = np.clip(beam_degrees, -24.5, 24.5)
        angles = np.deg2rad(beam_degrees)[None, None, :] + np.cumsum(angular_increments, axis=1)
        directions = np.sin(np.clip(angles, -np.deg2rad(80), np.deg2rad(80)))
        estimated_mean = (total_nominal_path * np.tan(np.deg2rad(beam_degrees))
                          + mean_rotor_displacement)
        source = np.clip(scan.mean(axis=0) - estimated_mean, -4.9, 4.9)
        proposals.append(dict(
            globals8=np.concatenate((indices, beam_degrees, speeds)),
            outgoing_directions=directions,
            affine4=np.asarray([distance, gap, source[0], source[1]]),
            diagnostics=dict(
                spectral, proposal_index=proposal_index, physical_order=tuple(order),
                spectral_basis_index=basis_index,
                spectral_basis_count=len(hypotheses),
                spectral_basis=basis_information.copy(),
                joint_sparse_proposal=sparse_information.copy(),
                material_geometry_variant=variant_index,
                schedule_repeats=proposal_index >= len(schedule),
                seed_wedge_limit_deg=wedge_limit,
                initial_effective_amplitudes=effective_amplitudes.copy(),
                initial_phase_deg=np.rad2deg(phases),
                phase_projection_applied=tuple(bool(abs(item["phase_rad"]) > phase_limit)
                                               for item in selected),
                unresolved_components=tuple(bool(value) for value in unresolved),
                co_rotating_component_split=tuple(bool(value) for value in shared_component),
                screen_circular_amplitudes=screen_amplitudes.copy(),
                observed_conjugate_amplitudes=tuple(item["conjugate_amplitude"] for item in selected),
                weak_prism_guesses_are_not_detections=True,
                geometry_material_beam_are_guesses=True,
                all18_parameters_must_remain_free=True,
                optical_forward_calls=0,
                physical_feasibility_checked=False,
                global_recovery_guarantee=False,
                initialization_deadline_reached=(deadline is not None and time.monotonic() >= deadline),
            ),
        ))
    return proposals
