"""Sparse inverse-state candidate finder for the ordered three-prism model.

The unknowns are twelve global coordinates and six outgoing air-ray angles
per observation time. Normals are recovered from adjacent ray directions;
the routine does not trace a proposed wedge through a forward Snell root.
Exact timestamp differences drive the normal-rotation constraints.

This is a local, finite-budget numerical optimizer. ``candidate`` means that
the returned lifted state meets the explicitly reported numerical tolerances.
It is not a certificate for the reconstructed 18-vector, a complete inverse,
or a proof of uniqueness. In particular, the returned vector still needs an
independent forward-model comparison before its optical fit is established.
No optical execution or recovery experiment accompanied this implementation.
"""
from dataclasses import dataclass, replace
import time

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.sparse import lil_matrix

from .model import LO, HI, SRC, THK


@dataclass(frozen=True)
class RayStateOptions:
    """Finite work limits and numerical convergence tolerances, not guarantees."""

    starts: int = 12
    outer_iterations: int = 8
    max_nfev_per_outer: int = 150
    max_residual_evaluations: int = 20000
    progress_every_evaluations: int = 100
    data_scale: float | None = None
    jacobian: str = 'analytic'
    initializer_max_seconds: float = 2.0
    initial_penalty: float = 100.0
    penalty_growth: float = 10.0
    maximum_penalty: float = 1.0e12
    required_constraint_reduction: float = 0.3
    inner_stationarity_initial: float = 1.0e-3
    inner_stationarity_decay: float = 0.1
    rotor_tolerance: float = 1.0e-8
    normal_closure_tolerance: float = 1.0e-7
    prior_tolerance: float = 1.0e-10
    data_atol: float = 1.0e-8
    gtol: float = 1.0e-10
    max_seconds: float | None = None
    max_candidates: int = 8
    seed: int | None = None


class _WorkLimit(RuntimeError):
    pass


def _options(options):
    result = RayStateOptions() if options is None else options
    if not isinstance(result, RayStateOptions):
        raise TypeError('options must be RayStateOptions')
    for name in ('starts', 'outer_iterations', 'max_nfev_per_outer', 'max_candidates',
                 'max_residual_evaluations', 'progress_every_evaluations'):
        value = getattr(result, name)
        if type(value) is not int or value < 1:
            raise ValueError(name + ' must be a positive integer')
    for name in ('initial_penalty', 'penalty_growth', 'maximum_penalty',
                 'required_constraint_reduction', 'rotor_tolerance',
                 'normal_closure_tolerance', 'prior_tolerance', 'data_atol',
                 'inner_stationarity_initial', 'inner_stationarity_decay',
                 'initializer_max_seconds', 'gtol'):
        value = getattr(result, name)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(name + ' must be finite and positive')
    if (result.penalty_growth <= 1 or result.maximum_penalty < result.initial_penalty
            or not 0 < result.required_constraint_reduction < 1
            or not 0 < result.inner_stationarity_decay < 1):
        raise ValueError('Invalid penalty growth or reduction settings')
    if result.gtol <= np.finfo(float).eps:
        raise ValueError('gtol must exceed machine epsilon for the TRF inner solve')
    if result.jacobian not in ('analytic', '2-point', '3-point'):
        raise ValueError('jacobian must be analytic, 2-point, or 3-point')
    if result.max_seconds is not None and (
            not np.isfinite(result.max_seconds) or result.max_seconds <= 0):
        raise ValueError('max_seconds must be positive or None')
    if result.data_scale is not None and (
            not np.isfinite(result.data_scale) or result.data_scale <= 0):
        raise ValueError('data_scale must be positive or None')
    return result


def _observation(observed, times, axis_rms):
    if any(np.iscomplexobj(value) for value in (observed, times, axis_rms)):
        raise ValueError('Observations, timestamps, and RMS allowances must be real')
    scan = np.asarray(observed, dtype=float)
    clock = np.asarray(times, dtype=float)
    allowance = np.asarray(axis_rms, dtype=float)
    if (scan.ndim != 2 or scan.shape[1] != 2 or scan.shape[0] < 2
            or clock.shape != (scan.shape[0],) or not np.all(np.isfinite(scan))
            or not np.all(np.isfinite(clock)) or not np.all(np.diff(clock) > 0)):
        raise ValueError('A finite (N,2) scan and N strictly increasing timestamps are required')
    if allowance.shape != (2,) or not np.all(np.isfinite(allowance)) or np.any(allowance < 0):
        raise ValueError('axis_rms must contain two finite nonnegative native-unit RMS allowances')
    return scan.copy(), clock.copy(), allowance.copy()


def _bounds(sample_count):
    # Global order: n1..n3, beam_x/beam_y degrees, N1..N3, d,g,px,py.
    index = np.array([9, 10, 11, 14, 15, 0, 1, 2, 12, 13, 16, 17])
    # Angles parameterize forward unit directions without a clipped root.
    edge = np.nextafter(np.pi / 2, 0.0)
    lower = np.r_[LO[index], np.full(6 * sample_count, -edge)]
    upper = np.r_[HI[index], np.full(6 * sample_count, edge)]
    return lower, upper


def _state(vector, sample_count):
    """Inverse-interface algebra; all source and output coordinates stay shared."""
    n = vector[:3][None, :, None]
    beam = np.deg2rad(vector[3:5])
    angle = vector[12:].reshape(sample_count, 3, 2)
    outgoing = np.sin(angle)
    vertical = np.cos(angle)
    incoming = np.concatenate((
        np.broadcast_to(np.sin(beam), (sample_count, 1, 2)),
        outgoing[:, :2, :]), axis=1)
    glass_vertical = np.sqrt(n * n - incoming * incoming)
    delta = outgoing - incoming
    cosine_numerator = glass_vertical - vertical
    normal_length = np.hypot(delta, cosine_numerator)
    normal_sine = delta / normal_length
    contrast = incoming * outgoing + glass_vertical * vertical
    ratio = (contrast - 1.0) / (n * n - contrast)
    gain = glass_vertical * ratio / vertical
    thickness_gain = incoming * ratio / vertical
    slope = outgoing / vertical

    K = gain[:, 2, :] * gain[:, 1, :] * gain[:, 0, :]
    J = gain[:, 2, :] * (gain[:, 1, :] * slope[:, 0, :] + slope[:, 1, :])
    H = gain[:, 2, :] * (
        gain[:, 1, :] * thickness_gain[:, 0, :] + thickness_gain[:, 1, :]
    ) + thickness_gain[:, 2, :]
    beta = SRC * np.tan(beam)[None, :] * K + THK * H
    matrix = np.zeros((sample_count, 2, 4))
    matrix[:, :, 0] = slope[:, 2, :]
    matrix[:, :, 1] = J
    matrix[:, 0, 2] = K[:, 0]
    matrix[:, 1, 3] = K[:, 1]
    prediction = beta + np.einsum('kaj,j->ka', matrix, vector[8:12])
    return dict(normals=normal_sine, incoming=incoming, outgoing=outgoing,
                vertical=vertical, glass_vertical=glass_vertical,
                cosine_numerator=cosine_numerator, contrast=contrast,
                affine_matrix=matrix, affine_offset=beta, prediction=prediction)


def _constraints(vector, state, times):
    normals = state['normals']
    speeds = vector[5:8]
    angle = 2 * np.pi * np.diff(times)[:, None] * speeds[None, :]
    co, si = np.cos(angle), np.sin(angle)
    previous = normals[:-1]
    rotated = np.stack((co * previous[:, :, 0] - si * previous[:, :, 1],
                        si * previous[:, :, 0] + co * previous[:, :, 1]), axis=2)
    rotor = normals[1:] - rotated
    initial = normals[0, :, 0] + 1j * normals[0, :, 1]
    reference = initial * np.exp(-2j * np.pi * speeds * times[0])
    wedge_cap = np.sin(np.deg2rad(HI[3:6])) ** 2
    phase_slope = np.tan(np.deg2rad(HI[6:9]))
    # All inequalities use g <= 0. Strict branch positivity is assessed
    # independently; a zero penalty at a branch boundary cannot be accepted.
    inequalities = np.concatenate((
        (1.0 - state['contrast']).ravel(),
        (-state['cosine_numerator']).ravel(),
        (np.sum(normals * normals, axis=2) - wedge_cap[None, :]).ravel(),
        np.abs(reference.imag) - phase_slope * np.abs(reference.real)))
    return rotor.ravel(), inequalities, reference


def _sparsity(sample_count):
    """Actual local dependencies; affine coordinates are NOT profiled here.

    A normal uses one glass index and the adjacent incoming/outgoing ray
    coordinates. Declaring every global coordinate in every row would force
    unnecessary finite-difference colors, including geometry in rotor rows.
    """
    row_count = 23 * sample_count - 3
    mask = lil_matrix((row_count, 12 + 6 * sample_count), dtype=np.int8)

    def normal_columns(k, prism, axis):
        incoming = 3 + axis if prism == 0 else 12 + 6 * k + 2 * (prism - 1) + axis
        outgoing = 12 + 6 * k + 2 * prism + axis
        return {prism, incoming, outgoing}

    def mark(row, columns):
        mask[row, sorted(columns)] = 1

    row = 0
    for k in range(sample_count):
        for axis in range(2):
            mark(row, {0, 1, 2, 3 + axis, 8, 9, 10 + axis}
                 | {12 + 6 * k + 2 * prism + axis for prism in range(3)})
            row += 1
    for k in range(sample_count - 1):
        for prism in range(3):
            previous = normal_columns(k, prism, 0) | normal_columns(k, prism, 1)
            for axis in range(2):
                mark(row, previous | normal_columns(k + 1, prism, axis) | {5 + prism})
                row += 1
    for _ in range(2):
        for k in range(sample_count):
            for prism in range(3):
                for axis in range(2):
                    mark(row, normal_columns(k, prism, axis))
                    row += 1
    for k in range(sample_count):
        for prism in range(3):
            mark(row, normal_columns(k, prism, 0) | normal_columns(k, prism, 1))
            row += 1
    for prism in range(3):
        mark(row, normal_columns(0, prism, 0) | normal_columns(0, prism, 1) | {5 + prism})
        row += 1
    return mask.tocsr()


def _affine_refresh(vector, observed):
    """Joint bounded LS between outer rounds, never inside a sparse residual."""
    state = _state(vector, len(observed))
    matrix = state['affine_matrix'].reshape(-1, 4)
    rhs = (observed - state['affine_offset']).ravel()
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(rhs)):
        return vector.copy(), dict(status='unresolved', reason='nonfinite_affine_system')
    fit = lsq_linear(matrix, rhs, bounds=(LO[[12, 13, 16, 17]], HI[[12, 13, 16, 17]]),
                     method='trf', tol=1.0e-12, max_iter=100)
    result = vector.copy()
    if np.all(np.isfinite(fit.x)):
        result[8:12] = np.clip(fit.x, LO[[12, 13, 16, 17]], HI[[12, 13, 16, 17]])
    return result, dict(status='candidate' if fit.success else 'unresolved',
                        optimizer_status=int(fit.status), cost=float(fit.cost))


def _initial_vector(proposal, sample_count, lower, upper):
    if any(np.iscomplexobj(proposal.get(name)) for name in
           ('globals8', 'outgoing_directions', 'affine4')):
        raise ValueError('Initializer coordinates must be real')
    globals8 = np.asarray(proposal['globals8'], dtype=float)
    outgoing = np.asarray(proposal['outgoing_directions'], dtype=float)
    affine = np.asarray(proposal.get('affine4', (LO[[12, 13, 16, 17]] + HI[[12, 13, 16, 17]]) / 2),
                        dtype=float)
    if (globals8.shape != (8,) or outgoing.shape != (sample_count, 3, 2)
            or affine.shape != (4,) or not np.all(np.isfinite(globals8))
            or not np.all(np.isfinite(outgoing)) or not np.all(np.isfinite(affine))):
        raise ValueError('Initializer must supply globals8, outgoing_directions (N,3,2), and affine4')
    unit_edge = np.nextafter(1.0, 0.0)
    angles = np.arcsin(np.clip(outgoing, -unit_edge, unit_edge))
    vector = np.r_[globals8, affine, angles.ravel()]
    return np.clip(vector, lower, upper)


def _diagnostics(vector, observed, times, axis_rms, options):
    """Convergence reporting of the lifted state, not forward certification."""
    state = _state(vector, len(observed))
    rotor, inequalities, reference = _constraints(vector, state, times)
    amplitude = np.abs(reference)
    sign = np.where(reference.real < 0, -1.0, 1.0)
    wedge = np.rad2deg(np.arcsin(np.clip(sign * amplitude, -1.0, 1.0)))
    phase = np.rad2deg(np.angle(reference * sign))
    phase = np.where(amplitude == 0.0, 0.0, phase)
    raw = np.r_[vector[5:8], wedge, phase, vector[:3], vector[8:10],
                vector[3:5], vector[10:12]]
    parameters = np.clip(raw, LO, HI)
    expected = np.sin(np.deg2rad(parameters[3:6]))[None, :] * np.exp(
        1j * (2 * np.pi * times[:, None] * parameters[:3][None, :]
              + np.deg2rad(parameters[6:9])[None, :]))
    actual = state['normals'][:, :, 0] + 1j * state['normals'][:, :, 1]
    closure = float(np.max(np.abs(expected - actual)))
    rms = np.sqrt(np.mean((state['prediction'] - observed) ** 2, axis=0))
    rotor_max = float(np.max(np.abs(rotor)))
    violation = float(max(0.0, np.max(inequalities)))
    branch = dict(minimum_B_minus_v=float(np.min(state['cosine_numerator'])),
                  minimum_Z_minus_one=float(np.min(state['contrast'] - 1.0)),
                  minimum_forward_component=float(np.min(state['vertical'])))
    finite = (np.all(np.isfinite(parameters)) and np.all(np.isfinite(rms))
              and np.isfinite(closure) and np.isfinite(rotor_max)
              and np.isfinite(violation))
    strict = all(value > 0 for value in branch.values())
    candidate = bool(finite and strict and rotor_max <= options.rotor_tolerance
                     and closure <= options.normal_closure_tolerance
                     and violation <= options.prior_tolerance
                     and np.all(rms <= axis_rms + options.data_atol))
    return dict(status='candidate' if candidate else 'unresolved', parameters=parameters,
                candidate_kind='lifted_state_with_projected_native_parameters',
                raw_reconstruction=raw, parameter_projection=np.abs(parameters - raw),
                outgoing_directions=state['outgoing'], normal_sines=state['normals'],
                lifted_prediction=state['prediction'], lifted_axis_rms=rms,
                within_requested_axis_rms=bool(np.all(rms <= axis_rms)),
                within_axis_rms_plus_numerical_atol=bool(np.all(rms <= axis_rms + options.data_atol)),
                rotor_max_abs=rotor_max, normal_closure_max_abs=closure,
                inequality_max_violation=violation, strict_branch=strict,
                branch_margins=branch, native_parameters_in_bounds=bool(
                    np.all(parameters >= LO) and np.all(parameters <= HI)),
                zero_normal_amplitude=(amplitude == 0.0),
                zero_wedge_fibers=[
                    dict(prism=i + 1, wedge_degrees=0.0,
                         speed_range=(float(LO[i]), float(HI[i])),
                         phase_range_degrees=(float(LO[6 + i]), float(HI[6 + i])),
                         returned_speed_and_phase_are_representatives=True)
                    for i in range(3) if amplitude[i] == 0.0],
                optical_forward_checked=False, deterministic_certificate=False,
                global_uniqueness_proved=False, global_search_complete=False)


def _diagnostic_score(diagnostic, axis_rms, options):
    """Balance reported tolerances when retaining a finite-budget iterate."""
    ratios = (diagnostic['rotor_max_abs'] / options.rotor_tolerance,
              diagnostic['normal_closure_max_abs'] / options.normal_closure_tolerance,
              diagnostic['inequality_max_violation'] / options.prior_tolerance,
              float(np.max(diagnostic['lifted_axis_rms'] / (axis_rms + options.data_atol))))
    if not all(np.isfinite(value) for value in ratios):
        return (True, True, np.inf, np.inf)
    return (diagnostic['status'] != 'candidate', not diagnostic['strict_branch'],
            max(ratios), sum(ratios))


def solve_ray_states(observed, times, *, axis_rms=(0.0, 0.0), options=None,
                     initializations=None, progress=None, stop=None):
    """Generate full18 candidates from a scan by sparse multiple shooting.

    ``times`` are caller-owned actual timestamps, including any nonzero origin;
    no equal-spacing assumption is made. ``axis_rms`` are separate original
    per-axis RMS budgets and are never replaced by per-row bands. Numerical
    ``data_atol`` is reported separately. All eighteen native parameter priors
    are retained; physical prism order is preserved.

    The initializer is data-only. Caller proposals, if supplied, use globals8
    ``(n1,n2,n3,beam_x_deg,beam_y_deg,N1,N2,N3)``, outgoing_directions ``(N,3,2)``
    and optionally affine4 ``(d_W,gap,source_x,source_y)``. They are only seeds.

    Equalities use augmented-Lagrangian multiplier updates; inequalities use
    nonnegative PHR multipliers. Finite penalty does not imply exact physics.
    Multipliers and penalties change only after an inner solve meets its
    declared bound-scaled gradient target. Under-solved chunks continue the
    same augmented-Lagrangian subproblem within the finite outer work budget.
    Affine LS refreshes occur between inner solves, preserving Jacobian locality.
    A callback receives small diagnostic dictionaries after completed rounds
    and every progress_every_evaluations residual calls; returning False stops
    the trial. The default analytic Jacobian shares a cached evaluation with
    the residual. Optional finite-difference modes count their perturbations. Unlike
    SciPy's max_nfev, max_residual_evaluations counts those perturbations too.
    The optional wall-time limit is cooperative: it is checked between inner
    residual evaluations and cannot interrupt an ongoing library operation.
    Each remaining start receives a share of the remaining wall budget. The
    initializer receives at most initializer_max_seconds and 15% of a bounded
    trial's remaining time. An optional zero-argument stop callable returning
    True cancels both initialization and optimization cooperatively.
    A common data scale conditions the augmented Lagrangian without changing
    the native least-squares minimizer. The default is the centered scan RMS,
    bounded below by one native length unit. All returned errors and acceptance
    tolerances retain the original units; this scale is not a noise estimate.
    """
    settings = _options(options)
    if stop is not None and not callable(stop):
        raise TypeError('stop must be callable or None')
    scan, clock, allowance = _observation(observed, times, axis_rms)
    started = time.monotonic()
    deadline = None if settings.max_seconds is None else started + settings.max_seconds
    data_scale = (max(1.0, float(np.sqrt(np.mean((scan - scan.mean(axis=0)) ** 2))))
                  if settings.data_scale is None else float(settings.data_scale))
    if initializations is None:
        if len(scan) < 4:
            raise ValueError('The data-only initializer requires at least four samples; '
                             'supply initializations explicitly for a two- or three-sample solve')
        from .ray_state_initialization import initialize_ray_states
        now = time.monotonic()
        initialization_share = settings.initializer_max_seconds
        if deadline is not None:
            initialization_share = min(initialization_share, max(0.0, deadline - now) * 0.15)
        initializations = initialize_ray_states(scan, clock, starts=settings.starts,
                                                wedge_limit_deg=float(HI[3]),
                                                speed_limit=float(HI[0]), seed=settings.seed,
                                                deadline=now + initialization_share, stop=stop)
    initialization_seconds = time.monotonic() - started
    planned_starts = min(settings.starts, len(initializations)) if hasattr(initializations, '__len__') else settings.starts
    lower, upper = _bounds(len(scan))
    sparsity = None if settings.jacobian == 'analytic' else _sparsity(len(scan))
    if settings.jacobian == 'analytic':
        from .ray_state_derivatives import residual_and_jacobian
    candidates, attempts = [], []
    best = None
    best_score = None
    stopped = False
    stop_reason = 'finite_work_budget'
    if stop is not None and stop():
        stopped = True
        stop_reason = 'callback_stop'
    residual_evaluations = 0
    linearization_evaluations = 0

    def emit(payload):
        if progress is not None and progress(payload) is False:
            raise _WorkLimit('callback_stop')

    for start_index, proposal in enumerate(initializations):
        if start_index >= settings.starts:
            break
        if stop is not None and stop():
            stopped = True
            stop_reason = 'callback_stop'
            break
        if deadline is not None and time.monotonic() >= deadline:
            stopped = True
            stop_reason = 'time_limit'
            break
        if residual_evaluations >= settings.max_residual_evaluations:
            stopped = True
            stop_reason = 'residual_evaluation_limit'
            break
        now = time.monotonic()
        start_deadline = None if deadline is None else now + max(0.0, deadline - now) / max(1, planned_starts - start_index)
        attempt = dict(start=start_index, rounds=[], status='unresolved',
                       allocated_seconds=None if start_deadline is None else start_deadline - now)
        attempts.append(attempt)
        try:
            vector = _initial_vector(proposal, len(scan), lower, upper)
        except (ValueError, TypeError, KeyError) as error:
            attempt['reason'] = 'invalid_initializer: ' + str(error)
            continue
        equality_dual = np.zeros(6 * (len(scan) - 1))
        inequality_dual = np.zeros(15 * len(scan) + 3)
        penalty = settings.initial_penalty
        previous_violation = np.inf
        outer_updates = 0
        latest = vector.copy()
        start_best = None
        start_best_score = None

        def check_work_limit():
            if stop is not None and stop():
                raise _WorkLimit('callback_stop')
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise _WorkLimit('time_limit')
            if start_deadline is not None and now >= start_deadline:
                raise _WorkLimit('start_time_limit')

        for outer in range(settings.outer_iterations):
            try:
                check_work_limit()
                vector, affine_info = _affine_refresh(vector, scan)
                latest = vector.copy()
                # Preserve a valid completed state before finite differences
                # begin; a budget stop must not erase every usable iterate.
                initial_diagnostic = _diagnostics(vector, scan, clock, allowance, settings)
                initial_score = _diagnostic_score(initial_diagnostic, allowance, settings)
                if start_best_score is None or initial_score < start_best_score:
                    initial_diagnostic['optimizer_vector'] = vector.copy()
                    start_best, start_best_score = initial_diagnostic, initial_score
                if initial_diagnostic['status'] == 'candidate':
                    attempt['status'] = 'candidate'
                    break
                round_calls_before = residual_evaluations
                round_linearizations_before = linearization_evaluations
                inner_target = max(settings.gtol, settings.inner_stationarity_initial
                                   * settings.inner_stationarity_decay ** outer_updates)
                cached_vector = None
                cached_result = None
                cached_jacobian = None

                def analytic_pair(candidate):
                    nonlocal cached_vector, cached_result, cached_jacobian, linearization_evaluations
                    check_work_limit()
                    if cached_vector is None or not np.array_equal(candidate, cached_vector):
                        value, jacobian = residual_and_jacobian(
                            candidate, scan, clock, data_scale, penalty,
                            equality_dual, inequality_dual)
                        if not np.all(np.isfinite(value)) or not np.all(np.isfinite(jacobian.data)):
                            raise FloatingPointError('nonfinite_inverse_state_linearization')
                        cached_vector = candidate.copy()
                        cached_result, cached_jacobian = value, jacobian
                        linearization_evaluations += 1
                    return cached_result, cached_jacobian

                def residual(candidate):
                    nonlocal latest, residual_evaluations
                    check_work_limit()
                    if residual_evaluations >= settings.max_residual_evaluations:
                        raise _WorkLimit('residual_evaluation_limit')
                    residual_evaluations += 1
                    if settings.jacobian == 'analytic':
                        result, _ = analytic_pair(candidate)
                    else:
                        state = _state(candidate, len(scan))
                        equality, inequality, _ = _constraints(candidate, state, clock)
                        result = np.r_[
                            ((state['prediction'] - scan) / data_scale).ravel(),
                            np.sqrt(penalty) * (equality + equality_dual / penalty),
                            np.sqrt(penalty) * np.maximum(inequality + inequality_dual / penalty, 0.0)]
                    if not np.all(np.isfinite(result)):
                        raise FloatingPointError('nonfinite_inverse_state_residual')
                    latest = candidate.copy()
                    if residual_evaluations % settings.progress_every_evaluations == 0:
                        data_end = 2 * len(scan)
                        equality_end = data_end + len(equality_dual)
                        data_residual = result[:data_end].reshape(-1, 2) * data_scale
                        equality_residual = (result[data_end:equality_end] / np.sqrt(penalty)
                                             - equality_dual / penalty)
                        inequality_step = (result[equality_end:] / np.sqrt(penalty)
                                           - inequality_dual / penalty)
                        emit(dict(event='inner_progress', start=start_index, outer=outer,
                                  residual_evaluations=residual_evaluations,
                                  linearization_evaluations=linearization_evaluations,
                                  elapsed_seconds=time.monotonic() - started,
                                  augmented_cost=float(result @ result / 2),
                                  lifted_axis_rms=np.sqrt(np.mean(data_residual ** 2, axis=0)),
                                  rotor_max_abs=float(np.max(np.abs(equality_residual))),
                                  inequality_max_violation=float(max(0.0, np.max(inequality_step))),
                                  iterate_may_be_jacobian_perturbation=settings.jacobian != 'analytic'))
                    return result

                def jacobian(candidate):
                    return analytic_pair(candidate)[1]

                fit = least_squares(residual, vector, bounds=(lower, upper),
                                    jac=jacobian if settings.jacobian == 'analytic' else settings.jacobian,
                                    jac_sparsity=sparsity,
                                    method='trf', tr_solver='lsmr',
                                    tr_options={'regularize': True}, x_scale='jac',
                                    ftol=None, xtol=None, gtol=inner_target,
                                    max_nfev=settings.max_nfev_per_outer)
                vector = fit.x
                diagnostic = _diagnostics(vector, scan, clock, allowance, settings)
                diagnostic_score = _diagnostic_score(diagnostic, allowance, settings)
                if start_best_score is None or diagnostic_score < start_best_score:
                    diagnostic['optimizer_vector'] = vector.copy()
                    start_best, start_best_score = diagnostic, diagnostic_score
                state = _state(vector, len(scan))
                equality, inequality, _ = _constraints(vector, state, clock)
                # max(g,-lambda/rho) is exactly the inequality multiplier
                # step divided by rho. Its zero set includes feasibility and
                # complementarity; positive-part(g) alone misses stale duals.
                shifted_inequality = np.maximum(inequality, -inequality_dual / penalty)
                violation = max(float(np.max(np.abs(equality))),
                                float(np.max(np.abs(shifted_inequality))))
                stationary = bool(np.isfinite(fit.optimality) and fit.optimality <= inner_target)
                next_penalty = penalty
                if stationary:
                    equality_dual += penalty * equality
                    inequality_dual = np.maximum(0.0, inequality_dual + penalty * inequality)
                    if violation > settings.required_constraint_reduction * previous_violation:
                        next_penalty = min(settings.maximum_penalty, penalty * settings.penalty_growth)
                    previous_violation = violation
                    outer_updates += 1
                round_info = dict(outer=outer, penalty=float(penalty), nfev=int(fit.nfev),
                                  residual_evaluations=residual_evaluations - round_calls_before,
                                  linearization_evaluations=linearization_evaluations - round_linearizations_before,
                                  total_residual_evaluations=residual_evaluations,
                                  elapsed_seconds=time.monotonic() - started,
                                  inner_optimality=float(fit.optimality),
                                  inner_stationarity_target=float(inner_target),
                                  inner_stationarity_met=stationary,
                                  augmented_lagrangian_updates=outer_updates,
                                  constraint_complementarity_measure=violation,
                                  next_penalty=float(next_penalty),
                                  next_action='update_augmented_lagrangian' if stationary else 'continue_inner_solve',
                                  optimizer_status=int(fit.status), message=str(fit.message),
                                  affine_refresh=affine_info, status=diagnostic['status'],
                                  lifted_axis_rms=diagnostic['lifted_axis_rms'].copy(),
                                  rotor_max_abs=diagnostic['rotor_max_abs'],
                                  normal_closure_max_abs=diagnostic['normal_closure_max_abs'],
                                  inequality_max_violation=diagnostic['inequality_max_violation'])
                attempt['rounds'].append(round_info)
                emit(dict(event='outer_complete', start=start_index, **round_info))
                if diagnostic['status'] == 'candidate':
                    attempt['status'] = 'candidate'
                    break
                penalty = next_penalty
            except _WorkLimit as error:
                vector = latest
                attempt['reason'] = str(error)
                if str(error) != 'start_time_limit':
                    stopped = True
                    stop_reason = str(error)
                break
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as error:
                vector = latest
                attempt['reason'] = type(error).__name__ + ': ' + str(error)
                break

        try:
            diagnostic = _diagnostics(vector, scan, clock, allowance, settings)
            diagnostic['start'] = start_index
            diagnostic['optimizer_vector'] = vector.copy()
            score = _diagnostic_score(diagnostic, allowance, settings)
            if start_best_score is not None and start_best_score < score:
                diagnostic = start_best
                diagnostic['start'] = start_index
                score = start_best_score
            attempt['status'] = diagnostic['status']
            if best_score is None or score < best_score:
                best, best_score = diagnostic, score
            if diagnostic['status'] == 'candidate':
                candidates.append(diagnostic)
            emit(dict(event='start_complete', start=start_index, status=diagnostic['status'],
                      residual_evaluations=residual_evaluations,
                      elapsed_seconds=time.monotonic() - started,
                      lifted_axis_rms=diagnostic['lifted_axis_rms'].copy(),
                      rotor_max_abs=diagnostic['rotor_max_abs'],
                      normal_closure_max_abs=diagnostic['normal_closure_max_abs']))
        except _WorkLimit as error:
            stopped = True
            stop_reason = str(error)
        except (ValueError, ArithmeticError) as error:
            attempt['reason'] = 'final_diagnostics: ' + str(error)
        if stopped or len(candidates) >= settings.max_candidates:
            break

    return dict(status='candidate' if candidates else 'unresolved', candidates=candidates,
                best_unresolved=None if best is None or best['status'] == 'candidate' else best,
                attempts=attempts, elapsed_seconds=time.monotonic() - started,
                initialization_seconds=initialization_seconds,
                stop_reason=stop_reason, residual_evaluations=residual_evaluations,
                linearization_evaluations=linearization_evaluations,
                jacobian_mode=settings.jacobian,
                residual_evaluation_limit=settings.max_residual_evaluations,
                augmented_lagrangian_data_scale=data_scale,
                sample_count=len(scan), timestamps=clock, axis_rms=allowance,
                numerical_tolerances=dict(rotor=settings.rotor_tolerance,
                    normal_closure=settings.normal_closure_tolerance,
                    prior=settings.prior_tolerance, data_atol=settings.data_atol),
                physical_order_preserved=True, optical_forward_checked=False,
                deterministic_certificate=False, global_search_complete=False,
                global_uniqueness_proved=False)


def run_bounded_ray_state_trial(observed, times, *, axis_rms=(0.0, 0.0),
                                seconds=60.0, residual_evaluations=2000,
                                options=None, initializations=None, progress=None, stop=None):
    """Callable bounded trial; no harness, saved report, or experiment is launched.

    Existing tighter option limits are honored. The callback receives live
    progress and may return False to stop. A wall-time limit is cooperative;
    the residual-call limit includes numerical Jacobian calls.
    """
    base = RayStateOptions(starts=1, outer_iterations=4) if options is None else _options(options)
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('seconds must be finite and positive')
    if type(residual_evaluations) is not int or residual_evaluations < 1:
        raise ValueError('residual_evaluations must be a positive integer')
    limited = replace(base, max_seconds=min(seconds, base.max_seconds)
                      if base.max_seconds is not None else seconds,
                      max_residual_evaluations=min(residual_evaluations,
                                                  base.max_residual_evaluations))
    return solve_ray_states(observed, times, axis_rms=axis_rms, options=limited,
                            initializations=initializations, progress=progress, stop=stop)
