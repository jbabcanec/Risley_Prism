"""Sparse constrained Gauss--Newton candidate search in inverse ray states.

SciPy's trust-constr supplies normal/tangential trust-region steps and its
inequality barrier. Rotor equations are explicit equalities, not residuals
whose weight is sent to infinity. The supplied Hessian products are damped
Gauss--Newton APPROXIMATIONS, not exact Lagrangian Hessians.

This is a finite-budget local candidate finder. Numerical lifted feasibility
does not establish a reconstructed forward fit, uniqueness, or a complete
inverse. No optical numerical execution accompanied this implementation.
"""
import time

import numpy as np
from scipy.optimize import Bounds, NonlinearConstraint, minimize
from scipy.sparse import csr_matrix, vstack

from .ray_state_derivatives import linearize_ray_states
from .ray_state_inverse import (
    HI, RayStateOptions, _WorkLimit, _affine_refresh, _bounds,
    _diagnostic_score, _diagnostics, _initial_vector, _observation, _options,
)


_STEP_MODEL_DAMPING = 1.0e-8


def solve_ray_states_constrained(scan, times, *, axis_rms=(0.0, 0.0),
                                options=None, initializations=None,
                                progress=None, stop=None):
    """Generate full18 candidates using explicit rotor equality constraints.

    Reuses RayStateOptions. Per-start maxiter is outer_iterations times
    max_nfev_per_outer; max_residual_evaluations limits the combined number of
    analytic linearizations, diagnostics, and initial affine refreshes. Cached
    function/Jacobian/Hessian-product requests do not spend another evaluation.
    The wall-clock limit is cooperative between library callbacks.

    Every optimization variable is q=(physical-midpoint)/halfwidth. Jacobian
    columns and Gauss--Newton products use exactly that same transformation.
    The common data_scale conditions the objective without changing its
    least-squares minimizers or the returned native RMS errors.

    initial_penalty sets trust-constr's INITIAL MERIT weight here, not an AL
    penalty. Its adaptive merit/barrier mechanism replaces the AL outer loop.
    The squared phase-sector inequalities preserve both signed-wedge sectors;
    their gradients can vanish at zero wedge, so no all-case constraint-
    qualification or convergence claim is made.
    """
    settings = _options(options)
    if stop is not None and not callable(stop):
        raise TypeError('stop must be callable or None')
    observed, clock, allowance = _observation(scan, times, axis_rms)
    started = time.monotonic()
    deadline = None if settings.max_seconds is None else started + settings.max_seconds
    data_scale = (max(1.0, float(np.sqrt(np.mean(
        (observed - observed.mean(axis=0)) ** 2))))
        if settings.data_scale is None else float(settings.data_scale))
    lower, upper = _bounds(len(observed))
    midpoint = (lower + upper) / 2
    halfwidth = (upper - lower) / 2
    variable_count = len(midpoint)
    scaled_bounds = Bounds(-np.ones(variable_count), np.ones(variable_count),
                           keep_feasible=True)
    zero_hessian = csr_matrix((variable_count, variable_count))
    maxiter = settings.outer_iterations * settings.max_nfev_per_outer
    evaluations = 0
    evaluation_counts = dict(linearization=0, diagnostics=0, affine_refresh=0)
    candidates, attempts = [], []
    best = None
    best_score = None
    stopped = False
    stop_reason = 'initializations_exhausted'
    start_deadline = None
    start_evaluation_limit = settings.max_residual_evaluations

    def check_time():
        if stop is not None and bool(stop()):
            raise _WorkLimit('stop_requested')
        if deadline is not None and time.monotonic() >= deadline:
            raise _WorkLimit('time_limit')
        if start_deadline is not None and time.monotonic() >= start_deadline:
            raise _WorkLimit('start_time_limit')

    def reserve(kind):
        nonlocal evaluations
        check_time()
        if evaluations >= settings.max_residual_evaluations:
            raise _WorkLimit('residual_evaluation_limit')
        if evaluations >= start_evaluation_limit:
            raise _WorkLimit('start_evaluation_limit')
        evaluations += 1
        evaluation_counts[kind] += 1

    def emit(payload):
        if progress is not None and progress(payload) is False:
            raise _WorkLimit('callback_stop')

    if initializations is None:
        if len(observed) < 4:
            raise ValueError('The data-only initializer requires at least four samples; '
                             'supply initializations for a shorter record')
        from .ray_state_initialization import initialize_ray_states
        now = time.monotonic()
        initialization_share = getattr(settings, 'initializer_max_seconds', 5.0)
        if deadline is not None:
            initialization_share = min(initialization_share, max(0.0, deadline - now) * 0.15)
        initializations = initialize_ray_states(
            observed, clock, starts=settings.starts,
            wedge_limit_deg=float(HI[3]), speed_limit=float(HI[0]), seed=settings.seed,
            deadline=now + initialization_share, stop=stop)
    initialization_seconds = time.monotonic() - started
    planned_starts = (min(settings.starts, len(initializations))
                      if hasattr(initializations, '__len__') else settings.starts)

    for start_index, proposal in enumerate(initializations):
        if start_index >= settings.starts:
            stop_reason = 'start_limit'
            break
        starts_left = max(1, planned_starts - start_index)
        now = time.monotonic()
        start_deadline = (None if deadline is None else
                          now + max(0.0, deadline - now) / starts_left)
        start_evaluation_limit = min(settings.max_residual_evaluations,
                                    evaluations + max(1, (
                                        settings.max_residual_evaluations - evaluations
                                    ) // starts_left))
        attempt = dict(start=start_index, status='unresolved', iterations=[])
        attempts.append(attempt)
        start_best = None
        start_best_score = None
        accepted_vector = None
        accepted_diagnostic = None
        candidate_found = False
        cache_point = None
        cache = None

        def remember(vector):
            nonlocal start_best, start_best_score, accepted_vector
            nonlocal accepted_diagnostic, candidate_found
            # Only initial and accepted optimizer iterates enter this record.
            if accepted_vector is not None and np.array_equal(vector, accepted_vector):
                return accepted_diagnostic
            reserve('diagnostics')
            diagnostic = _diagnostics(vector, observed, clock, allowance, settings)
            diagnostic['optimizer_vector'] = vector.copy()
            diagnostic['start'] = start_index
            diagnostic['solver_method'] = 'trust-constr_sparse_gauss_newton'
            score = _diagnostic_score(diagnostic, allowance, settings)
            accepted_vector = vector.copy()
            accepted_diagnostic = diagnostic
            if start_best_score is None or score < start_best_score:
                start_best, start_best_score = diagnostic, score
            candidate_found = diagnostic['status'] == 'candidate'
            return diagnostic

        def values(q):
            nonlocal cache_point, cache
            check_time()
            if cache_point is not None and np.array_equal(q, cache_point):
                return cache
            reserve('linearization')
            vector = midpoint + halfwidth * np.asarray(q)
            raw = linearize_ray_states(vector, observed, clock)
            # A squared sector is the same double cone as the absolute-value
            # sector, and avoids its nonsmooth Jacobian in trust-constr.
            inequality = np.r_[raw['inequality'][:-3], raw['smooth_sector']]
            inequality_jac = vstack((raw['inequality_jac'][:-3],
                                     raw['smooth_sector_jac']), format='csr')
            current = dict(
                data=np.asarray(raw['data']) / data_scale,
                data_jac=raw['data_jac'].multiply(halfwidth[None, :]).tocsr() / data_scale,
                equality=np.asarray(raw['equality']),
                equality_jac=raw['equality_jac'].multiply(halfwidth[None, :]).tocsr(),
                inequality=inequality,
                inequality_jac=inequality_jac.multiply(halfwidth[None, :]).tocsr())
            if (any(not np.all(np.isfinite(current[name])) for name in
                    ('data', 'equality', 'inequality'))
                    or any(not np.all(np.isfinite(current[name].data)) for name in
                           ('data_jac', 'equality_jac', 'inequality_jac'))):
                raise FloatingPointError('nonfinite_inverse_state_linearization')
            cache_point, cache = np.asarray(q).copy(), current
            if evaluations % settings.progress_every_evaluations == 0:
                emit(dict(event='linearization_progress', start=start_index,
                          residual_evaluations=evaluations,
                          elapsed_seconds=time.monotonic() - started,
                          scaled_data_cost=float(current['data'] @ current['data'] / 2),
                          rotor_max_abs=float(np.max(np.abs(current['equality']))),
                          inequality_max_violation=float(max(0.0, np.max(inequality))),
                          iterate_is_accepted=False))
            return current

        def objective(q):
            residual = values(q)['data']
            return float(residual @ residual / 2)

        def gradient(q):
            current = values(q)
            return np.asarray(current['data_jac'].T @ current['data']).ravel()

        def hessian_product(q, direction):
            jacobian = values(q)['data_jac']
            # Model damping changes only the step, not the original objective.
            return np.asarray(jacobian.T @ (jacobian @ direction)).ravel() + (
                _STEP_MODEL_DAMPING * np.asarray(direction))

        def constraint_hessian(q, multipliers):
            check_time()
            # Generalized Gauss--Newton omits nonlinear-constraint curvature.
            return zero_hessian

        def callback(q, optimizer_state):
            vector = midpoint + halfwidth * np.asarray(q)
            # Preserve the accepted optimizer coordinates even if the next
            # budget check prevents another diagnostic state evaluation.
            attempt['last_accepted_optimizer_vector'] = vector.copy()
            check_time()
            diagnostic = remember(vector)
            information = dict(
                iteration=int(optimizer_state.nit),
                scaled_objective=float(optimizer_state.fun),
                optimizer_optimality=float(optimizer_state.optimality),
                optimizer_constraint_violation=float(optimizer_state.constr_violation),
                trust_radius=float(optimizer_state.tr_radius),
                barrier_parameter=float(getattr(optimizer_state, 'barrier_parameter', 0.0)),
                elapsed_seconds=time.monotonic() - started,
                residual_evaluations=evaluations,
                status=diagnostic['status'],
                lifted_axis_rms=diagnostic['lifted_axis_rms'].copy(),
                rotor_max_abs=diagnostic['rotor_max_abs'],
                normal_closure_max_abs=diagnostic['normal_closure_max_abs'],
                inequality_max_violation=diagnostic['inequality_max_violation'])
            attempt['iterations'].append(information)
            emit(dict(event='constrained_iteration', start=start_index, **information))
            return candidate_found

        try:
            check_time()
            vector = _initial_vector(proposal, len(observed), lower, upper)
            reserve('affine_refresh')
            vector, affine_info = _affine_refresh(vector, observed)
            attempt['affine_refresh'] = affine_info
            # An interior box seed avoids starting the bound barrier exactly
            # on a finite endpoint; no physical parameter bound is narrowed.
            q0 = np.clip((vector - midpoint) / halfwidth,
                         np.nextafter(-1.0, 0.0), np.nextafter(1.0, 0.0))
            vector = midpoint + halfwidth * q0
            remember(vector)
            if not candidate_found:
                equality = NonlinearConstraint(
                    lambda q: values(q)['equality'], 0.0, 0.0,
                    jac=lambda q: values(q)['equality_jac'], hess=constraint_hessian)
                inequality = NonlinearConstraint(
                    lambda q: values(q)['inequality'], -np.inf, 0.0,
                    jac=lambda q: values(q)['inequality_jac'], hess=constraint_hessian,
                    keep_feasible=False)
                fit = minimize(
                    objective, q0, method='trust-constr', jac=gradient,
                    hessp=hessian_product, bounds=scaled_bounds,
                    constraints=(equality, inequality), callback=callback,
                    options=dict(
                        sparse_jacobian=True, factorization_method='AugmentedSystem',
                        maxiter=maxiter, gtol=settings.gtol, xtol=settings.gtol,
                        barrier_tol=min(settings.gtol, settings.prior_tolerance),
                        initial_tr_radius=1.0, initial_constr_penalty=settings.initial_penalty,
                        verbose=0))
                remember(midpoint + halfwidth * fit.x)
                attempt.update(optimizer_status=int(fit.status), message=str(fit.message),
                               optimizer_success=bool(fit.success), iterations_run=int(fit.nit),
                               final_optimality=float(fit.optimality),
                               final_constraint_violation=float(fit.constr_violation))
            else:
                attempt['message'] = 'initializer meets reported lifted tolerances'
        except _WorkLimit as error:
            attempt['reason'] = str(error)
            if str(error) in ('start_time_limit', 'start_evaluation_limit'):
                stop_reason = 'per_start_budget_exhausted'
            else:
                stopped, stop_reason = True, str(error)
        except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as error:
            attempt['reason'] = type(error).__name__ + ': ' + str(error)

        # Failed trial points are never promoted over the last accepted iterate.
        if start_best is not None:
            attempt['status'] = start_best['status']
            if best_score is None or start_best_score < best_score:
                best, best_score = start_best, start_best_score
            if start_best['status'] == 'candidate':
                candidates.append(start_best)
            try:
                emit(dict(event='start_complete', start=start_index,
                          status=start_best['status'], residual_evaluations=evaluations,
                          elapsed_seconds=time.monotonic() - started,
                          lifted_axis_rms=start_best['lifted_axis_rms'].copy(),
                          rotor_max_abs=start_best['rotor_max_abs'],
                          normal_closure_max_abs=start_best['normal_closure_max_abs']))
            except _WorkLimit as error:
                stopped, stop_reason = True, str(error)
        if stopped:
            break
        if len(candidates) >= settings.max_candidates:
            stop_reason = 'candidate_limit'
            break

    if not attempts and stop is not None and bool(stop()):
        stop_reason = 'stop_requested'
    return dict(
        status='candidate' if candidates else 'unresolved', candidates=candidates,
        best_unresolved=None if best is None or best['status'] == 'candidate' else best,
        attempts=attempts, elapsed_seconds=time.monotonic() - started,
        stop_reason=stop_reason, residual_evaluations=evaluations,
        evaluation_counts=evaluation_counts, initialization_seconds=initialization_seconds,
        residual_evaluation_limit=settings.max_residual_evaluations,
        method='trust-constr_sparse_gauss_newton', data_scale=data_scale,
        hessian_model='data_gauss_newton_plus_step_damping; constraint_curvature_omitted',
        step_model_damping=_STEP_MODEL_DAMPING,
        variable_scaling='physical_midpoint_plus_halfwidth_times_scaled_variable',
        phase_sector_form='squared_exact_double_cone',
        sample_count=len(observed), timestamps=clock, axis_rms=allowance,
        numerical_tolerances=dict(rotor=settings.rotor_tolerance,
                                 normal_closure=settings.normal_closure_tolerance,
                                 prior=settings.prior_tolerance, data_atol=settings.data_atol),
        physical_order_preserved=True, optical_forward_checked=False,
        deterministic_certificate=False, global_search_complete=False,
        global_uniqueness_proved=False)
