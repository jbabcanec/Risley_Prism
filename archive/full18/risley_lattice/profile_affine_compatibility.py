"""Exact affine gates after a globally localized physical feature profile.

No optical model is evaluated. A separate uniform localization theorem must
cover every eta-compatible member of the fixed hardware/rotor fiber. The
Taylor and arithmetic bounds are supplied, proved obligations, not estimated
from the LP. A numerical optimizer proposes; exact rational checks decide.
"""
from fractions import Fraction as F

from .affine_compatibility_lp import certify_affine_minimax, _inputs
from .poly_dual import exact_rational


def localized_step_box(native_bounds, center, radii):
    """Intersect a feasible center's displacement box with native bounds."""
    box = tuple(tuple(map(exact_rational, pair)) for pair in native_bounds)
    c, r = tuple(map(exact_rational, center)), tuple(map(exact_rational, radii))
    if not box or len(box) != len(c) or len(c) != len(r):
        raise ValueError('Dimension mismatch')
    if any(len(pair) != 2 or pair[0] > pair[1] for pair in box):
        raise ValueError('Unordered native bounds')
    if min(r) < 0 or any(not lo <= v <= hi for (lo, hi), v in zip(box, c)):
        raise ValueError('The center must be physically feasible and radii nonnegative')
    return tuple((max(-radius, lo-v), min(radius, hi-v))
                 for (lo, hi), v, radius in zip(box, c, r))


def certify_profile_affine_compatibility(matrix, target, native_bounds,
        center, localization_radii, proposed_step, proposed_dual, *,
        input_error, affine_remainder, surrogate_arithmetic_error=0,
        objective_gap_allowance=0, output_record_rounding_error=0):
    """Certify a widened candidate or exclude one whole physical fiber.

    target = observed record - enclosed affine constant, matrix = enclosed
    physical Jacobian. All record coordinates must be included. The exact
    rational surrogate differs from the true nonlinear residual by at most
    R+alpha throughout the localized box. Every eta-compatible point of the
    entire physical fiber must belong to that box. These are EXTERNAL
    hypotheses, explicitly returned below; this routine does not prove them.

    If a finite LP gap is accepted, one of the two substantive verdicts
    follows. Otherwise a useful primal or dual may still decide, or the
    result is unresolved. Final native output must preserve feasibility and
    change the record by no more than its supplied rounding allowance.
    """
    eta, R, alpha, gap, rounding = map(exact_rational, (input_error,
        affine_remainder, surrogate_arithmetic_error, objective_gap_allowance,
        output_record_rounding_error))
    if min(eta, R, alpha, gap, rounding) < 0:
        raise ValueError('Negative error allowance')
    box = localized_step_box(native_bounds, center, localization_radii)
    proof = certify_affine_minimax(matrix, target, box, proposed_step,
        proposed_dual, objective_gap_allowance=gap)
    threshold = eta+R+alpha
    upper, lower = proof['affine_residual_upper'], proof['objective_lower']
    if lower > threshold:
        verdict = 'fiber_excluded_at_input_tolerance'
    elif upper <= threshold+gap:
        verdict = 'candidate_at_widened_tolerance'
    else:
        verdict = 'unresolved_affine_gap'
    if proof['requested_gap_certified']:
        assert verdict != 'unresolved_affine_gap'
    c = tuple(map(exact_rational, center))
    return dict(verdict=verdict, affine_certificate=proof,
        exact_physical_candidate=tuple(v+d for v, d in zip(c, proof['step'])),
        candidate_in_native_inner_box=True, record_coordinate_count=len(target),
        input_error=eta, affine_remainder_upper=R,
        surrogate_arithmetic_error_upper=alpha,
        exclusion_affine_threshold=threshold,
        local_nonlinear_optimum_lower=max(F(0), lower-R-alpha),
        candidate_full_record_error_upper=upper+R+alpha+rounding,
        widened_candidate_error_upper=eta+2*R+2*alpha+gap+rounding,
        output_record_rounding_error_upper=rounding,
        all_compatible_fiber_points_must_be_localized=True,
        uniform_surrogate_error_must_hold_on_entire_local_box=True,
        center_must_come_from_certified_feasible_profile=True,
        fixed_free_hardware_and_rotors_required=True,
        final_native_output_must_preserve_physical_feasibility=True,
        whole_record_rows_required=True,
        outer_hardware_or_rotor_search_solved=False,
        hypotheses_checked_by_this_scalar_gate=False,
        optical_record_evaluations=0)


def _source_inputs(wedge_matrix, target, source_slopes, axes, source_bounds):
    b = tuple(map(exact_rational, target))
    W = tuple(tuple(map(exact_rational, row)) for row in wedge_matrix)
    s, ax = tuple(map(exact_rational, source_slopes)), tuple(axes)
    box = tuple(tuple(map(exact_rational, pair)) for pair in source_bounds)
    if (not b or len(W) != len(b) or len(s) != len(b) or len(ax) != len(b)
            or any(len(row) != 3 for row in W) or min(s) <= 0
            or len(box) != 2 or set(ax) != {0, 1}
            or any(len(pair) != 2 or pair[0] > pair[1] for pair in box)):
        raise ValueError('Expected three wedge columns, two axes and positive fixed slopes')
    return W, b, s, ax, box


def source_eliminated_planes(wedge_matrix, target, source_slopes, axes,
                             source_bounds):
    """Eliminate the two source variables exactly from an AFFINE minimax LP.

    Each returned plane is intercept + gradient dot wedge_step. Its sparse
    dual realizes that plane after minimization over the source intervals.
    The maximum of all planes equals the best full-record affine residual.
    Slopes are fixed affine-model coefficients, not wedge-dependent optics.
    """
    W, b, s, ax, box = _source_inputs(wedge_matrix, target, source_slopes,
                                     axes, source_bounds)
    planes = [dict(intercept=F(0), gradient=(F(0),)*3, dual=())]
    for axis in (0, 1):
        indices = [i for i, value in enumerate(ax) if value == axis]
        lo, hi = box[axis]
        for i in indices:
            planes.append(dict(intercept=b[i]-s[i]*hi,
                gradient=tuple(-a for a in W[i]), dual=((i, F(1)),)))
            planes.append(dict(intercept=s[i]*lo-b[i],
                gradient=W[i], dual=((i, -F(1)),)))
        for offset, i in enumerate(indices):
            for j in indices[offset+1:]:
                denominator = s[i]+s[j]
                intercept = (s[j]*b[i]-s[i]*b[j])/denominator
                gradient = tuple((s[i]*aj-s[j]*ai)/denominator
                                 for ai, aj in zip(W[i], W[j]))
                dual = ((i, s[j]/denominator), (j, -s[i]/denominator))
                for sign in (1, -1):
                    planes.append(dict(intercept=sign*intercept,
                        gradient=tuple(sign*v for v in gradient),
                        dual=tuple((k, sign*v) for k, v in dual)))
    return tuple(planes)


def recover_affine_sources(wedge_matrix, target, source_slopes, axes,
                          source_bounds, wedge_step, *, residual_cap=None):
    """Recover feasible sources by exact one-dimensional interval intersection.

    Without a cap, computes the exact optimum at the supplied wedge step.
    A supplied insufficient cap is rejected, including at native boundaries.
    """
    W, b, s, ax, box = _source_inputs(wedge_matrix, target, source_slopes,
                                     axes, source_bounds)
    u = tuple(map(exact_rational, wedge_step))
    if len(u) != 3:
        raise ValueError('Expected three wedge steps')
    w = tuple(rhs-sum((a*v for a, v in zip(row, u)), F(0))
              for row, rhs in zip(W, b))
    optimum = F(0)
    for axis in (0, 1):
        indices = [i for i, value in enumerate(ax) if value == axis]
        lo, hi = box[axis]
        for i in indices:
            optimum = max(optimum, w[i]-s[i]*hi, s[i]*lo-w[i])
        for offset, i in enumerate(indices):
            for j in indices[offset+1:]:
                optimum = max(optimum, abs(s[j]*w[i]-s[i]*w[j])/(s[i]+s[j]))
    cap = optimum if residual_cap is None else exact_rational(residual_cap)
    if cap < optimum:
        raise ValueError('Residual cap is infeasible for the supplied wedge step')
    intervals, sources = [], []
    for axis in (0, 1):
        indices = [i for i, value in enumerate(ax) if value == axis]
        lo = max(box[axis][0], max((w[i]-cap)/s[i] for i in indices))
        hi = min(box[axis][1], min((w[i]+cap)/s[i] for i in indices))
        assert lo <= hi
        intervals.append((lo, hi))
        sources.append((lo+hi)/2)
    residual = tuple(wi-si*sources[axis] for wi, si, axis in zip(w, s, ax))
    assert max(map(abs, residual)) <= cap
    return dict(sources=tuple(sources), source_intervals=tuple(intervals),
        optimum_at_wedge_step=optimum, residual_cap=cap,
        affine_residuals=residual, optical_record_evaluations=0)


def propose_source_eliminated_minimax(wedge_matrix, target, source_slopes,
        axes, wedge_bounds, source_bounds, *, objective_gap_allowance=0):
    """Four-variable numerical LP proposal, exact five-variable certificate.

    There are 80,401 planes for two axes of 200 samples. This reduces the
    dimension, not necessarily the computational cost versus the original
    800-inequality LP. Failed exact gap acceptance is reported, not hidden.
    """
    import numpy as np
    from scipy.optimize import linprog
    W, b, s, ax, source_box = _source_inputs(wedge_matrix, target,
        source_slopes, axes, source_bounds)
    original = tuple(row+(si if axis == 0 else F(0),
                          si if axis == 1 else F(0))
                     for row, si, axis in zip(W, s, ax))
    A, b, box = _inputs(original, b, tuple(wedge_bounds)+source_box)
    mid = tuple((lo+hi)/2 for lo, hi in box[:3])
    half = tuple((hi-lo)/2 for lo, hi in box[:3])
    planes = source_eliminated_planes(W, b, s, ax, source_box)
    intercepts = tuple(p['intercept']+sum((a*v for a, v in
        zip(p['gradient'], mid)), F(0)) for p in planes)
    gradients = tuple(tuple(a*r for a, r in zip(p['gradient'], half)) for p in planes)
    scale = max(F(1, 10**300), max(map(abs, intercepts)),
                max(sum(map(abs, row), F(0)) for row in gradients))
    constraints = np.asarray([[float(a/scale) for a in row]+[-1.]
                              for row in gradients])
    result = linprog([0., 0., 0., 1.], A_ub=constraints,
        b_ub=np.asarray([-float(v/scale) for v in intercepts]),
        bounds=[(-1., 1.)]*3+[(0., None)], method='highs',
        options=dict(primal_feasibility_tolerance=1e-9,
                     dual_feasibility_tolerance=1e-9))
    if result.x is None or not np.isfinite(result.x).all():
        u = mid
    else:
        u = tuple(min(hi, max(lo, c+r*F(float(v)))) for (lo, hi), c, r, v
                  in zip(box[:3], mid, half, result.x[:3]))
    recovered = recover_affine_sources(W, b, s, ax, source_box, u)
    dual = [F(0)]*len(b)
    weights = getattr(getattr(result, 'ineqlin', None), 'marginals', None)
    if weights is not None and len(weights) == len(planes) and np.isfinite(weights).all():
        for plane, weight in zip(planes, weights):
            for index, value in plane['dual']:
                dual[index] -= F(float(weight))*value
    proof = certify_affine_minimax(A, b, box, u+recovered['sources'], dual,
                                   objective_gap_allowance=objective_gap_allowance)
    proof.update(reduced_LP_variable_count=4, original_physical_variable_count=5,
        source_eliminated_plane_count=len(planes), source_recovery=recovered,
        optimizer_status=int(result.status), optimizer_message=str(result.message),
        fixed_affine_source_slopes_required=True)
    return proof
