"""Conditional finite tolerances for exact-slope inner reconstruction.

This module consumes proved slope certificates. It does not establish a
hardware cover, generate optical records, or select the outer hardware.
The two source inverses may be nonlinear monotone scalar functions.
"""
from fractions import Fraction as F

from .constructive_rotor_tolerances import _sqrt_upper
from .validated_arithmetic import DyadicContext


def _finite_power_upper(value, exponent):
    """Outward dyadic power avoids enormous exact rational report fields."""
    ctx = DyadicContext(128)
    base, result = ctx.interval(value), ctx.interval(1)
    while exponent:
        if exponent & 1:
            result *= base
        exponent //= 2
        if exponent:
            base *= base
    return result.upper


def monotone_source_readout_bound(axis_certificate, *,
                                 axis_to_recovered_center_ratios=(1, 1, 1)):
    """Bound an axis's source readout in recovered X-scaled wedges.

    The ratios are certified bounds for c_axis_i/c_X_i at the SAME fixed
    hardware. Thus analytic glass factors common to both axes can cancel
    before this function is called. The source coordinate is whatever the
    supplied physical certificate uses; in the atan gauge it is z=p/d.
    """
    ratios = tuple(map(F, axis_to_recovered_center_ratios))
    radii = tuple(map(F, axis_certificate['relative_slope_radii']))
    gamma = F(axis_certificate['collective_feature_Gram_lower'])
    rms2 = F(axis_certificate['rotor_RMS_squared_upper'])
    margin = F(axis_certificate['fitted_source_coefficient_lower'])
    source_radius = F(axis_certificate['source_radius'])
    if len(ratios) != 3 or min(ratios) <= 0 or margin <= 0:
        raise ValueError('Expected three positive center ratios and source margin')
    cross2 = rms2*sum(((r*c)**2 for r, c in zip(radii, ratios)), F(0))
    return dict(
        source_wedge_lipschitz_upper=_sqrt_upper(cross2/gamma)/margin,
        source_record_lipschitz_upper=_sqrt_upper(1/gamma)/margin,
        source_scalar_solution_error_to_wedge_update_upper=
            _sqrt_upper(2*source_radius*source_radius/gamma),
        fitted_source_derivative_lower=margin,
        axis_to_recovered_center_ratio_bounds=ratios,
        same_fixed_hardware_and_rotors_required=True,
        clipped_monotone_source_inverse_required=True,
        source_coordinate_units_must_match_certificate=True,
        physical_source_affinity_assumed=False,
        optical_record_evaluations=0)


def monotone_source_finite_execution(source_interval_width, source_margin, *,
                                    resolved_bisection_steps,
                                    unresolved_value_enclosure_width=0,
                                    source_rounding_error=0):
    """A finite scalar inversion gate, including undecided comparisons.

    Return either after J resolved bisections or at a midpoint whose
    certified value interval contains the target. In the latter branch
    interval width e bounds function error and hence source error by e/m.
    Endpoint comparisons and output rounding must preserve feasibility.
    No optical or scalar solver execution is performed here.
    """
    width, margin, e, rounding = map(F, (source_interval_width, source_margin,
        unresolved_value_enclosure_width, source_rounding_error))
    if (width < 0 or margin <= 0 or min(e, rounding) < 0
            or not isinstance(resolved_bisection_steps, int)
            or resolved_bisection_steps < 0):
        raise ValueError('Invalid monotone scalar execution allowances')
    bracket = width/2**resolved_bisection_steps
    return dict(resolved_bisection_steps=resolved_bisection_steps,
        resolved_bracket_width_upper=bracket,
        unresolved_midpoint_error_upper=e/margin,
        scalar_source_error_upper=max(bracket, e/margin)+rounding,
        output_must_stay_in_source_interval=True,
        endpoint_clipping_must_use_validated_comparisons=True,
        certified_response_evaluations_required=True,
        optical_record_evaluations=0)


def conditional_atan_inner_tolerances(x_certificate, y_certificate,
        physical_x_center_intervals, distance_interval, wedge_sine_upper, *,
        y_to_x_center_ratio_bounds=(1, 1, 1), iterations=8192,
        native_x_RMS_error=F(1, 10**5), native_y_RMS_error=F(1, 10**5),
        feasible_wedge_update_error=F(1, 10**12),
        final_normalized_source_execution_error=F(1, 10**12)):
    """Localize every compatible member of one fixed hardware/rotor fiber.

    X determines the three wedges. X and Y then determine their own scalar
    sources. Centers may depend on known candidate hardware; supplied
    intervals must enclose them throughout the hardware proof cell.
    Native record errors pass through atan(y/d-B0/d) with gain <=1/d.
    Native source positions are p=d*z. Distance intervals preserve these
    units conservatively without replacing the physical d by a midpoint.
    """
    centers = tuple(tuple(map(F, pair)) for pair in physical_x_center_intervals)
    d0, d1 = map(F, distance_interval)
    a, ex, ey, mu, muz = map(F, (wedge_sine_upper, native_x_RMS_error,
        native_y_RMS_error, feasible_wedge_update_error,
        final_normalized_source_execution_error))
    q = F(x_certificate['contraction_upper'])
    if (len(centers) != 3 or any(not 0 < lo <= hi for lo, hi in centers)
            or not 0 < d0 <= d1 or not 0 <= q < 1 or not 0 < a < 1
            or min(ex, ey, mu, muz) < 0 or not isinstance(iterations, int)
            or iterations < 0):
        raise ValueError('Invalid positive centers, box, contraction or allowances')
    diameter = 2*a*_sqrt_upper(sum((hi*hi for lo, hi in centers), F(0)))
    finite = _finite_power_upper(q, iterations)*diameter+mu/(1-q)
    data = F(x_certificate['joint_source_eliminated_data_gain_upper'])*ex/d0/(1-q)
    ev = finite+data
    component_errors = tuple(ev/lo for lo, hi in centers)
    vector_error = ev/min(lo for lo, hi in centers)
    rx = monotone_source_readout_bound(x_certificate)
    ry = monotone_source_readout_bound(y_certificate,
        axis_to_recovered_center_ratios=y_to_x_center_ratio_bounds)
    def source_error(row, eta):
        return d1*(row['source_wedge_lipschitz_upper']*ev
            +row['source_record_lipschitz_upper']*eta/d0+muz)
    return dict(
        iterations=iterations, contraction_upper=q,
        feasible_wedge_update_error_allowance=mu,
        normalized_source_execution_error_allowance=muz,
        normalized_X_wedge_error_upper=ev,
        finite_wedge_iteration_error_upper=finite,
        compatible_data_wedge_error_upper=data,
        native_wedge_sine_component_errors_upper=component_errors,
        native_wedge_sine_vector_error_upper=vector_error,
        native_wedge_angle_vector_radian_error_upper=
            vector_error*_sqrt_upper(1/(1-a*a)),
        native_source_x_error_upper=source_error(rx, ex),
        native_source_y_error_upper=source_error(ry, ey),
        X_source_readout=rx, Y_source_readout=ry,
        physical_x_center_intervals=centers,
        distance_interval=(d0, d1), wedge_sine_upper=a,
        native_X_RMS_error_upper=ex, native_Y_RMS_error_upper=ey,
        all_compatible_members_of_same_fixed_fiber_localized=True,
        hardware_cover_and_gain_windows_are_external_hypotheses=True,
        actual_feasible_inverse_execution_is_an_external_gate=True,
        same_fixed_hardware_and_rotors_required=True,
        original_full_record_residual_certified=False,
        outer_hardware_and_rotor_selection_supplied=False,
        optical_record_evaluations=0)
