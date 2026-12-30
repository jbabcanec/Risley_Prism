"""Finite execution and data-error bounds for the source-first wedge chart.

The physical derivative cover is supplied separately. These calculations
do not evaluate an optical record or assume the remaining seven hardware
coordinates or rotors have been recovered.
"""
from fractions import Fraction as F

from .constructive_rotor_tolerances import _sqrt_upper, pi_bounds
from .native_feature_chart import (
    native_feature_sampling_certificate, projected_feature_iteration_bound,
)


def source_first_map_data_bound(source_target_transfer_upper, record_error=0):
    """Map perturbation from one X record, retaining shared DC/linear data.

    If changing the fitted DC target by dc changes the vector of three
    physical linears by at most B*abs(dc), then the projected wedge map
    changes by at most sqrt((2+B^2)/gamma)*eta under native X-axis RMS
    error eta. The four normalized LS coefficients have collective error
    at most eta/sqrt(gamma); their raw linear coordinates carry sqrt(2).
    """
    B, eta = map(F, (source_target_transfer_upper, record_error))
    if min(B, eta) < 0:
        raise ValueError('Expected nonnegative transfer and record bounds')
    gamma = native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']
    gain = _sqrt_upper((2+B*B)/gamma)
    return dict(
        source_target_transfer_upper=B,
        normalized_four_column_gram_lower=gamma,
        collective_native_X_record_gain_upper=gain,
        projected_wedge_map_data_perturbation_upper=gain*eta,
        native_X_record_error_upper=eta,
        Y_record_affects_wedge_iteration=False,
        candidate_rotors_must_match_feature_operator=True,
        optical_record_evaluations=0,
    )


def source_first_finite_certificate(wedge_sine_upper, contraction_upper,
                                    source_target_transfer_upper, *,
                                    iterations=128, per_update_error=0,
                                    compatible_native_X_error=0):
    """Finite rectangle-projected contraction with explicit execution gates.

    v_i=Gxi(p=0)*Ai, with 0<Gxi<300, so the rectangle has diameter at
    most 600*a*sqrt(3). Every approximate update must remain in that
    physical rectangle and be within mu of its exact projected update.
    Compatibility-error output additionally assumes the same fixed free
    hardware and rotors as the generating system.
    """
    a, q = map(F, (wedge_sine_upper, contraction_upper))
    if not 0 < a <= F(1, 80) or not 0 <= q < 1:
        raise ValueError('Expected the proved wedge range and contraction')
    data = source_first_map_data_bound(source_target_transfer_upper,
                                       compatible_native_X_error)
    diameter = 600*a*_sqrt_upper(F(3))
    iteration = projected_feature_iteration_bound(
        q, diameter, iterations, per_update_error=per_update_error,
        compatible_input_error=data['projected_wedge_map_data_perturbation_upper'],
    )
    # The comparison fixes h, so the same positive Gxi(0) divides both v's.
    sine_error = F(13, 160)*iteration['distance_to_compatible_feature_tuple_upper']
    pi_lower, _ = pi_bounds()
    native_angle_gain = F(180)/pi_lower*_sqrt_upper(1/(1-a*a))
    return dict(
        wedge_sine_upper=a,
        contraction_upper=q,
        scaled_wedge_rectangle_diameter_upper=diameter,
        finite_iteration=iteration,
        data_perturbation=data,
        compatible_wedge_sine_vector_error_upper=sine_error,
        compatible_native_wedge_angle_vector_error_upper_degrees=native_angle_gain*sine_error,
        native_wedge_error_requires_same_true_free_hardware_and_rotors=True,
        native_source_error_supplied=False,
        inner_iteration_dimension=3,
        source_coordinates_read_by_affine_division_and_clipping=True,
        seven_free_hardware_coordinates_remain=True,
        unknown_rotor_recovery_supplied=False,
        full_record_compatibility_supplied=False,
        projected_fixed_point_need_not_match_noisy_features=True,
        optical_record_evaluations=0,
    )
