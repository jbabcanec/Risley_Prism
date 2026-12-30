"""Bind the replayed optical extension to caller-owned affine data and noise.

Numerical entry points are provided for subsequent authorized use. This module
does not by itself execute optics. A data-dependent extension must be tied to
the actual effective row tolerances, not merely a freely asserted cap.
"""
from fractions import Fraction as F

from .affine_fiber_profile_2026_09_27 import interval_affine_problem
from .center_extension_compiler_2026_09_27 import verify_extension_enclosure
from .output_transmission_refinement_2026_09_27 import SECOND_THRESHOLD
from .poly_dual import exact_rational as q
from .profile_accuracy_bridge_2026_09_27 import certify_profile_accuracy


def compatibility_amplitude_premise(problem,*,data_radius=None,profile_threshold=0):
    """Exact generic row arithmetic; no model evaluation or existence inference.

    A profile excess <=threshold implies residual_i<=allowance_i+threshold.
    Triangle inequality then gives the required absolute model-output cap.
    """
    p=interval_affine_problem(problem['beta'],problem['matrix'],problem['targets'],
        problem['affine_bounds'],problem['allowances'],row_ids=problem['row_ids'])
    threshold=q(profile_threshold)
    if threshold<0:raise ValueError('Nonnegative profile threshold required')
    radius=None if data_radius is None else q(data_radius)
    effective=tuple(e+threshold for e in p['allowances'])
    required=max(abs(y)+e for y,e in zip(p['targets'],effective))
    if radius is not None and (not 0<=radius<SECOND_THRESHOLD or required>radius):
        raise ValueError('Data radius fails the actual selected-row compatibility cap')
    return dict(problem_fingerprint=p['fingerprint'],row_ids=p['row_ids'],
        data_radius=radius,profile_threshold=threshold,effective_row_tolerances=effective,
        sufficient_compatible_output_cap=required,data_cap_verified=radius is not None,
        original_coordinate_frame_required=True,coordinatewise_allowances_required=True,
        measurement_or_storage_error_bound_verified=False,physical_existence_proved=False)


def extension_affine_problem(graph,inputs,enclosure,targets,allowances=None,*,
                             row_keys=None,data_radius=None,bits=None,profile_threshold=0):
    """Reconstruct actual-source enclosure, then bind its rows and cap premise.

    This invokes numerical enclosure replay; it is not a symbolic-only API.
    In data mode the resulting agreement applies at the declared effective
    tolerances. Increasing a later profile threshold requires a fresh premise.
    """
    if not verify_extension_enclosure(graph,inputs,enclosure,row_keys=row_keys,data_radius=data_radius,bits=bits):
        raise ValueError('Actual-source extension enclosure did not verify')
    coefficients=enclosure['coefficient_intervals']
    problem=interval_affine_problem(coefficients['beta'],coefficients['matrix'],targets,
        coefficients['affine_bounds'],allowances,row_ids=coefficients['row_ids'])
    premise=compatibility_amplitude_premise(problem,data_radius=data_radius,profile_threshold=profile_threshold)
    return dict(status='ready',problem=problem,enclosure=enclosure,amplitude_premise=premise,
        row_keys=enclosure['compiled']['declaration']['row_keys'],
        optical_source_binding_verified=True,arithmetic_evaluation_verified=True,
        physical_existence_proved=False,source_extra_constraints_not_certified_by_upper=True,
        coefficient_error_already_in_interval_family=True,
        data_agreement_only_for_declared_tolerances=data_radius is not None)


def verify_extension_affine_problem(graph,inputs,proof,targets,allowances=None,*,
                                    row_keys=None,data_radius=None,bits=None,profile_threshold=0):
    try:
        return proof==extension_affine_problem(graph,inputs,proof['enclosure'],targets,allowances,
            row_keys=row_keys,data_radius=data_radius,bits=bits,profile_threshold=profile_threshold)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False


def certify_extension_profile(graph,inputs,enclosure,targets,lp_certificate,allowances=None,*,
                               row_keys=None,data_radius=None,bits=None,profile_threshold=0,
                               requested_gap=None):
    """One replayed direct-cell gate; bind the data cap to the SAME threshold.

    Coefficient intervals cover the entire declared input box. No separate
    global spatial modulus or additional coefficient error is charged. The
    upper is an extension-formula witness, never physical existence.
    """
    binding=extension_affine_problem(graph,inputs,enclosure,targets,allowances,
        row_keys=row_keys,data_radius=data_radius,bits=bits,profile_threshold=profile_threshold)
    accuracy=certify_profile_accuracy(binding['problem'],lp_certificate,spatial_error=0,
        profile_threshold=profile_threshold,requested_gap=requested_gap)
    return dict(status='ready',binding=binding,accuracy=accuracy,
        input_box=enclosure['inputs'],row_keys=binding['row_keys'],
        source_compatible_exclusion_proved=accuracy['verdict']=='excluded_at_declared_row_tolerances',
        exclusion_scope='exact-grid closed transmitted source solutions in the declared nonlinear input box at the selected rows and effective tolerances',
        physical_existence_proved=False,native_angular_membership_proved=False,
        physical_upper_fit_proved=False,additional_spatial_error_charged=F(0))


def verify_extension_profile(graph,inputs,proof,targets,lp_certificate,allowances=None,*,
                             row_keys=None,data_radius=None,bits=None,profile_threshold=0,
                             requested_gap=None):
    try:
        return proof==certify_extension_profile(graph,inputs,proof['binding']['enclosure'],targets,
            lp_certificate,allowances,row_keys=row_keys,data_radius=data_radius,bits=bits,
            profile_threshold=profile_threshold,requested_gap=requested_gap)
    except (ValueError,TypeError,KeyError,AttributeError,IndexError,ArithmeticError):return False
