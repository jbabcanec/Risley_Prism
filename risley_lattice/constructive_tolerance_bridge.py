"""Conditional physical-record tolerance from cubic jets plus optical tails.

This is a local TWELVE-shape-parameter certificate at fixed model/projection
rotors in a certified neighborhood of (3.1,1.2,.1), arbitrary fixed phases,
and ideal times k/20. Actual rotor errors require a separate discrepancy
budget. It does not certify rotor estimation, blind basin entry, or the
prototype's all40-row Gauss-Newton algorithm. No record is generated/fitted.
"""
from __future__ import annotations

import numpy as np

from .ivx import ihi, ilo, madd, msub, mmul, mdiv
from .certify_physical_jet import (certify_cubic_coefficient_box,
                                  coefficient_noise_allowance,
                                  DFT_COEFFICIENT_CAPS,
                                  _interval_matmul, _positive_product_upper)
from .constructive_tail_bounds import optical_taylor_tail_box


def certify_fixed_rotor_shape_map(center, radii, left_inverse, epsilon, *,
                                 estimated_speed_radius_hz=0.):
    """Bound T_y(beta)=beta+C D^-1 P[y-F_epsilon(beta)] on a shape box.

    P extracts cubic coefficients after degree4 real polynomial projection.
    At the fixed DFT rotors it is an exact left inverse on degree4 polynomials
    and has separately proved point-noise row caps25/16/36/8. All twelve shape
    coordinates (including sources and beam directions) vary in the box.
    In a nonzero estimated-speed neighborhood these caps are increased by
    the inverse certified singular lower bound; polynomial reproduction is
    still exact. The speeds used by this map remain fixed during correction.

    If Q=D^-1 P F=G+E, then I-C DQ=(I-C DG)-C DE. Interval bounds on both terms
    yield the displayed weighted contraction. This implies local injectivity
    of the complete moving-record map on the shape box. A positive reported
    eta also proves a unique T_y fixed point for data within eta of the EXACT
    nominal record F(center). That projected fixed point need not fit every
    original observation within eta when data are noisy.
    """
    # This radius describes the FIXED projection/model speeds, not their
    # errors from unknown true speeds. Exact Chebyshev singular values are
    # >=1-522*r about the DFT witness; all phases are allowed. Their row caps
    # can therefore be inflated by the reciprocal lower singular bound.
    if (not np.isscalar(estimated_speed_radius_hz)
            or not np.isfinite(estimated_speed_radius_hz)
            or estimated_speed_radius_hz<0):
        raise ValueError('Expected a finite nonnegative projection-speed radius')
    singular_lower=float(ilo(*msub(1.,0.,*mmul(522.,0.,estimated_speed_radius_hz,0.))))
    if singular_lower<=0:
        raise ValueError('Projection speed neighborhood has no certified singular lower bound')
    caps=(None if estimated_speed_radius_hz==0 else
          ihi(*mdiv(DFT_COEFFICIENT_CAPS,np.zeros(40),singular_lower,0.)))
    coefficient=certify_cubic_coefficient_box(center,radii,left_inverse=left_inverse,
                                             coefficient_caps=caps,epsilon=epsilon)
    tail=optical_taylor_tail_box(center,radii,epsilon)
    radius=np.asarray(coefficient['radii'],float)
    C=np.asarray(coefficient['left_inverse_binary'],float)
    weights=np.asarray(coefficient['noise_allowance']['coefficient_caps_normalized_upper'],float)
    remainder_derivative=np.asarray(tail['remainder_shape_derivative_abs_bound'])
    Ebound=np.empty((40,12))
    for i in range(40):
        product=mmul(weights[i],0.,remainder_derivative[i//20],np.zeros(12))
        Ebound[i]=ihi(*product)
    cb_mid,cb_rad=_interval_matmul(np.abs(C),np.zeros_like(C),Ebound,np.zeros_like(Ebound))
    cb=ihi(cb_mid,cb_rad)
    tail_image=_positive_product_upper(cb,radius)
    qG=np.asarray(coefficient['weighted_row_norms_upper'],float)
    base_image=ihi(*mmul(qG,np.zeros(12),radius,np.zeros(12)))
    complete_image=ihi(*madd(base_image,np.zeros(12),tail_image,np.zeros(12)))
    complete_rows=ihi(*mdiv(complete_image,np.zeros(12),radius,np.zeros(12)))
    q=float(np.max(complete_rows))
    qtail_rows=ihi(*mdiv(tail_image,np.zeros(12),radius,np.zeros(12)))
    gains=np.asarray(coefficient['noise_allowance']['preconditioned_coefficient_gain_upper'],float)
    # Exact nominal physical record in this theorem, NOT a claimed computed
    # midpoint. Numerical forward/projector error must enter the data budget.
    available=ilo(*msub(radius,np.zeros(12),complete_image,np.zeros(12)))
    allowances=ilo(*mdiv(np.maximum(available,0.),np.zeros(12),gains,np.zeros(12)))
    eta=max(0.,float(np.min(allowances))) if q<1 else 0.
    weighted_gain=float(np.max(ihi(*mdiv(gains,np.zeros(12),radius,np.zeros(12)))))
    inverse_gap=ilo(*msub(1.,0.,q,0.))
    weighted_error_gain=(float(ihi(*mdiv(weighted_gain,0.,inverse_gap,0.))) if q<1 else None)
    return dict(scope='Fixed projection/model rotors, local12-shape physical-record map; true rotor errors need separate transfer',
                fixed_speeds_exact=(['31/10','6/5','1/10'] if estimated_speed_radius_hz==0 else None),
                speed_neighborhood_center_exact=['31/10','6/5','1/10'],
                estimated_speed_radius_hz=float(estimated_speed_radius_hz),
                projection_singular_lower=singular_lower,
                clock='t_k=k/20,k=0,...,199',
                phases='arbitrary fixed phases',epsilon=float(epsilon),
                center=coefficient['center'],radii=coefficient['radii'],
                coefficient_map_contraction_upper=coefficient['weighted_contraction_upper'],
                optical_tail_derivative_contraction_upper=float(np.max(qtail_rows)),
                complete_shape_map_contraction_upper=q,
                complete_weighted_rows_upper=complete_rows.tolist(),
                contraction_certified=bool(q<1),
                local_injectivity_certified=bool(q<1),
                nominal_record_noise_eta_max=eta,
                preconditioned_noise_gain_upper=gains.tolist(),
                noise_to_weighted_parameter_error_gain_upper=weighted_error_gain,
                inner_true_parameter_box_fraction=.5,
                inner_true_parameter_box_noise_eta_max=(max(0.,float(ilo(*mmul(eta,0.,.5,0.)))) if q<1 else 0.),
                nominal_record_noise_limits_by_coordinate_lower=np.maximum(allowances,0.).tolist(),
                native_shape_radius_bounds=coefficient['noise_allowance']['native_radius_bounds'],
                nominal_record_is_exact_mathematical_reference=True,
                whole_record_noisy_compatibility_certified=False,
                blind_initializer_certified=False,rotor_recovery_certified=False,
                iterative_float_implementation_certified=False,
                tail={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in tail.items()},
                coefficient_map_noise_eta_max=coefficient['noise_allowance']['coefficient_eta_max'],
                discarded_terms_are_bounded_not_treated_as_observations=True)


def inner_family_accuracy_bound(certificate, noise_bound):
    """Uniform local shape accuracy when truth lies in the inner half-box.

    The target-centered half-size box stays within the certified outer box
    and contains its common center. The Banach argument there gives a fixed
    point and bounds its error from the unknown true shape. This still assumes
    fixed exact rotors and entry to the declared inner shape family; neither
    is certified by this helper. Numerical iteration errors are not included.
    """
    if not np.isscalar(noise_bound) or not np.isfinite(noise_bound) or noise_bound<0:
        raise ValueError('Expected finite nonnegative hard observation error')
    if not certificate['contraction_certified']:
        return dict(status='NO_CONTRACTION',certified=False)
    if noise_bound>certificate['inner_true_parameter_box_noise_eta_max']:
        return dict(status='NO_INNER_FAMILY_SELF_MAP',certified=False)
    gain=certificate['noise_to_weighted_parameter_error_gain_upper']
    weighted=ihi(*mmul(noise_bound,0.,gain,0.))
    native=np.asarray(certificate['native_shape_radius_bounds'],float)
    errors=ihi(*mmul(native,np.zeros(12),weighted,0.))
    return dict(status='CONDITIONAL_INNER_FAMILY_ACCURACY',certified=True,
                noise_bound=float(noise_bound),native_shape_error_bounds=errors.tolist(),
                max_native_shape_error_bound=float(np.max(errors)),
                true_parameter_box_fraction=.5,start='common outer-box center',
                covered_unknowns=12,rotor_coordinates_covered=0,
                exact_projected_iteration_only=True,
                whole_record_noisy_compatibility_certified=False)
