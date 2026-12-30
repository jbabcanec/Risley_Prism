"""Exact phase cancellation in a complete Fourier coefficient readout.

This is a new readout lemma, not a certificate for the existing real35
least-squares implementation.  It evaluates no optical observation record.
The Fourier design has all 129 signed labels of total degree at most four;
after its coefficient solve, signed-label orbits are symmetrized to recover
the 35 normalized real Chebyshev coefficients.  Projection onto the real35
space alone need not have this cancellation away from the DFT witness.
"""
from fractions import Fraction as F
from itertools import product

from .constructive_rotor_tolerances import (
    MONOMIALS, LABELS, _sqrt_upper, conditioning_certificate,
    frequency_gram_certificate, frequency_neighborhood_certificate)


def phase_orbit_certificate():
    """Check the exact sign-orbit identities behind phase cancellation.

    The normalized Chebyshev column a has Fourier coefficients of modulus
    2^(-support(a)/2), on the disjoint orbit |m|=a.  Column phases are
    exp(i*m.phi); a fixed pi/2 shift covers sine rather than cosine rotors.
    Hence E(phi_hat)^* E(phi_true) is diagonal, with diagonal
    product_i cos(a_i*(phi_true_i-phi_hat_i)).  Its first derivative vanishes
    at zero phase error, and its Hessian is -diag(a_i^2).

    The finite inequality |1-product cos(a_i*p_i)| <= sum a_i^2*p_i^2/2
    holds for all real p, not just infinitesimal perturbations.
    """
    seen = set()
    records = []
    for a in MONOMIALS:
        orbit = tuple(product(*(((-v, v) if v else (0,)) for v in a)))
        assert len(orbit) == 2**sum(v > 0 for v in a)
        assert not (seen & set(orbit))
        seen.update(orbit)
        first = tuple(sum(F(m[i], len(orbit)) for m in orbit) for i in range(3))
        second = tuple(tuple(sum(F(m[i]*m[j], len(orbit)) for m in orbit)
                             for j in range(3)) for i in range(3))
        assert first == (0, 0, 0)
        assert second == tuple(tuple(F(a[i]**2 if i == j else 0)
                                     for j in range(3)) for i in range(3))
        records.append(dict(monomial=a, orbit_size=len(orbit), first_moment=first,
                            second_moment=second,
                            max_phase_quadratic_factor=F(sum(v*v for v in a), 2)))
    assert seen == set(LABELS)
    return dict(polynomial_columns=len(MONOMIALS), signed_fourier_columns=len(LABELS),
                all_first_phase_derivatives_exactly_zero=True,
                maximum_phase_quadratic_factor=max(r['max_phase_quadratic_factor'] for r in records),
                phase_identity_valid_at_any_full_rank_fourier_design=True,
                real35_only_projection_covered=False, rows=records,
                optical_record_evaluations=0)


def finite_split_mismatch(*, nonconstant_chebyshev_norm, speed_error_hz,
                          midpoint_phase_error_rad, estimated_speed_radius_hz=0):
    """Finite normalized-Chebyshev error, separating speed and phase.

    A single-axis true degree-four polynomial has nonconstant coefficient
    norm <=D.  Its phase changes at fixed estimated speed cause <=8*D*p^2
    coefficient error exactly under the orbit-symmetrized readout.  Changing
    its frequencies first costs <=522*D*f in normalized record RMS, then
    division by the certified Fourier singular value.  Both errors are
    deterministic.  Optical tails, noise and numerical arithmetic are NOT
    included by this helper.
    """
    D, f, p, r = map(F, (nonconstant_chebyshev_norm, speed_error_hz,
                         midpoint_phase_error_rad, estimated_speed_radius_hz))
    if min(D, f, p, r) < 0:
        raise ValueError('Expected nonnegative hard bounds')
    gamma = conditioning_certificate(r)['singular_min_lower']
    frequency = 522*D*f/gamma
    phase = 8*D*p*p
    return dict(frequency_term=frequency, phase_term=phase,
                normalized_chebyshev_error_l2_upper=frequency+phase,
                phase_dependence='quadratic, with exactly zero linear term',
                fourier_singular_min_lower=gamma,
                optical_tail_noise_and_arithmetic_included=False,
                full18_recovery_certified=False)


def fundamental_tangent_projection_certificate(speed_radius_hz=F(1, 100000)):
    """Rank/norm bounds for an optional three-tangent oblique readout.

    In the complex trace x+i*y, let V be the complete normalized129 design,
    W its three positive-fundamental frequency derivative columns, and
    Q=I-V V^dagger.  B=V^dagger - V^dagger W (QW)^dagger Q satisfies BV=I
    and BW=0.  It therefore removes the leading positive-frequency linear
    speed error independent of its unknown amplitudes/phases.

    ||B|| <= gamma^-1 sqrt(1+(32/s)^2), where gamma bounds V's singular
    value and s bounds QW's singular value.  This cost is material.  The
    negative-frequency beam leakage and nonfundamental harmonics remain;
    neither this lemma nor this bound is a complete shape-map certificate.
    """
    witness = frequency_gram_certificate()
    local = frequency_neighborhood_certificate(speed_radius_hz)
    gamma = conditioning_certificate(speed_radius_hz)['singular_min_lower']
    s = local['projected_singular_min_lower']
    norm = _sqrt_upper(1+(F(32)/s)**2)/gamma
    return dict(projected_tangent_singular_min_lower=s,
                witness_projected_gram_min_lower=witness['lower_bound'],
                fourier_singular_min_lower=gamma,
                oblique_coefficient_operator_norm_upper=norm,
                exact_polynomial_reproduction=True,
                positive_fundamental_speed_tangents_annihilated=True,
                all_frequency_error_annihilated=False,
                negative_frequency_and_higher_harmonic_terms_remain=True,
                numerical_optical_algorithm_executed=False,
                full18_recovery_certified=False)
