"""Correlated native-record error bounds for the constructive shape map.

This preserves the common Chebyshev coefficient channels before bounding
their noise. It uses exact rational matrix arithmetic and the already proved
phase-uniform sampling singular bound. No optical record is evaluated.
"""
from fractions import Fraction as F
from itertools import product

from .physical_jet import CUBIC_POWERS
from .constructive_rotor_tolerances import _sqrt_upper


CHEBYSHEV = ((1,), (0, 1), (-1, 0, 2), (0, -3, 0, 4), (1, 0, -8, 0, 8),
             (0, 5, 0, -20, 0, 16), (-1, 0, 18, 0, -48, 0, 32))
POWERS4 = tuple(p for p in product(range(5), repeat=3) if sum(p) <= 4)


def projection_powers(degree):
    if degree not in (4, 6):
        raise ValueError('Supported projection degrees are4 and6')
    return tuple(p for p in product(range(degree+1), repeat=3) if sum(p) <= degree)


def chebyshev_to_selected_monomials(degree=4):
    """Exact integer map from Chebyshev coefficients to20 cubic rows."""
    return tuple(tuple(
        (CHEBYSHEV[m[0]][p[0]] if p[0] <= m[0] else 0)
        * (CHEBYSHEV[m[1]][p[1]] if p[1] <= m[1] else 0)
        * (CHEBYSHEV[m[2]][p[2]] if p[2] <= m[2] else 0)
        for m in projection_powers(degree)) for p in CUBIC_POWERS)


def correlated_noise_gains(left_inverse, epsilon, *, speed_radius=0,
                           projection_degree=4, sampling_singular_lower=None,
                           sampling_scope=None):
    """Bound |C D^-1 P e| with |e_k,axis|<=eta, uniformly in phases.

    At the exact DFT witness, normalized tensor-Chebyshev columns W obey
    W*W=I. For a monomial readout row a, its projected noise norm is bounded
    by eta sqrt(sum_m a_m^2 2^support(m)). Sum the two independent axis
    bounds, after multiplying by C and wedge-scale normalization. In the
    declared speed neighborhood replace eta by eta/(1-522*radius).

    The input floats denote exact binary values. All cancellation, sums,
    and squares below are rational; only upper-enclosed square roots enter.
    """
    ep, radius = F(epsilon), F(speed_radius)
    if not 0 < ep <= 1 or not 0 <= radius < F(1, 522):
        raise ValueError('Expected positive wedge scale and certified speed neighborhood')
    rows = tuple(tuple(map(F, row)) for row in left_inverse)
    if len(rows) != 12 or any(len(row) != 40 for row in rows):
        raise ValueError('Expected a12x40 physical coefficient left inverse')
    powers = projection_powers(projection_degree)
    B = chebyshev_to_selected_monomials(projection_degree)
    weights = tuple(2**sum(x > 0 for x in p) for p in powers)
    if projection_degree == 4 and sampling_singular_lower is None:
        gamma = 1-522*radius
        sampling_scope = 'all fixed native phases, speed radius about(3.1,1.2,.1)'
    else:
        if sampling_singular_lower is None or not sampling_scope:
            raise ValueError('A separately certified sampling bound and scope are required')
        gamma = F(sampling_singular_lower)
        if gamma <= 0:
            raise ValueError('Sampling singular lower bound must be positive')
    squared, gains = [], []
    for row in rows:
        ss, gg = [], []
        for axis in range(2):
            transform = tuple(sum((row[20*axis+j]*B[j][m]/ep**sum(p)
                                   for j, p in enumerate(CUBIC_POWERS)), F(0))
                              for m in range(len(powers)))
            norm_squared = sum((a*a*w for a, w in zip(transform, weights)), F(0))
            ss.append(norm_squared)
            gg.append(_sqrt_upper(norm_squared)/gamma)
        squared.append(tuple(ss)); gains.append(tuple(gg))
    return dict(per_axis_noise_gains=tuple(gains),
                combined_noise_gains=tuple(sum(g) for g in gains),
                exact_squared_row_norms=tuple(squared),
                sampling_singular_lower=gamma,
                sampling_scope=sampling_scope, projection_degree=projection_degree,
                external_sampling_bound_required=projection_degree != 4 or sampling_singular_lower is not None,
                optical_record_evaluations=0)


def correlated_shape_bound(coefficient, tail, *, epsilon, speed_radius=0,
                            projection_degree=4, sampling_singular_lower=None,
                            sampling_scope=None):
    """Recompose the EXISTING local12 theorem with correlated projection.

    The coefficient Jacobian contraction, physical tail/derivatives and
    physical margins remain the original independently certified inputs.
    This changes only their composition with the shared sample projector.
    It does not prove data-derived entry or recover the six rotor variables.
    """
    ep = F(epsilon)
    if F(tail['epsilon']) != ep:
        raise ValueError('Tail and projection scales must match exactly')
    if tail.get('degree', 4) != projection_degree:
        raise ValueError('Taylor remainder and projection degrees must agree')
    for key in ('center', 'radii'):
        if tuple(map(F, tail[key])) != tuple(map(F, coefficient[key])):
            raise ValueError('Tail and coefficient certificates must cover the same box')
    if not all(F(value) > 0 for value in tail['physical_margins'].values()):
        raise ValueError('Uniform physical branch margins must be positive')
    radii = tuple(map(F, coefficient['radii']))
    if min(radii) <= 0:
        raise ValueError('All shape radii must be positive')
    noise = correlated_noise_gains(coefficient['left_inverse_binary'], ep,
                                   speed_radius=speed_radius, projection_degree=projection_degree,
                                   sampling_singular_lower=sampling_singular_lower,
                                   sampling_scope=sampling_scope)
    G = noise['combined_noise_gains']
    tail_D = tuple(tuple(map(F, row)) for row in tail['remainder_shape_derivative_abs_bound'])
    if len(tail_D) != 2 or any(len(row) != 12 for row in tail_D):
        raise ValueError('Expected two-axis twelve-shape tail derivatives')
    weighted_tail = tuple(sum(d*r for d, r in zip(row, radii)) for row in tail_D)
    tail_rows = tuple(sum(noise['per_axis_noise_gains'][i][a]*weighted_tail[a]
                          for a in range(2))/radii[i] for i in range(12))
    rows = tuple(F(q)+t for q, t in zip(coefficient['weighted_row_norms_upper'], tail_rows))
    q = max(rows)
    eta = min((1-z)*r/g for z, r, g in zip(rows, radii, G)) if q < 1 else F(0)
    weighted_gain = max(g/r for g, r in zip(G, radii))
    return dict(contraction_certified=q < 1, weighted_contraction_upper=q,
                coefficient_contraction_upper=F(coefficient['weighted_contraction_upper']),
                tail_contraction_upper=max(tail_rows),
                weighted_row_bounds=rows, nominal_noise_allowance=eta,
                weighted_noise_to_shape_gain=(weighted_gain/(1-q) if q < 1 else None),
                projection=noise, epsilon=ep,
                rotor_recovery_certified=False, preseed_entry_certified=False,
                optical_record_evaluations=0,
                scope='conditional local12 map; fixed exact model/projection rotors')


def propose_correlated_left_inverse(jacobian, radii, epsilon):
    """Floating proposal minimizing the joint L2 sample-noise surrogate.

    No property of this proposal is trusted: callers must recertify its
    coefficient Jacobian, physical remainder and gains with interval/exact
    arithmetic. Whitening is done before wedge scaling to avoid forming an
    ill-conditioned covariance matrix with inverse powers of epsilon.
    """
    import numpy as np
    B = np.asarray(chebyshev_to_selected_monomials(), dtype=float)
    weights = np.asarray([2**sum(x > 0 for x in p) for p in POWERS4])
    covariance = (B*weights)@B.T
    L = np.linalg.cholesky(covariance)
    degrees = np.asarray([sum(p) for p in CUBIC_POWERS])
    W0 = np.linalg.solve(L, np.diag(float(epsilon)**degrees))
    W = np.zeros((40,40)); W[:20,:20] = W0; W[20:,20:] = W0
    radii = np.asarray(radii, dtype=float)
    A = (W@np.asarray(jacobian))*radii
    inverse = np.linalg.pinv(A, rcond=1e-15)
    return radii[:,None]*(inverse@W)
