"""Boundary-safe full-record bounds for a fixed-free projected feature fit.

All constants are supplied deterministic operator/derivative certificates.
This module does not evaluate an optical record or find the seven free
hardware coordinates.
"""
from fractions import Fraction as F
from .constructive_rotor_tolerances import _sqrt_upper


def normal_cone_ellipse_gain(contraction, complement_derivative, lifting_row_norm):
    """Maximize rho*a+ell*b under a²+b²<=(eta+q*a)², divided by eta."""
    q,rho,ell=map(F,(contraction,complement_derivative,lifting_row_norm))
    if not 0<=q<1 or min(rho,ell)<0:
        raise ValueError('Expected q in[0,1) and nonnegative row bounds')
    h=1-q*q
    return (q*rho+_sqrt_upper(rho*rho+ell*ell*h))/h


def projected_profile_sup_bound(*, contraction, feature_noise_gain,
        complement_noise_row_gains, complement_derivative_row_norms,
        lifting_row_norms, full_derivative_row_norms, input_error,
        iterations, feature_diameter, each_update_error=0):
    """Conditional per-axis full-record sup bound, including boundary fits.

    P is the exact linear five-feature extractor, E any fixed right inverse
    PE=I, Q=I-EP. Projection is in the feature Hilbert norm. Required bounds:
      feature_noise_gain: ||Pe|| <= p*||e||_infinity;
      complement_noise_row_gains[a]: every axis-a row of Q has l1 norm<=lambda;
      complement_derivative_row_norms[a]: ||row D(QF)|| <=rho on K;
      lifting_row_norms[a]: ||row E|| <=ell in the dual feature norm;
      full_derivative_row_norms[a]: ||row DF|| <=L on K.
    q bounds Lip(PF-I) on convex K. All iterates must remain in K. The true
    hardware must lie in this SAME fixed-free/fixed-rotor fiber. Exact-data
    features are targeted; feature evaluation/projection errors are charged
    in each_update_error. No interior feature solution is assumed.
    """
    q,p,eta,D,mu=map(F,(contraction,feature_noise_gain,input_error,
                       feature_diameter,each_update_error))
    rows=[tuple(map(F,values)) for values in (complement_noise_row_gains,
          complement_derivative_row_norms,lifting_row_norms,full_derivative_row_norms)]
    if (not 0<=q<1 or min(p,eta,D,mu)<0 or
        not isinstance(iterations,int) or iterations<0 or
        any(len(values)!=2 or min(values)<0 for values in rows)):
        raise ValueError('Invalid deterministic constants or iteration count')
    lam,rho,ell,L=rows
    gains=tuple(normal_cone_ellipse_gain(q,r,e) for r,e in zip(rho,ell))
    factors=tuple(l+p*g for l,g in zip(lam,gains))
    iteration=q**iterations*D+mu*(1-q**iterations)/(1-q)
    residual=tuple(c*eta+l*iteration for c,l in zip(factors,L))
    return dict(per_axis_exact_fixed_point_noise_factors=factors,
                normal_cone_ellipse_gains=gains,
                distance_to_exact_fixed_point_upper=iteration,
                per_axis_full_record_residual_upper=residual,
                maximum_full_record_residual_upper=max(residual),
                feature_solution_interior_required=False,
                every_iterate_must_remain_in_K=True,
                true_free_coordinates_and_rotors_required=True,
                all_operator_and_derivative_bounds_are_supplied_premises=True,
                outer_seven_coordinate_search_solved=False,
                optical_record_evaluations=0)


def projected_profile_rms_factor(*, contraction, extractor_norm, lifting_norm,
                                 complement_derivative_norm, partitions=128):
    """A correlated RMS factor when E=P*(PP*)^-1 and Q is orthogonal.

    The record norm is Hilbert (e.g. combined-axis normalized RMS), and
    projection uses the specified feature Hilbert norm. p bounds ||P||,
    ell bounds ||E||, rho bounds ||D(QF)||. A simple exact expression applies
    when rho²>=ell²(1-q²). Otherwise a finite rational interval cover bounds
    the remaining one-dimensional normal-cone direction, not sampled data.
    """
    q,p,ell,rho=map(F,(contraction,extractor_norm,lifting_norm,complement_derivative_norm))
    if not 0<=q<1 or min(p,ell,rho)<0 or not isinstance(partitions,int) or partitions<1:
        raise ValueError('Invalid Hilbert operator bounds or partition count')
    h=1-q*q
    if rho*rho>=ell*ell*h:
        square=max(ell*ell*p*p,1+rho*rho*p*p/(1-q)**2)
        route='convex normal-cone quadratic: exact endpoint bound'
    else:
        square=F(0)
        for i in range(partitions):
            lo=-q+(1+q)*i/partitions;hi=-q+(1+q)*(i+1)/partitions
            t2min=F(0) if lo<=0<=hi else min(lo*lo,hi*hi)
            A2=ell*ell*p*p*(1-t2min)/h
            B=rho*p*(q+hi)/h
            diagonal=A2+B*B
            eigen=(diagonal+1+_sqrt_upper((diagonal-1)**2+4*B*B))/2
            square=max(square,eigen)
        route='finite rational interval cover of all normal-cone directions'
    return dict(full_record_rms_noise_factor_upper=_sqrt_upper(square),
                squared_noise_factor_upper=square,route=route,
                record_and_feature_norms_must_be_the_declared_Hilbert_norms=True,
                right_inverse_must_be_minimum_norm=True,
                no_boundary_or_interior_assumption=True,
                outer_seven_coordinate_search_solved=False,optical_record_evaluations=0)
