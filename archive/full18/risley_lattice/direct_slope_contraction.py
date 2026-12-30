"""Global source-first inversion from full nonlinear response slopes.

No flat Taylor remainder is used. The physical slope windows are external
certified inputs. No optical observations are formed.
"""
from fractions import Fraction as F

from .constructive_rotor_tolerances import _sqrt_upper
from .native_feature_chart import native_feature_sampling_certificate
from .validated_arithmetic import DyadicContext


def native_rotor_rms_certificate():
    """Uniform RMS of each actual cosine/sine column on 200 native times.

    The doubled-frequency Dirichlet bound is at most 11/200 because
    sin(2*pi*.2995/20)>1/11, and |N|<=3.5005<5 keeps that sine increasing.
    Thus mean(u^2)<=1/2+11/400=211/400, for every phase and either axis.
    """
    fmin, fmax = F(599, 2000), F(7001, 2000)
    assert 0 < fmin <= fmax < 5
    sine, _ = DyadicContext(128).sincos_turns(fmin/20)
    assert sine.lower > F(1, 11)
    return dict(native_sample_count=200, sampling_step=F(1, 20),
        absolute_frequency_bounds=(fmin, fmax), arbitrary_phases=True,
        doubled_frequency_dirichlet_upper=F(11, 200),
        rotor_RMS_squared_upper=F(211, 400),
        rotor_RMS_upper=_sqrt_upper(F(211, 400)),
        minimum_sine_lower=sine.lower, optical_record_evaluations=0)


def direct_slope_certificate(gain_intervals, source_interval, *,
                             gram_lower=F(18, 25), source_affine=True):
    """Certify a rectangle-projected wedge contraction at fixed hardware.

    Let xi_i=Ai*ui and Hi=dF/dxi_i in [li,hi]. Set ci=(li+hi)/2,
    ri=(hi-li)/(hi+li), v_i=ci*Ai. Let Fp lie in [c0-s,c0+s].
    The fitted DC source equation is strictly monotone by the margin below.
    Its unique inverse is clipped to the physical source interval. If F is
    affine in p, division suffices; otherwise use a certified scalar inverse.

    Normalized joint four-feature error retains DC/linear covariance.
    With gamma the normalized design Gram floor and R^2=sum ri^2 RMS(ui)^2,
    q^2 <= (2/gamma) R^2 / (1-s^2/(gamma*c0^2)).
    The same prefactor bounds perturbations by one whole observed record.
    These calculations do not establish the supplied physical windows.
    """
    windows = tuple(tuple(map(F, pair)) for pair in gain_intervals)
    source = tuple(map(F, source_interval))
    gamma = F(gram_lower)
    sampling = native_feature_sampling_certificate()
    if (len(windows) != 3 or any(len(pair) != 2 or not 0 < pair[0] <= pair[1]
                                for pair in windows)
            or len(source) != 2 or not 0 < source[0] <= source[1]
            or not 0 < gamma <= sampling['normalized_real_four_column_gram_lower']):
        raise ValueError('Expected positive physical slope/source windows and proved Gram floor')
    centers = tuple((lo+hi)/2 for lo, hi in windows)
    relative = tuple((hi-lo)/(hi+lo) for lo, hi in windows)
    c0, s = (source[0]+source[1])/2, (source[1]-source[0])/2
    normalized_source_radius2 = s*s/(gamma*c0*c0)
    if normalized_source_radius2 >= 1:
        raise ValueError('Fitted source coefficient is not certified positive')
    rms = native_rotor_rms_certificate()['rotor_RMS_squared_upper']
    R2 = rms*sum((r*r for r in relative), F(0))
    prefactor2 = (2/gamma)/(1-normalized_source_radius2)
    q2 = prefactor2*R2
    margin = c0-_sqrt_upper(s*s/gamma)
    assert margin > 0
    return dict(
        gain_intervals=windows, source_interval=source,
        slope_centers=centers, relative_slope_radii=relative,
        source_midpoint=c0, source_radius=s,
        fitted_source_coefficient_lower=margin,
        normalized_source_radius_squared=normalized_source_radius2,
        rotor_RMS_squared_upper=rms,
        normalized_response_defect_Frobenius_squared_upper=R2,
        joint_source_eliminated_data_gain_squared_upper=prefactor2,
        joint_source_eliminated_data_gain_upper=_sqrt_upper(prefactor2),
        squared_contraction_upper=q2, contraction_upper=_sqrt_upper(q2),
        contraction_certified=q2 < 1,
        collective_feature_Gram_lower=gamma,
        clipped_source_wedge_Lipschitz_upper=_sqrt_upper(R2/gamma)/margin,
        source_DC_target_Lipschitz_upper=1/margin,
        direct_physical_derivative_windows_required=True,
        physical_source_affinity_required=False,
        fitted_DC_source_monotone_inverse_required=True,
        exact_affine_source_division_available=bool(source_affine),
        source_and_wedge_updates_must_stay_in_the_physical_box=True,
        flat_Taylor_remainder_used=False,
        source_DC_linear_feature_covariance_retained=True,
        outer_hardware_or_rotor_recovery_supplied=False,
        optical_record_evaluations=0)


def direct_slope_finite_bound(certificate, wedge_sine_upper, *,
                             iterations=128, per_update_error=0,
                             compatible_record_RMS_error=0):
    """Finite conditional error for the same fixed physical fiber.

    A normalized F/d record requires the normalized input error eta/d.
    The source coordinate can likewise be p/d. The caller must retain the
    units of the response, source and gains in its physical certificate.
    """
    a, mu, eta = map(F, (wedge_sine_upper, per_update_error,
                         compatible_record_RMS_error))
    q = F(certificate['contraction_upper'])
    if not 0 < a < 1 or min(mu, eta) < 0 or not 0 <= q < 1:
        raise ValueError('Expected a contraction, positive wedge box, and nonnegative errors')
    if not isinstance(iterations, int) or iterations < 0:
        raise ValueError('Iteration count must be a nonnegative integer')
    centers = tuple(map(F, certificate['slope_centers']))
    diameter = 2*a*_sqrt_upper(sum((c*c for c in centers), F(0)))
    finite = q**iterations*diameter+(1-q**iterations)*mu/(1-q)
    data_error = F(certificate['joint_source_eliminated_data_gain_upper'])*eta/(1-q)
    total = finite+data_error
    return dict(iterations=iterations, per_feasible_update_error=mu,
        wedge_sine_upper=a, scaled_wedge_rectangle_diameter_upper=diameter,
        distance_to_projected_fixed_point_upper=finite,
        distance_to_compatible_scaled_wedge_vector_upper=total,
        compatible_wedge_sine_component_error_upper=tuple(total/c for c in centers),
        same_fixed_hardware_and_rotors_required=True,
        source_variable_units_must_match_physical_certificate=True,
        full_record_compatibility_supplied=False,
        optical_record_evaluations=0)
