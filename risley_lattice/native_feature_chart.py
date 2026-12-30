"""Direct native-observable hardware chart: sampling and theorem constants.

No free high-degree Taylor coefficients are estimated here. The five data
features are two fitted constants and three X-axis leading coefficients.
Higher-order terms must be computed from the same physical hardware.
"""
from fractions import Fraction as F
from .constructive_rotor_tolerances import _QI,_sincos,_sqrt_upper,pi_bounds


FEATURE_NAMES=('constant_x','constant_y','linear_x1','linear_x2','linear_x3')


def native_feature_sampling_certificate():
    """Uniform constant+three cosine/sine extraction on a broad speed class.

    The candidate rotors satisfy min|N|>=.2995, max|N|<=3.5005 and distinct
    absolute-speed separation>=.499Hz. All phases are allowed. This covers
    .0005Hz component errors about min|N|>=.3, max|N|<=3.5, absolute-speed
    separation>=.5. Signed separation alone is insufficient.
    """
    pl,ph=pi_bounds();pi=_QI.make(pl,ph)
    from .constructive_rotor_release import _ldl_pivots
    checks=((F(599,2000),22),(F(1597,2000),8),(F(2595,2000),5),
            (F(499,1000),13),(F(499,500),7),(F(599,1000),11),
            (F(549,500),6),(F(1597,1000),5),(F(262,125),4),(F(519,200),3))
    for separation,cap in checks:
        sine,_=_sincos(pi*separation/20)
        assert sine.lo>F(1,cap)
    assert 2*F(7001,2000)<10
    # Sort absolute speeds a1<a2<a3. Matrix order is0,-a1,-a2,-a3,+a1,+a2,+a3.
    comparison=[[F(0)]*7 for _ in range(7)]
    for j,cap in enumerate((22,8,5)):
        for q in (1+j,4+j):comparison[0][q]=comparison[q][0]=F(cap,200)
    for shift in (1,4):
        for i,j,cap in ((0,1,13),(1,2,13),(0,2,7)):
            comparison[shift+i][shift+j]=comparison[shift+j][shift+i]=F(cap,200)
    for i,row in enumerate(((11,6,5),(6,5,4),(5,4,3))):
        for j,cap in enumerate(row):comparison[1+i][4+j]=comparison[4+j][1+i]=F(cap,200)
    pivots=_ldl_pivots([[F(7,25)*(i==j)-comparison[i][j] for j in range(7)] for i in range(7)])
    lower=F(18,25)
    return dict(sample_count=200,dt=F(1,20),
                candidate_absolute_speed_min=F(599,2000),
                candidate_absolute_speed_max=F(7001,2000),
                candidate_absolute_speed_separation_min=F(499,1000),
                complex_dc_and_six_signed_line_gram_lower=lower,
                exact_off_diagonal_comparison=tuple(map(tuple,comparison)),
                exact_comparison_ldl_pivots=tuple(pivots),
                normalized_real_four_column_gram_lower=lower,
                raw_real_four_column_gram_lower=lower/2,
                constant_row_rms_gain_upper=_sqrt_upper(1/lower),
                linear_row_rms_gain_upper=_sqrt_upper(2/lower),
                all_phase_choices_allowed=True,
                signed_speed_separation_alone_sufficient=False,
                optical_record_evaluations=0)


def weighted_native_feature_bound(remainder_derivative_bounds,*,
                                  weights=(1,1,1,1,1),record_error=(0,0)):
    """Collective weighted-Euclidean derivative and noise certificate.

    The2x5 derivative bounds enclose F-P1 differentiated with respect to
    flat-feature coordinates at fixed seven free hardware coordinates.
    They may be native RMS bounds or stronger all-state sup bounds. Source
    and wedge coupling must be included before supplying them here.
    record_error bounds both real axes and includes any supplied optical
    tail, clock/evaluation error, or fixed-candidate rotor mismatch.
    Here weights are coordinate SCALES: ||z||_weights=||z/weights||_2.
    A projection API using quadratic objective weights must receive
    1/weights[j]^2. The current composed certificate is unweighted.
    """
    if len(remainder_derivative_bounds)!=2 or any(len(row)!=5 for row in remainder_derivative_bounds):
        raise ValueError('Expected two axes of five feature derivatives')
    r=tuple(tuple(map(F,row)) for row in remainder_derivative_bounds)
    w=tuple(map(F,weights));eta=tuple(map(F,record_error))
    if len(w)!=5 or len(eta)!=2 or min(w)<=0 or min(eta)<0 or min(v for row in r for v in row)<0:
        raise ValueError('Expected positive weights and nonnegative bounds')
    gamma2=native_feature_sampling_certificate()['normalized_real_four_column_gram_lower']
    x2=max(F(1)/(w[0]*w[0]),*(F(2)/(v*v) for v in w[2:]))
    y2=F(1)/(w[1]*w[1])
    q2=sum(w[j]*w[j]*(x2*r[0][j]*r[0][j]+y2*r[1][j]*r[1][j]) for j in range(5))/gamma2
    q=_sqrt_upper(q2)
    noise=_sqrt_upper((x2*eta[0]*eta[0]+y2*eta[1]*eta[1])/gamma2)
    return dict(weights=w,collective_x_operator_squared_upper=x2/gamma2,
                collective_y_constant_operator_squared_upper=y2/gamma2,
                weighted_feature_remainder_jacobian_norm_squared_upper=q2,
                weighted_feature_remainder_jacobian_norm_upper=q,
                projected_correction_contraction_certified=q<1,
                weighted_extracted_input_error_upper=noise,
                fixed_point_error_from_compatible_feature_tuple=(noise/(1-q) if q<1 else None),
                number_of_free_hardware_coordinates=7,
                global_physical_feasibility_solved=False,
                full_record_residual_certified=False,
                optical_record_evaluations=0)


def source_affine_feature_margin(source_remainder_derivative_bounds):
    """Positive fitted-DC source coefficient when its defect is small.

    Each axis is affine in its own source position. Its fitted-DC source
    coefficient equals1 plus extraction of d(F-P1)/dp. The leading source
    coefficient's rotor-linear terms are annihilated by the exact extractor.
    """
    if len(source_remainder_derivative_bounds)!=2:raise ValueError('Expected one bound per axis')
    values=tuple(map(F,source_remainder_derivative_bounds))
    if min(values)<0:raise ValueError('Expected nonnegative bounds')
    gain=native_feature_sampling_certificate()['constant_row_rms_gain_upper']
    lower=tuple(1-gain*v for v in values)
    return dict(fitted_dc_source_coefficient_lower=lower,
                exact_affine_source_elimination_certified=min(lower)>0,
                source_prior_membership_automatic=False,
                optical_record_evaluations=0)


def feature_polytope_diameter(wedge_sine_upper,*,weights=(1,1,1,1,1)):
    """Uniform diameter at fixed free hardware, including original endpoints."""
    a=F(wedge_sine_upper);w=tuple(map(F,weights))
    if not 0<a<=F(31,100) or len(w)!=5 or min(w)<=0:raise ValueError('Invalid wedge bound/weights')
    t=F(7,15);H=1+t*t;imin=F(13,10)
    upper=F(81,100)*H*(230*H+6*(1/imin+t*t/imin**3)+25*t/imin)
    assert upper<300
    width=(F(10),F(10),600*a,600*a,600*a)
    return dict(leading_gain_strict_upper=F(300),computed_gain_upper=upper,
                weighted_feature_polytope_diameter_upper=_sqrt_upper(sum((v/s)**2 for v,s in zip(width,w))),
                wedge_sine_upper=a,weights=w)


def projected_feature_iteration_bound(contraction_upper,diameter_upper,iterations,*,
                                      per_update_error=0,compatible_input_error=0):
    """Finite projected-contraction error, conditional on feasible executions.

    Each approximate projection/correction must return a point in K and be
    within per_update_error of the exact projected update in the same norm.
    No optical iteration is executed or assumed to have been executed here.
    """
    q,D,mu,noise=map(F,(contraction_upper,diameter_upper,per_update_error,compatible_input_error))
    if not 0<=q<1 or min(D,mu,noise)<0 or not isinstance(iterations,int) or iterations<0:
        raise ValueError('Invalid contraction/execution inputs')
    distance=q**iterations*D+(1-q**iterations)*mu/(1-q)
    return dict(iterations=iterations,distance_to_exact_projected_fixed_point_upper=distance,
                distance_to_compatible_feature_tuple_upper=distance+noise/(1-q),
                per_update_weighted_error_allowance=mu,
                requires_each_iterate_in_physical_feature_polytope=True,
                fixed_point_need_not_exactly_match_noisy_features=True,
                full_record_residual_certified=False,optical_record_evaluations=0)
