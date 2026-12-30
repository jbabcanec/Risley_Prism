"""Finite coupled shape/rotor error bounds for optical-tail subtraction.

No observation records are evaluated. This composes separately proved local
shape contraction and quartic rotor-refinement bounds. It is an error-to-
truth recursion; it does not assert a pairwise Lipschitz bound for the whole
implemented algorithm or global uniqueness.
"""
from fractions import Fraction as F


def joint_error_certificate(shape, *, rotor_envelope, measurement_error, rotor_weight,
                            initial_error, true_shape_center_radius,
                            iterations, target_radius=F(19,20),
                            shape_update_arithmetic=0, tail_subtraction_error=0,
                            rotor_step_arithmetic=0, rotor_coefficient_arithmetic=0,
                            rotor_angle_arithmetic=0, rotor_refinement_iterations=80):
    """Certify simultaneous shape update and rotor fit after tail subtraction.

    Let a=||beta-beta_true||_r and
    b=max|midpoint phase error|+40 max|frequency error|. The joint norm is
    max(a,b/rotor_weight). At each step shape correction uses the old rotors,
    and rotor refinement fits y-R4(old shape,old rotors). Every cached rotor
    start is required to stay inside its separately proved 1e-7 Hz basin.

    Rotor arithmetic inputs are normalized as in refinement_transfer:
    step error in frequency l2, coefficient error normalized by epsilon,
    and midpoint phase extraction error in radians. All are hard bounds.
    """
    values=[measurement_error,rotor_weight,initial_error,true_shape_center_radius,
            target_radius,shape_update_arithmetic,tail_subtraction_error,
            rotor_step_arithmetic,rotor_coefficient_arithmetic,rotor_angle_arithmetic]
    values=list(map(F,values))
    if any(v<0 for v in values) or values[1]==0:
        raise ValueError('Expected nonnegative bounds and a positive rotor weight')
    (eta,w,u0,h,R,ashape,atail,astep,acoeff,aangle)=values
    if (not isinstance(iterations,int) or iterations<0 or
            not isinstance(rotor_refinement_iterations,int) or rotor_refinement_iterations<0):
        raise ValueError('Expected nonnegative integer iteration counts')
    if not shape['contraction_certified']:
        return dict(certified=False,status='NO_SHAPE_CONTRACTION')
    ep=F(shape['epsilon']);r=list(map(F,shape['radii']));tail=shape['tail']
    G=max(F(g)/ri for g,ri in zip(shape['preconditioned_noise_gain_upper'],r))
    L=max(sum(map(F,row)) for row in tail['rotor_state_derivative_abs_bound'])
    S=sum(F(tail['remainder_shape_derivative_abs_bound'][axis][j])*r[j]
          for axis in range(2) for j in range(12))
    U=sum(F(value) for row in tail['remainder_rotor_derivative_abs_bound'] for value in row)
    # The two axes' errors sum to an upper bound on complex normalized RMS.
    # |R4(true)-R4(old)| <= S*a+U*b, including the entire mean-value path.
    K=F(2112)
    matrix=((F(shape['complete_shape_map_contraction_upper']),G*L*w),
            (K*S/(ep*w),K*U/ep))
    q=max(sum(row) for row in matrix)
    transient=F(1,10**7)*F(1,5)**rotor_refinement_iterations
    rotor_execution=(1700*astep+1400*transient+F(501,1000)*acoeff+aangle)
    forcing=(G*eta+ashape,(K*(2*eta+2*atail)/ep+rotor_execution)/w)
    z=max(forcing)
    # The refinement basin uses l2 frequency error; sqrt(3)<2 converts the
    # componentwise part of b. Each native speed bound below remains b/40.
    containment=(h+R<=1 and 2*w*R/40<=F(1,10**7) and u0<=R)
    normalized_refit_error=(2*eta+2*atail+(S+U*w)*R)/ep
    containment=containment and normalized_refit_error<=F(1,10**9)
    containment=containment and normalized_refit_error+astep<=F(4,5)*F(1,10**7)
    # Tail subtraction changes the input record but leaves its true quartic
    # base unchanged. Check its energy margin for EVERY subsequent refit.
    quartic_energy=F(rotor_envelope['normalized_nonconstant_fourier_coefficient_l2_upper'])
    centered_refit_energy=(1+522*F(1,100000))*quartic_energy+normalized_refit_error
    containment=containment and centered_refit_energy<=20
    containment=containment and min(map(F,rotor_envelope['main_amplitude_absolute_lower']))>=4
    containment=containment and F(rotor_envelope['normalized_other_fourier_coefficient_l2_upper'])<=F(1,1000)
    invariant=containment and q<1 and q*R+z<=R
    if q<1:
        error=q**iterations*u0+z*(1-q**iterations)/(1-q)
        floor=z/(1-q)
    else:
        error=q**iterations*u0+z*sum((q**j for j in range(iterations)),F(0))
        floor=None
    # Preserve the distinct forcing channels. Replacing both by their maximum
    # is valid for invariance, but loses the weak rotor-to-shape coupling.
    component_error=(u0,u0)
    for _ in range(iterations):
        component_error=tuple(sum(matrix[i][j]*component_error[j] for j in range(2))+forcing[i]
                              for i in range(2))
    shape_error,rotor_error=component_error
    native=tuple(F(radius)*shape_error for radius in shape['native_shape_radius_bounds'])
    speed=w*rotor_error/40
    phase=60*w*rotor_error  # pi>3 and 2*pi*4.975<40.
    all18=(speed,)*3+native[:3]+(phase,)*3+native[3:8]+native[10:12]+native[8:10]
    physical_shape_L=max(sum(F(row[j])*r[j] for j in range(12))
                         for row in tail['shape_derivative_abs_bound'])
    residual=eta+physical_shape_L*shape_error+L*w*rotor_error
    return dict(status=('CONDITIONAL_COUPLED_ALL18_FINITE_RECOVERY' if invariant else 'BOUND_INSUFFICIENT'),
                certified=bool(invariant),joint_error_matrix=matrix,joint_error_factor=q,
                forcing=forcing,rotor_metric_weight=w,initial_joint_error=u0,
                normalized_refit_record_error_upper=normalized_refit_error,
                normalized_centered_refit_record_upper=centered_refit_energy,
                invariant_joint_radius=R,weighted_error_after_iterations=error,
                component_error_after_iterations=component_error,
                weighted_error_floor=floor,iterations=iterations,
                rotor_refinement_iterations_per_update=rotor_refinement_iterations,
                native_all18_error_bounds=all18,max_native_error=max(all18),
                all_native_errors_strictly_below_0_001=all(v<F(1,1000) for v in all18),
                whole_record_residual_bound=residual,
                within_input_measurement_error_certified=bool(residual<=eta),
                tail_shape_lipschitz_weighted=S,tail_rotor_lipschitz=U,
                rotor_refinement_arithmetic_contribution=rotor_execution,
                quartic_refinement_lemma_required=True,
                initial_entry_and_arithmetic_bounds_are_external_premises=True,
                global_uniqueness_claimed=False,optical_record_evaluations=0)
