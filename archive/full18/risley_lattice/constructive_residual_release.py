"""Finite scan-compatibility bounds from a constrained affine correction.

The exact optical model is enclosed over parameter/rotor boxes, never
evaluated on an observation record. No inverse Jacobian or rank assumption
appears in the compatibility lemma. Hardware accuracy is a separate claim.
"""
from fractions import Fraction as F

import numpy as np

from .ivx import ihi, ilo, MarginError
from .ivx2 import IvDual2, unpack
from .constructive_rotor_tolerances import (
    _QI, _sincos, _sqrt_upper, pi_bounds, WITNESS_BINS, K, DT, MID_TIME,
    TIME_VARIANCE)


def _positive(value,name,margins):
    lower=float(np.min(value.lower()))
    margins[name]=min(margins.get(name,float('inf')),lower)
    if lower<=0:raise MarginError(name,lower)
    return value


def physical_second_order_box(center,radii,epsilon):
    """Enclose the exact physical Hessian in (12 shape,3 rotor states).

    Every rotor state is in[-1,1]. This uniformly covers both physical axes,
    every phase and every time. The scale epsilon is binary-exact; alpha
    coordinates represent wedge sines divided by epsilon. Arithmetic uses
    ivx A-fp only: no trigonometric or BLAS routine enters the enclosure.
    """
    center,radii=np.asarray(center,float),np.asarray(radii,float)
    ep=F(epsilon)
    if (center.shape!=(12,) or radii.shape!=(12,) or not np.isfinite(center).all()
            or not np.isfinite(radii).all() or np.any(radii<0)
            or not 0<ep<=1 or F(float(ep))!=ep):
        raise ValueError('Expected finite twelve-shape box and positive binary-exact epsilon<=1')
    if (np.any(ilo(center[3:6],radii[3:6])<=1)
            or np.any(ilo(center[6:8],radii[6:8])<=0)):
        raise ValueError('Glass indices and propagation lengths leave the physical domain')
    params=[IvDual2.param(c,r,i,15) for i,(c,r) in enumerate(zip(center,radii))]
    rotors=[IvDual2.param(0.,1.,12+i,15) for i in range(3)]
    margins={};outputs=[]
    for axis in range(2):
        air=params[10+axis]
        vertical=_positive(1-air*air,'incoming_vertical_squared',margins).sqrt()
        position=params[8+axis]+6*air/vertical
        for i,(index,length) in enumerate(zip(params[3:6],(params[7],params[7],params[6]))):
            sine=float(ep)*params[i]*rotors[i]
            cosine=_positive(1-sine*sine,'face_cosine_squared',margins).sqrt()
            glass_vertical=_positive(index*index-air*air,'glass_vertical_squared',margins).sqrt()
            glass_tangent=air/glass_vertical
            tangential=air*cosine+glass_vertical*sine
            exit_normal=_positive(1-tangential*tangential,'exit_TIR_margin',margins).sqrt()
            internal_normal=glass_vertical*cosine-air*sine
            _positive(internal_normal,'internal_normal',margins)
            outgoing=air+(index*index-1)*sine/(internal_normal+exit_normal)
            _positive(tangential*sine+exit_normal*cosine,'exit_forward_vertical',margins)
            outgoing_vertical=_positive(1-outgoing*outgoing,'outgoing_vertical_squared',margins).sqrt()
            outgoing_tangent=outgoing/outgoing_vertical
            face_tangent=sine/cosine
            denominator=_positive(1-face_tangent*glass_tangent,'entry_to_exit_denominator',margins)
            position=((position+3*glass_tangent)*(1-face_tangent*outgoing_tangent)/denominator
                      +length*outgoing_tangent)
            air=outgoing
        outputs.append(position)
    gradients=[ihi(abs(out.gm[:,0]),out.gr[:,0]).tolist() for out in outputs]
    hessians=[ihi(abs(unpack(out.hm,15)[:,:,0]),unpack(out.hr,15)[:,:,0]).tolist()
              for out in outputs]
    return dict(center=center.tolist(),radii=radii.tolist(),epsilon=str(ep),
                gradient_absolute_upper=gradients,hessian_absolute_upper=hessians,
                gradient_midpoint=[out.gm[:,0].tolist() for out in outputs],
                gradient_radius=[out.gr[:,0].tolist() for out in outputs],
                hessian_midpoint=[unpack(out.hm,15)[:,:,0].tolist() for out in outputs],
                hessian_radius=[unpack(out.hr,15)[:,:,0].tolist() for out in outputs],
                physical_margins=margins,independent_rotor_box=[[-1,1]]*3,
                shape_and_rotor_coordinate_count=15,arithmetic='ivx A-fp; no libm or BLAS',
                optical_record_evaluations=0)


def _triple(value):
    return (F(value),)*3 if np.isscalar(value) else tuple(map(F,value))


def native_prior_containment(center,shape_offset_radii,epsilon,*,
                             candidate_speed_radius,native_phase_absolute_degrees,
                             candidate_speed_absolute_upper=None):
    """Check the returned ideal candidate against the original native prior.

    The sine-angle estimate60*s/(1-s^2) degrees is an elementary upper
    bound for |asin(s)| in degrees, for |s|<1. No libm inverse sine is used.
    The supplied phase bound must include its explicit midpoint/origin
    gauge conversion. Output rounding must preserve these prior margins.
    """
    c=tuple(map(F,center));r=tuple(map(F,shape_offset_radii));ep=F(epsilon)
    speed_radius=F(candidate_speed_radius);phase=F(native_phase_absolute_degrees)
    if len(c)!=12 or len(r)!=12 or min(r+(speed_radius,phase))<0 or ep<=0:
        raise ValueError('Invalid prior-containment inputs')
    checks={}
    angular=[]
    for i,limit in ((0,18),(1,18),(2,18),(10,25),(11,25)):
        sine=(abs(c[i])+r[i])*(ep if i<3 else 1)
        if sine>=1:raise ValueError('Candidate sine bound leaves its physical branch')
        bound=60*sine/(1-sine*sine)
        checks['angle_'+str(i)]=bound<=limit;angular.append(bound)
    for i in (3,4,5):checks['glass_'+str(i)]=(c[i]-r[i]>=F(13,10) and c[i]+r[i]<=F(9,5))
    for i,lo,hi in ((6,50,200),(7,2,15),(8,-5,5),(9,-5,5)):
        checks['shape_'+str(i)]=(c[i]-r[i]>=lo and c[i]+r[i]<=hi)
    if candidate_speed_absolute_upper is None:
        speed_bounds=tuple(abs(n)+speed_radius for n in (F(31,10),F(6,5),F(1,10)))
    else:
        speed_bounds=_triple(candidate_speed_absolute_upper)
        if min(speed_bounds)<0:raise ValueError('Negative absolute speed bound')
    for i,bound in enumerate(speed_bounds):checks['speed_'+str(i)]=bound<=F(7,2)
    checks['native_phases']=phase<=18
    if not all(checks.values()):raise ValueError('The candidate box leaves an original native prior')
    return dict(all_native_parameters_inside_original_prior=True,coordinate_checks=checks,
                wedge_angle_absolute_degrees=tuple(angular[:3]),
                beam_angle_absolute_degrees=tuple(angular[3:]),
                native_phase_absolute_degrees=phase,candidate_speed_radius=speed_radius,
                candidate_speed_absolute_upper=speed_bounds,
                ideal_candidate_only_output_rounding_must_preserve_margins=True)


def physical_affine_remainder(certificate,*,shape_step_radii,
                              midpoint_phase_step_radii=0,frequency_step_radii=0,
                              reference_shape_offset_radii=None):
    """Bound Taylor error for an18-coordinate physical affine model.

    An affine model is formed at any reference whose shape displacement
    from certificate.center is bounded by reference_shape_offset_radii.
    Step coordinates are beta12, midpoint phase3 (radians), frequency3(Hz).
    The certificate covers the entire physical segment. Exact trig Taylor
    remainder |u(theta+h)-u(theta)-u'(theta)h|<=h^2/2 is included explicitly.
    """
    shape=tuple(map(F,shape_step_radii));phase=_triple(midpoint_phase_step_radii)
    freq=_triple(frequency_step_radii)
    offset=((F(0),)*12 if reference_shape_offset_radii is None
            else tuple(map(F,reference_shape_offset_radii)))
    if len(shape)!=12 or len(phase)!=3 or len(freq)!=3 or len(offset)!=12:
        raise ValueError('Expected twelve shape and three phase/frequency radii')
    if min(shape+phase+freq+offset)<0:raise ValueError('Radii must be nonnegative')
    outer=tuple(map(F,certificate['radii']))
    if any(a+b>r for a,b,r in zip(shape,offset,outer)):
        raise ValueError('Reference plus step leaves the certified shape box')
    pi_upper=pi_bounds()[1]
    angular=tuple(p+2*pi_upper*MID_TIME*f for p,f in zip(phase,freq))
    delta=shape+angular
    bounds=[];coordinate_remainders=[];rotor_remainders=[]
    for axis in range(2):
        H=certificate['hessian_absolute_upper'][axis]
        J=certificate['gradient_absolute_upper'][axis]
        second=sum((F(H[i][j])*delta[i]*delta[j] for i in range(15) for j in range(15)),F(0))/2
        rotor=sum((F(J[12+i])*angular[i]**2 for i in range(3)),F(0))/2
        coordinate_remainders.append(second);rotor_remainders.append(rotor);bounds.append(second+rotor)
    return dict(per_axis_remainder_upper=tuple(bounds),maximum_remainder_upper=max(bounds),
                shape_rotor_coordinate_remainder=tuple(coordinate_remainders),
                trigonometric_chain_remainder=tuple(rotor_remainders),
                shape_step_radii=shape,midpoint_phase_step_radii=phase,frequency_step_radii=freq,
                uniform_rotor_angle_step_radii=angular,reference_shape_offset_radii=offset,
                all_original200_samples_covered=True,requires_exact_or_enclosed_affine_coefficients=True,
                optical_record_evaluations=0)


def constrained_affine_compatibility(*,input_error,remainder_bound,
                                    uniform_affine_evaluation_error=0,
                                    linear_program_objective_gap=0,output_forward_rounding_error=0):
    """Finite compatibility theorem for ONE constrained linear program.

    A true generating parameter lies in reference+step_box and its record
    differs from y by <=eta. Let an affine surrogate approximate the exact
    reference value/Jacobian uniformly on step_box to error<=a. Minimize
    ||y-affine_surrogate(step)||_infinity over that box, to objective gap g.
    The resulting physical system has residual<=eta+2*(R+a)+g+o, where R
    is the rigorous physical Taylor remainder and o covers output rounding.

    The objective/constraints are convex and all rational if the surrogate
    coefficients and record are rational. No rank or parameter inverse is
    assumed. The method seeks one compatible explanation, not true hardware
    accuracy. This helper computes the theorem's bound; it does not run an LP.
    """
    eta,R,a,g,o=map(F,(input_error,remainder_bound,uniform_affine_evaluation_error,
                      linear_program_objective_gap,output_forward_rounding_error))
    if min(eta,R,a,g,o)<0:raise ValueError('Expected nonnegative hard bounds')
    return dict(certified_output_residual=eta+2*(R+a)+g+o,
                input_error=eta,physical_taylor_remainder=R,affine_evaluation_allowance=a,
                objective_gap_allowance=g,output_forward_rounding_allowance=o,
                true_step_feasible_affine_residual_bound=eta+R+a,
                one_constrained_convex_linear_program=True,jacobian_rank_assumption=False,
                native_parameter_accuracy_claimed=False,
                exact_input_noise_compatibility_guaranteed=bool(2*(R+a)+g+o==0),
                numerical_linear_program_executed=False,optical_record_evaluations=0)


def a_posteriori_compatibility(*,affine_residual_bound,actual_step_remainder,
                              uniform_affine_evaluation_error=0,
                              output_forward_rounding_error=0,target_error):
    """Strict target compatibility requires actual affine residual slack.

    This check needs only a box-feasible returned candidate and a validated
    affine residual upper bound; it does not require LP optimality. Failure
    means that this bound was insufficient, not physical impossibility.
    """
    rho,R,a,o,target=map(F,(affine_residual_bound,actual_step_remainder,
                          uniform_affine_evaluation_error,output_forward_rounding_error,target_error))
    if min(rho,R,a,o,target)<0:raise ValueError('Expected nonnegative hard bounds')
    total=rho+R+a+o
    return dict(physical_residual_upper=total,target_error=target,
                target_compatibility_certified=bool(total<=target),
                affine_slack_required=R+a+o,lp_optimality_required=False)


def dft_phase_box_entry(envelope,*,input_error,speed_radius=F(1,200000),
                        phase_arithmetic_error=0,normalized_dft_coefficient_error=0):
    """Finite signed DFT phase enclosure without requiring a GN basin.

    Frequencies start at the declared witness. Observed centered DFT
    coefficients supply the three midpoint phases, using the fixed sign
    chart and native +/-17 degree sector. Only a nonzero signed fundamental
    disk is needed; the former1e-5 normalized GN-noise gate is not imposed.
    The optical quartic tail, coefficient evaluation and phase errors are
    included. The returned radii can feed a constrained affine correction.
    """
    eta,r,pa,ce=map(F,(input_error,speed_radius,phase_arithmetic_error,normalized_dft_coefficient_error))
    if min(eta,r,pa,ce)<0 or 126*r>=1:raise ValueError('Invalid error/radius bounds')
    ep=F(envelope['epsilon']);pi_lo,pi_hi=pi_bounds();pi=_QI.make(pi_lo,pi_hi)
    if F(envelope['per_axis_noise_upper'])!=0:
        raise ValueError('Supply a zero-noise optical envelope; input_error is charged here')
    signs=[]
    for c,width in zip(envelope['center'][:3],envelope['radii'][:3]):
        c,width=F(c),F(width)
        if c-width>0:signs.append(1)
        elif c+width<0:signs.append(-1)
        else:raise ValueError('The declared wedge-sign chart includes zero')
    amin=min(map(F,envelope['main_amplitude_absolute_lower']))
    amax=max(map(F,envelope['main_amplitude_absolute_upper']))
    nuisance=F(envelope['normalized_other_fourier_coefficient_l2_upper'])
    delta=F(envelope['refinement_normalized_trace_error_upper'])+2*eta/ep
    quadratic=2*pi_hi*pi_hi*TIME_VARIANCE*r*r
    aligned=amin*(1-quadratic)-nuisance
    other=126*r/(1-126*r)*nuisance
    phases=[];discs=[]
    for i in range(3):
        cross=F(0)
        for j in range(3):
            if i==j:continue
            separation=abs(WITNESS_BINS[i]-WITNESS_BINS[j])
            sine,_=_sincos(pi*F(separation,K))
            if sine.lo<=0:raise ArithmeticError('DFT frequency separation was not certified')
            cross+=amax*(pi_hi*DT*r/sine.lo+quadratic)
        disc=cross+other+delta+ce
        if aligned<=disc:raise ValueError('The signed fundamental disk reaches the origin')
        # arctan(disc/(aligned-disc)) <= disc/(aligned-disc).
        phases.append(disc/(aligned-disc)+pa);discs.append(disc)
    branch=17*pi_hi/180+2*pi_hi*MID_TIME*r+max(phases)
    if branch>=pi_lo/2:raise ValueError('Declared unwrapped phase chart was not certified')
    return dict(input_error=eta,declared_frequency_radius=r,frequency_seed_is_prior_witness=True,
                fixed_wedge_signs=tuple(signs),
                observed_DFT_phase_component_error_upper=tuple(phases),
                fundamental_disk_radii=tuple(discs),aligned_fundamental_lower=aligned,
                normalized_optical_and_measurement_error=delta,
                native_phase_prior_degrees=17,unwrapping_angle_from_center_upper=branch,
                phase_arithmetic_error=pa,normalized_dft_coefficient_error=ce,
                GN_basin_entry_claimed=False,phase_seed_comes_from_observations=True,
                observation_record_evaluations=0)
