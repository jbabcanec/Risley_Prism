"""Exact-rational composition of conditional constructive error budgets.

No observations or forward records are evaluated. Input certificate floats
mean their exact binary values; decimal allowances should be supplied as
strings or Fraction. Rotor-error inputs are hypotheses, not estimated here.
"""
from __future__ import annotations

from fractions import Fraction as F
from math import inf, nextafter


def _nonnegative(value, name):
    value = F(value)
    if value < 0:
        raise ValueError(name+' must be nonnegative')
    return value


def _triple(values, name):
    if len(values) != 3:
        raise ValueError(name+' needs three bounds')
    return tuple(_nonnegative(v, name) for v in values)


def outward(value, upper=True):
    value=F(value)
    result=float(value)
    if (upper and F(result)<value) or (not upper and F(result)>value):
        result=nextafter(result, inf if upper else -inf)
    return result


def serializable(value):
    if isinstance(value,F):
        return dict(exact=str(value),lower=outward(value,False),upper=outward(value))
    if isinstance(value,dict):
        return {key:serializable(item) for key,item in value.items()}
    if isinstance(value,(tuple,list)):
        return [serializable(item) for item in value]
    return value


def rotor_mismatch_bound(certificate, speed_error_hz, midpoint_phase_error_rad):
    """Uniform |F_true(beta)-F_fixed(beta)| at the same shape beta.

    The mean-value path may vary all rotor angles, so the saved full [-1,1]^3
    optical derivative enclosure covers it. Phase errors are differences
    in consistently unwrapped midpoint phases, with the physical labels
    and wedge-sign convention fixed. pi<4 gives 2*pi<8 without libm.
    """
    speed=_triple(speed_error_hz,'speed errors')
    phase=_triple(midpoint_phase_error_rad,'midpoint phase errors')
    tail=certificate['tail']
    if tail['rotor_centers']!=[0.,0.,0.] or tail['rotor_radii']!=[1.,1.,1.]:
        raise ValueError('Rotor transfer requires the full rotor-state enclosure')
    derivative=tail['rotor_state_derivative_abs_bound']
    midtime=F(199,40)
    angle=tuple(phase[i]+8*midtime*speed[i] for i in range(3))
    position=tuple(sum((F(derivative[a][i])*angle[i] for i in range(3)),F(0))
                   for a in range(2))
    # The same centered-to-initial phase bound applies at t=0. Since pi>3,
    # 180/pi<60; these are native phase-angle errors in degrees.
    native_phase=tuple(60*value for value in angle)
    return dict(position_error_by_axis=position,position_error=max(position),
                initial_phase_error_degrees=native_phase,speed_error_hz=speed,
                midpoint_phase_error_rad=phase,phase_path_error_rad=angle,
                rotor_accuracy_assumed_not_proved=True)


def finite_iteration_budget(certificate, *, measurement_error, speed_error_hz,
                            midpoint_phase_error_rad, iterations,
                            update_roundoff_weighted=0, other_record_error=0,
                            initial_truth_radius=F(1,2), native_target=F(1,1000),
                            true_center_radius=None, start_center_radius=None):
    """Prove finite-step all18 accuracy CONDITIONAL on rotor and shape entry.

    Each implemented correction differs from its exact fixed-rotor map by
    at most update_roundoff_weighted in the radius-weighted infinity norm.
    The actual true shape and initial iterate must be in the declared
    target-centered initial-radius box; its containment in the outer box is
    established by the inner-family assumption, not inferred from samples.
    """
    if not isinstance(iterations,int) or isinstance(iterations,bool) or iterations<0:
        raise ValueError('Expected a nonnegative integer iteration count')
    if not certificate['contraction_certified']:
        return dict(certified=False,status='NO_CONTRACTION')
    q=F(certificate['complete_shape_map_contraction_upper'])
    if not 0<=q<1:
        raise ValueError('Invalid contraction certificate')
    if (true_center_radius is None)!=(start_center_radius is None):
        raise ValueError('Supply both true and start center-relative radii')
    if true_center_radius is None:
        initial=_nonnegative(initial_truth_radius,'initial radius')
        if initial>F(1,2):
            raise ValueError('Target-centered entry requires radius at most one half')
        entry_method='target-centered inner box'
        true_radius=start_radius=None
    else:
        true_radius=_nonnegative(true_center_radius,'true center radius')
        start_radius=_nonnegative(start_center_radius,'start center radius')
        if max(true_radius,start_radius)>1:
            raise ValueError('Center-relative entry must lie in the outer box')
        initial=true_radius+start_radius
        entry_method='whole outer box from bounded center drift'
    target=_nonnegative(native_target,'native target')
    observation=_nonnegative(measurement_error,'measurement error')
    extra=_nonnegative(other_record_error,'other record error')
    update=_nonnegative(update_roundoff_weighted,'weighted update rounding')
    rotor=rotor_mismatch_bound(certificate,speed_error_hz,midpoint_phase_error_rad)
    total=observation+extra+rotor['position_error']
    radii=tuple(map(F,certificate['radii']))
    gains=tuple(map(F,certificate['preconditioned_noise_gain_upper']))
    forcing=total*max(g/r for g,r in zip(gains,radii))+update
    if entry_method=='target-centered inner box':
        self_map=forcing<=(1-q)*initial
        self_map_image=q*initial+forcing
    else:
        # |T(c)-c|<=|T(c)-T(beta*)|+|T(beta*)-beta*|+|beta*-c|.
        # This certifies invariance of the complete outer box, so every
        # admissible preseed in it may start the iteration.
        self_map_image=q+(1+q)*true_radius+forcing
        self_map=self_map_image<=1
    power=q**iterations
    error=power*initial+forcing*(1-power)/(1-q)
    native=tuple(F(radius)*error for radius in certificate['native_shape_radius_bounds'])
    all18=(rotor['speed_error_hz']+native[:3]+rotor['initial_phase_error_degrees']+
           native[3:8]+native[10:12]+native[8:10])
    assert len(all18)==18
    accurate=all(bound<target for bound in all18)
    # Full-record residual is bounded separately. This usually exceeds the
    # input noise budget; do not call a projected fixed point eta-compatible.
    shape_derivative=certificate['tail'].get('shape_derivative_abs_bound')
    full_residual=None
    if shape_derivative is not None:
        full_residual=tuple(total+error*sum((F(shape_derivative[a][j])*radii[j]
                                           for j in range(12)),F(0)) for a in range(2))
    return dict(status=('CONDITIONAL_ALL18_FINITE_ACCURACY' if self_map and accurate
                        else 'BOUND_INSUFFICIENT'),
                certified=bool(self_map and accurate),self_map_certified=self_map,
                entry_method=entry_method,self_map_image_radius=self_map_image,
                true_center_radius=true_radius,start_center_radius=start_radius,
                iterations=iterations,contraction_upper=q,
                total_record_discrepancy=total,rotor_transfer=rotor,
                weighted_update_error=update,weighted_forcing=forcing,
                weighted_error_after_iterations=error,
                weighted_error_floor=forcing/(1-q),
                native_shape_error_bounds=native,native_all18_error_bounds=all18,
                max_native_error=max(all18),native_target_exact=target,
                full_record_residual_bound=full_residual,
                within_input_measurement_error_certified=False,
                initial_shape_entry_assumed=True,rotor_accuracy_assumed=True,
                implementation_roundoff_bound_assumed=True,
                blind_end_to_end_recovery_certified=False)
