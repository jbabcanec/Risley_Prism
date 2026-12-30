"""Finite branch construction for broad-speed affine scan compatibility.

This module performs exact rational chart/box operations, not optical
evaluations. The correct assignment of the three recovered tones to the
three physical prisms is included among six branches. A caller must supply
certified errors for its frequency and midpoint-phasor estimates.
"""
from fractions import Fraction as F
from itertools import permutations

from .constructive_rotor_tolerances import MID_TIME, pi_bounds


def broad_phase_budget(phase_error_radians, frequency_error_hz):
    """Outward rational turns box and native-phase bounds for all branches."""
    p,f=F(phase_error_radians),F(frequency_error_hz)
    if min(p,f)<0:raise ValueError('Expected nonnegative rotor error bounds')
    pl,ph=pi_bounds()
    turns=p/(2*pl)
    native_reference=F(17,360)+turns+MID_TIME*f
    native_candidate=native_reference+turns+MID_TIME*f
    if native_candidate>F(18,360):
        raise ValueError('The branch correction could leave the native phase prior')
    return dict(midpoint_phase_step_turns=turns,
                midpoint_phase_step_radians_upper=2*ph*turns,
                frequency_step_hz=f,
                reference_native_phase_turns_upper=native_reference,
                candidate_native_phase_turns_upper=native_candidate,
                candidate_native_phase_degrees_upper=360*native_candidate)


def broad_correction_branch_boxes(frequencies_hz, raw_midpoint_phasor_turns,
                                  wedge_signs, shape_step_radii, *,
                                  phase_error_radians, frequency_error_hz):
    """Build every admissible physical assignment with exact rational boxes.

    Raw phasor phases include a half turn when the physical wedge is
    negative. The caller's phase-error bound includes any representation
    error. Step order is shape12, midpoint phase3 in turns, frequency3 Hz.
    The midpoint phase is unwrapped so that its native phase lies near the
    declared [-17,17] degree chart. Branches outside that chart enlarged by
    the certified errors are discarded. The correct assignment survives.

    Frequency intervals are intersected with the original [-3.5,3.5]
    native prior. This preserves the true correction even at an endpoint.
    All accepted candidates, including wrong assignments, remain physical.
    """
    speeds=tuple(map(F,frequencies_hz));raw=tuple(map(F,raw_midpoint_phasor_turns))
    signs=tuple(wedge_signs);shape=tuple(map(F,shape_step_radii))
    if len(speeds)!=3 or len(raw)!=3 or len(signs)!=3 or len(shape)!=12:
        raise ValueError('Expected three rotors and twelve shape radii')
    if any(sign not in (-1,1) for sign in signs) or min(shape)<0:
        raise ValueError('Invalid wedge signs or shape radii')
    budget=broad_phase_budget(phase_error_radians,frequency_error_hz)
    p=budget['midpoint_phase_step_turns'];f=budget['frequency_step_hz']
    branches=[]
    for order in permutations(range(3)):
        n=tuple(speeds[i] for i in order)
        midpoint=[];native=[]
        for j,i in enumerate(order):
            phase=raw[i]-(F(1,2) if signs[j]<0 else F(0))
            origin=phase-MID_TIME*n[j]
            shifted=origin+F(1,2)
            winding=shifted.numerator//shifted.denominator
            midpoint.append(phase-winding);native.append(origin-winding)
        if any(abs(v)>budget['reference_native_phase_turns_upper'] for v in native):
            continue
        freq_bounds=tuple((max(-f,-F(7,2)-v),min(f,F(7,2)-v)) for v in n)
        if any(lo>hi for lo,hi in freq_bounds):continue
        bounds=tuple((-v,v) for v in shape)+((-p,p),)*3+freq_bounds
        assert all(-F(7,2)<=v+lo<=v+hi<=F(7,2) for v,(lo,hi) in zip(n,freq_bounds))
        assert all(abs(v)+p+MID_TIME*f<=F(18,360) for v in native)
        branches.append(dict(tone_to_prism_assignment=order,
            reference_frequencies_hz=n,reference_midpoint_phase_turns=tuple(midpoint),
            reference_native_phase_turns=tuple(native),step_box=bounds,
            midpoint_phase_step_turns=p,frequency_step_hz=f,
            original_native_speed_prior_preserved=True,
            original_native_phase_prior_preserved=True))
    return dict(branches=branches,maximum_physical_order_branches=6,
                native_phase_budget=budget,
                correct_branch_survives_if_input_error_certificate_holds=True,
                optical_record_evaluations=0)


def select_affine_candidate(branch_certificates):
    """Choose the smallest certified affine residual among feasible branches.

    Every entry must describe a returned box-feasible candidate, with an
    exact bound for its affine residual. Only the correct branch needs the
    advertised objective-gap guarantee. The common physical Taylor bound
    transfers its compatibility guarantee to this selected candidate.
    No physical residual evaluation or physical-order identification enters.
    """
    candidates=list(branch_certificates)
    if not candidates or any(not row['box_feasible'] for row in candidates):
        raise ValueError('Expected nonempty box-feasible certified candidates')
    bounds=tuple(F(row['affine_residual_upper']) for row in candidates)
    if min(bounds)<0:raise ValueError('Negative residual bound')
    index=min(range(len(candidates)),key=bounds.__getitem__)
    return dict(selected_index=index,selected_certificate=candidates[index],
                selected_affine_residual_upper=bounds[index],
                physical_order_identification_claimed=False,
                optical_record_evaluations=0)
