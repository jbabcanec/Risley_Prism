"""Broad-speed compatibility composition; no optical observations or LPs."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.constructive_blind_compatibility import (
    broad_phase_budget,broad_correction_branch_boxes,select_affine_candidate)
from risley_lattice.constructive_residual_release import (
    physical_second_order_box,physical_affine_remainder,
    constrained_affine_compatibility,native_prior_containment)
from risley_lattice.constructive_blind_rotor import three_line_profile_transfer
from risley_lattice.constructive_rotor_tolerances import MID_TIME
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.affine_validated_arithmetic import (
    uniform_affine_arithmetic,uniform_native_output_error)


def decode(value):return F(value['exact'])


def branch_controls(shape,phase,frequency):
    budget=broad_phase_budget(phase,frequency)
    p=budget['midpoint_phase_step_turns'];f=frequency
    signs=(1,1,-1)
    true_n=(F(7,2),F(-7,2),F(2,5))
    true_native=(F(17,360),-F(17,360),F(0))
    # The first estimate is outside the speed prior; its asymmetric
    # correction interval still contains the true endpoint correction.
    estimated_n=(true_n[0]+f/2,true_n[1]-f/2,true_n[2]+f/2)
    truth_mid=tuple(v+MID_TIME*n for v,n in zip(true_native,true_n))
    phasors=tuple(v+(F(1,2) if sign<0 else 0)+p/4 for v,sign in zip(truth_mid,signs))
    scrambled=(2,0,1)
    branches=broad_correction_branch_boxes([estimated_n[i] for i in scrambled],
        [phasors[i] for i in scrambled],signs,shape,
        phase_error_radians=phase,frequency_error_hz=f)
    correct=next(row for row in branches['branches'] if row['tone_to_prism_assignment']==(1,2,0))
    for i in range(3):
        dp=truth_mid[i]-correct['reference_midpoint_phase_turns'][i]
        df=true_n[i]-correct['reference_frequencies_hz'][i]
        assert correct['step_box'][12+i][0]<=dp<=correct['step_box'][12+i][1]
        assert correct['step_box'][15+i][0]<=df<=correct['step_box'][15+i][1]
    assert correct['step_box'][15][1]<0 and correct['step_box'][16][0]>0
    select=select_affine_candidate([
        dict(box_feasible=True,affine_residual_upper=F(3,100000)),
        dict(box_feasible=True,affine_residual_upper=F(1,100000))])
    assert select['selected_index']==1
    return dict(correct_assignment_retained=True,correct_true_step_retained=True,
        endpoint_speed_intersection_checked=True,phase_gauge_unwrapping_checked=True,
        minimum_affine_residual_selection_checked=True,
        accepted_fixture_branches=len(branches['branches']),optical_record=False)


def main():
    source=ROOT/'experiments/results/constructive_release_2026_09_22/blind_rotor.json'
    blind=json.loads(source.read_text())
    envelope=blind['absorbed_cubic_physical_envelope']
    pencil=blind['tight_blind_pencil']
    first=blind['first_three_line_refit'];second=blind['second_three_line_refit']
    eta=decode(envelope['per_axis_input_error']);ep=decode(envelope['epsilon'])
    assert eta==F(1,100000) and ep==F(1,16)
    delta=decode(envelope['normalized_three_line_pointwise_error_bound'])
    assert 3*decode(pencil['final_frequency_error_hz_upper'])**2<=decode(first['initial_frequency_radius_hz'])**2
    assert decode(first['frequency_error_l2_hz_upper'])<=decode(second['initial_frequency_radius_hz'])
    for saved in (first,second):
        fresh=three_line_profile_transfer(normalized_record_error=delta,
            iterations=saved['iterations'],initial_radius=decode(saved['initial_frequency_radius_hz']))
        for key in ('frequency_error_l2_hz_upper','midpoint_phasor_phase_l2_error_upper'):
            assert fresh[key]==decode(saved[key])
    executed_stages=[three_line_profile_transfer(normalized_record_error=delta,
        iterations=16,initial_radius=radius,each_update_error=F(1,10**12))
        for radius in (F(1,2000),F(1,20000))]
    assert executed_stages[0]['frequency_error_l2_hz_upper']<=F(1,20000)
    shape=tuple(map(F,envelope['radii']));center=envelope['center']
    assert tuple(1 if F(v)-r>0 else -1 if F(v)+r<0 else 0 for v,r in zip(center[:3],shape[:3]))==(1,1,-1)
    frequency=executed_stages[-1]['frequency_error_l2_hz_upper']
    phase=executed_stages[-1]['midpoint_phasor_phase_l2_error_upper']+F(1,10**8)
    budget=broad_phase_budget(phase,frequency)
    # The source envelope used the inner half of the physical shape box.
    hessian=physical_second_order_box(center,[float(2*v) for v in shape],ep)
    remainder=physical_affine_remainder(hessian,shape_step_radii=shape,
        midpoint_phase_step_radii=budget['midpoint_phase_step_radians_upper'],
        frequency_step_radii=frequency)
    arithmetic=uniform_affine_arithmetic(center,tuple(2*v for v in shape),ep,
        shape_step_radii=shape,midpoint_phase_radian_step_radii=(phase,)*3,
        frequency_step_radii=(frequency,)*3,bits=192)
    output_arithmetic=uniform_native_output_error(hessian,bits=192,steps=96)
    assert arithmetic['effective_radian_step_radii']==(budget['midpoint_phase_step_radians_upper'],)*3
    assert arithmetic['maximum_uniform_affine_error']<F(1,10**8)
    assert output_arithmetic['output_record_error_upper']<F(1,10**8)
    compatibility=constrained_affine_compatibility(input_error=eta,
        remainder_bound=remainder['maximum_remainder_upper'],
        uniform_affine_evaluation_error=F(1,10**8),linear_program_objective_gap=F(1,10**8),
        output_forward_rounding_error=F(1,10**8))
    prior=native_prior_containment(center,shape,ep,candidate_speed_radius=0,
        candidate_speed_absolute_upper=F(7,2),
        native_phase_absolute_degrees=budget['candidate_native_phase_degrees_upper'])
    rounded_prior=native_prior_containment(center,
        tuple(r+e for r,e in zip(shape,output_arithmetic['shape_coordinate_rounding_error'])),
        ep,candidate_speed_radius=0,candidate_speed_absolute_upper=F(7,2),
        native_phase_absolute_degrees=budget['candidate_native_phase_degrees_upper'])
    controls=branch_controls(shape,phase,frequency)
    assert compatibility['certified_output_residual']<F(21,10**6)
    paths=[source,Path(__file__),ROOT/'risley_lattice/constructive_blind_compatibility.py',
        ROOT/'risley_lattice/constructive_residual_release.py',ROOT/'risley_lattice/constructive_blind_rotor.py',
        ROOT/'risley_lattice/affine_validated_arithmetic.py',ROOT/'risley_lattice/validated_arithmetic.py',
        ROOT/'risley_lattice/frontend_arithmetic.py']
    report=dict(scope='Broad blind rotor entry plus finite-branch convex physical scan compatibility',
        input_per_axis_error=eta,declared_output_per_axis_tolerance=F(21,10**6),
        shape_prior_center=center,shape_prior_radii=shape,wedge_scale=ep,
        absolute_speed_min=decode(pencil['absolute_speed_min']),
        absolute_speed_max=decode(pencil['absolute_speed_max']),
        pairwise_speed_separation_min=decode(pencil['pairwise_speed_separation_min']),
        pairwise_modulo_one_separation_min=decode(pencil['pairwise_modulo_one_separation_min']),
        native_phase_prior_degrees=17,fixed_wedge_signs=(1,1,-1),
        fixed_speed_centers_used=False,true_rotor_parameters_used=False,
        maximum_physical_order_branches=6,physical_order_identification_required=False,
        arbitrary_native_speed_endpoints_preserved_by_box_intersection=True,
        blind_pencil=pencil,first_frequency_refit=first,second_frequency_refit=second,
        arithmetic_aware_frequency_stages=executed_stages,each_frequency_update_error=F(1,10**12),
        total_frequency_GN_updates=first['iterations']+second['iterations'],
        midpoint_phase_readout_arithmetic_allowance=F(1,10**8),
        phase_box_budget=budget,physical_hessian=hessian,physical_remainder=remainder,
        compatibility=compatibility,candidate_native_prior=prior,branch_controls=controls,
        affine_arithmetic=arithmetic,native_output_arithmetic=output_arithmetic,
        rounded_candidate_native_prior=rounded_prior,
        select_by_smallest_certified_affine_residual=True,
        correct_branch_objective_gap_required=True,wrong_branch_objective_gaps_not_required=True,
        exact_frontend_execution_is_premise=False,affine_and_output_allowances_explicit=True,
        successful_frontend_execution_checks_required=True,
        universal_frontend_acceptance_or_runtime_proved=False,
        affine_and_output_execution_allowances_uniformly_discharged=True,
        final_native_output_rational_no_later_binary_conversion_assumed=True,
        LP_gap_verified_per_input_without_guaranteed_numerical_runtime=True,
        broad_original_hardware_prior_covered=False,native_parameter_accuracy_claimed=False,
        numerical_optical_solver_executed=False,optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    target=ROOT/'experiments/results/constructive_turbo_2026_09_22/blind_compatibility.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(target),input_error=float(eta),
        frequency_error=float(frequency),phase_error=float(phase),
        physical_remainder=float(remainder['maximum_remainder_upper']),
        output_residual=float(compatibility['certified_output_residual']),
        native_phase_bound=float(budget['candidate_native_phase_degrees_upper']),
        maximum_order_branches=6,optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
