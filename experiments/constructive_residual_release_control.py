"""Exact-box residual guarantees; no optical observations or LP runs."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import hashlib
import json
import sys
from fractions import Fraction as F
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.constructive_residual_release import (
    physical_second_order_box,physical_affine_remainder,
    constrained_affine_compatibility,a_posteriori_compatibility,dft_phase_box_entry,native_prior_containment)
from risley_lattice.constructive_rotor_entry import physical_leading_envelope
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.ivx import ilo,ihi
from risley_lattice.constructive_rotor_tolerances import pi_bounds,MID_TIME


def decode(value):
    return F(value['exact'])


def flat_interface_controls(center):
    """Independent exact zero-wedge formulas for beam/geometry derivatives."""
    flat=np.asarray(center,float).copy();flat[:3]=0.;flat[8:]=0.
    certificate=physical_second_order_box(flat,np.zeros(12),F(1,16))
    checks=0
    for axis in range(2):
        sigma=10+axis
        expected_gradient=F(6)+2*F(float(flat[7]))+F(float(flat[6]))+sum((3/F(float(n)) for n in flat[3:6]),F(0))
        gm=certificate['gradient_midpoint'][axis];gr=certificate['gradient_radius'][axis]
        hm=certificate['hessian_midpoint'][axis];hr=certificate['hessian_radius'][axis]
        def contains(mid,rad,value):
            nonlocal checks
            assert F(float(ilo(mid,rad)))<=value<=F(float(ihi(mid,rad)))
            checks+=1
        contains(gm[sigma],gr[sigma],expected_gradient)
        contains(gm[8+axis],gr[8+axis],F(1))
        contains(gm[9-axis],gr[9-axis],F(0))
        contains(hm[sigma][6],hr[sigma][6],F(1))
        contains(hm[sigma][7],hr[sigma][7],F(2))
        contains(hm[sigma][sigma],hr[sigma][sigma],F(0))
        for j,n in enumerate(flat[3:6]):
            contains(hm[sigma][3+j],hr[sigma][3+j],-3/F(float(n))**2)
    return checks


def main():
    physical_source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    joint_source=ROOT/'experiments/results/constructive_release_2026_09_22/joint14.json'
    physical=json.loads(physical_source.read_text())['startup_boxes'][-1]['certificate']
    joint=json.loads(joint_source.read_text())
    center=physical['center'];r=tuple(map(F,physical['radii']));ep=F(1,16)
    hessian=physical_second_order_box(center,physical['radii'],ep)
    checks=flat_interface_controls(center)
    assert checks==18 and min(hessian['physical_margins'].values())>F(9,10)
    # Post-correction: joint14 supplies the complete TRUE-error enclosure;
    # all calculations here use its bounds, not its unknown returned state.
    errors=tuple(map(decode,joint['final_weighted_error']))
    steps=tuple(ri*e for ri,e in zip(r,errors[:12]))
    phase=decode(joint['rotor_weights']['phase'])*errors[13]
    frequency=decode(joint['rotor_weights']['frequency'])*errors[12]
    post_remainder=physical_affine_remainder(hessian,shape_step_radii=steps,
        midpoint_phase_step_radii=phase,frequency_step_radii=frequency,
        reference_shape_offset_radii=tuple(ri/2+d for ri,d in zip(r,steps)))
    post=constrained_affine_compatibility(input_error=decode(joint['certified_input_error']),
        remainder_bound=post_remainder['maximum_remainder_upper'])
    post_prior=native_prior_containment(center,tuple(ri/2+2*d for ri,d in zip(r,steps)),ep,
        candidate_speed_radius=F(1,200000)+2*frequency,
        native_phase_absolute_degrees=17+120*(phase+2*pi_bounds()[1]*MID_TIME*frequency))
    post_native_errors=tuple(2*decode(value) for value in joint['native_all18_error_bounds'])
    assert post['certified_output_residual']<F(12,10**10)
    # Direct attainable-noise route: no tiny-noise parameter inverse is used.
    # The prior center initializes hardware; the observed DFT initializes
    # phases. A single constrained affine fit then seeks scan compatibility.
    eta=F(1,100000)
    envelope=physical_leading_envelope(center,[float(ri/2) for ri in r],float(ep))
    entry=dft_phase_box_entry(envelope,input_error=eta,phase_arithmetic_error=F(1,10**8),
                              normalized_dft_coefficient_error=F(1,10**8))
    direct_remainder=physical_affine_remainder(hessian,shape_step_radii=tuple(ri/2 for ri in r),
        midpoint_phase_step_radii=entry['observed_DFT_phase_component_error_upper'],
        frequency_step_radii=entry['declared_frequency_radius'])
    direct=constrained_affine_compatibility(input_error=eta,
        remainder_bound=direct_remainder['maximum_remainder_upper'],
        uniform_affine_evaluation_error=F(1,10**8),
        linear_program_objective_gap=F(1,10**8),output_forward_rounding_error=F(1,10**8))
    direct_prior=native_prior_containment(center,tuple(ri/2 for ri in r),ep,
        candidate_speed_radius=entry['declared_frequency_radius'],
        native_phase_absolute_degrees=17+120*(max(entry['observed_DFT_phase_component_error_upper'])
            +2*pi_bounds()[1]*MID_TIME*entry['declared_frequency_radius']))
    assert direct['certified_output_residual']<F(17,10**6)
    # Independent algebraic slack checks cover both successful and
    # inconclusive same-noise compatibility certificates.
    strict=a_posteriori_compatibility(affine_residual_bound=F(8,10**6),
        actual_step_remainder=F(1,10**6),target_error=eta)
    inconclusive=a_posteriori_compatibility(affine_residual_bound=eta,
        actual_step_remainder=F(1,10**6),target_error=eta)
    assert strict['target_compatibility_certified'] and not inconclusive['target_compatibility_certified']
    paths=[physical_source,joint_source,Path(__file__),ROOT/'risley_lattice/constructive_residual_release.py',
           ROOT/'risley_lattice/ivx2.py',ROOT/'risley_lattice/constructive_rotor_entry.py']
    report=dict(scope='One constrained affine correction gives a physical scan-compatibility bound; not hardware accuracy',
        physical_hessian=hessian,independent_flat_interface_checks=checks,
        prior_shape_center=center,prior_shape_radii=tuple(ri/2 for ri in r),
        wedge_scale=ep,true_speed_prior_radius=F(1,200000),native_phase_prior_degrees=17,
        post_joint14_remainder=post_remainder,post_joint14_compatibility=post,
        post_candidate_native_prior=post_prior,post_native_parameter_error_bounds=post_native_errors,
        post_preserves_original_joint14_0_001_accuracy=False,
        direct_noise_entry=entry,direct_prior_remainder=direct_remainder,direct_noise_compatibility=direct,
        direct_candidate_native_prior=direct_prior,
        a_posteriori_success_control=strict,a_posteriori_insufficient_control=inconclusive,
        direct_method_requires_tiny_noise_parameter_inverse=False,
        declared_direct_output_tolerance=F(17,10**6),
        direct_output_budget_is_larger_than_input_noise=True,
        affine_DFT_LP_and_output_execution_allowances_are_premises=True,
        broad_original_hardware_prior_covered=False,native_parameter_accuracy_claimed=False,
        numerical_optical_solver_executed=False,numerical_linear_program_executed=False,
        optical_record_evaluations=0,
        hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    target=ROOT/'experiments/results/constructive_release_2026_09_22/residual.json'
    target.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(target),post_remainder=float(post_remainder['maximum_remainder_upper']),
        post_output_residual=float(post['certified_output_residual']),
        direct_input_noise=float(eta),direct_remainder=float(direct_remainder['maximum_remainder_upper']),
        direct_output_residual=float(direct['certified_output_residual']),
        phase_error=max(map(float,entry['observed_DFT_phase_component_error_upper'])),
        physical_prior_distance_radius=float(r[6]/2),optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
