"""Initialized larger-wedge inverse inequalities with coordinatewise bounds.

All evaluations are coefficient/interval proof controls. Exact inverse-map
execution is assumed; this does not run or certify an optical-record solver.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.constructive_rotor_release import (
    structured_profile_constants_certificate, structured_profile_transfer,
    declared_window_entry_certificate)
from risley_lattice.constructive_rotor_entry import physical_leading_envelope
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.constructive_rotor_tolerances import _sqrt_upper
from risley_lattice.certify_physical_jet import (interval_cubic_jet,
    _interval_matmul, native_radius_bounds)
from risley_lattice.ivx import msub, ihi, ilo, msqrt


def rounded_upper(value):
    scale=2**160
    return F(-((-value.numerator*scale)//value.denominator),scale)


def native_errors(e,r,wf,wp):
    shape=[x*y for x,y in zip(r,e[:12])]
    freq=wf*e[12];phase=60*(wp*e[13]+40*freq)
    return [freq]*3+shape[:3]+[phase]*3+shape[3:8]+shape[10:12]+shape[8:10]


def main():
    root_results=ROOT/'experiments/results'
    source=root_results/'constructive_tolerances_2026_09_22/coupling_release_covariance_box.json'
    rotor_source=root_results/'constructive_tolerances_2026_09_22/rotor_release.json'
    physical_source=root_results/'quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    bridge_source=root_results/'constructive_tolerances_2026_09_22/bridge.json'
    physical=json.loads(physical_source.read_text())['startup_boxes'][-1]['certificate']
    b=json.loads(source.read_text())
    bridge=json.loads(bridge_source.read_text())
    tail=next(c for c in bridge['cases'] if c['box_label']=='broader' and c['epsilon']==.0625)['tail']
    ep=F(1,16);R=F(1,2);wf=F(1,10**9);wp=F(1,10**7)
    r=tuple(map(F,physical['radii']))
    C=np.asarray(b['left_inverse_binary'])
    _,_,jm,jr,_=interval_cubic_jet(physical['center'],physical['radii'])
    product=_interval_matmul(C,np.zeros_like(C),jm,jr)
    defect=msub(np.eye(12),np.zeros((12,12)),*product)
    defect_abs=ihi(abs(defect[0]),defect[1])
    noise=tuple(map(F,b['readout']['weighted_point_noise_gain_upper']))
    sqrt2_lower=F(float(ilo(*msqrt(2.,0.))))
    cp=tuple(g/sqrt2_lower for g in noise)
    # Preserve each shape coordinate instead of assigning the worst one to all.
    Sj=tuple(_sqrt_upper(sum(F(tail['remainder_shape_derivative_abs_bound'][a][j])**2
                            for a in range(2)))*r[j] for j in range(12))
    S=sum(Sj);U=F(b['complex_tail_rotor_lipschitz'])
    Kf=tuple(map(F,b['shape_frequency_linear_coefficients']))
    Kff=tuple(map(F,b['shape_frequency_quadratic_coefficients']))
    Kp=tuple(map(F,b['phase']['complete_weighted_phase_quadratic_coefficients']))
    Kt=tuple(map(F,b['shape_tail_rotor_coefficients']))
    proof=structured_profile_constants_certificate()
    envelope=physical_leading_envelope(physical['center'],[v/2 for v in physical['radii']],float(ep))
    assert min(map(F,envelope['main_amplitude_absolute_lower']))>=proof['leading_absolute_amplitude_lower']
    assert max(map(F,envelope['main_amplitude_absolute_upper']))<=proof['leading_absolute_amplitude_upper']
    assert F(envelope['normalized_other_fourier_coefficient_l2_upper'])<=proof['remaining_fourier_coefficient_norm_upper']
    inner=16;outer=120;cache=F(1,10000)
    transfer=structured_profile_transfer(normalized_record_error=0,iterations=inner,initial_radius=cache)
    kf=transfer['normalized_record_to_frequency_gain'];kp=20*kf
    transient=transfer['scaled_rotor_error_l2_upper']
    M=[]
    for i in range(12):
        row=[F(defect_abs[i,j])*r[j]/r[i]+cp[i]*Sj[j] for j in range(12)]
        row.extend(((Kf[i]+40*Kt[i])*wf+Kff[i]*wf*wf*R,
                    Kt[i]*wp+Kp[i]*wp*wp*R))
        M.append(tuple(row))
    M.append(tuple(kf*s/(ep*wf) for s in Sj)+(kf*U*40/ep,kf*U*wp/(ep*wf)))
    M.append(tuple(kp*s/(ep*wp) for s in Sj)+(kp*U*40*wf/(ep*wp),kp*U/ep))
    M=tuple(M)
    gain=noise+(2*kf/(ep*wf),2*kp/(ep*wp))
    numerical_transient=(F(0),)*12+(transient/(20*wf),transient/wp)
    q=max(sum(row) for row in M)
    assert q<1
    const=(R,)*14;slope=(F(0),)*14
    for _ in range(outer):
        const=tuple(rounded_upper(sum(row[j]*const[j] for j in range(14))+z)
                    for row,z in zip(M,numerical_transient))
        slope=tuple(rounded_upper(sum(row[j]*slope[j] for j in range(14))+g)
                    for row,g in zip(M,gain))
    nr=tuple(map(F,native_radius_bounds(physical['center'],physical['radii'],epsilon=float(ep))))
    native_const=native_errors(const,nr,wf,wp);native_slope=native_errors(slope,nr,wf,wp)
    accuracy_cap=min((F(1,1000)-c)/g for c,g in zip(native_const,native_slope) if g>0)
    invariance_cap=min((R-sum(row)*R-z)/g for row,z,g in zip(M,numerical_transient,gain))
    entry_delta_cap=F(61,10**8)
    input_entry_cap=(entry_delta_cap-F(envelope['refinement_normalized_trace_error_upper']))*ep/2
    assert min(accuracy_cap,invariance_cap,input_entry_cap)>0
    # This is a derived sufficient precision; the practical benchmark remains1e-5.
    eta=F(9,10)*min(accuracy_cap,invariance_cap,input_entry_cap)
    assert all(sum(row)*R+z+g*eta<R for row,z,g in zip(M,numerical_transient,gain))
    delta=(2*eta+(S+U*(wp+40*wf))*R)/ep
    assert delta<proof['normalized_record_error_gate']
    structured_profile_transfer(normalized_record_error=delta,iterations=inner,initial_radius=cache)
    assert 2*(wp+20*wf)*R<cache
    assert F(1,200000)+wf*R<F(6,1000000)
    assert 60*(wp*R+40*wf*R+40*F(1,200000))<F(1,20)
    # INITIALIZATION: declared shape center; observed signed DFT phases;
    # one structured quartic refit; then one tail-corrected structured refit.
    entry_delta=F(envelope['refinement_normalized_trace_error_upper'])+2*eta/ep
    assert entry_delta<=entry_delta_cap
    entry=declared_window_entry_certificate(speed_radius_hz=F(1,200000),
                                           normalized_record_error=entry_delta)
    first=structured_profile_transfer(normalized_record_error=entry_delta,iterations=inner,
                                      initial_radius=F(1,1000))
    initial_q=first['scaled_rotor_error_l2_upper']
    assert initial_q<cache
    # First refit q controls p+40f by sqrt5*q<2.24q. The full tail
    # envelope covers this startup comparison even before the joint ball.
    debias_delta=(2*eta+S*R+U*F(56,25)*initial_q)/ep
    debiased=structured_profile_transfer(normalized_record_error=debias_delta,
                                         iterations=inner,initial_radius=cache)
    assert debiased['frequency_error_l2_hz_upper']<=wf*R
    assert debiased['midpoint_phase_error_l2_rad_upper']<=wp*R
    errors=tuple(c+eta*g for c,g in zip(const,slope))
    native=native_errors(errors,nr,wf,wp)
    assert len(native)==18 and max(native)<F(1,1000)
    optical_shape=max(sum(F(row[j])*r[j]*errors[j] for j in range(12))
                      for row in tail['shape_derivative_abs_bound'])
    optical_rotor=max(sum(map(F,row)) for row in tail['rotor_state_derivative_abs_bound'])
    residual=eta+optical_shape+optical_rotor*(wp*errors[13]+40*wf*errors[12])
    paths=[source,rotor_source,physical_source,bridge_source,Path(__file__),
           ROOT/'risley_lattice/constructive_rotor_release.py',ROOT/'risley_lattice/constructive_coupling_release_box.py',
           ROOT/'risley_lattice/certify_physical_jet.py']
    report=dict(scope='Initialized finite mathematical correction with all18 varying; numerical execution remains uncertified',
                epsilon=ep,shape_center=physical['center'],shape_outer_radii=r,
                true_shape_prior_fraction=R,true_speed_prior_radius=F(1,200000),native_phase_prior_degrees=17,
                coefficient_left_inverse_binary=C.tolist(),matrix=M,noise_gain=gain,
                numerical_inner_iteration_transient=numerical_transient,weighted_contraction_upper=q,
                derived_native_accuracy_noise_cap=accuracy_cap,derived_invariance_noise_cap=invariance_cap,
                derived_DFT_entry_noise_cap=input_entry_cap,certified_input_error=eta,
                desired_practical_benchmark_noise=F(1,100000),practical_benchmark_met=False,
                DFT_entry=entry,first_structured_refit=first,tail_corrected_startup_refit=debiased,
                startup_tail_corrected_normalized_error=debias_delta,
                profile_constants=proof,physical_envelope=envelope,
                outer_iterations=outer,inner_iterations_per_refit=inner,
                rotor_weights=dict(frequency=wf,phase=wp),uniform_cached_record_perturbation=delta,
                final_weighted_error=errors,native_all18_error_bounds=native,max_native_error=max(native),
                full_record_residual_bound=residual,
                initial_entry_and_finite_joint_correction_proved=True,
                inverse_execution_arithmetic_certified=False,native_output_rounding_certified=False,
                original_full_prior_covered=False,practical_full18_release_achieved=False,
                optical_record_evaluations=0,numerical_optical_algorithm_benchmarked=False,
                report_arithmetic='exact rational operations and upward rounding to2^-160; no inverse-arithmetic implication',
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out=root_results/'constructive_release_2026_09_22/joint14.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(out),q=float(q),noise=float(eta),accuracy_cap=float(accuracy_cap),
                         max_native_error=float(max(native)),record_residual=float(residual),
                         initial_DFT_error=float(entry['scaled_rotor_seed_l2_error_upper']),
                         initial_debiased_q=float(debiased['scaled_rotor_error_l2_upper']),
                         initialized_math_chain=True,practical_release=False),indent=2))


if __name__=='__main__':main()
