"""Larger-wedge joint correction proof; entry/arithmetic remain premises.

No optical record is generated or fitted. This composes the new finite
oblique shape bounds and structured six-rotor refit inequalities, retaining
phase and frequency errors as distinct coordinates.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.constructive_rotor_release import (
    structured_profile_constants_certificate, structured_profile_transfer)
from risley_lattice.constructive_rotor_entry import physical_leading_envelope
from risley_lattice.constructive_error_budget import serializable


def main():
    source=ROOT/'experiments/results/constructive_tolerances_2026_09_22/coupling_release_box.json'
    physical_path=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    physical=json.loads(physical_path.read_text())['startup_boxes'][-1]['certificate']
    b=json.loads(source.read_text())
    eps=F(1,16);eta=F(1,10**13);R=F(1,2)
    wf=F(1,10**9);wp=F(1,10**7)
    n_outer=400;n_inner=16
    G=F(b['readout']['maximum_weighted_point_noise_gain_upper'])
    q=F(b['fixed_estimated_rotor_shape_contraction_upper'])
    Kf=max(map(F,b['shape_frequency_linear_coefficients']))
    Kff=max(map(F,b['shape_frequency_quadratic_coefficients']))
    Kp=F(b['phase']['maximum_weighted_phase_quadratic_coefficient'])
    Kt=max(map(F,b['shape_tail_rotor_coefficients']))
    S=F(b['complex_tail_shape_weighted_lipschitz'])
    U=F(b['complex_tail_rotor_lipschitz'])
    proof=structured_profile_constants_certificate()
    envelope=physical_leading_envelope(physical['center'],[r/2 for r in physical['radii']],float(eps))
    assert min(map(F,envelope['main_amplitude_absolute_lower']))>=proof['leading_absolute_amplitude_lower']
    assert max(map(F,envelope['main_amplitude_absolute_upper']))<=proof['leading_absolute_amplitude_upper']
    assert F(envelope['normalized_other_fourier_coefficient_l2_upper'])<=proof['remaining_fourier_coefficient_norm_upper']
    cache=F(1,10000)
    transfer=structured_profile_transfer(normalized_record_error=0,iterations=n_inner,initial_radius=cache)
    kf=transfer['normalized_record_to_frequency_gain'];kp=20*kf
    transient=transfer['scaled_rotor_error_l2_upper']
    # Noise is per-axis. The two-axis RMS error is <=sqrt2*eta<=2*eta.
    # The coupling source already takes Euclidean norms across the two tail axes.
    delta=(2*eta+(S+U*(wp+40*wf))*R)/eps
    assert delta<=proof['normalized_record_error_gate']
    structured_profile_transfer(normalized_record_error=delta,iterations=n_inner,initial_radius=cache)
    # sqrt3<2 converts componentwise phase and frequency errors into the
    # six-coordinate q=(psi,20*N) Euclidean cached-entry radius.
    assert 2*(wp+20*wf)*R<cache
    assert F(1,200000)+wf*R<F(6,1000000)
    # Native phase versus fixed-witness gauge: 2*pi*t_mid<40, rad->deg<60.
    assert 60*(wp*R+40*wf*R+40*F(1,200000))<F(1,20)
    M=((q,(Kf+40*Kt)*wf+Kff*wf*wf*R,Kt*wp+Kp*wp*wp*R),
       (kf*S/(eps*wf),kf*U*40/eps,kf*U*wp/(eps*wf)),
       (kp*S/(eps*wp),kp*U*40*wf/(eps*wp),kp*U/eps))
    forcing=(G*eta,2*kf*eta/(eps*wf)+transient/(20*wf),
             2*kp*eta/(eps*wp)+transient/wp)
    contraction=max(sum(row) for row in M)
    assert contraction<1
    assert all(sum(row)*R+z<R for row,z in zip(M,forcing))
    errors=(R,R,R)
    # Keep exact recurrence without giant rational denominators by rounding
    # UP to a fixed binary grid after each step. This rounding belongs to
    # certificate arithmetic; it is NOT an inverse-execution allowance.
    denominator=2**160
    def upper_grid(x):
        return F(-((-x.numerator*denominator)//x.denominator),denominator)
    for _ in range(n_outer):
        errors=tuple(upper_grid(sum(row[j]*errors[j] for j in range(3))+z)
                     for row,z in zip(M,forcing))
    native_radius=list(map(F,physical['noise_allowance']['native_radius_bounds']))
    # Saved native radii used epsilon1 in the coefficient certificate;
    # recompute their valid angular conversion at this larger-wedge scale.
    from risley_lattice.certify_physical_jet import native_radius_bounds
    native_radius=list(map(F,native_radius_bounds(physical['center'],physical['radii'],epsilon=float(eps))))
    shape=[r*errors[0] for r in native_radius]
    freq=wf*errors[1];phase=60*(wp*errors[2]+40*freq)
    all18=[freq]*3+shape[:3]+[phase]*3+shape[3:8]+shape[10:12]+shape[8:10]
    assert len(all18)==18 and max(all18)<F(1,1000)
    paths=[source,physical_path,Path(__file__),ROOT/'risley_lattice/constructive_rotor_release.py',
           ROOT/'risley_lattice/constructive_coupling_release_box.py']
    report=dict(scope='Finite conditional joint18 correction at epsilon1/16; not a complete initialized numerical solver',
                epsilon=eps,per_axis_measurement_error=eta,shape_true_prior_fraction=R,
                initial_shape_error_radius=R,initial_frequency_error_componentwise=wf*R,
                initial_midpoint_phase_error_componentwise=wp*R,
                required_true_speed_radius_hz=F(1,200000),required_native_phase_sector_degrees=17,
                rotor_weights=dict(frequency=wf,phase=wp),matrix=M,forcing=forcing,
                weighted_contraction_upper=contraction,uniform_refit_normalized_error=delta,
                profile_constants=proof,physical_leading_envelope=envelope,
                outer_iterations=n_outer,rotor_refit_iterations=n_inner,
                final_weighted_errors=errors,native_all18_error_bounds=all18,
                max_native_error=max(all18),conditional_joint_correction_certified=True,
                rotor_entry_proved_here=False,inverse_execution_arithmetic_certified=False,
                full_record_output_residual_certified=False,full_prior_recovery_certified=False,
                practical_full18_release_achieved=False,optical_record_evaluations=0,
                certificate_recurrence_rounding='exact rational upper rounding to2^-160 after each step',
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/constructive_release_2026_09_22/joint.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(out),q=float(contraction),noise=float(eta),
                         max_native_error=float(max(all18)),refit_delta=float(delta),
                         final_errors=list(map(float,errors)),full_release=False),indent=2))


if __name__=='__main__':main()
