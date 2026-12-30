"""Recompute useful-wedge rotor design certificates; no optical records."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'

import json
from fractions import Fraction as F
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np

from risley_lattice.constructive_rotor_release import (
    indices,degree6_zero_phase_certificate,degree6_phase_rankloss_certificate,
    structured_degree4_gram_certificate,structured_degree4_speed_extension,
    structured_profile_constants_certificate,structured_profile_transfer,
    declared_window_entry_certificate,_structured_frequency_gram_polynomials,
)
from risley_lattice.constructive_rotor_entry import physical_leading_envelope
from risley_lattice.constructive_rotor_tolerances import serializable


def design_formula_control():
    """Independent direct design Gram vs exact Laurent Gram at three phases."""
    polys,_,_,_=_structured_frequency_gram_polynomials()
    aa=np.asarray(indices(4));support=np.count_nonzero(aa,axis=1)
    t=np.arange(200)/20;tau=t-t.mean()
    n=np.asarray([3.1,1.2,.1]);scenarios=[]
    for degrees in [(0,0,0),(7,-9,12),(93,-114,167)]:
        phase=np.deg2rad(degrees);angles=2*np.pi*t[:,None]*n+phase
        gram=np.zeros((6,6))
        for axis in range(2):
            e=np.prod(np.cos((angles[:,None,:]-axis*np.pi/2)*aa[None,:,:]),axis=2)
            e*=2**(support/2)/np.sqrt(200)
            ph=(-np.sin(angles) if axis==0 else np.cos(angles))/np.sqrt(200)
            j=np.hstack([ph,(2*np.pi*tau/20)[:,None]*ph])
            j-=e@(e.T@j)
            gram+=j.T@j
        reconstructed=np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                value=0j
                for label,(re,im) in polys[i][j].items():
                    value+=complex(float((re.lo+re.hi)/2),float((im.lo+im.hi)/2))*np.exp(1j*np.dot(label,phase))
                reconstructed[i,j]=value.real
        error=np.max(abs(gram[3:,3:]-reconstructed))
        if not error<2e-12 or not np.linalg.eigvalsh(gram)[0]>.2:
            raise AssertionError('Independent design/Laurent formula control failed')
        scenarios.append(dict(phases_degrees=degrees,max_formula_difference=float(error),
                              numerical_smallest_eigenvalue=float(np.linalg.eigvalsh(gram)[0])))
    return scenarios


def declared_dft_entry_control(certificate):
    """Polynomial fixtures only; the estimator uses declared centers and data."""
    n0=np.asarray([3.1,1.2,.1]);sign=np.asarray([1,1,-1])
    a=np.asarray([4.64,6.74,-5.])
    t=np.arange(200)/20;tau=t-t.mean()
    basis=np.exp(-2j*np.pi*tau[:,None]*n0)
    scenarios=[]
    for delta_n,phi_degrees in [([2.5e-5,-2e-5,1e-5],[17,-17,8]),
                               ([-1.5e-5,2.5e-5,-2.5e-5],[-15,11,-17])]:
        n=n0+delta_n;phi=np.deg2rad(phi_degrees)
        g=2*np.pi*t[:,None]*n+phi
        # Polynomial Fourier energy of the extra terms is below .011.
        x=np.cos(g)@a+.003*np.cos(g[:,0])**3+.002*np.cos(g[:,1])**2
        y=np.sin(g)@a-.002*np.sin(g[:,0])**3+.001*np.sin(g[:,2])**4
        z=x+1j*y+3e-7*np.exp(2j*np.pi*83*t/10)
        observed=np.mean(z[:,None]*basis,axis=0)*sign
        nominal_mid=2*np.pi*n0*t.mean()
        estimated_mid=nominal_mid+np.angle(observed*np.exp(-1j*nominal_mid))
        actual_mid=phi+2*np.pi*n*t.mean()
        errors=estimated_mid-actual_mid
        norm=np.linalg.norm(np.r_[errors,20*(n0-n)])
        if norm>float(certificate['scaled_rotor_seed_l2_error_upper']):
            raise AssertionError('Declared-window synthetic polynomial DFT control failed')
        scenarios.append(dict(speed_offsets_hz=delta_n,original_phases_degrees=phi_degrees,
                              observed_polynomial_seed_error=float(norm)))
    return scenarios


def main():
    fixed=degree6_zero_phase_certificate()
    obstruction=degree6_phase_rankloss_certificate()
    gram=structured_degree4_gram_certificate()
    speed=structured_degree4_speed_extension()
    profile=structured_profile_constants_certificate()
    entry=declared_window_entry_certificate()
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    box=json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    envelope=physical_leading_envelope(box['center'],np.asarray(box['radii'])/2,1/16)
    gates=dict(amplitudes_lower=min(envelope['main_amplitude_absolute_lower'])>=4.6,
               amplitudes_upper=max(envelope['main_amplitude_absolute_upper'])<=7,
               remaining_coefficients=envelope['normalized_other_fourier_coefficient_l2_upper']<=.011,
               normalized_tail=envelope['refinement_normalized_trace_error_upper']<=1e-5)
    if not all(gates.values()):raise AssertionError(gates)
    startup=structured_profile_transfer(normalized_record_error=F(61,10**8),iterations=12)
    cached=structured_profile_transfer(normalized_record_error=F(61,10**8),iterations=12,
                                       initial_radius=F(1,10000))
    negatives={}
    for key,action in [('too_wide_speed',lambda:structured_degree4_speed_extension(F(1,500))),
                       ('too_large_record_error',lambda:structured_profile_transfer(normalized_record_error=F(1,100),iterations=1)),
                       ('too_wide_entry_prior',lambda:declared_window_entry_certificate(speed_radius_hz=F(1,10000)))]:
        try:action()
        except ValueError:negatives[key]=True
        else:raise AssertionError('Expected refusal: '+key)
    result=dict(scope='Exact design algebra, physical coefficient intervals and finite local refit; no blind entry claim',
                degree6_zero_phase=fixed,degree6_internal_rankloss=obstruction,
                degree4_all_phase_gram=gram,degree4_speed_extension=speed,
                full_profile_constants=profile,half_shape_box_envelope=envelope,
                half_shape_box_gates=gates,local_startup_example=startup,
                local_cached_example=cached,independent_design_controls=design_formula_control(),
                declared_window_data_entry=entry,
                polynomial_dft_entry_controls=declared_dft_entry_control(entry),
                negative_controls=negatives,optical_record_evaluations=0,
                blind_initializer_entry_certified_on_declared_narrow_speed_prior=True,
                arithmetic_execution_certified=False)
    path=ROOT/'experiments/results/constructive_tolerances_2026_09_22/rotor_release.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(serializable(result),indent=2)+'\n')
    print('PASS: exact degree6 scope/obstruction; all-phase degree4 Gram; +/- .001Hz; finite local sixrotor refit')
    print('PASS: half-shape epsilon1/16 coefficient envelope; three independent design controls; negative controls')
    print('PASS: data-derived DFT phase entry on declared +/-2.5e-5Hz prior; no unknown true rotor initializer')
    print('Broad-prior blind entry and arithmetic execution are not certified by this control.')
    print(path)


if __name__=='__main__':main()
