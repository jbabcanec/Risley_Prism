"""Exact blind-pencil bounds and bounded non-optical multitone controls."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from fractions import Fraction as F
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import numpy as np
from risley_lattice.constructive_blind_rotor import (
    blind_pencil_certificate,centered_two_lag_pencil,physical_three_line_envelope,
    physical_cubic_three_line_envelope,three_line_profile_constants,
    three_line_profile_transfer,refine_three_line_frequencies,
)
from risley_lattice.constructive_rotor_tolerances import serializable


def multitone_controls(certificate):
    """Native arrays are explicit exponential fixtures, never optical scans."""
    t=np.arange(200)/20
    cases=[([-2.73,.63,2.92],[.3,-1.7,2.1]),
           ([-3.41,-.73,1.92],[-2.9,.4,1.1]),
           ([.31,.82,1.55],[1.8,-.7,-2.2]),
           ([-3.49,-1.22,2.11],[-.4,2.9,-1.3])]
    results=[]
    for i,(speeds,phases) in enumerate(cases):
        exact=tuple(map(F,speeds))
        assert min(map(abs,exact))>=F(3,10) and max(map(abs,exact))<=F(7,2)
        for j in range(3):
            for k in range(j):
                difference=abs(exact[j]-exact[k])
                residue=difference-difference.numerator//difference.denominator
                assert difference>=F(1,2) and min(residue,1-residue)>=F(1,5)
        angles=2*np.pi*t[:,None]*speeds+phases
        lead=np.exp(1j*angles)@np.asarray([4.62,5.1,6.9])
        remainder=(.004*np.exp(1j*(2*angles[:,0]-angles[:,1]))
                   +.003*np.exp(1j*(angles[:,1]+angles[:,2]))
                   +.002*np.exp(2j*np.pi*8.3*t)
                   +.001*np.exp(7j*np.sin(np.arange(200))))
        # Triangle inequality proves |remainder|<=.010<.011.
        dc=complex(10000*i,7000*i)
        z=dc+(lead+remainder)/16
        fit=centered_two_lag_pencil(z,certificate=certificate)
        error=float(np.max(abs(np.sort(fit['frequencies_hz'])-np.sort(speeds))))
        if error>=float(certificate['final_frequency_error_hz_upper']):
            raise AssertionError('Numerical multitone proposal exceeded the exact-map bound')
        scaled=centered_two_lag_pencil((z-dc)*8,certificate=certificate)
        if np.max(abs(np.sort(scaled['frequencies_hz'])-np.sort(fit['frequencies_hz'])))>1e-7:
            raise AssertionError('Scale/DC invariance sanity control failed')
        results.append(dict(speeds_hz=speeds,phases_radians=phases,
                            proposed_speeds_hz=fit['frequencies_hz'].tolist(),
                            actual_maximum_proposal_error_hz=error,
                            observed_third_fourth_singular_gap=fit['observed_hankel_third_fourth_gap'],
                            optical_record=False,validated_execution=False))
    return results


def main():
    generic=blind_pencil_certificate()
    assert generic['final_frequency_error_hz_upper']<F(31,10000)
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    shape=json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    physical=[]
    for eta in (F(0),F(1,100000)):
        envelope=physical_three_line_envelope(shape['center'],np.asarray(shape['radii'])/2,
                                             F(1,16),per_axis_noise=eta)
        assert min(envelope['leading_amplitude_absolute_lower'])>=F(23,5)
        cert=blind_pencil_certificate(envelope['normalized_three_line_pointwise_error_bound'])
        assert cert['final_frequency_error_hz_upper']<F(7,10000)
        physical.append(dict(envelope=envelope,blind_localization_certificate=cert))
    absorbed=physical_cubic_three_line_envelope(shape['center'],np.asarray(shape['radii'])/2,
                                               F(1,16),per_axis_noise=F(1,100000))
    delta=absorbed['normalized_three_line_pointwise_error_bound']
    assert delta<F(1,1000)
    assert min(absorbed['effective_amplitude_absolute_lower'])>=F(23,5)
    assert max(absorbed['effective_amplitude_absolute_upper'])<=7
    tight_pencil=blind_pencil_certificate(delta,modulo_one_separation=F(1,50))
    # sqrt3<1.733. This upper bound avoids a floating norm conversion.
    initial=F(1733,1000)*tight_pencil['final_frequency_error_hz_upper']
    assert initial<F(1,2000)
    profile=three_line_profile_constants()
    first=three_line_profile_transfer(normalized_record_error=delta,iterations=16)
    assert first['frequency_error_l2_hz_upper']<F(1,20000)
    refined=three_line_profile_transfer(normalized_record_error=delta,iterations=16,
                                         initial_radius=F(1,20000))
    assert refined['phase_and_twenty_frequency_l2_error_upper']<F(1,1000)
    # One additional explicit fixture exercises the weaker modulo-gap class
    # and both exact-VarPro stages. It is not a physical observation.
    n=np.asarray([.31,1.331,2.65]);ph=np.asarray([.4,-1.2,2.7])
    t=np.arange(200)/20;psi=ph+2*np.pi*n*t.mean()
    a=np.asarray([4.64,5.2,6.8])
    model=np.exp(1j*(2*np.pi*t[:,None]*n+ph))@a
    z=(model+.0005*np.exp(2j*np.pi*7.31*t))/16+7-4j
    fixture_cert=blind_pencil_certificate(F(1,1000),modulo_one_separation=F(1,50))
    proposal=centered_two_lag_pencil(z,certificate=fixture_cert)
    stage1=refine_three_line_frequencies(z,proposal['frequencies_hz'],iterations=16)
    stage2=refine_three_line_frequencies(z,stage1['frequencies_hz'],iterations=16)
    frequency_error=float(np.linalg.norm(stage2['frequencies_hz']-n))
    phase_error=float(np.linalg.norm(np.angle(stage2['midpoint_complex_amplitudes']*np.exp(-1j*psi))))
    joint_error=float(np.hypot(phase_error,20*frequency_error))
    fixture_bound=three_line_profile_transfer(normalized_record_error=F(1,1000),iterations=16,
                                              initial_radius=F(1,20000))
    assert joint_error<float(fixture_bound['phase_and_twenty_frequency_l2_error_upper'])
    refinement_fixture=dict(speeds_hz=n.tolist(),minimum_modulo_gap_hz=.021,
                            final_frequency_l2_error_hz=frequency_error,
                            final_midpoint_phase_l2_error_rad=phase_error,
                            final_scaled_joint_error=joint_error,
                            optical_record=False,validated_execution=False)
    negatives={}
    for name,call in [('too_large_remainder',lambda:blind_pencil_certificate(F(1,10))),
                      ('wrong_record_size',lambda:centered_two_lag_pencil(np.zeros(199))),
                      ('constant_record_rank_loss',lambda:centered_two_lag_pencil(np.ones(200)*(1+2j)))]:
        try:call()
        except ValueError:negatives[name]=True
        else:raise AssertionError('Expected negative control refusal: '+name)
    result=dict(scope='Broad separated signed-speed localization without true centers; not complete physical recovery',
                generic_certificate=generic,physical_cases=physical,
                absorbed_cubic_physical_envelope=absorbed,tight_blind_pencil=tight_pencil,
                generic_three_line_profile_constants=profile,
                first_three_line_refit=first,second_three_line_refit=refined,
                scaled_rotor_accuracy_below_001_proved=True,
                generic_quartic_profile_basin_proved=False,
                multitone_refinement_control=refinement_fixture,
                multitone_controls=multitone_controls(generic),negative_controls=negatives,
                fixed_speed_centers_used=False,phase_priors_used=False,
                optical_record_evaluations=0,full18_inverse_basin_proved=False,
                inverse_execution_arithmetic_certified=False)
    output=ROOT/'experiments/results/constructive_release_2026_09_22/blind_rotor.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(serializable(result),indent=2)+'\n')
    print('PASS: broad-class centered two-lag pencil/root/alias bounds')
    print('PASS: physical epsilon1/16 coefficient envelopes at noise0 and1e-5; speed error<.0007Hz')
    print('PASS: four non-optical multitone fixtures, DC/scale checks and three negative controls')
    print('PASS: generic three-line32-step GN; physical noise1e-5 gives scaledphase+20N error<.000690')
    print('No physical inverse basin or floating execution guarantee claimed.')
    print(output)


if __name__=='__main__':main()
