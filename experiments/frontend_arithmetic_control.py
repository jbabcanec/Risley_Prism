"""Accepted-proposal arithmetic controls on nonoptical rational tones."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.frontend_arithmetic import (Complex,propose_and_certify_blind_pencil,
    validated_three_line_refinement,certify_blind_pencil,_inverse)
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.constructive_rotor_tolerances import MID_TIME,pi_bounds


def rational_multitone():
    """A mathematical exponential fixture; not an optical observation."""
    ctx=DyadicContext(160)
    n=(F(-273,100),F(63,100),F(292,100));phase=(F(1,10),F(-1,5),F(1,3))
    amplitude=(F(24,5),F(11,2),F(34,5));ep=F(1,16)
    record=[];rounding=F(0)
    for k in range(200):
        real=ctx.interval(1000);imag=ctx.interval(-700)
        for a,f,p in zip(amplitude,n,phase):
            s,c=ctx.sincos_turns(f*F(k,20)+p)
            real=real+ep*a*c;imag=imag+ep*a*s
        rounding=max(rounding,real.width+imag.width)
        noise=ep*F(1,2000)*F((k%7)-3,3)
        record.append(Complex(real.midpoint+noise,imag.midpoint))
    delta=F(1,1000)
    assert rounding/ep+F(1,2000)<delta
    return record,n,phase,delta,ep,rounding


def main():
    assert isinstance((Complex(F(1))/91).real,F)
    inverse=_inverse([[Complex(F(1)),Complex(F(0),F(1))],
                      [Complex(F(0),F(-1)),Complex(F(2))]])
    assert inverse==[[Complex(F(2)),Complex(F(0),F(-1))],
                     [Complex(F(0),F(1)),Complex(F(1))]]
    record,truth,true_origin_phase,delta,ep,rounding=rational_multitone()
    cert=propose_and_certify_blind_pencil(record,normalized_pointwise_error=delta,epsilon=ep)
    assert cert['existing_frequency_GN_gate_passed']
    unmatched=list(truth)
    for lo,hi in cert['frequency_intervals']:
        hit=[v for v in unmatched if lo<=v<=hi]
        assert len(hit)==1;unmatched.remove(hit[0])
    assert not unmatched
    refused=False
    try:
        certify_blind_pencil(record,[[0]*3 for _ in range(90)],[[0]*3 for _ in range(91)],{},
            normalized_pointwise_error=delta,epsilon=ep)
    except ValueError:refused=True
    assert refused
    refinement=validated_three_line_refinement(record,cert['frequencies_hz'],
        normalized_record_error=delta,epsilon=ep)
    final_error=sum((min(abs(n-v) for v in truth)**2 for n in refinement['frequencies_hz']),F(0))
    assert final_error<=refinement['frequency_error_l2_hz_upper']**2
    for n,p in zip(refinement['frequencies_hz'],refinement['raw_midpoint_phasor_turns']):
        i=min(range(3),key=lambda i:abs(n-truth[i]))
        error=p-true_origin_phase[i]-MID_TIME*truth[i]
        shifted=error+F(1,2);error-=shifted.numerator//shifted.denominator
        assert 2*pi_bounds()[1]*abs(error)<=refinement['midpoint_phase_error_componentwise_radians_upper']
    paths=[Path(__file__),ROOT/'risley_lattice/frontend_arithmetic.py',ROOT/'risley_lattice/validated_arithmetic.py',
           ROOT/'risley_lattice/constructive_blind_rotor.py',ROOT/'risley_lattice/constructive_rotor_tolerances.py']
    report=dict(scope='A posteriori pencil execution certificate on a nonoptical rational multitone fixture',
        fixture_true_speeds=truth,normalized_remainder_bound=delta,fixture_trig_rounding=rounding,
        certificate=cert,validated_frequency_refinement=refinement,optical_record_evaluations=0,
        exact_complex_arithmetic_controls=2,unverified_singular_basis_refused=True,
        physical_midpoint_phase_convention_control_passed=True,
        independent_readthrough_audit=dict(status='PASS',auditor='root agent',
            scope=['principal-angle subspace capture','raw basis conditioning','signal compression invertibility',
                'pencil perturbation identity','unit-node residual inclusion and disk bijection',
                'principal branch and alias matching','residual-dependent complex profile Jacobian',
                'normalized200 real frequency updates','additive execution error and invariant balls',
                'phase rotation certificate and componentwise output bound']),
        all_input_acceptance_or_runtime_proved=False,frequency_GN_execution_certified=True,
        hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    path=ROOT/'experiments/results/constructive_turbo_2026_09_22/frontend_arithmetic.json'
    path.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(output=str(path),pencil_frequency_l2_bound=float(cert['frequency_error_l2_hz']),
        signal_pencil_condition=float(cert['signal_pencil_eigenvector_condition_upper']),
        final_frequency_l2_bound=float(refinement['frequency_error_l2_hz_upper']),
        maximum_step_arithmetic_error=float(refinement['maximum_executed_update_arithmetic_error']),
        SVD_or_eigensolver_accuracy_trusted=False,optical_record_evaluations=0),indent=2))


if __name__=='__main__':main()
