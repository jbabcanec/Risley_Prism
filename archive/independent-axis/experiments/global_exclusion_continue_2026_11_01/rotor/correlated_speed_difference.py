"""Preserve Snell/transfer cancellation in the two-endpoint speed cut.

The exact identity A=(1-m*T)/(1-m*tg), m=U/Q, replaces separate BE/(tD)
differences. Its denominator is >=1-(1/3)*cap(tg)>0 over the entire prior.
Thus endpoint differences satisfy
  delta A <= ((Tcap+Acap*tgcap)*delta m
              +(1/3)*delta T+Acap*(1/3)*delta tg)/(1-tgcap/3).
No intermediate ray, derivative, or calibrated parameter is used.
"""
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from speed_nonperiodicity import (ZERO,Q_CAP,N_CAP,WEDGE_CAP,B_LOWER,INCOMING_X_CAP,
    PI_UPPER,GAIN_CAP,OUTER_GLASS_SLOPE,OUTER_SLOPE_CAP,OUTER_T_LOWER,
    add,scale,sqrt_upper,exact,exit_margins_from_amplitude)
from run_nonperiodicity import encode


def envelope(radius):
    radius=exact(radius)
    if radius<0:raise ValueError('Nonnegative cap required')
    margins=exit_margins_from_amplitude(radius)
    e_lower=(F(213,1000),margins['second_E_lower'],margins['third_E_lower'])
    if min(e_lower)<=0:return dict(status='unresolved')
    dx,dp,pcap=ZERO,ZERO,F(8)
    stages=[]
    for j in range(3):
        unit=tuple(F(i==j) for i in range(3))
        dq=scale(WEDGE_CAP,unit)
        db=scale(INCOMING_X_CAP[j]/B_LOWER[j],dx)
        ds=add(scale(Q_CAP,dx),scale(INCOMING_X_CAP[j],dq),
               scale(N_CAP,unit),scale(WEDGE_CAP,db))
        de=scale(Q_CAP/e_lower[j],ds)
        du=add(scale(Q_CAP,ds),scale(Q_CAP,dq),
               scale(WEDGE_CAP,de),scale(Q_CAP,unit))
        dt=add(scale(WEDGE_CAP,ds),scale(Q_CAP,unit),
               scale(Q_CAP,de),scale(Q_CAP,dq))
        tgcap=OUTER_GLASS_SLOPE[j]
        before_cap=pcap+3*tgcap
        tcap,tlo=OUTER_SLOPE_CAP[j],OUTER_T_LOWER[j]
        if j==2:
            tcap=min(tcap,(radius+GAIN_CAP[j]*before_cap)/50)
            tlo=max(tlo,1/sqrt_upper(1+tcap*tcap))
        dtg=scale(1/B_LOWER[j],add(dx,scale(tgcap,db)))
        dT=scale(1/tlo,add(du,scale(tcap,dt)))
        dm=add(unit,scale(WEDGE_CAP,dq))
        gain_denominator=1-WEDGE_CAP*tgcap
        assert gain_denominator>0
        da=scale(1/gain_denominator,add(scale(tcap+GAIN_CAP[j]*tgcap,dm),
            scale(WEDGE_CAP,dT),scale(GAIN_CAP[j]*WEDGE_CAP,dtg)))
        gap=F(15 if j<2 else 200)
        next_dp=add(scale(GAIN_CAP[j],add(dp,scale(F(3),dtg))),
                    scale(before_cap,da),scale(gap,dT))
        stages.append(dict(prism=j+1,gain_denominator_lower=gain_denominator,
            gain_difference_coefficients=da,position_difference_coefficients=next_dp,
            E_lower=e_lower[j],vertical_lower=tlo,slope_cap=tcap))
        dx,dp,pcap=du,next_dp,GAIN_CAP[j]*before_cap+gap*tcap
    return dict(status='ready',output_abs_cap=radius,coefficients=dp,
        sine_coefficients=scale(F(2,3),dp),stages=stages,
        preserves_transfer_correlation=True,intermediate_physical_path_required=False)


def main():
    output=Path(__file__).with_name('correlated_pair.json')
    if output.exists():raise FileExistsError('Preserve completed evidence')
    start=time.monotonic()
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    raw=record_path.read_bytes();record=json.loads(raw)
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    selected=json.loads(Path(__file__).with_name('nonperiodicity.json').read_bytes())
    assert selected['record_sha256']==hashlib.sha256(raw).hexdigest()
    selection=selected['strongest_zero_speed_exclusion']
    k,l,axis=selection['left_sample'],selection['right_sample'],selection['axis']
    eta=F(record['eta']);a,b=(F(record['positions'][i][axis]) for i in (k,l))
    radius=F(selection['proof']['output_abs_cap'])
    assert max(abs(a),abs(b))+eta<=radius
    e=envelope(radius);assert e['status']=='ready'
    required=abs(a-b)-2*eta
    coefficients=e['sine_coefficients']
    # Each coordinate receives one sixth of the available output gap; total
    # upper difference is required/2, so the complete closed box is excluded.
    halfwidths=tuple(20*required/(6*c*PI_UPPER*(l-k)) for c in coefficients)
    upper=sum((c*PI_UPPER*(l-k)*w/20 for c,w in zip(coefficients,halfwidths)),F(0))
    assert upper==required/2 and required-upper>0
    uniform=20*required/(2*sum(coefficients,F(0))*PI_UPPER*(l-k))
    report=dict(status='proved_joint_speed_box_exclusion',seconds=time.monotonic()-start,
        record_sha256=hashlib.sha256(raw).hexdigest(),sample_pair=(k,l),axis=axis,
        hard_error_allowance=eta,output_abs_cap=radius,required_model_difference=required,
        zero_speed_box=tuple((-w,w) for w in halfwidths),
        uniform_zero_speed_halfwidth=uniform,
        certified_max_model_difference_in_box=upper,strict_contradiction_gap=required-upper,
        envelope=e,all_other15_original_prior_coordinates_free=True,
        candidate_read=False,generating_parameters_read=False,physical_order_restricted=False,
        phase_interpolation_assumed=False,full18_recovery=False,
        scope='A complete joint speed box excluded over every remaining original-prior parameter',
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'experiments/global_exclusion_continue_2026_11_01/rotor/correlated_speed_difference.py',
            'experiments/global_exclusion_continue_2026_11_01/rotor/speed_nonperiodicity.py')})
    output.write_text(json.dumps(encode(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],sine_coefficients=list(map(float,coefficients)),
        zero_speed_halfwidths=list(map(float,halfwidths)),uniform_halfwidth=float(uniform),
        strict_gap=float(required-upper),output=str(output))),flush=True)


if __name__=='__main__':main()
