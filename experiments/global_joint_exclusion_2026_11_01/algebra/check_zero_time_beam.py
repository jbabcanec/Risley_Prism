"""Exact replay and negative controls for the global native beam-Y bound."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import sympy as S
from zero_time_beam_bound import HERE,ROOT,derive,verify,ZeroTimeBeamContractor,plain,digest,upper_under_beam

def main():
    start=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery'
    raw=(discovery/'record.json').read_bytes();record=json.loads(raw)
    record_hash=hashlib.sha256(raw).hexdigest()
    assert record_hash=='da33d510b57f1dfde1d446942517ed7cc9e345d63e77da4830b936f817ddd2c5'
    cert=derive(record);assert verify(record,cert) and verify(record,plain(cert))
    engine=ZeroTimeBeamContractor(record,cert)
    whole=engine.contract(engine.prior);assert whole['after'][15]==(F(-5,4),F(25))
    forbidden=list(engine.prior);forbidden[15]=(F(-25),F(-5,4))
    assert engine.contract(forbidden)['status']=='excluded'
    boundary=list(engine.prior);boundary[15]=(F(-5,4),F(-5,4))
    assert engine.contract(boundary)['status']=='excluded'
    admitted=list(engine.prior);admitted[15]=(F(0),F(25))
    assert engine.contract(admitted)['status']=='retained'
    # The positive-root geometric rotation and normal-gap identities are exact.
    x,B,s,c,n,qv,D,E,u,v=S.symbols('x B s c n q D E u v')
    assert S.expand((c*x+s*B)**2+(c*B-s*x)**2-(c*c+s*s)*(x*x+B*B))==0
    assert S.expand((c*qv-s*E)**2+(s*qv+c*E)**2-(c*c+s*s)*(qv*qv+E*E))==0
    assert S.expand((D-E)**2+2*E*(D-E)-(D*D-E*E))==0
    # Both signed distance branches are exercised by hypothetical bounds, and
    # a nearby unproved stronger cutoff is refused instead of being promoted.
    negative=upper_under_beam(cert['prior_Y_envelope'],cert['original_prior'],F(-25))
    assert any(r['distance_endpoint_rule']=='lower' for r in negative['stages'])
    assert any(r['distance_endpoint_rule']=='upper' for r in cert['hypothetical_region_bound']['stages'])
    refused=False
    try:derive(record,F(-1))
    except ValueError:refused=True
    assert refused
    tamper=[]
    for mode in ('observation','eta','clock','prior','gain','beam_cut','source'):
        r=deepcopy(record);proof=deepcopy(cert)
        if mode=='observation':r['positions'][0][1]+=1
        elif mode=='eta':r['eta']*=2
        elif mode=='clock':r['clock']='binary64_clock'
        elif mode=='prior':r['prior_upper'][6]=19
        elif mode=='gain':proof['prior_Y_envelope']['stages'][0]['gain_upper_rounded']=F(1)
        elif mode=='beam_cut':proof['strict_native_lower']=F(0)
        else:proof['source_hashes'][next(iter(proof['source_hashes']))]='bad'
        assert not verify(r,proof);tamper.append(mode)
    candidate_path=discovery/'candidate.json';candidate=json.loads(candidate_path.read_text())['result']['parameters']
    # Coordinate membership is only a retained-candidate control. Neither the
    # theorem nor the contractor was initialized from these saved parameters.
    point=engine.contract(tuple((F(v),F(v)) for v in candidate))
    assert point['status']=='retained'
    summary=dict(record_sha256=record_hash,certificate_binding=digest(cert),
        strict_global_native_beam_y_lower=cert['strict_native_lower'],
        global_closed_outer_interval=whole['after'][15],
        proved_excluded_full_prior_volume_fraction=cert['excluded_full_native_prior_volume_fraction'],
        proved_excluded_full_prior_volume_percent=float(100*cert['excluded_full_native_prior_volume_fraction']),
        hypothetical_Y0_upper=cert['hypothetical_region_bound']['final_output_upper'],
        hypothetical_Y0_upper_approx=float(cert['hypothetical_region_bound']['final_output_upper']),
        actual_Y0_lower=cert['actual_output_lower'],exact_contradiction_gap=cert['exact_contradiction_gap'],
        contradiction_gap_approx=float(cert['exact_contradiction_gap']),
        exact_replay=True,serialized_replay=True,source_rotation_identities_checked=3,
        negative_slope_distance_branch_checked=True,unproved_stronger_cut_refused=True,
        closed_exclusion_boundary_checked=True,tamper_controls=tamper,
        saved_blind_candidate_coordinate_retained=True,candidate_used_only_for_final_control=True,
        candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        truth_read=False,optical_forward_calls=0,all_other17_native_ranges_free=True,
        source_and_glass_signs_preserved=True,global_recovery_proved=False,
        elapsed_seconds=time.monotonic()-start,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,value in (('zero_time_beam_certificate.json',dict(record_sha256=record_hash,certificate=cert)),
        ('zero_time_beam_controls.json',summary),('zero_time_beam_whole_prior.json',whole)):
        path=HERE/name
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(plain(value),indent=2)+'\n')
    print(json.dumps(plain(summary)))

if __name__=='__main__':main()
