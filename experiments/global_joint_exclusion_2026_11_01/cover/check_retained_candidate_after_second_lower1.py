"""Regression control: the observation-only feasible candidate survives new cuts.

This is a control, never an input to region selection or the exclusion proofs.
No generating parameters or synthetic generation helpers are read.
"""
from pathlib import Path
from fractions import Fraction as F
import json,sys,time
import verify_signed_amplitude_v5 as signed
import native_amplitude_angles_v2 as angles
import zero_face_order_bounds as zero
import numpy as np
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    started=time.perf_counter();candidate_path=signed.ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text());v=list(map(F,candidate['result']['parameters']))
    bins=[(400*x).numerator//(400*x).denominator for x in v[:3]]
    categories=[n//4+350+(700 if v[3+j]>0 else 0) for j,n in enumerate(bins)]
    child0=sum(((n%4)//2)<<j for j,n in enumerate(bins));child1=sum((n%2)<<j for j,n in enumerate(bins))
    key=((categories[0]*1400+categories[1])*1400+categories[2])*64+child0*8+child1
    phase=sum((((v[6+j]+18)*F(2,9)).numerator//((v[6+j]+18)*F(2,9)).denominator)<<(3*j) for j in range(3))
    states_path=signed.BASE/'ibex/global_magnitude/signed_second_lower1_full.remaining.bin';states=np.fromfile(states_path,dtype=signed.STATE_DTYPE)
    selected=states[(states['key']==key)&(states['phase']==phase)];assert len(selected)==1;s=selected[0]
    grid_path=signed.BASE/'algebra/native_amplitude_angle_grid_v2.json';grid=json.loads(grid_path.read_text())
    lower=np.array([s['a'+str(j)] for j in range(3)]);upper=np.array([s['b'+str(j)] for j in range(3)])
    dl,du=angles.degree_indices(lower,upper,grid)
    for bits in (128,192):
        ctx=DyadicContext(bits)
        for j in range(3):
            amplitude=ctx.sincos_turns(abs(v[3+j])/360)[0]
            assert F(int(lower[j]),signed.Q)<=amplitude.lower<=amplitude.upper<=F(int(upper[j]),signed.Q)
            assert F(int(dl[j]),128)<=abs(v[3+j])<=F(int(du[j]),128)
    beam_path=signed.BASE/'algebra/zero_face_full_beam_bounds_verified/bounds.npz'
    with np.load(beam_path,allow_pickle=False) as z:
        ids=np.flatnonzero((z['key']==key)&(z['phase']==phase));assert len(ids)==1
        floors=z['beam_lower_eighth_degrees'][ids[0]];ceilings=z['beam_upper_eighth_degrees'][ids[0]]
        assert all(F(int(floors[j]),8)<=v[14+j]<=F(int(ceilings[j]),8) for j in (0,1))
    result=dict(status='PASS',native_key=key,eighth_phase=phase,exact_candidate_amplitudes_retained_at_bits=[128,192],
        candidate_native_angles_inside_outward_grid_enclosures=True,qualified_beam_bounds_retain_candidate=True,
        candidate_used_only_as_regression_control=True,original_prior_not_narrowed_from_candidate=True,generating_truth_read=False,
        source_sha256=signed.sha(Path(__file__)),input_hashes={str(p.relative_to(signed.ROOT)):signed.sha(p) for p in (candidate_path,states_path,grid_path,beam_path)},
        seconds=time.perf_counter()-started,global_recovery_proved=False)
    out=signed.HERE/'retained_candidate_after_second_lower1_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
