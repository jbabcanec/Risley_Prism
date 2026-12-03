"""Derive and replay global speed-resonance exclusions from the frozen record."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from speed_nonperiodicity import difference_envelope,pair_cut,verify_pair_cut


def encode(value):
    if isinstance(value,F):return str(value)
    if isinstance(value,dict):return {str(k):encode(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v) for v in value]
    return value


def resonance_family(proof):
    lag=proof['lag']
    eps=proof['resonance_phase_halfwidth']
    width=proof['native_speed_halfwidth']
    lo,hi=-F(7,2),F(7,2)
    first=(lo*lag/20-eps).__ceil__()
    last=(hi*lag/20+eps).__floor__()
    rows=[]
    for m in range(first,last+1):
        center=F(20*m,lag)
        interval=max(lo,center-width),min(hi,center+width)
        if interval[0]<=interval[1]:
            rows.append(dict(integer=m,center=center,interval=interval))
    axis_measure=sum((r['interval'][1]-r['interval'][0] for r in rows),F(0))
    assert all(rows[i]['interval'][1]<rows[i+1]['interval'][0] for i in range(len(rows)-1))
    return dict(one_axis_intervals=rows,cartesian_box_count=len(rows)**3,
        speed_prior_volume_fraction=(axis_measure/7)**3,
        boxes_disjoint_within_this_lag=True,overlap_between_different_lags_not_removed=True)


def main():
    start=time.monotonic()
    output=Path(__file__).with_name('nonperiodicity.json')
    if output.exists():raise FileExistsError('Preserve completed evidence')
    source=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    raw=source.read_bytes();record=json.loads(raw)
    assert record['model']=='independent_axis' and record['clock']=='ideal_k_over_20'
    y=tuple(tuple(F.from_float(float(v)) for v in row) for row in record['positions'])
    eta=F.from_float(float(record['eta']))
    cuts=[];candidates_examined=0
    for lag in range(1,len(y)):
        best=None
        for k in range(len(y)-lag):
            for axis in (0,1):
                left,right=y[k][axis],y[k+lag][axis]
                required=abs(left-right)-2*eta
                if required<=0:continue
                radius=F((4*(max(abs(left),abs(right))+eta)).__ceil__(),4)
                if radius>=F(165063,3125):continue
                envelope=difference_envelope(radius)
                if envelope['status']!='ready':continue
                coefficient=sum(envelope['sine_coefficients'],F(0))
                score=float(required/coefficient)  # proposal ranking only
                candidates_examined+=1
                if best is None or score>best[0]:
                    best=score,k,axis,radius
        if best is None:continue
        _,k,axis,radius=best
        proof=pair_cut(y[k][axis],y[k+lag][axis],eta,lag,radius)
        assert proof['status']=='excluded_speed_regions' and verify_pair_cut(proof)
        assert proof['contradiction_gap']>0
        cuts.append(dict(axis=axis,left_sample=k,right_sample=k+lag,
            proof=proof,resonance_family=resonance_family(proof)))
    assert cuts
    strongest_zero=max(cuts,key=lambda row:row['proof']['native_speed_halfwidth'])
    largest_fraction=max(cuts,key=lambda row:row['resonance_family']['speed_prior_volume_fraction'])
    bad=deepcopy(strongest_zero['proof']);bad['native_speed_halfwidth']*=2
    assert not verify_pair_cut(bad)
    assert pair_cut(F(0),F(0),eta,1,F(1))['status']=='unresolved'
    assert difference_envelope(F(100))['status']=='unresolved'
    # Tight recorded noise is essential: exactly erasing the observed
    # difference must refuse this proof, rather than assert impossibility.
    a,b=strongest_zero['proof']['observations']
    relaxed_eta=abs(a-b)/2
    assert pair_cut(a,b,relaxed_eta,1,max(abs(a),abs(b))+relaxed_eta)['status']=='unresolved'
    radii=sorted(set(row['proof']['output_abs_cap'] for row in cuts))
    sources=(
        'experiments/global_exclusion_continue_2026_11_01/rotor/speed_nonperiodicity.py',
        'experiments/global_exclusion_continue_2026_11_01/rotor/run_nonperiodicity.py',
        'risley_lattice/optical_margin_sharpening_2026_09_27.py',
        'risley_lattice/output_transmission_refinement_2026_09_27.py',
        'risley_lattice/output_transmission_margins_2026_09_27.py',
        'paper/RAY_TRANSFER_ELIMINATION.md',
        'paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md')
    report=dict(status='proved_global_necessary_speed_cuts',seconds=time.monotonic()-start,
        input_record=str(source.relative_to(ROOT)),record_sha256=hashlib.sha256(raw).hexdigest(),
        input_files_read=[str(source.relative_to(ROOT))],candidate_read=False,generating_parameters_read=False,
        model='independent_axis',clock='ideal_k_over_20',full_original_prior=True,
        all18_parameters_unknown=True,physical_order_restricted=False,intermediate_physical_path_assumed=False,
        observation_pairs_considered=candidates_examined,proved_lag_cuts=len(cuts),
        original_sample_count=len(y),hard_error_allowance=eta,
        strongest_zero_speed_exclusion=strongest_zero,
        largest_single_lag_excluded_fraction=largest_fraction,
        speed_cut_family=cuts,
        exact_envelope_replays={str(r):difference_envelope(r) for r in radii},
        controls=dict(each_scalar_proof_recomputed_exactly=True,changed_radius_rejected=True,
            constant_record_not_excluded=True,unproved_root_margin_refused=True,
            relaxed_noise_without_temporal_gap_not_excluded=True),
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in sources},
        individual_speed_localization=False,phase_localization=False,full18_recovery=False,
        remaining_original_prior_excluded=False,
        scope='Entire simultaneous speed-resonance boxes excluded with all other15 original-prior coordinates free; no global YES')
    with output.open('x',encoding='utf-8') as stream:json.dump(encode(report),stream,indent=2)
    best=strongest_zero['proof']
    print(json.dumps(dict(status=report['status'],seconds=report['seconds'],proved_lag_cuts=len(cuts),
        strongest_zero_speed_halfwidth=float(best['native_speed_halfwidth']),
        lag=best['lag'],pair=[strongest_zero['left_sample'],strongest_zero['right_sample']],
        axis=strongest_zero['axis'],required_model_difference=float(best['required_model_difference']),
        sine_sum_coefficient=float(best['sine_sum_coefficient']),
        contradiction_gap=float(best['contradiction_gap']),
        largest_single_lag_volume_fraction=float(largest_fraction['resonance_family']['speed_prior_volume_fraction']),
        output=str(output))),flush=True)


if __name__=='__main__':main()
