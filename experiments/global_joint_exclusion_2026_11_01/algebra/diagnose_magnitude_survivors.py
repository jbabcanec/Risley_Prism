"""Exact grid-family counts of proposed survivors; never a physical witness.

Counts use closed speed-bin intersections, not inferred point frequencies.
The blind numerical candidate is read only for the requested retention check.
No truth, initialization, parameter fit, or cover mutation occurs here.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import product
import argparse,hashlib,json,time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
PAIRS=((0,1),(1,2),(0,2))


def analyze(scan_path):
    started=time.perf_counter();scan_path=Path(scan_path);scan=json.loads(scan_path.read_text())
    survivor_path=scan_path.with_suffix('.remaining.bin');survivor_sha=sha(survivor_path)
    if scan['output_hashes'][str(survivor_path.relative_to(ROOT)).replace('\\','/')]!=survivor_sha:raise ValueError('Changed survivor file')
    keys=np.fromfile(survivor_path,dtype='<u4').astype(np.uint64)
    if len(keys)!=scan['result']['remaining'] or np.any(keys[1:]<=keys[:-1]) or np.any(keys>=1400**3):raise ValueError('Malformed survivor key sequence')
    ids=np.column_stack((keys//(1400**2),(keys//1400)%1400,keys%1400)).astype(np.int16)
    bins=ids%700;signs=np.where(ids>=700,1,-1).astype(np.int8)
    branches=((ids[:,0]//700)*4+(ids[:,1]//700)*2+ids[:,2]//700).astype(np.int8)
    exact_zero=(bins>=349)&(bins<=350);any_zero=np.any(exact_zero,axis=1)
    diff=[np.abs(bins[:,i]-bins[:,j]) for i,j in PAIRS]
    total=[np.abs(bins[:,i]+bins[:,j]-699) for i,j in PAIRS]
    thresholds=[]
    for epsilon_bins in (0,1,5,10):
        pair_touch=[(a<=1+epsilon_bins)|(b<=1+epsilon_bins) for a,b in zip(diff,total)]
        mask=sum(v.astype(np.uint8)*(1<<j) for j,v in enumerate(pair_touch))
        pair_counts=[]
        for j,(i,k) in enumerate(PAIRS):
            same_speed=diff[j]<=1+epsilon_bins;opposite_speed=total[j]<=1+epsilon_bins
            opposite_wedge=signs[:,i]!=signs[:,k]
            pair_counts.append(dict(physical_prisms=[i+1,k+1],
                touches_equal_signed_speed=int(np.count_nonzero(same_speed)),
                touches_opposite_signed_speed=int(np.count_nonzero(opposite_speed)),
                touches_either_signed_relation=int(np.count_nonzero(pair_touch[j])),
                opposite_native_wedges=int(np.count_nonzero(pair_touch[j]&opposite_wedge)),
                equal_native_wedges=int(np.count_nonzero(pair_touch[j]&~opposite_wedge))))
        thresholds.append(dict(epsilon=str(F(epsilon_bins,100)),
            any_pair=int(np.count_nonzero(mask)),
            zero_or_any_pair=int(np.count_nonzero(any_zero|(mask!=0))),
            away_from_zero_and_all_pairs=int(np.count_nonzero(~any_zero&(mask==0))),
            exclusive_pair_membership=[dict(pair_mask=value,count=int(np.count_nonzero(mask==value))) for value in range(8)],
            physical_pair_order=['1,2','2,3','1,3'],pair_counts=pair_counts,
            by_wedge_orthant=[dict(wedge_signs=[1 if branch&bit else -1 for bit in (4,2,1)],
                cells=int(np.count_nonzero(branches==branch)),
                touches_any_pair=int(np.count_nonzero((branches==branch)&(mask!=0))),
                touches_zero=int(np.count_nonzero((branches==branch)&any_zero)),
                away_from_zero_and_all_pairs=int(np.count_nonzero((branches==branch)&~any_zero&(mask==0)))) for branch in range(8)]))
    margins=[]
    for axis in range(3):
        counts=np.bincount(bins[:,axis],minlength=700);active=np.flatnonzero(counts)
        margins.append(dict(physical_prism=axis+1,active_speed_bins=len(active),
            native_outer_hull=[str(F(int(active[0])-350,100)),str(F(int(active[-1])-349,100))] if len(active) else None,
            largest_bin_counts=[dict(bin=int(i),count=int(counts[i]),native_interval=[str(F(int(i)-350,100)),str(F(int(i)-349,100))]) for i in np.argsort(-counts,kind='stable')[:12]],
            touches_zero_cells=int(np.count_nonzero(exact_zero[:,axis]))))
    candidate_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters'];candidate_axes=[]
    for i in range(3):
        v=100*F(candidate[i]);floor=v.__floor__();native_bins=[floor+350]
        if v.denominator==1:native_bins.append(floor+349)
        native_bins=[b for b in native_bins if 0<=b<700]
        orthants=[1] if candidate[i+3]>0 else ([-1] if candidate[i+3]<0 else [-1,1])
        candidate_axes.append([(b+(700 if s>0 else 0)) for b,s in product(native_bins,orthants)])
    candidate_cells=[]
    for a,b,c in product(*candidate_axes):
        key=(a*1400+b)*1400+c;where=np.searchsorted(keys,key)
        candidate_cells.append(dict(packed_key=key,categories=[a,b,c],retained=bool(where<len(keys) and keys[where]==key)))
    result=dict(schema='magnitude_survivor_family_diagnostic.v1',scan_sha256=sha(scan_path),survivor_sha256=survivor_sha,
        source_sha256=sha(__file__),scan_proof_status=scan['proof_status'],
        actual_scan_exclusion_proof_claimed_here=False,processed_pair_rows=scan['result']['processed_rows'],
        survivor_count=len(keys),touches_exact_zero=int(np.count_nonzero(any_zero)),
        collision_threshold_diagnostics=thresholds,speed_marginals=margins,
        candidate_retention=dict(candidate_file_sha256=sha(candidate_path),used_only_for_retention_control=True,
            covering_grid_cells=candidate_cells,all_covering_cells_retained=all(r['retained'] for r in candidate_cells)),
        relation_scope='Closed speed-bin intersection with N_i=0 or |N_i-N_j|<=epsilon or |N_i+N_j|<=epsilon',
        pair_membership_masks='bit0=(1,2), bit1=(2,3), bit2=(1,3); counts overlap only when explicitly indicated',
        surviving_cells_are_not_compatibility_witnesses=True,no_cells_removed=True,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    if sha(survivor_path)!=survivor_sha:raise ValueError('Survivors changed during diagnosis')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=Path,default=HERE.parent/'ibex/global_magnitude/scan30.json');p.add_argument('--output',type=Path,default=HERE/'magnitude_scan30_survivor_diagnostic.json');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=analyze(a.scan);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('survivor_count','touches_exact_zero','candidate_retention','seconds')}),flush=True)
    print(json.dumps(result['collision_threshold_diagnostics'][1]),flush=True)
