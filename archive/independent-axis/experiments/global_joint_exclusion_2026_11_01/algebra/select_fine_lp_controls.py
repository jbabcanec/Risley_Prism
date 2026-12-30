"""Select two actual fine survivors for a bounded LP diagnostic, not a proof.

The collision cell is chosen without candidate coordinates by greatest native
speed magnitude then smallest packed key. The second is a surviving cell
containing a nonidentity physical permutation of the candidate speed/wedge
coordinates, used only for ranking. Every chosen phase is an existing closed
half cell and every unpartitioned native coordinate retains its full prior.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations
import hashlib,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(ROOT))
from risley_lattice.exact_prior import export_prior


def main():
    p=HERE.parent/'ibex/global_magnitude/fine_tighter_full.remaining.bin';summary_path=p.with_name('fine_tighter_full.json')
    summary=json.loads(summary_path.read_text());sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha==summary['output_hashes'][str(p.relative_to(ROOT)).replace('\\','/')]
    data=np.fromfile(p,dtype=np.dtype([('key','<u8'),('mask','<u4')]))
    keys=data['key'];masks=data['mask'];parent=keys//8;child=keys%8
    cats=np.column_stack((parent//1400**2,(parent//1400)%1400,parent%1400)).astype(np.int64)
    bins=2*(cats%700-350)+np.column_stack(tuple((child>>j)&1 for j in range(3))).astype(np.int64)
    near=np.zeros(len(data),dtype=bool)
    for i,j in ((0,1),(1,2),(0,2)):near|=(np.abs(bins[:,i]-bins[:,j])<=3)|(np.abs(bins[:,i]+bins[:,j]+1)<=3)
    magnitude=np.max(np.maximum(abs(bins),abs(bins+1)),axis=1)
    collision=min(np.flatnonzero(near),key=lambda i:(-int(magnitude[i]),int(keys[i])))
    cp=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=tuple(map(F,json.loads(cp.read_text())['result']['parameters']))
    wrong=[]
    for perm in permutations(range(3)):
        if perm==(0,1,2):continue
        selected=np.ones(len(data),dtype=bool)
        for j,old in enumerate(perm):
            # Exact inequalities, with no rounding restriction of a cell.
            selected&=np.array([F(int(n),200)<=candidate[old]<=F(int(n)+1,200) for n in bins[:,j]])
            selected&=((cats[:,j]>=700)==(candidate[3+old]>=0))
        for index in np.flatnonzero(selected):wrong.append((perm,int(keys[index]),int(index)))
    if not wrong:raise ValueError('No actual surviving wrong-permutation component cell')
    perm,_,permuted=min(wrong)
    prior=tuple(tuple(F(*v) for v in r['native_interval']) for r in export_prior()['coordinates'])
    rows=[]
    for name,index,physical_order in (('distant_collision',collision,None),('wrong_physical_permutation',permuted,perm)):
        labels=[j for j in range(8) if int(masks[index])&(1<<j)];phase=labels[0]
        box=list(prior)
        for j in range(3):
            n=int(bins[index,j]);box[j]=(F(n,200),F(n+1,200))
            box[3+j]=(F(0),F(18)) if cats[index,j]>=700 else (F(-18),F(0))
            box[6+j]=(F(0),F(18)) if phase&(1<<j) else (F(-18),F(0))
        distance=max(max(lo-candidate[j],F(0),candidate[j]-hi) for j,(lo,hi) in enumerate(box[:3]))
        assert distance>0
        rows.append(dict(label=name,fine_key=int(keys[index]),parent_key=int(parent[index]),speed_child=int(child[index]),
            phase_label=phase,available_phase_mask=int(masks[index]),available_phase_labels=labels,
            fine_bins_n_over_200=bins[index].tolist(),wedge_signs=[1 if c>=700 else -1 for c in cats[index]],
            physical_candidate_source_order=None if physical_order is None else [j+1 for j in physical_order],
            candidate_original_order_speed_distance=str(distance),candidate_original_order_not_in_cell=True,
            full_native_box=[[str(lo),str(hi)] for lo,hi in box]))
    result=dict(status='TWO_ACTUAL_FINE_SURVIVOR_LP_DIAGNOSTIC_CONTROLS',proof_status=summary['proof_status'],
        survivor_sha256=sha,summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        collision_ranking='Maximum absolute native speed endpoint, then smallest actual surviving fine key; candidate not used',
        permutation_ranking='Lexicographically first nonidentity physical permutation then smallest actual surviving fine key',
        phase_ranking='Smallest surviving phase label',candidate_used_only_for_ranking_and_retention_scoring=True,
        no_candidate_derived_native_bounds=True,all_unpartitioned_native_priors_unchanged=True,rows=rows,
        surviving_cells_are_not_compatibility_witnesses=True,global_recovery_proved=False)
    out=HERE/'fine_lp_control_selection.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
