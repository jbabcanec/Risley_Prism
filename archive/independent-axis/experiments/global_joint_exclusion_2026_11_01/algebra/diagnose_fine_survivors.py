"""Data-only fine-grid family diagnostic; no candidate or truth is read."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def main():
    p=HERE.parent/'ibex/global_magnitude/fine_tighter_full.remaining.bin';summary_path=p.with_name('fine_tighter_full.json')
    summary=json.loads(summary_path.read_text());sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha==summary['output_hashes'][str(p.relative_to(ROOT)).replace('\\','/')]
    data=np.fromfile(p,dtype=np.dtype([('key','<u8'),('mask','<u4')]))
    keys=data['key'];mask=data['mask'];parent=keys//8;child=keys%8
    assert np.all(keys[1:]>keys[:-1]) and np.all((mask>0)&(mask<=255))
    cats=np.column_stack((parent//1400**2,(parent//1400)%1400,parent%1400)).astype(np.int64)
    bins=2*(cats%700-350)+np.column_stack(tuple((child>>j)&1 for j in range(3))).astype(np.int64)
    zero=np.any((bins<=0)&(bins+1>=0),axis=1);near=np.zeros(len(data),dtype=bool);pairs=[]
    for i,j in ((0,1),(1,2),(0,2)):
        present=(np.abs(bins[:,i]-bins[:,j])<=3)|(np.abs(bins[:,i]+bins[:,j]+1)<=3)
        pairs.append(int(present.sum()));near|=present
    outside=np.flatnonzero(~zero&~near)
    rank=sorted(outside,key=lambda i:(int(np.max(np.maximum(abs(bins[i]),abs(bins[i]+1)))),int(keys[i])))
    selected=[]
    for i in rank[:2]:
        selected.append(dict(fine_key=int(keys[i]),parent_key=int(parent[i]),speed_child=int(child[i]),
            fine_bin_lower_n_over_200=bins[i].tolist(),speed_intervals=[[str(F(int(v),200)),str(F(int(v)+1,200))] for v in bins[i]],
            wedge_signs=[1 if v>=700 else -1 for v in cats[i]],phase_mask=int(mask[i]),
            retained_phase_labels=[j for j in range(8) if int(mask[i])&(1<<j)]))
    old_categories=([363,1060,1066],[364,1061,1067])
    result=dict(status='DATA_ONLY_FINE_SURVIVOR_DIAGNOSTIC',proof_status=summary['proof_status'],
        summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),survivor_sha256=sha,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        native_cells=len(keys),phase_cells=sum(int(v).bit_count() for v in mask),
        touches_zero=int(zero.sum()),touches_some_signed_pair_distance_at_most_001=int(near.sum()),
        physical_pair_order=['1,2','2,3','1,3'],pair_tube_counts=pairs,
        noncollision_native_cells=len(outside),noncollision_phase_cells=sum(int(mask[i]).bit_count() for i in outside),
        old_two_noncollision_parents_remaining_counts=[int(np.all(cats==c,axis=1).sum()) for c in old_categories],
        selection_rule='Among all cells avoiding exact zero and closed .01 signed-pair tubes, minimize max absolute native speed endpoint then fine_key',
        selected=selected,candidate_or_truth_read=False,surviving_cells_are_not_compatibility_witnesses=True,
        no_cells_excluded_here=True,global_recovery_proved=False)
    assert result['native_cells']==summary['result']['remaining_native_cells'] and result['phase_cells']==summary['result']['remaining_phase_cells']
    out=HERE/'fine_tighter_full_survivor_diagnostic.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
