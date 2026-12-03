"""Read-only phase-cover family diagnostics and explicit noncollision cells.

Candidate parameters are used only to describe distances after the complete
survivor set has been read. No candidate-based restriction or removal occurs.
"""
from fractions import Fraction as F
from pathlib import Path
from itertools import permutations,product
import argparse,hashlib,json,time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
PAIRS=((0,1),(1,2),(0,2))


def analyze(summary_path):
    started=time.perf_counter();summary_path=Path(summary_path).resolve();summary=json.loads(summary_path.read_text())
    path=summary_path.with_suffix('.remaining.bin');bound_hash=sha(path)
    if summary['output_hashes'][str(path.relative_to(ROOT)).replace('\\','/')]!=bound_hash:raise ValueError('Changed phase survivor file')
    raw=np.fromfile(path,dtype='<u4').reshape(-1,2);keys=raw[:,0].astype(np.uint64);masks=raw[:,1]
    if len(keys)!=summary['result']['remaining_native_cells'] or np.any(keys[1:]<=keys[:-1]) or np.any(masks==0) or np.any(masks>255):raise ValueError('Invalid phase remainder')
    phases=np.array([int(v).bit_count() for v in masks],dtype=np.int16)
    if int(phases.sum())!=summary['result']['remaining_phase_cells']:raise ValueError('Phase-cell count mismatch')
    ids=np.column_stack((keys//1400**2,(keys//1400)%1400,keys%1400)).astype(np.int16);bins=ids%700
    signs=np.where(ids>=700,1,-1).astype(np.int8);branches=((ids[:,0]//700)*4+(ids[:,1]//700)*2+ids[:,2]//700).astype(np.int8)
    zero=np.any((bins>=349)&(bins<=350),axis=1)
    pair_near=[(np.abs(bins[:,a]-bins[:,b])<=2)|(np.abs(bins[:,a]+bins[:,b]-699)<=2) for a,b in PAIRS]
    pair_mask=sum(t.astype(np.uint8)*(1<<j) for j,t in enumerate(pair_near));outside=~zero&(pair_mask==0)
    candidate_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters'];candidate_speeds=tuple(F(v) for v in candidate[:3])
    comparisons=[]
    for perm in permutations(range(3)):
        for flips in product((-1,1),repeat=3):
            values=tuple(flips[j]*candidate_speeds[perm[j]] for j in range(3))
            comparisons.append((perm,flips,values))
    outside_rows=[];category_groups={}
    for at in np.flatnonzero(outside):
        cell=tuple((F(int(v)-350,100),F(int(v)-349,100)) for v in bins[at])
        def distance(values):return max(max(lo-v,F(0),v-hi) for (lo,hi),v in zip(cell,values))
        nearest=min(comparisons,key=lambda row:(distance(row[2]),sum(v==-1 for v in row[1]),row[0]))
        same_sign_nearest=min((row for row in comparisons if row[1]==(1,1,1)),key=lambda row:distance(row[2]))
        item=dict(packed_key=int(keys[at]),categories=ids[at].tolist(),speed_bins=bins[at].tolist(),
            speed_intervals=[[str(a),str(b)] for a,b in cell],wedge_signs=signs[at].tolist(),phase_mask=int(masks[at]),
            retained_phase_labels=[p for p in range(8) if masks[at]&(1<<p)],
            nearest_candidate_signed_permutation=dict(physical_source_order=[j+1 for j in nearest[0]],speed_flips=nearest[1],
                maximum_interval_distance=str(distance(nearest[2]))),
            nearest_unflipped_candidate_permutation=dict(physical_source_order=[j+1 for j in same_sign_nearest[0]],
                maximum_interval_distance=str(distance(same_sign_nearest[2]))))
        outside_rows.append(item)
        key=tuple(int(v) for v in ids[at]);category_groups[key]=category_groups.get(key,0)+1
    # Components use face-neighbor speed bins within a fixed physical wedge
    # orthant. Phase masks remain attached to every cell; no cells are filled in.
    positions={tuple(row['categories']):j for j,row in enumerate(outside_rows)};unseen=set(positions);components=[]
    while unseen:
        start=min(unseen);stack=[start];unseen.remove(start);members=[]
        while stack:
            key=stack.pop();members.append(positions[key])
            for axis in range(3):
                for delta in (-1,1):
                    nxt=list(key);nxt[axis]+=delta;nxt=tuple(nxt)
                    if not 0<=nxt[axis]<1400 or nxt[axis]//700!=key[axis]//700:continue
                    if nxt in unseen:unseen.remove(nxt);stack.append(nxt)
        rows=[outside_rows[j] for j in members]
        components.append(dict(component=len(components),cell_count=len(rows),
            phase_cell_count=sum(len(r['retained_phase_labels']) for r in rows),
            packed_keys=sorted(r['packed_key'] for r in rows),wedge_signs=rows[0]['wedge_signs'],
            speed_bin_hull=[[min(r['speed_bins'][j] for r in rows),max(r['speed_bins'][j] for r in rows)+1] for j in range(3)],
            best_candidate_signed_permutation_distance=min((r['nearest_candidate_signed_permutation']['maximum_interval_distance'] for r in rows),key=F),
            best_candidate_unflipped_permutation_distance=min((r['nearest_unflipped_candidate_permutation']['maximum_interval_distance'] for r in rows),key=F)))
    # One canonical candidate cell, plus every closed phase-half containing ay.
    cats=[int((100*candidate_speeds[j]).__floor__())+350+(700 if candidate[j+3]>=0 else 0) for j in range(3)]
    candidate_key=(cats[0]*1400+cats[1])*1400+cats[2];at=np.searchsorted(keys,candidate_key)
    candidate_mask=int(masks[at]) if at<len(keys) and keys[at]==candidate_key else 0
    candidate_phase_labels=[]
    for p in range(8):
        if all((-18<=candidate[6+j]<=0) if not(p&(1<<j)) else (0<=candidate[6+j]<=18) for j in range(3)):candidate_phase_labels.append(p)
    result=dict(schema='phase_survivor_family_diagnostic.v1',scan_summary_sha256=sha(summary_path),phase_survivor_sha256=bound_hash,
        source_sha256=sha(__file__),scan_proof_status=summary['proof_status'],processed_rows=summary['result']['processed_rows'],
        retained_native_cells=len(keys),retained_phase_cells=int(phases.sum()),touches_exact_zero=int(zero.sum()),
        touches_some_signed_pair_distance_at_most_001=int(np.count_nonzero(pair_mask)),
        outside_zero_and_pair_tubes_native_cells=int(outside.sum()),outside_zero_and_pair_tubes_phase_cells=int(phases[outside].sum()),
        exclusive_pair_membership=[dict(pair_mask=p,native_cells=int(np.count_nonzero(pair_mask==p)),phase_cells=int(phases[pair_mask==p].sum())) for p in range(8)],
        physical_pair_order=['1,2','2,3','1,3'],
        by_wedge_orthant=[dict(wedge_signs=[1 if branch&bit else -1 for bit in (4,2,1)],native_cells=int(np.count_nonzero(branches==branch)),
            phase_cells=int(phases[branches==branch].sum()),noncollision_native_cells=int(np.count_nonzero((branches==branch)&outside))) for branch in range(8)],
        noncollision_components=components,noncollision_cells=outside_rows,
        candidate_retention=dict(candidate_file_sha256=sha(candidate_path),used_only_for_scoring=True,packed_key=candidate_key,
            retained_phase_mask=candidate_mask,phase_labels_containing_candidate=candidate_phase_labels,
            all_candidate_phase_labels_retained=all(candidate_mask&(1<<p) for p in candidate_phase_labels)),
        candidate_used_to_define_any_prior_or_selection=False,
        no_cells_removed=True,surviving_cells_are_not_compatibility_witnesses=True,
        actual_partial_exclusions_proved_here=False,global_recovery_proved=False,seconds=time.perf_counter()-started)
    if sha(path)!=bound_hash:raise ValueError('Phase survivors changed during diagnosis')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--summary',type=Path,default=HERE.parent/'ibex/global_magnitude/phase_full.json');p.add_argument('--output',type=Path,default=HERE/'phase_full_survivor_diagnostic.json');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=analyze(a.summary);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('retained_native_cells','retained_phase_cells','outside_zero_and_pair_tubes_native_cells','outside_zero_and_pair_tubes_phase_cells','candidate_retention','seconds')}),flush=True)
    print(json.dumps(result['noncollision_components']),flush=True)
