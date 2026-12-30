"""Exact finite-cell diagnostics of the proved retained cover, no new exclusions.

Collision counts mean that CLOSED speed intervals touch N_i=+/-N_j; they do
not assert equality at a compatible point. Components are face-adjacent cells
of the speed projection within a fixed ordered wedge-sign label. Native prism
coordinates are never sorted or permuted. Neither truth nor candidate is read.
"""
from pathlib import Path
from fractions import Fraction as F
from itertools import permutations
import hashlib,json,time
import numpy as np
import verify_magnitude_phase_eighths as v

PROOF_SHA='66e20417e1428d7915a267d509f69eee07ea0089f26e6bb3334acfbaa0dc44d4'
PAIRS=((0,1),(0,2),(1,2))


def collision_masks(n,tolerance=F(0)):
    width=400*F(tolerance)
    if width.denominator!=1:raise ValueError('This diagnostic uses integral grid-unit tolerances')
    width=int(width);answer=[]
    for i,j in PAIRS:
        difference=n[:,i]-n[:,j];total=n[:,i]+n[:,j]
        same=(difference-1<=width)&(difference+1>=-width)
        opposite=(total<=width)&(total+2>=-width)
        answer.append((same,opposite))
    return answer


def counted(mask,weights):
    return dict(native_speed_cells=int(np.count_nonzero(mask)),phase_labels=int(weights[mask].sum(dtype=np.uint64)))


def run():
    start=time.perf_counter();path=v.BASE/'ibex/global_magnitude/phase_eighth_full.independent.json'
    if v.sha(path)!=PROOF_SHA:raise ValueError('Expected the actual completed eighth proof')
    proof=json.loads(path.read_text())
    for field in ('source_hashes','scan_input_hashes','scan_output_hashes'):v.check_hashes(proof[field])
    binary=v.BASE/'ibex/global_magnitude/phase_eighth_full.remaining.bin'
    data=np.fromfile(binary,dtype=np.dtype([('key','<u8'),('phase','<u4')],align=False))
    keys,weights=np.unique(data['key'],return_counts=True);weights=weights.astype(np.uint64)
    if len(data)!=proof['remaining_labelled_phase_grid_cells'] or len(keys)!=proof['remaining_native_grid_cells']:raise ValueError('Proof cardinality differs')
    category=np.column_stack(v.prior.coordinates(keys));n=category%2800-1400;wedge=category//2800
    names=[''.join('+' if bit else '-' for bit in row) for row in wedge]
    phase=np.column_stack((data['phase']&7,(data['phase']>>3)&7,(data['phase']>>6)&7))
    indices=np.searchsorted(keys,data['key']);phase_lo=np.full((len(keys),3),8,dtype=np.int64);phase_hi=np.full((len(keys),3),-1,dtype=np.int64)
    for j in range(3):np.minimum.at(phase_lo[:,j],indices,phase[:,j]);np.maximum.at(phase_hi[:,j],indices,phase[:,j])
    exact=collision_masks(n);flags=np.zeros(len(keys),dtype=np.uint8)
    for j,(same,opposite) in enumerate(exact):flags|=(same.astype(np.uint8)<<(2*j))|(opposite.astype(np.uint8)<<(2*j+1))
    near=[]
    for tolerance in (F(0),F(1,100),F(1,20),F(1,10)):
        masks=collision_masks(n,tolerance);union=np.zeros(len(keys),dtype=bool);pairs=[]
        for pair,(same,opposite) in zip(PAIRS,masks):
            union|=same|opposite;pairs.append(dict(physical_pair=[x+1 for x in pair],same_speed_touch=counted(same,weights),opposite_speed_touch=counted(opposite,weights),either_touch=counted(same|opposite,weights)))
        grid=int(400*tolerance);zero=np.any((n<=grid)&(n+1>=-grid),axis=1)
        near.append(dict(tolerance_hz=str(tolerance),any_pair_touch=counted(union,weights),no_pair_touch=counted(~union,weights),any_speed_touches_zero_band=counted(zero,weights),pairs=pairs))
    orthants=[]
    for name in sorted(set(names)):
        mask=np.array([x==name for x in names]);orthants.append(dict(ordered_wedge_signs=name,**counted(mask,weights),exact_collision_plane_touch=counted(mask&(flags!=0),weights)))
    signature=[]
    for code in sorted(set(map(int,flags))):signature.append(dict(collision_bitmask=code,**counted(flags==code,weights)))
    low=np.where((n<=0)&(n+1>=0),0,np.minimum(np.abs(n),np.abs(n+1)));high=np.maximum(np.abs(n),np.abs(n+1))
    rankings=[];certain=np.zeros(len(keys),dtype=bool)
    for perm in permutations(range(3)):
        mask=(low[:,perm[0]]>high[:,perm[1]])&(low[:,perm[1]]>high[:,perm[2]])
        certain|=mask;rankings.append(dict(strict_descending_abs_speed_physical_indices=[j+1 for j in perm],**counted(mask,weights)))
    rankings.append(dict(strict_order_ambiguous=True,**counted(~certain,weights)))
    descriptors=[tuple(map(int,np.r_[wedge[i],n[i]])) for i in range(len(keys))]
    lookup={desc:i for i,desc in enumerate(descriptors)}
    if len(lookup)!=len(keys):raise AssertionError('Native physical mapping lost uniqueness')
    unseen=set(lookup);components=[]
    while unseen:
        first=min(unseen);unseen.remove(first);stack=[first];members=[]
        while stack:
            cell=stack.pop();members.append(lookup[cell])
            for axis in range(3,6):
                for direction in (-1,1):
                    neighbor=list(cell);neighbor[axis]+=direction;neighbor=tuple(neighbor)
                    if neighbor in unseen:unseen.remove(neighbor);stack.append(neighbor)
        members=np.array(members,dtype=np.int64);first_i=int(members[0])
        components.append(dict(ordered_wedge_signs=names[first_i],native_speed_cells=len(members),phase_labels=int(weights[members].sum(dtype=np.uint64)),
            speed_projection_exact_hull_hz=[[str(F(int(n[members,j].min()),400)),str(F(int(n[members,j].max())+1,400))] for j in range(3)],
            phase_projection_exact_hull_degrees=[[str(F(-18)+F(9,2)*int(phase_lo[members,j].min())),str(F(-18)+F(9,2)*(int(phase_hi[members,j].max())+1))] for j in range(3)],
            touches_exact_pair_collision_native_cells=int(np.count_nonzero(flags[members])),
            touches_exact_pair_collision_phase_labels=int(weights[members][flags[members]!=0].sum(dtype=np.uint64)),
            example_native_key=int(keys[members].min())))
    components.sort(key=lambda item:(-item['phase_labels'],-item['native_speed_cells'],item['ordered_wedge_signs'],item['example_native_key']))
    assert sum(item['native_speed_cells'] for item in components)==len(keys)
    assert sum(item['phase_labels'] for item in components)==len(data)
    assert sum(item['native_speed_cells'] for item in orthants)==len(keys)
    assert sum(item['native_speed_cells'] for item in rankings)==len(keys)
    # Closed endpoint contact and sign-reflected collisions, with exact integer units.
    control=np.array([[0,1,4],[-1,-1,4],[1,-3,4],[1,3,8]],dtype=np.int64)
    same,opposite=collision_masks(control)[0]
    assert same.tolist()==[True,True,False,False] and opposite.tolist()==[False,True,True,False]
    return dict(schema='exact_retained_eighth_cover_diagnostics.v1',status='FINITE_COVER_DIAGNOSTIC',proof_sha256=PROOF_SHA,
        survivor_sha256=v.sha(binary),source_sha256=v.sha(Path(__file__)),native_speed_cells=len(keys),phase_labels=len(data),
        native_speed_width='1/400',native_phase_width_degrees='9/2',ordered_wedge_orthants=orthants,
        exact_collision_bit_order=['N1=N2','N1=-N2','N1=N3','N1=-N3','N2=N3','N2=-N3'],collision_signature_partition=signature,
        collision_and_zero_band_counts=near,strict_absolute_speed_order_partition=rankings,
        speed_projection_face_components=components,component_count=len(components),
        component_definition='Face-adjacent speed-grid projection within each ordered wedge-sign label; phase coordinates projected out. Corner-only contacts and cross-wedge zero faces are not merged.',
        closed_cell_touch_is_not_actual_parameter_equality=True,counts_do_not_measure_probability=True,
        remaining_cells_are_not_compatibility_witnesses=True,candidate_read=False,truth_read=False,
        new_exclusions_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-start)


if __name__=='__main__':
    output=v.BASE/'ibex/global_magnitude/phase_eighth_diagnostics.json'
    if output.exists():raise FileExistsError(output)
    report=run();output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','native_speed_cells','phase_labels','component_count','seconds')}),flush=True)
