"""Necessary native unions grouped by the original .01Hz speed/sign cells.

Each member keeps its independently proved amplitude and beam bounds. The
hull is only a search root; the complete closed member union remains an
explicit necessary constraint. No candidate or generating truth is read.
"""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
import sys,json,argparse
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE),str(BASE/'algebra')]
import risley_lattice.validated_arithmetic
import current_second_lower10_context as current
import signed_native_selection as geometry
import native_amplitude_angles_v2 as angles
from linear_dual import digest
from check_sampled_sign_cones import encode,decode
import numpy as np
_CACHE={}


def native_cell_from_prior(key,phase,prior):
    """Same closed integer cell decoder with the exact prior exported once."""
    if type(key) is not int or not 0<=key<64*1400**3 or type(phase) is not int or not 0<=phase<512:raise ValueError('Invalid native member label')
    cell=list(prior);coarse=key//64;first=(key//8)%8;second=key%8
    categories=(coarse//1400**2,(coarse//1400)%1400,coarse%1400)
    for j,c in enumerate(categories):
        n=4*(c%700-350)+2*((first>>j)&1)+((second>>j)&1)
        cell[j]=(F(n,400),F(n+1,400));cell[3+j]=(F(-18),F(0)) if c<700 else (F(0),F(18))
        p=(phase>>(3*j))&7;cell[6+j]=(F(-18)+F(9*p,2),F(-18)+F(9*(p+1),2))
    return tuple(cell),categories


def build(count=4):
    if type(count) is not int or not 1<=count<=116:raise ValueError('Bounded native group count required')
    ctx=current.context();bindings=dict(ctx['bindings']);grid_path=BASE/'algebra/native_amplitude_angle_grid_v2.json'
    array_path=BASE/'algebra/zero_face_full_beam_bounds_verified/bounds.npz'
    pins=((grid_path,'d4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f'),
          (array_path,'0ab306160f846fc5eaf81efa6d69c7ed7a85fb3a92779680d0d93f56e2e8713d'))
    for path,pin in pins:
        if current.completed.sha(path)!=pin or bindings.get(str(path.relative_to(ROOT)))!=pin:raise ValueError('Necessary angle/beam artifact absent from completed closure')
    for path in (Path(__file__),Path(geometry.__file__),Path(angles.__file__)):
        bindings[str(path.relative_to(ROOT))]=current.completed.sha(path)
    key=digest((bindings,count))
    if key in _CACHE:current.completed.check(bindings);return deepcopy(_CACHE[key])
    grid=json.loads(grid_path.read_text())
    if not angles.verify(grid):raise ValueError('Angle endpoint proof failed')
    with np.load(array_path,allow_pickle=False) as archive:arrays={k:archive[k].copy() for k in archive.files}
    state=ctx['states'];lows=np.stack([state['a'+str(j)] for j in range(3)],axis=1);highs=np.stack([state['b'+str(j)] for j in range(3)],axis=1)
    lower,upper=angles.degree_indices(lows,highs,grid);codes=ctx['codes']
    beam_codes=arrays['key']*np.uint64(512)+arrays['phase'];at=np.searchsorted(beam_codes,codes)
    if np.any(at>=len(beam_codes)) or np.any(beam_codes[at]!=codes):raise ValueError('Missing full-parent beam member')
    beam_lo=arrays['beam_lower_eighth_degrees'][at];beam_hi=arrays['beam_upper_eighth_degrees'][at]
    roots=state['key']//np.uint64(64);unique=np.unique(roots);rank=[]
    for root in unique:
        ids=np.flatnonzero(roots==root);p=state['phase'][ids];phase_widths=[int(((p>>(3*j))&7).max()-((p>>(3*j))&7).min()+1) for j in range(3)]
        angle_widths=upper[ids].max(axis=0)-lower[ids].min(axis=0)
        score=F(int(np.prod(angle_widths,dtype=np.int64))*int(np.prod(phase_widths)),len(ids))
        # Test nontrivial groups first; the ordering has no evidentiary role.
        rank.append((len(ids)<32,score,int(root),ids))
    rank.sort(key=lambda r:r[:3]);groups=[]
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in geometry.export_prior()['coordinates'])
    for gid,(_,score,root,ids) in enumerate(rank[:count],1):
        members=[]
        for i in ids:
            native_key=int(state[i]['key']);phase=int(state[i]['phase']);full,categories=native_cell_from_prior(native_key,phase,prior);necessary=list(full)
            for j,category in enumerate(categories):
                a,b=F(int(lower[i,j]),128),F(int(upper[i,j]),128)
                necessary[3+j]=(a,b) if category>=700 else (-b,-a)
            for axis in (0,1):necessary[14+axis]=(F(int(beam_lo[i,axis]),8),F(int(beam_hi[i,axis]),8))
            if any(not a<=c<=d<=b for (a,b),(c,d) in zip(full,necessary)):raise ValueError('Necessary member escaped its original closed label')
            members.append(dict(native_key=native_key,phase=phase,box=tuple(geometry.outward(pair) for pair in necessary)))
        hull=tuple((min(F(m['box'][j][0]) for m in members),max(F(m['box'][j][1]) for m in members)) for j in range(18))
        groups.append(dict(id=gid,coarse_root=root,member_count=len(members),score=score,members=members,
            box=tuple(geometry.outward(pair) for pair in hull)))
    current.completed.check(bindings)
    result=dict(schema='current_lower10_original_speed_sign_native_groups.v1',groups=groups,count=count,
        total_current_labels=len(state),total_coarse_groups=len(unique),input_and_source_hashes=bindings,dependency_binding=digest(bindings),
        completed_signed_receipt_sha256=current.SCAN_SHA,each_member_preserves_full_original_label_via_necessary_bounds=True,
        group_hulls_enclose_every_member=True,unselected_groups_retained=True,no_labels_removed_by_selection=True,
        original_unknown_parameters=18,candidate_read=False,generating_truth_read=False,global_recovery_proved=False)
    _CACHE[key]=deepcopy(result);return deepcopy(result)


def verify(proof):return digest(build(proof['count']))==digest(proof)


def union_text(group):
    return 'RISLEY_IBEX_UNION_V1 '+str(len(group['members']))+'\n'+''.join(str(i)+' '+' '.join(float(v).hex() for pair in m['box'] for v in pair)+'\n' for i,m in enumerate(group['members'],1))


def root_text(group):return 'RISLEY_IBEX_FRONTIER_V1 1000 1\n'+str(group['id'])+' '+' '.join(float(v).hex() for pair in group['box'] for v in pair)+'\n'


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=4);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    proof=build(a.count);assert verify(proof);a.output.mkdir()
    (a.output/'selection.json').write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    for group in proof['groups']:
        (a.output/f"group_{group['id']}.tsv").write_text(root_text(group),encoding='utf8',newline='\n')
        (a.output/f"group_{group['id']}.union.tsv").write_text(union_text(group),encoding='utf8',newline='\n')
    print(json.dumps(dict(groups=count,members=[g['member_count'] for g in proof['groups']],total_coarse_groups=proof['total_coarse_groups'],selection_sha256=current.completed.sha(a.output/'selection.json'))),flush=True)


if __name__=='__main__':main()
