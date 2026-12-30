"""Current first512 signed frontier with exact native angle/beam outer bounds.

Only proved necessary restrictions are composed. Ranking uses angle-volume
alone, leaves all unselected labels intact, and never reads a candidate.
The independent signed receipt must be pinned after its replay completes.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import argparse,json,sys

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import signed_native_selection as geometry
import verify_signed_amplitude_v4 as signed
import native_amplitude_angles_v2 as angles
import zero_face_full_beam_bounds as beam
import numpy as np
from linear_dual import digest
from check_sampled_sign_cones import decode,encode

ROOT=geometry.ROOT;BASE=geometry.BASE;sha=geometry.sha
native_cell=geometry.native_cell;outward=geometry.outward
SIGNED_SHA='64e861f4ac308aac1a665650058136483e5af2fde50d3d112abb92da1407f6f5'
ANGLE_SHA='d4d9e03d9608f4a5356e1d803505fbe00c2276b4bff758393d3e0d6e957c0a4f'
BEAM_SHA='fd737e4c81cb7d0c43deab159ae39de3252ef238ab33c28db68dca88169dcee4'
GEOMETRY_SOURCE_SHA='40edba01baab8a9f67d1bf6d52041564f98f0e6998dc1b630b93bf613f92d164'
_CACHE={}


def context():
    import current_later_native_context as current
    key,ctx=current.context()
    sources=dict(ctx['sources']);artifacts=dict(ctx['artifacts'])
    for p in (Path(__file__),Path(geometry.__file__)):
        sources[str(p.relative_to(ROOT))]=sha(p);artifacts[str(p.relative_to(ROOT))]=sha(p)
    if sha(Path(geometry.__file__))!=GEOMETRY_SOURCE_SHA:raise ValueError('Changed native cell decoder')
    ctx['sources']=sources;ctx['artifacts']=artifacts
    return digest(dict(sources=sources,artifacts=artifacts)),ctx


def build_selection(count=512):
    if type(count) is not int or not 1<=count<=79734:raise ValueError('Positive bounded native selection count required')
    key,ctx=context();cache_key=(key,count)
    if cache_key in _CACHE:return deepcopy(_CACHE[cache_key])
    # The complete all-parent beam lemma is pinned and its full current closure checked.
    if not angles.verify(ctx['grid']):
        raise ValueError('Exact angle or two-sided beam proof does not replay')
    state=np.fromfile(ctx['state_path'],dtype=signed.STATE_DTYPE)
    if ctx['state_path'].stat().st_size%60 or len(state)!=ctx['receipt']['remaining_labelled_phase_grid_cells'] or count>len(state):
        raise ValueError('Truncated frontier or oversized cohort')
    codes=state['key']*np.uint64(512)+state['phase']
    if np.any(state['key']>=64*1400**3) or np.any(state['phase']>=512) or np.any(codes[1:]<=codes[:-1]):
        raise ValueError('Invalid ordered current signed labels')
    lows=np.stack([state['a'+str(j)] for j in range(3)],axis=1)
    highs=np.stack([state['b'+str(j)] for j in range(3)],axis=1)
    lower,upper=angles.degree_indices(lows,highs,ctx['grid']);widths=upper-lower
    if np.any(widths<0) or np.any(widths>2304):raise ValueError('Invalid necessary native angle width')
    scores=np.prod(widths,dtype=np.int64,axis=1)
    order=sorted(range(len(state)),key=lambda i:(int(scores[i]),int(state[i]['key']),int(state[i]['phase'])))[:count]
    arrays=ctx['arrays'];beam_codes=arrays['key']*np.uint64(512)+arrays['phase']
    bl=arrays['beam_lower_eighth_degrees'];bu=arrays['beam_upper_eighth_degrees']
    if (bl.shape!=(len(beam_codes),2) or bu.shape!=(len(beam_codes),2) or bl.dtype.kind not in 'iu' or bu.dtype.kind not in 'iu' or
        np.any(beam_codes[1:]<=beam_codes[:-1]) or np.any(bl>bu) or np.any(bl < -200) or np.any(bu>200)):
        raise ValueError('Invalid exact whole-cover beam endpoints')
    cells=[]
    for cid,i in enumerate(order,1):
        native_key=int(state[i]['key']);phase=int(state[i]['phase']);full,categories=native_cell(native_key,phase);retained=list(full)
        for j,c in enumerate(categories):
            a,b=F(int(lower[i,j]),128),F(int(upper[i,j]),128);retained[3+j]=(a,b) if c>=700 else (-b,-a)
        at=int(np.searchsorted(beam_codes,codes[i]))
        if at==len(beam_codes) or beam_codes[at]!=codes[i]:raise ValueError('Current signed label absent from proved beam cover')
        for axis in (0,1):retained[14+axis]=(F(int(bl[at,axis]),8),F(int(bu[at,axis]),8))
        if any(not a<=c<=d<=b for (a,b),(c,d) in zip(full,retained)):raise ValueError('Necessary native box escaped original label')
        for j in (*range(3),*range(6,14),16,17):
            if retained[j]!=full[j]:raise ValueError('Unproved native nuisance restriction')
        retained=tuple(retained)
        cells.append(dict(id=cid,native_key=native_key,phase=phase,signed_row_index=i,
            angle_width_product_grid_units=int(scores[i]),native_speed_width=F(1,400),native_phase_width=F(9,2),
            amplitude_integer_bounds=tuple((int(lows[i,j]),int(highs[i,j])) for j in range(3)),
            absolute_angle_degree_indices=tuple((int(lower[i,j]),int(upper[i,j])) for j in range(3)),
            beam_lower_eighth_degrees=tuple(int(x) for x in bl[at]),beam_upper_eighth_degrees=tuple(int(x) for x in bu[at]),
            full_original_native_cell=full,exact_native_cell=retained,box=tuple(outward(p) for p in retained)))
    final,_=context()
    if final!=key:raise ValueError('A current native prerequisite changed during selection')
    result=dict(schema='verified_later384_256_signed_native_selection.v1',count=count,cells=cells,
        selection_rule='smallest exact product of three necessary angle-index widths; ties ordered native key then phase',
        completed_signed_receipt_sha256=SIGNED_SHA,angle_grid_sha256=ANGLE_SHA,two_sided_beam_receipt_sha256=BEAM_SHA,
        source_hashes=deepcopy(ctx['sources']),artifact_hashes=deepcopy(ctx['artifacts']),dependency_binding=key,
        input_surviving_labels=len(state),unselected_labels_retained=len(state)-count,
        original_native_unknowns=18,physical_prism_order_preserved=True,all_other_nuisance_priors_unchanged=True,
        amplitude_and_beam_changes_are_proved_necessary_outer_bounds=True,full_closed_speed_and_phase_labels_retained=True,
        unknown_angles_are_continuous=True,candidate_used_for_selection=False,generating_truth_read=False,
        selected_cells_are_not_compatibility_witnesses=True,no_new_exclusions_from_selection=True,global_recovery_proved=False)
    _CACHE[cache_key]=deepcopy(result);return deepcopy(result)


def verify_selection(selection):
    if not isinstance(selection,dict):raise ValueError('Selection object required')
    rebuilt=build_selection(selection.get('count'))
    if digest(selection)!=digest(rebuilt):raise ValueError('Current first512 native selection differs from complete reconstruction')
    return dict(status='VERIFIED_NECESSARY_NATIVE_SELECTION',count=rebuilt['count'],dependency_binding=rebuilt['dependency_binding'],
        completed_signed_receipt_sha256=SIGNED_SHA,two_sided_beam_receipt_sha256=BEAM_SHA,
        full_original_scope_preserved=True,all_unselected_labels_retained=True,global_recovery_proved=False)


def request_text(selection,count=None):return geometry.request_text(selection,count)


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=512);p.add_argument('--output',type=Path,default=HERE/'signed_later_native512');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    selected=build_selection(a.count);validation=verify_selection(selected);a.output.mkdir(parents=True)
    (a.output/'selection.json').write_text(json.dumps(selected,default=encode,indent=2)+'\n')
    for count in sorted({a.count,min(64,a.count)}):(a.output/f'requests{count}.tsv').write_text(request_text(selected,count),encoding='utf8',newline='\n')
    (a.output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(dict(status=validation['status'],count=a.count,selection_sha256=sha(a.output/'selection.json'),
        source_sha256=sha(__file__),global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
