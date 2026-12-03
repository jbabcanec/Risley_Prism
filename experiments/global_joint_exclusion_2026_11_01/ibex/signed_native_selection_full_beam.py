"""Same frozen 512 labels with both proved zero-face beam endpoints.

This version composes the original continuous native scopes with necessary
angle and beam bounds. It does not rerank labels, assume calibration, or
discard any unselected label. The one-sided predecessor stays byte-preserved.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import argparse, json, sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import signed_native_selection as old
import zero_face_full_beam_bounds as beam
import numpy as np
from linear_dual import digest
from check_sampled_sign_cones import decode,encode

ROOT=old.ROOT;BASE=old.BASE;sha=old.sha;outward=old.outward;native_cell=old.native_cell
SIGNED_SHA=old.SIGNED_SHA
OLD_SELECTOR_SHA='40edba01baab8a9f67d1bf6d52041564f98f0e6998dc1b630b93bf613f92d164'
OLD_SELECTION_SHA='c6552c15e33c4f050d7652861075fd5b29f17c069da7a3c7ec15e2a9576a76e2'
BEAM_SHA='fd737e4c81cb7d0c43deab159ae39de3252ef238ab33c28db68dca88169dcee4'
OLD_SELECTION=HERE/'signed_native512/selection.json'
BEAM_PATH=BASE/'algebra/zero_face_full_beam_bounds_verified/certificate.json'
_CACHE={}


def context():
    # Enter every old signed/lower/zero/angle prerequisite even on cache hits.
    old_key,old_context=old.context()
    if sha(old.__file__)!=OLD_SELECTOR_SHA or sha(OLD_SELECTION)!=OLD_SELECTION_SHA:
        raise ValueError('Frozen matched selection changed')
    selected=decode(json.loads(OLD_SELECTION.read_text()))
    if selected['dependency_binding']!=old_key or selected['count']!=512:
        raise ValueError('Old native selection does not match current complete ancestry')
    if sha(BEAM_PATH)!=BEAM_SHA:raise ValueError('Unrecognized completed two-sided beam proof')
    proof=json.loads(BEAM_PATH.read_text());record=old_context['record']
    # The predecessor receipt itself is pinned by the new theorem. This call
    # refreshes every transitive optical/global-cover source and artifact.
    _,_,ancestor_artifacts=beam.completed_zero_receipt(record)
    for field in ('source_hashes','artifact_hashes'):old.signed.hashes(proof[field])
    if (proof['status']!='CERTIFIED_NECESSARY_NATIVE_BOUNDS' or
        proof['all_parent_labels_retained'] is not True or proof['removed_labels']!=0 or
        proof['all18_unknown'] is not True or proof['global_recovery_proved'] is not False):
        raise ValueError('Two-sided beam proof has the wrong scope')
    array_path=BEAM_PATH.with_name('bounds.npz')
    with np.load(array_path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    if beam.old.array_digest(arrays)!=proof['output_array_binding']:
        raise ValueError('Two-sided beam arrays changed')
    sources=dict(old_context['sources']);sources.update(proof['source_hashes'])
    sources[str(Path(__file__).relative_to(ROOT))]=sha(__file__)
    artifacts=dict(old_context['artifacts']);artifacts.update(ancestor_artifacts);artifacts.update(proof['artifact_hashes'])
    for p in (OLD_SELECTION,BEAM_PATH,array_path):artifacts[str(p.relative_to(ROOT))]=sha(p)
    key=digest(dict(sources=sources,artifacts=artifacts))
    return key,dict(old_selection=selected,record=record,beam=proof,arrays=arrays,sources=sources,artifacts=artifacts)


def build_selection(count=512):
    if type(count) is not int or count!=512:raise ValueError('This matched protocol requires the same frozen 512 labels')
    key,ctx=context()
    if key in _CACHE:return deepcopy(_CACHE[key])
    old.verify_selection(ctx['old_selection'])
    if not beam.verify(ctx['record'],ctx['beam'],ctx['arrays']):
        raise ValueError('Exact two-sided native beam proof replay failed')
    selected=deepcopy(ctx['old_selection']);arrays=ctx['arrays']
    codes=arrays['key']*np.uint64(512)+arrays['phase']
    lows=arrays['beam_lower_eighth_degrees'];highs=arrays['beam_upper_eighth_degrees']
    if (lows.shape!=(len(codes),2) or highs.shape!=(len(codes),2) or
        lows.dtype.kind not in 'iu' or highs.dtype.kind not in 'iu' or
        np.any(codes[1:]<=codes[:-1]) or np.any(lows>highs) or np.any(lows < -200) or np.any(highs>200)):
        raise ValueError('Invalid exact two-sided beam array')
    for cell in selected['cells']:
        label=np.uint64(cell['native_key'])*np.uint64(512)+np.uint64(cell['phase'])
        at=int(np.searchsorted(codes,label))
        if at==len(codes) or codes[at]!=label:raise ValueError('Matched label missing from whole beam cover')
        prior=tuple(tuple(map(F,p)) for p in cell['full_original_native_cell'])
        before=tuple(tuple(map(F,p)) for p in cell['exact_native_cell']);after=list(before)
        for axis in (0,1):
            lo,hi=F(int(lows[at,axis]),8),F(int(highs[at,axis]),8)
            after[14+axis]=(max(before[14+axis][0],lo),min(before[14+axis][1],hi))
        if any(not a<=c<=d<=b for (a,b),(c,d) in zip(prior,after)):
            raise ValueError('Necessary beam intersection escaped original cell or became empty')
        if any(after[j]!=before[j] for j in (*range(14),16,17)):
            raise ValueError('Two-sided beam extension changed another coordinate')
        cell['one_sided_necessary_native_cell']=before
        cell['beam_lower_eighth_degrees']=tuple(int(x) for x in lows[at])
        cell['beam_upper_eighth_degrees']=tuple(int(x) for x in highs[at])
        cell['exact_native_cell']=tuple(after);cell['box']=tuple(outward(p) for p in after)
    selected.update(schema='verified_signed_amplitude_two_sided_native_selection.v1',
        predecessor_selection_sha256=OLD_SELECTION_SHA,two_sided_beam_receipt_sha256=BEAM_SHA,
        same_selected_labels_and_order_as_one_sided_control=True,both_native_beam_coordinates_use_proved_outer_bounds=True,
        source_hashes=deepcopy(ctx['sources']),artifact_hashes=deepcopy(ctx['artifacts']),dependency_binding=key)
    final,_=context()
    if final!=key:raise ValueError('A full native-selection dependency changed during two-sided replay')
    _CACHE[key]=deepcopy(selected);return deepcopy(selected)


def verify_selection(selection):
    if not isinstance(selection,dict):raise ValueError('Selection object required')
    rebuilt=build_selection(selection.get('count'))
    if digest(selection)!=digest(rebuilt):raise ValueError('Two-sided native selection differs from complete reconstruction')
    return dict(status='VERIFIED_NECESSARY_NATIVE_SELECTION',count=512,dependency_binding=rebuilt['dependency_binding'],
        predecessor_selection_sha256=OLD_SELECTION_SHA,completed_signed_receipt_sha256=SIGNED_SHA,
        two_sided_beam_receipt_sha256=BEAM_SHA,same_labels_preserved=True,full_original_scope_preserved=True,
        all_unselected_labels_retained=True,global_recovery_proved=False)


def request_text(selection,count=None):return old.request_text(selection,count)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=HERE/'signed_native512_full_beam');a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    selected=build_selection();validation=verify_selection(selected);a.output.mkdir(parents=True)
    (a.output/'selection.json').write_text(json.dumps(selected,default=encode,indent=2)+'\n')
    for count in (512,64):(a.output/f'requests{count}.tsv').write_text(request_text(selected,count),encoding='utf8',newline='\n')
    (a.output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    print(json.dumps(dict(status=validation['status'],count=512,selection_sha256=sha(a.output/'selection.json'),
        source_sha256=sha(__file__),global_recovery_proved=False)),flush=True)


if __name__=='__main__':main()
