"""Exact matched scope checks, separate from the full theorem replay."""
from pathlib import Path
from fractions import Fraction as F
import json
import signed_native_selection_full_beam as native
import numpy as np

HERE=Path(__file__).resolve().parent;D=HERE/'signed_native512_full_beam'


def check(old,new,arrays):
    if old['count']!=512 or new['count']!=512 or len(old['cells'])!=512 or len(new['cells'])!=512:
        raise ValueError('Complete matched512 labels required')
    lookup={(int(k),int(p)):i for i,(k,p) in enumerate(zip(arrays['key'],arrays['phase']))}
    if len(lookup)!=len(arrays['key']):raise ValueError('Duplicate beam labels')
    for a,b in zip(old['cells'],new['cells']):
        for field in ('id','native_key','phase','full_original_native_cell','absolute_angle_degree_indices'):
            if a[field]!=b[field]:raise ValueError('Changed native identity or original scope')
        i=lookup[(b['native_key'],b['phase'])]
        expected=[tuple(map(F,p)) for p in a['exact_native_cell']]
        for axis in (0,1):
            lower=F(int(arrays['beam_lower_eighth_degrees'][i,axis]),8)
            upper=F(int(arrays['beam_upper_eighth_degrees'][i,axis]),8)
            expected[14+axis]=(max(expected[14+axis][0],lower),min(expected[14+axis][1],upper))
        if any(x>y for x,y in expected):raise ValueError('Unexpected empty matched beam cell')
        if expected!=[tuple(map(F,p)) for p in b['exact_native_cell']]:raise ValueError('Native endpoints differ from proved intersection')
        if [native.outward(p) for p in expected]!=[tuple(p) for p in b['box']]:raise ValueError('Inward or changed binary request')
    if new['unselected_labels_retained']!=old['unselected_labels_retained'] or new['global_recovery_proved'] is not False:
        raise ValueError('Changed implicit complement or false recovery claim')


def main():
    old=native.decode(json.loads(native.OLD_SELECTION.read_text()))
    new=native.decode(json.loads((D/'selection.json').read_text()))
    if native.sha(native.OLD_SELECTION)!=native.OLD_SELECTION_SHA:raise ValueError('Frozen matched predecessor changed')
    with np.load(native.BEAM_PATH.with_name('bounds.npz'),allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    check(old,new,arrays)
    from copy import deepcopy
    def replace_coordinate(x,field,j,pair):
        rows=list(x['cells'][0][field]);rows[j]=tuple(pair);x['cells'][0][field]=tuple(rows)
    corruptions=(('wrong_key',lambda x:x['cells'][0].update(native_key=x['cells'][0]['native_key']^1)),
        ('nuisance_restriction',lambda x:replace_coordinate(x,'exact_native_cell',12,(F(51),F(200)))),
        ('wrong_beam',lambda x:replace_coordinate(x,'exact_native_cell',14,(F(-8),F(10)))),
        ('inward_request',lambda x:replace_coordinate(x,'box',0,(float(x['cells'][0]['box'][0][0])+1e-5,x['cells'][0]['box'][0][1]))),
        ('missing_label',lambda x:x.update(cells=x['cells'][:-1])),
        ('false_global',lambda x:x.update(global_recovery_proved=True)))
    rejected=[]
    for name,mutate in corruptions:
        changed=deepcopy(new);mutate(changed)
        try:check(old,changed,arrays)
        except (ValueError,KeyError):rejected.append(name)
        else:raise AssertionError('Accepted corrupted matched scope: '+name)
    result=dict(status='PASS',all512_exact_matched_label_and_beam_intersections=True,
        all_other_native_intervals_preserved=True,all_binary_requests_outward=True,
        negative_controls=rejected,selection_sha256=native.sha(D/'selection.json'),
        selector_source_sha256=native.sha(native.__file__),controls_source_sha256=native.sha(__file__),
        scientific_prerequisites_replayed_by_selection_builder=True,these_controls_do_not_replace_theorem_replay=True,
        global_recovery_proved=False)
    (D/'geometry_controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
