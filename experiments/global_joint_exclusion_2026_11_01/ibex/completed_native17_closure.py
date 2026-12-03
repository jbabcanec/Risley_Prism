"""Reuse completed native17 and LP selection with their full current closure.

The already checked112-file optical closure seeds the traversal. New native
and global-cover manifests extend it, including every nested path/hash map.
Completed arithmetic is a literal pinned lemma; no interval batch is rerun.
Every cold and warm access hashes the full resulting dependency set.
"""
from pathlib import Path
from copy import deepcopy
import json,hashlib,sys
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(HERE),str(BASE/'algebra')]
from check_sampled_sign_cones import decode
from linear_dual import digest
import numpy as np

PINS=(
 ('ibex/signed512_native512/certificate.json','025be32cc6d1c3fd3fcc1e25cd29f606646c3c0de910cf9120887dae4956ee24'),
 ('ibex/signed512_native512/certificate_controls.json','e74f321d21192a947900739bcb8770c999f6933b1cc4cecc8f8e755f973db69d'),
 ('ibex/signed512_native512/lp3/selection.json','88f594772dfae483e74c939375f38ae57904c0a9d43f896f56f01adcf16f9c82'),
 ('algebra/directed_magnitude_v6_proved/optical_certificate.json','f349f813a8c169ea2d7e2184f5314e6cc57c65f49ad7e53749a2b4f4f08c0357'),
 ('algebra/directed_signed_magnitude_v4_proved/optical_certificate.json','82a7415e77c5cfef4a266c24e88cc23107559cc0c52396e3ce80e8c8d18b05bc'),
 ('algebra/joint_later_cap_composition_controls.json','17a40924e42f31fd59f802bb4a3c7f1770782af5add6ae0d12147054e744ca16'))
_CACHE=None


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def resolve(name):return ROOT/str(name).replace('\\','/')
def check(closure):
    for name,h in closure.items():
        if sha(resolve(name))!=h:raise ValueError('Changed completed native dependency: '+name)


def current():
    global _CACHE
    if _CACHE is not None:
        check(_CACHE['bindings']);return deepcopy(_CACHE)
    for name,h in PINS:
        if sha(BASE/name)!=h:raise ValueError('Changed literal completed native/optical receipt')
    native=json.loads((BASE/PINS[0][0]).read_text());control=json.loads((BASE/PINS[1][0]).read_text())
    selected_raw=json.loads((BASE/PINS[2][0]).read_text());selected=decode(selected_raw)
    optical=json.loads((BASE/PINS[3][0]).read_text());signed=json.loads((BASE/PINS[4][0]).read_text())
    if (native['status']!='CERTIFIED_PARTIAL_GLOBAL_EXCLUSION' or native['excluded_label_count']!=17 or
        native['global_recovery_proved'] is not False or native['original18_native_scope_preserved_by_composed_necessary_bounds'] is not True or
        native['all_processed_contractions_freshly_executed'] is not True or control['status']!='PASS' or control['proof_sha256']!=PINS[0][1] or
        selected['native_certificate_sha256']!=PINS[0][1] or selected['native_controls_sha256']!=PINS[1][1] or
        selected['candidate_used'] is not False or selected['generating_truth_read'] is not False or selected['global_recovery_proved'] is not False):
        raise ValueError('Wrong completed native/selection scope')
    closure=dict(optical['artifact_hashes']);closure.update(signed['artifact_hashes']);check(closure)
    pending=[];visited=set()
    def add(name,h):
        name=str(resolve(name).relative_to(ROOT))
        if name in closure:
            if closure[name]!=h:raise ValueError('Conflicting completed dependency')
            return
        if sha(resolve(name))!=h:raise ValueError('Changed native manifest dependency: '+name)
        closure[name]=h
        if resolve(name).suffix.lower()=='.json':pending.append(name)
    def visit(value):
        if isinstance(value,dict):
            for key,v in value.items():
                if key.endswith('_hashes') and isinstance(v,dict):
                    for name,h in v.items():
                        if not isinstance(h,str) or len(h)!=64:raise ValueError('Malformed proof dependency map')
                        add(name,h)
                else:visit(v)
        elif isinstance(value,(list,tuple)):
            for v in value:visit(v)
    for name,h in PINS:add(str((BASE/name).relative_to(ROOT)),h)
    for value in (native,selected_raw,optical,signed):visit(value)
    while pending:
        name=pending.pop()
        if name in visited:continue
        visited.add(name);visit(json.loads(resolve(name).read_text()))
    add(str(Path(__file__).relative_to(ROOT)),sha(__file__))
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(record_path)!=native['original_record_sha256']:raise ValueError('Different native observations')
    record=json.loads(record_path.read_text())
    zero_path=BASE/'algebra/zero_face_order_bounds_verified/certificate.json';array_path=zero_path.with_name('bounds.npz')
    if str(zero_path.relative_to(ROOT)) not in closure or str(array_path.relative_to(ROOT)) not in closure:raise ValueError('Missing completed zero-face witnesses')
    zero=json.loads(zero_path.read_text())
    with np.load(array_path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
    retained={r['id']:r for r in native['retained_selected_boxes']}
    for cell in selected['cells']:
        row=retained[cell['id']]
        if (cell['native_key'],cell['phase'])!=(row['native_key'],row['phase']):raise ValueError('Relabelled retained native cell')
    for name in ('algebra/later_partial_lower_v1.py','ibex/first_face_upper_v7/cover60.jsonl','ibex/global_magnitude/signed512_full.trace.bin'):
        if str((BASE/name).relative_to(ROOT)) not in closure:raise ValueError('Missing transitive native proof dependency: '+name)
    check(closure)
    _CACHE=dict(record=record,zero=zero,arrays=arrays,cohort=selected,bindings=closure,dependency_binding=digest(closure),
        literal_completed_native_receipt=PINS[0][1],full_current_transitive_closure_checked=True)
    return deepcopy(_CACHE)
