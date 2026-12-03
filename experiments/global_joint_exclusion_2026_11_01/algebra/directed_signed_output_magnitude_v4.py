"""Signed level-path composition using complete caps(512,384,256).

The completed signed512 ancestor supplies the level path and lower(0,0,10).
The upper-v6 context supplies the completed later-face cap lemmas and checks
their entire current dependency closure. Integrating those pointwise bounds
along the unchanged coordinate-monotone path proves the new signed bound.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import directed_output_magnitude_v6 as upper
from native_direction_caps import ROOT,plain,digest

LOWERS=(F(0),F(0),F(10));_VERIFIED={}


def current_key(record):
    stronger=upper.derive(record);_,context=upper.current_key(record);old=context['ancestor_signed']
    for name in ('original_prior','output_strip_abs_upper','positive_order_certificate_binding','generic_strip_binding','qualified_samples_by_axis'):
        if digest(stronger[name])!=digest(old[name]):raise ValueError('Signed and upper domains differ')
    if (tuple(map(F,old['partial_lowers']))!=LOWERS or
        stronger['partial_certificate_bindings'][0]!=old['partial_certificate_bindings'][0]):
        raise ValueError('Unchanged signed lower/first proof changed')
    own_hash=upper.completed.sha(Path(__file__))
    return digest((record,stronger,context['closure_binding'],own_hash)),stronger,old,context


def derive(record):
    key,stronger,old,context=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    sources=dict(old['source_hashes'])
    for name,h in stronger['source_hashes'].items():
        if name in sources and sources[name]!=h:raise ValueError('Conflicting signed optical source')
        sources[name]=h
    own=str(Path(__file__).relative_to(ROOT));sources[own]=upper.completed.sha(Path(__file__))
    artifacts=dict(context['closure']);artifacts[own]=sources[own]
    result=deepcopy(old)
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v4',source_hashes=sources,artifact_hashes=artifacts,
        partial_caps=upper.CAPS,partial_lowers=LOWERS,partial_certificate_bindings=stronger['partial_certificate_bindings'],
        stronger_upper_certificate_binding=digest(stronger),signed_ancestor_receipt_sha256=upper.completed.SIGNED_SHA,
        previous_signed_ancestor_receipt_sha256=upper.completed.signed.OLD_SIGNED_SHA,
        new_completed_partial_receipts=context['new_completed_partial_receipts'],current_dependency_closure_binding=digest(artifacts),
        reused_complete_partial_faces=(0,),new_known_complete_partial_faces=(1,2),
        all_current_nested_dependency_hashes_rechecked=True,unchanged_pointwise_leaf_arithmetic_repeated=False,
        proof_route='Reintegrate the proved coordinate-monotone level path with completed upper(512,384,256) and unchanged lower(0,0,10)',
        inference_from_old_signed_inequality_alone=False,necessary_signed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('new_known_complete_partial_face',None)
    if current_key(record)[0]!=key:raise ValueError('Signed later-cap composition inputs changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
