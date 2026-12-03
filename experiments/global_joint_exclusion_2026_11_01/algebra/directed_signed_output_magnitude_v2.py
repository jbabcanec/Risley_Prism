"""Reintegrate the proved signed level path with upper caps(512,512,512).

Lower bounds(0,0,10), the generic-strip level path and all unchanged positive
lemmas come from the pinned completed signed receipt. The first512 pointwise
cap comes from its independently COMPLETED exact leaf receipt, with every
current native/source/artifact binding checked by the new upper composition.
Neither the937891 first-upper leaves nor the unchanged third-lower leaves are
repeated here. No self-declared completion flag can enable the pending first
receipt. The signed inequality is obtained by integration with the newly
available pointwise upper cap, not by weakening an old RHS algebraically.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import directed_signed_output_magnitude as previous
import directed_output_magnitude_v4 as upper
from native_direction_caps import ROOT,HERE,plain,digest

OLD_SIGNED_PATH=HERE/'directed_signed_magnitude_proved/optical_certificate.json'
OLD_SIGNED_SUMMARY=HERE/'directed_signed_magnitude_proved/summary.json'
OLD_SIGNED_SHA='c5f09cdf06b1e9ba00d77b20cad9ec065288ed15d0f73a16fc65619e05f72111'
OLD_SUMMARY_SHA='abe0f5fe0ca702a07fb90b86c9e0293e8c615cdecac1a16f5ae572f8fc891d15'
OLD_GATE_SHA='aaaf7c81c65f0b4a03d5b55cc3bcd3959e765125b7d6c5c62badb1fd323a77b6'
LOWER_PATH=HERE/'third_partial_lower10_v1.json'
LOWER_SHA='30e140c4be44def59482957586c1b81535af06603f257e6882df9ec70c299521'
CAPS=upper.CAPS;LOWERS=(F(0),F(0),F(10));_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_signed_ancestor(record):
    if (sha(OLD_SIGNED_PATH)!=OLD_SIGNED_SHA or sha(OLD_SIGNED_SUMMARY)!=OLD_SUMMARY_SHA or
        sha(Path(previous.__file__))!=OLD_GATE_SHA or sha(LOWER_PATH)!=LOWER_SHA):raise ValueError('Changed completed signed ancestor')
    old=json.loads(OLD_SIGNED_PATH.read_text());summary=json.loads(OLD_SIGNED_SUMMARY.read_text());lower=json.loads(LOWER_PATH.read_text())
    old_key,old_upper,_,artifacts=previous.current_key(record,lower)
    if (old['schema']!='verified_signed_scalar_output_magnitude.v1' or old['record_binding']!=digest(record) or
        tuple(map(F,old['partial_caps']))!=(F(1024),F(512),F(512)) or tuple(map(F,old['partial_lowers']))!=LOWERS or
        old['necessary_signed_magnitude_proved'] is not True or old['global_recovery_proved'] is not False or
        old['third_lower_certificate_binding']!=digest(lower) or old['upper_optical_receipt_sha256']!=previous.UPPER_SHA):
        raise ValueError('Signed ancestor scope changed')
    if (summary['status']!='COMPLETE_SIGNED_DIRECTED_OPTICAL_BOUND' or summary['optical_certificate_sha256']!=OLD_SIGNED_SHA or
        summary['gate_source_sha256']!=OLD_GATE_SHA or summary['third_lower_certificate_sha256']!=LOWER_SHA or
        summary['third_lower_certificate_binding']!=digest(lower) or summary['new_lower_verified_by_complete_exact_adapter'] is not True or
        summary['global_recovery_proved'] is not False):raise ValueError('Signed ancestor completion receipt changed')
    for name in ('original_prior','output_strip_abs_upper','positive_order_certificate_binding','generic_strip_binding','qualified_samples_by_axis'):
        if digest(old[name])!=digest(old_upper[name]):raise ValueError('Signed ancestor scalar foundations changed')
    previous.upper_gate.check_hashes(old,artifacts);previous.upper_gate.check_hashes(lower,artifacts)
    artifacts.update({str(OLD_SIGNED_PATH.relative_to(ROOT)):OLD_SIGNED_SHA,str(OLD_SIGNED_SUMMARY.relative_to(ROOT)):OLD_SUMMARY_SHA,
        str(LOWER_PATH.relative_to(ROOT)):LOWER_SHA})
    return old,old_key,artifacts


def current_key(record):
    stronger=upper.derive(record)  # fails closed while the first receipt is pending
    old,old_key,artifacts=verified_signed_ancestor(record)
    for name in ('original_prior','output_strip_abs_upper','positive_order_certificate_binding','generic_strip_binding','qualified_samples_by_axis'):
        if digest(stronger[name])!=digest(old[name]):raise ValueError('Stronger upper has another scalar domain')
    previous.upper_gate.check_hashes(stronger,artifacts)
    return digest((record,stronger,old,old_key,artifacts,sha(Path(__file__)))),stronger,old,artifacts


def derive(record):
    key,stronger,old,artifacts=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    sources=dict(old['source_hashes'])
    for name,value in stronger['source_hashes'].items():
        if sha(ROOT/name)!=value or (name in sources and sources[name]!=value):raise ValueError('Signed and upper source versions disagree')
        sources[name]=value
    sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    result=deepcopy(old)
    for name in ('new_complete_partial_face','new_partial_adapter_schema','new_partial_exact_leaf_replay_required',
                 'third_lower_full_arithmetic_replay_required','ancestor_optical_receipt_sha256','ancestor_summary_sha256',
                 'ancestor_partial_certificate_bindings','upper_optical_receipt_sha256','upper_summary_sha256'):
        result.pop(name,None)
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v2',source_hashes=sources,artifact_hashes=artifacts,
        partial_caps=CAPS,partial_lowers=LOWERS,partial_certificate_bindings=stronger['partial_certificate_bindings'],
        stronger_upper_certificate_binding=digest(stronger),signed_ancestor_receipt_sha256=OLD_SIGNED_SHA,
        ancestor_upper_optical_receipt_sha256=previous.UPPER_SHA,
        signed_ancestor_summary_sha256=OLD_SUMMARY_SHA,first_complete_arithmetic_receipt_sha256=upper.first.FIRST_RECEIPT_SHA,
        first_complete_controls_sha256=upper.first.FIRST_CONTROLS_SHA,
        third_lower_certificate_sha256=LOWER_SHA,third_lower_full_arithmetic_replay_previously_completed=True,
        unchanged_leaf_arithmetic_repeated_in_this_composition=False,
        reused_complete_partial_faces=(1,2),new_known_complete_partial_face=0,
        proof_route='Reintegrate the already proved coordinate-monotone level path using completed first512, unchanged second/third512 and unchanged third-lower10 pointwise lemmas',
        inference_from_old_signed_inequality_alone=False,necessary_signed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    if current_key(record)[0]!=key:raise ValueError('Signed512 composition dependencies changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
