"""Reintegrate the completed signed level path with a stronger terminal cap.

Lower bounds remain (0,0,10). The unchanged first/second caps, third lower
bound and the physical level path are completed lemmas with current full
ancestry checks. The new upper composition replays the new terminal proof.
No smaller RHS is inferred merely from the older directed inequality.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import directed_signed_output_magnitude_v2 as previous
import directed_output_magnitude_v5 as upper
from native_direction_caps import ROOT,HERE,plain,digest

ANCESTOR_PATH=HERE/'directed_signed_magnitude_v2_proved/optical_certificate.json'
ANCESTOR_SUMMARY=HERE/'directed_signed_magnitude_v2_proved/summary.json'
ANCESTOR_SHA='e1768d1560d8a51034ebdd38476766cfd211c4334443ff54bc476a0c0a1fcacb'
ANCESTOR_SUMMARY_SHA='314fa92c94f0a3d7eac4cb34c48b4d35ee15b4d1f09b909db8fac205f618b027'
ANCESTOR_GATE_SHA='e5f44aa74fd8193ef33aa3460fdd731a21c43e2eafe055d46b1e9e82ff4cd759'
LOWERS=(F(0),F(0),F(10));_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_key(record):
    stronger=upper.derive(record)
    pins=((ANCESTOR_PATH,ANCESTOR_SHA),(ANCESTOR_SUMMARY,ANCESTOR_SUMMARY_SHA),
          (Path(previous.__file__),ANCESTOR_GATE_SHA))
    if any(sha(p)!=h for p,h in pins):raise ValueError('Changed completed signed512 ancestor')
    old=json.loads(ANCESTOR_PATH.read_text());summary=json.loads(ANCESTOR_SUMMARY.read_text())
    old_key=previous.current_key(record)[0]
    if digest(previous.derive(record))!=digest(old):raise ValueError('Completed signed512 ancestor no longer reconstructs')
    if (summary['status']!='COMPLETE_SIGNED_FIRST512_OPTICAL_COMPOSITION' or
        summary['optical_certificate_sha256']!=ANCESTOR_SHA or summary['gate_source_sha256']!=ANCESTOR_GATE_SHA or
        summary['global_recovery_proved'] is not False or tuple(map(F,old['partial_lowers']))!=LOWERS):
        raise ValueError('Signed512 ancestor completion scope changed')
    for name in ('original_prior','output_strip_abs_upper','positive_order_certificate_binding',
                 'generic_strip_binding','qualified_samples_by_axis'):
        if digest(stronger[name])!=digest(old[name]):raise ValueError('Upper and signed scalar foundations disagree')
    if stronger['partial_certificate_bindings'][:2]!=old['partial_certificate_bindings'][:2]:
        raise ValueError('Unchanged first/second pointwise lemmas changed')
    artifacts=dict(old['artifact_hashes'])
    for name,h in stronger['artifact_hashes'].items():
        if name in artifacts and artifacts[name]!=h:raise ValueError('Conflicting signed proof artifact')
        artifacts[name]=h
    for p,h in pins:artifacts[str(p.relative_to(ROOT))]=h
    upper.checked_maps(old,artifacts);upper.checked_maps(stronger,artifacts)
    key=digest((record,stronger,old,old_key,artifacts,sha(Path(__file__)),sha(Path(upper.__file__))))
    return key,stronger,old,artifacts


def derive(record):
    key,stronger,old,artifacts=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    sources=dict(old['source_hashes'])
    for name,h in stronger['source_hashes'].items():
        if sha(ROOT/name)!=h or (name in sources and sources[name]!=h):raise ValueError('Conflicting signed optical source')
        sources[name]=h
    for p in (Path(__file__),Path(previous.__file__),Path(upper.__file__)):
        sources[str(p.relative_to(ROOT))]=sha(p)
    result=deepcopy(old)
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v3',source_hashes=sources,artifact_hashes=artifacts,
        partial_caps=upper.caps(),partial_lowers=LOWERS,partial_certificate_bindings=stronger['partial_certificate_bindings'],
        stronger_upper_certificate_binding=digest(stronger),signed_ancestor_receipt_sha256=ANCESTOR_SHA,
        signed_ancestor_summary_sha256=ANCESTOR_SUMMARY_SHA,
        previous_signed_ancestor_receipt_sha256=previous.OLD_SIGNED_SHA,
        terminal_complete_certificate_sha256=upper.TERMINAL_SHA,terminal_complete_controls_sha256=upper.TERMINAL_CONTROLS_SHA,
        new_complete_partial_face=2,new_partial_exact_leaf_replay_completed=True,
        reused_complete_partial_faces=(0,1),
        proof_route='Reintegrate the proved coordinate-monotone level path with unchanged first/second512, the newly replayed terminal upper cap and unchanged third-lower10',
        inference_from_old_signed_inequality_alone=False,necessary_signed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('new_known_complete_partial_face',None)
    if current_key(record)[0]!=key:raise ValueError('Stronger signed composition dependencies changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
