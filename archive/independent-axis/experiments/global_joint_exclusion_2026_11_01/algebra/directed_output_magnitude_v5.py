"""Versioned physical-path composition with a newly verified terminal cap.

The two unchanged 512 caps are completed lemmas, identified by literal
receipts and reconstructed current native/source/artifact bindings. The new
third cap is independently replayed on every leaf once before caching. The
directed inequality follows by reintegrating the same proved physical path.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import directed_output_magnitude_v4 as previous
import later_partial_upper_target_v2_certificate as terminal
from native_direction_caps import ROOT,HERE,plain,digest

ANCESTOR_PATH=HERE/'directed_magnitude_v4_proved/optical_certificate.json'
ANCESTOR_SUMMARY=HERE/'directed_magnitude_v4_proved/summary.json'
ANCESTOR_SHA='84114e13c6706c41f21f6f6e43810c261646d6cbc3ecaa8f31539b1eef4f3f19'
ANCESTOR_SUMMARY_SHA='739f857a8aae1842b3f036fd910d87cde93594da33057fb5e4d194b0fa6a413d'
ANCESTOR_GATE_SHA='91024a74f42de689f896ad3f1d1b983752eb41770a5d1f95b625ef3e37cbf02c'
# These literal pins identify the independently observed complete 305-leaf
# exact replay and its serialized/AD/tamper controls, never a partial search.
TERMINAL_PATH=HERE/'third_partial_upper_256_v5_checkpoint_01.json'
TERMINAL_CONTROLS=HERE/'third_partial_upper_256_v5_controls.json'
TERMINAL_SHA='3a6bd6c43834754f37b3811fc3d66117dd1ef59eff2536b19246c0744c2621c3'
TERMINAL_CONTROLS_SHA='5eb0dd5d52b3a111eac3f35f9aa13a2947eb18dc83e750bd805065c6b21073bb'
TERMINAL_CAP=F(256)
_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def caps():
    if TERMINAL_CAP is None:raise ValueError('New terminal cap has not been pinned')
    return F(512),F(512),F(TERMINAL_CAP)


def checked_maps(certificate,artifacts):
    previous.previous.upper_gate.check_hashes(certificate,artifacts)


def current_key(record):
    if any(v is None for v in (TERMINAL_PATH,TERMINAL_CONTROLS,
                               TERMINAL_SHA,TERMINAL_CONTROLS_SHA,TERMINAL_CAP)):
        raise ValueError('New terminal complete proof has not been pinned')
    expected_caps=caps()
    pins=((ANCESTOR_PATH,ANCESTOR_SHA),(ANCESTOR_SUMMARY,ANCESTOR_SUMMARY_SHA),
          (Path(previous.__file__),ANCESTOR_GATE_SHA),(TERMINAL_PATH,TERMINAL_SHA),
          (TERMINAL_CONTROLS,TERMINAL_CONTROLS_SHA))
    if any(sha(p)!=h for p,h in pins):raise ValueError('Changed complete optical input receipt')
    old=json.loads(ANCESTOR_PATH.read_text());summary=json.loads(ANCESTOR_SUMMARY.read_text())
    old_key=previous.current_key(record)[0]
    if digest(previous.derive(record))!=digest(old):raise ValueError('Completed upper ancestor no longer reconstructs')
    if (summary['optical_certificate_sha256']!=ANCESTOR_SHA or summary['gate_source_sha256']!=ANCESTOR_GATE_SHA or
        summary['status']!='COMPLETE_FIRST512_OPTICAL_COMPOSITION' or summary['global_recovery_proved'] is not False):
        raise ValueError('Wrong ancestor completion receipt')
    child=json.loads(TERMINAL_PATH.read_text());controls=json.loads(TERMINAL_CONTROLS.read_text())
    if (child['face_index']!=2 or F(child['uniform_partial_upper'])!=expected_caps[2] or
        child['complete'] is not True or child['pending_cells']!=0 or child['pending'] or
        child['all_physical_scalar_states_in_output_strip'] is not True or child['global_recovery_proved'] is not False):
        raise ValueError('Wrong terminal pointwise scope')
    basis=terminal.basis(record,2,child['bits'],expected_caps[2])
    if any(digest(child[k])!=digest(v) for k,v in basis.items()):raise ValueError('Changed terminal native foundation')
    if (controls['certificate_sha256']!=TERMINAL_SHA or controls['serialized_complete_arithmetic_replay'] is not True or
        controls['pending_cells']!=0 or F(controls['uniform_partial_upper'])!=expected_caps[2] or
        controls['original_native_prior_and_generic_output_strip_preserved'] is not True or controls['global_recovery_proved'] is not False):
        raise ValueError('Terminal proof controls do not match')
    if (digest(child['original_prior'])!=digest(old['original_prior']) or
        F(child['output_strip_abs_upper'])!=F(old['output_strip_abs_upper']) or child['record_binding']!=digest(record)):
        raise ValueError('Terminal cap and optical ancestor have different domains')
    artifacts=dict(old['artifact_hashes'])
    for p,h in pins:artifacts[str(p.relative_to(ROOT))]=h
    checked_maps(old,artifacts);checked_maps(child,artifacts)
    key=digest((record,old_key,old,child,basis,controls,artifacts,sha(Path(__file__)),sha(Path(terminal.__file__))))
    return key,old,child,artifacts


def derive(record):
    key,old,child,artifacts=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    if not terminal.verify(record,child):raise ValueError('New terminal complete arithmetic replay failed')
    sources=dict(old['source_hashes'])
    for name,h in child['source_hashes'].items():
        if sha(ROOT/name)!=h or (name in sources and sources[name]!=h):raise ValueError('Conflicting terminal proof source')
        sources[name]=h
    for p in (Path(__file__),Path(previous.__file__),Path(terminal.__file__)):
        sources[str(p.relative_to(ROOT))]=sha(p)
    bindings=list(old['partial_certificate_bindings']);bindings[2]=digest(child)
    result=deepcopy(old)
    result.update(plain(dict(schema='verified_directed_scalar_output_magnitude.v5',source_hashes=sources,artifact_hashes=artifacts,
        partial_caps=caps(),partial_certificate_bindings=bindings,ancestor_optical_receipt_sha256=ANCESTOR_SHA,
        ancestor_summary_sha256=ANCESTOR_SUMMARY_SHA,ancestor_partial_certificate_bindings=old['partial_certificate_bindings'],
        terminal_complete_certificate_sha256=TERMINAL_SHA,terminal_complete_controls_sha256=TERMINAL_CONTROLS_SHA,
        new_complete_partial_face=2,new_partial_adapter_schema=child['schema'],new_partial_exact_leaf_replay_required=True,
        new_partial_exact_leaf_replay_completed=True,reused_complete_partial_faces=(0,1),
        proof_route='Reintegrate the proved physical output-strip path with unchanged first/second512 and the newly replayed terminal cap',
        inference_from_old_directed_inequality_alone=False,necessary_directed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('new_known_complete_partial_face',None)
    if current_key(record)[0]!=key:raise ValueError('Terminal optical composition dependencies changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
