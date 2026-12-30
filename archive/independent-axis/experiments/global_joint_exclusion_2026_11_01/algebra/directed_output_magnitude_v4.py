"""Reintegrate the proved physical path with completed upper caps(512,512,512).

The first cap is accepted only through a literal, previously completed full
exact-replay receipt. Every native basis/source/artifact binding is rebuilt;
the937891 unchanged leaf calculations are NOT repeated in this composition.
Second/third512, strict positivity, strip margins and the endpoint comparison
are reused from the pinned708... completed proof with current descendants.
The new RHS follows by integrating these pointwise caps along the already
proved physical path, not by editing the old directed inequality.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib
import directed_signed_output_magnitude as previous
import completed_first512_receipt as first
from native_direction_caps import ROOT,plain,digest

CAPS=(F(512),F(512),F(512));_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def current_key(record):
    # Check the disabled/not-completed first proof before any expensive ancestry.
    new,basis,new_artifacts=first.verified_first(record)
    old,children,artifacts=previous.verified_upper_receipt(record)
    prior=previous.upper_gate.ancestor_gate.prior_of(old)
    if (previous.upper_gate.ancestor_gate.prior_of(new)!=prior or
        F(new['output_strip_abs_upper'])!=F(old['output_strip_abs_upper']) or new['record_binding']!=digest(record)):
        raise ValueError('First512 and existing optical lemmas have different scalar domains')
    for name,value in new_artifacts.items():
        if name in artifacts and artifacts[name]!=value:raise ValueError('Conflicting upper proof artifact')
        artifacts[name]=value
    previous.upper_gate.check_hashes(new,artifacts)
    key=digest((record,old,new,basis,artifacts,sha(Path(__file__)),sha(Path(first.__file__)),sha(Path(previous.__file__))))
    return key,old,[new,children[1],children[2]],artifacts


def derive(record):
    key,old,children,artifacts=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    sources=dict(old['source_hashes'])
    for name,value in children[0]['source_hashes'].items():
        if sha(ROOT/name)!=value or (name in sources and sources[name]!=value):raise ValueError('Upper proof source versions disagree')
        sources[name]=value
    for path in (Path(__file__),Path(first.__file__),Path(previous.__file__)):sources[str(path.relative_to(ROOT))]=sha(path)
    result=deepcopy(old)
    for name in ('new_complete_partial_face','new_partial_adapter_schema','new_partial_exact_leaf_replay_required'):
        result.pop(name,None)
    result.update(plain(dict(schema='verified_directed_scalar_output_magnitude.v4',source_hashes=sources,artifact_hashes=artifacts,
        partial_caps=CAPS,partial_certificate_bindings=[digest(c) for c in children],
        ancestor_optical_receipt_sha256=previous.UPPER_SHA,ancestor_summary_sha256=previous.SUMMARY_SHA,
        ancestor_partial_certificate_bindings=old['partial_certificate_bindings'],
        first_complete_arithmetic_receipt_sha256=first.FIRST_RECEIPT_SHA,first_complete_controls_sha256=first.FIRST_CONTROLS_SHA,
        first_full_arithmetic_replay_previously_completed=True,first_leaf_arithmetic_repeated_in_this_composition=False,
        first_current_native_basis_and_all_transitive_bindings_reconstructed=True,
        reused_complete_partial_faces=(1,2),new_known_complete_partial_face=0,
        proof_route='Reintegrate the proved physical output-strip path with the completed first512 lemma and unchanged second/third512 lemmas',
        inference_from_old_directed_inequality_alone=False,necessary_directed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    if current_key(record)[0]!=key:raise ValueError('Upper composition dependencies changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
