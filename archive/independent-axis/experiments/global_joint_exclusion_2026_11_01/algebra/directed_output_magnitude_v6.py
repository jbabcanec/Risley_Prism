"""Reintegrate the proved path with completed pointwise caps(512,384,256).

The two new later-face proofs have already completed all-leaf exact replay
and serialized negative controls, witnessed by literal receipt pins. Cold
validation rebuilds their native bases and complete closed partitions; it
does not repeat the unchanged 21445/305 leaf arithmetic. Every cache call
rehashes the complete recursive source/artifact closure.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import json
import completed_optical512_closure as completed
import second_partial_Q2_upper_certificate as second
import later_partial_upper_target_v2_certificate as third
from native_direction_caps import ROOT,HERE,plain,digest

CAPS=(F(512),F(384),F(256));_CONTEXT={};_VERIFIED={}
CHILDREN=(
    (1,second,HERE/'second_partial_upper384_Q2_checkpoint_04.json',
     'f9cd2270db83740b0a676e7b647265e26016cac3d83301097dfc3f0422bb3068',
     HERE/'second_partial_upper384_Q2_controls.json','ca1cb3505aac1127085d94e8ae97b76c409dc1bbc91b37fd3456aa8c982ae197'),
    (2,third,HERE/'third_partial_upper_256_v5_checkpoint_01.json',
     '3a6bd6c43834754f37b3811fc3d66117dd1ef59eff2536b19246c0744c2621c3',
     HERE/'third_partial_upper_256_v5_controls.json','5eb0dd5d52b3a111eac3f35f9aa13a2947eb18dc83e750bd805065c6b21073bb'))


def current_context(record):
    record_key=digest(record)
    if record_key in _CONTEXT:
        result=_CONTEXT[record_key];completed.check(result['closure']);return deepcopy(result)
    ancestor=completed.verified(record);old=ancestor['upper'];sources=dict(old['source_hashes'])
    pins={};child_bindings=list(old['partial_certificate_bindings']);receipts=[];values=[]
    for face,gate,path,pin,control_path,control_pin in CHILDREN:
        if completed.sha(path)!=pin or completed.sha(control_path)!=control_pin:raise ValueError('Changed completed later-face proof receipt')
        child=json.loads(path.read_text());control=json.loads(control_path.read_text())
        if (child['face_index']!=face or F(child['uniform_partial_upper'])!=CAPS[face] or child['complete'] is not True or
            child['pending_cells']!=0 or child['pending'] or child['status']!='COMPLETE_POINTWISE_PARTIAL_UPPER' or
            child['uniform_partial_bound_proved'] is not True or child['every_terminal_leaf_arithmetic_replayed'] is not True or
            child['all_physical_scalar_states_in_output_strip'] is not True or child['partial_nonnegativity_proved_here'] is not False or
            child['global_recovery_proved'] is not False):raise ValueError('Incomplete or wrong-scope later cap')
        basis=gate.basis(record,face,child['bits'],CAPS[face])
        if any(digest(child[k])!=digest(v) for k,v in basis.items()):raise ValueError('Changed later-cap native basis')
        if (digest(child['original_prior'])!=digest(old['original_prior']) or F(child['output_strip_abs_upper'])!=F(old['output_strip_abs_upper']) or
            child['record_binding']!=record_key):raise ValueError('Later cap has another scalar domain')
        counts=gate.audit(child,arithmetic=False)
        if not counts['complete'] or counts['pending_cells']:raise ValueError('Incomplete later-cap partition')
        if control['certificate_sha256']!=pin or control['global_recovery_proved'] is not False:raise ValueError('Wrong later-cap controls')
        if face==1:
            if (control['serialized_complete_proof_freshly_replayed'] is not True or
                control['terminal_leaves_freshly_replayed']!=counts['bounded_leaves']+counts['impossible_leaves']):
                raise ValueError('Second-cap completed arithmetic receipt changed')
        elif (control['serialized_complete_arithmetic_replay'] is not True or control['pending_cells']!=0 or
              F(control['uniform_partial_upper'])!=CAPS[face] or control['original_native_prior_and_generic_output_strip_preserved'] is not True):
            raise ValueError('Third-cap completed arithmetic receipt changed')
        child_bindings[face]=digest(child)
        for name,h in child['source_hashes'].items():
            if name in sources and sources[name]!=h:raise ValueError('Conflicting pointwise proof source')
            sources[name]=h
        pins[str(path.relative_to(ROOT))]=pin;pins[str(control_path.relative_to(ROOT))]=control_pin
        receipts.append(dict(face_index=face,path=str(path.relative_to(ROOT)),sha256=pin,controls_path=str(control_path.relative_to(ROOT)),
            controls_sha256=control_pin,object_binding=child_bindings[face],foundation_binding=digest(basis),
            terminal_leaves=counts['bounded_leaves']+counts['impossible_leaves'],full_exact_arithmetic_previously_completed=True,
            complete_partition_rechecked=True,leaf_arithmetic_repeated_here=False))
        values.extend((child,basis,control))
    for path in (Path(__file__),Path(completed.__file__),Path(second.__file__),Path(third.__file__)):
        sources[str(path.relative_to(ROOT))]=completed.sha(path)
    closure=completed.collect(values+[{'source_hashes':sources}],maps=(ancestor['closure'],pins))
    completed.check(closure)
    result=dict(ancestor_upper=old,ancestor_signed=ancestor['signed'],source_hashes=sources,closure=closure,
        closure_binding=digest(closure),partial_certificate_bindings=child_bindings,new_completed_partial_receipts=receipts,
        record_binding=record_key)
    _CONTEXT[record_key]=deepcopy(result);return deepcopy(result)


def current_key(record):
    context=current_context(record)
    return digest((context['record_binding'],context['closure_binding'],context['partial_certificate_bindings'])),context


def derive(record):
    key,context=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    old=context['ancestor_upper'];result=deepcopy(old)
    result.update(plain(dict(schema='verified_directed_scalar_output_magnitude.v6',partial_caps=CAPS,
        source_hashes=context['source_hashes'],artifact_hashes=context['closure'],current_dependency_closure_binding=context['closure_binding'],
        partial_certificate_bindings=context['partial_certificate_bindings'],new_completed_partial_receipts=context['new_completed_partial_receipts'],
        ancestor_optical_receipt_sha256=completed.UPPER_SHA,ancestor_partial_certificate_bindings=old['partial_certificate_bindings'],
        reused_complete_partial_faces=(0,),new_known_complete_partial_faces=(1,2),
        complete_later_partitions_rechecked=True,all_current_nested_dependency_hashes_rechecked=True,
        unchanged_pointwise_leaf_arithmetic_repeated=False,
        proof_route='Reintegrate the proved physical output-strip path with completed first512, second384 and third256 pointwise lemmas',
        inference_from_old_directed_inequality_alone=False,necessary_directed_magnitude_proved=True,
        native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('new_known_complete_partial_face',None)
    if current_key(record)[0]!=key:raise ValueError('Later-cap composition dependencies changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
