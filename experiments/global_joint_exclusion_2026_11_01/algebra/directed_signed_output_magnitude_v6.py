"""Integrate the completed positive second-face lower10 along the proved path.

The original coordinate-monotone output-strip path is unchanged. The new
pointwise lower is valid on that entire domain, so its signed contribution
may replace zero before integration. Original native priors are unchanged.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import json,sys
import directed_signed_output_magnitude_v4 as previous
import second_partial_lower10_hybrid_certificate as lower_gate
from native_direction_caps import ROOT,HERE,plain,digest
sys.path.insert(0,str(HERE.parent/'ibex'))
import completed_native17_closure as completed

upper=previous.upper
LOWERS=(F(0),F(10),F(10))
LOWER_PATH=HERE/'second_partial_lower10_hybrid_05.json'
LOWER_SHA='abb3fd8d9147c08dc4cfcc3b55249321efe2977bc073c6b3ad1ef87e10f5eed3'
CONTROLS_PATH=HERE/'second_partial_lower10_hybrid_controls.json'
CONTROLS_SHA='452014747239c46d7cfcda10f472cd472e3af81ab5b118d6fbbcea09f1779455'
OLD_PATH=HERE/'directed_signed_magnitude_v4_proved/optical_certificate.json'
OLD_SHA='82a7415e77c5cfef4a266c24e88cc23107559cc0c52396e3ce80e8c8d18b05bc'
_CONTEXT={};_VERIFIED={}


def current_key(record):
    record_key=digest(record)
    if record_key in _CONTEXT:
        context=_CONTEXT[record_key];completed.check(context['closure'])
        return context['binding'],deepcopy(context)
    old_context=completed.current();closure=dict(old_context['bindings'])
    if digest(old_context['record'])!=record_key:raise ValueError('Different observed record')
    for path,pin in ((OLD_PATH,OLD_SHA),(LOWER_PATH,LOWER_SHA),(CONTROLS_PATH,CONTROLS_SHA)):
        if completed.sha(path)!=pin:raise ValueError('Changed completed lower/ancestor receipt')
        closure[str(path.relative_to(ROOT))]=pin
    old=json.loads(OLD_PATH.read_text());child=json.loads(LOWER_PATH.read_text());control=json.loads(CONTROLS_PATH.read_text())
    if tuple(map(F,old['partial_lowers']))!=(F(0),F(0),F(10)) or tuple(map(F,old['partial_caps']))!=upper.CAPS:raise ValueError('Changed old derivative bounds')
    if (child['face_index']!=1 or F(child['uniform_partial_lower'])!=10 or child['complete'] is not True or
        child['pending_cells'] or child['pending'] or child['status']!='COMPLETE_POINTWISE_PARTIAL_LOWER' or
        child['uniform_partial_bound_proved'] is not True or child['every_terminal_leaf_arithmetic_replayed'] is not True or
        child['all_physical_scalar_states_in_output_strip'] is not True or child['global_recovery_proved'] is not False):raise ValueError('Incomplete lower theorem')
    base=lower_gate.basis(record,1,child['bits'],F(10))
    if any(digest(child[k])!=digest(v) for k,v in base.items()):raise ValueError('Changed lower native foundation')
    if (digest(child['original_prior'])!=digest(old['original_prior']) or
        F(child['output_strip_abs_upper'])!=F(old['output_strip_abs_upper']) or child['record_binding']!=record_key):raise ValueError('Different pointwise/path domain')
    counts=lower_gate.audit(child,arithmetic=False)
    if (not counts['complete'] or control['status']!='PASS' or control['certificate_sha256']!=LOWER_SHA or
        control['serialized_complete_proof_freshly_replayed'] is not True or
        control['terminal_leaves_freshly_replayed']!=counts['bounded_leaves']+counts['impossible_leaves'] or
        control['global_recovery_proved'] is not False):raise ValueError('Missing completed lower replay controls')
    sources=dict(old['source_hashes'])
    for name,h in child['source_hashes'].items():
        if name in closure and closure[name]!=h:raise ValueError('Conflicting lower theorem source')
        closure[name]=h;sources[name]=h
    control_source=HERE/'check_second_lower10_hybrid_certificate.py'
    if completed.sha(control_source)!=control['source_sha256']:raise ValueError('Changed lower control source')
    for path in (Path(__file__),Path(completed.__file__),control_source):
        name=str(path.relative_to(ROOT));closure[name]=completed.sha(path);sources[name]=closure[name]
    completed.check(closure)
    context=dict(old=old,closure=closure,sources=sources,lower_binding=digest(child),foundation_binding=digest(base),
        terminal_leaves=counts['bounded_leaves']+counts['impossible_leaves'])
    context['binding']=digest((record_key,closure,context['lower_binding']))
    _CONTEXT[record_key]=deepcopy(context)
    return context['binding'],deepcopy(context)


def derive(record):
    key,ctx=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    result=deepcopy(ctx['old'])
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v6',partial_lowers=LOWERS,
        source_hashes=ctx['sources'],artifact_hashes=ctx['closure'],current_dependency_closure_binding=digest(ctx['closure']),
        previous_completed_signed_receipt_sha256=OLD_SHA,second_lower_certificate_sha256=LOWER_SHA,
        second_lower_controls_sha256=CONTROLS_SHA,second_lower_certificate_binding=ctx['lower_binding'],
        second_lower_foundation_binding=ctx['foundation_binding'],second_lower_terminal_leaves=ctx['terminal_leaves'],
        complete_second_lower_partition_rechecked=True,completed_leaf_arithmetic_repeated_here=False,
        proof_route='Integrate completed upper(512,384,256) and lower(0,10,10) along the unchanged coordinate-monotone output-strip path',
        inference_from_old_signed_inequality_alone=False,native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('zero_quantitative_first_second_lowers_do_not_replace_strict_positivity',None)
    result['first_zero_lower_preserves_strict_order_positivity']=True
    result['second_positive_quantitative_lower_reintegrated']=True
    if current_key(record)[0]!=key:raise ValueError('Signed lower composition inputs changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
