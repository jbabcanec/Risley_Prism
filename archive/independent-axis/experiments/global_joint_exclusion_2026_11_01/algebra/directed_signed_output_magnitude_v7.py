"""Reintegrate completed first lower1 on the original signed optical path."""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import json
import directed_signed_output_magnitude_v6 as previous
import first_partial_lower_scaled_certificate as lower_gate
from native_direction_caps import ROOT,HERE,plain,digest
completed=previous.completed;upper=previous.upper
LOWERS=(F(1),F(10),F(10))
LOWER_PATH=HERE/'first_partial_lower1_scaled_03.json'
LOWER_SHA='069a3fc4f1e4cd30ecac9ce3bf500b2c48450278631f79a8dbddcd2ac2fd0894'
CONTROLS_PATH=HERE/'first_partial_lower1_scaled_certificate_controls.json'
CONTROLS_SHA='c423dd309ae9232f85ce78f0432b462cfac7b74f959fa85ae4f8dfea0ef53e24'
OLD_PATH=HERE/'directed_signed_magnitude_v6_proved/optical_certificate.json'
OLD_SHA='1cbb970d811fd264a76190058c5995ffbf78c45c60571835cbbc95ff15179abd'
_CONTEXT={};_VERIFIED={}


def current_key(record):
    record_key=digest(record)
    if record_key in _CONTEXT:
        ctx=_CONTEXT[record_key];completed.check(ctx['closure']);return ctx['binding'],deepcopy(ctx)
    old_key,old_context=previous.current_key(record);closure=dict(old_context['closure'])
    for path,pin in ((OLD_PATH,OLD_SHA),(LOWER_PATH,LOWER_SHA),(CONTROLS_PATH,CONTROLS_SHA)):
        if completed.sha(path)!=pin:raise ValueError('Changed completed first-lower/ancestor receipt')
        closure[str(path.relative_to(ROOT))]=pin
    old=json.loads(OLD_PATH.read_text());child=json.loads(LOWER_PATH.read_text());control=json.loads(CONTROLS_PATH.read_text())
    if digest(old)!=digest(previous.derive(record)):raise ValueError('Completed previous optical theorem differs')
    if tuple(map(F,old['partial_lowers']))!=(F(0),F(10),F(10)) or tuple(map(F,old['partial_caps']))!=upper.CAPS:raise ValueError('Different ancestor bounds')
    if (child['face_index']!=0 or F(child['uniform_partial_lower'])!=1 or child['complete'] is not True or
        child['pending_cells'] or child['pending'] or child['status']!='COMPLETE_POINTWISE_PARTIAL_LOWER' or
        child['uniform_partial_bound_proved'] is not True or child['every_terminal_leaf_arithmetic_replayed'] is not True or
        child['all_physical_scalar_states_in_output_strip'] is not True or child['global_recovery_proved'] is not False):raise ValueError('Incomplete first lower theorem')
    base=lower_gate.basis(record,0,child['bits'],F(1))
    if any(digest(child[k])!=digest(v) for k,v in base.items()):raise ValueError('Different first lower foundation')
    if (digest(child['original_prior'])!=digest(old['original_prior']) or
        F(child['output_strip_abs_upper'])!=F(old['output_strip_abs_upper']) or child['record_binding']!=record_key):raise ValueError('Different lower/path native domain')
    counts=lower_gate.audit(child,arithmetic=False)
    if (not counts['complete'] or control['status']!='PASS' or control['certificate_sha256']!=LOWER_SHA or
        control['serialized_complete_proof_freshly_replayed'] is not True or
        control['terminal_leaves_freshly_replayed']!=counts['bounded_leaves']+counts['impossible_leaves'] or
        control['global_recovery_proved'] is not False):raise ValueError('Missing independent complete first-lower replay')
    sources=dict(old['source_hashes'])
    for name,h in child['source_hashes'].items():
        if name in closure and closure[name]!=h:raise ValueError('Conflicting first lower dependency')
        closure[name]=h;sources[name]=h
    control_source=HERE/'check_first_lower_scaled_certificate.py'
    if completed.sha(control_source)!=control['source_sha256']:raise ValueError('Changed independent first lower checker')
    for path in (Path(__file__),Path(previous.__file__),control_source):
        name=str(path.relative_to(ROOT));closure[name]=completed.sha(path);sources[name]=closure[name]
    completed.check(closure)
    ctx=dict(old=old,closure=closure,sources=sources,lower_binding=digest(child),foundation_binding=digest(base),
        terminal_leaves=counts['bounded_leaves']+counts['impossible_leaves'])
    ctx['binding']=digest((record_key,old_key,closure,ctx['lower_binding']))
    _CONTEXT[record_key]=deepcopy(ctx);return ctx['binding'],deepcopy(ctx)


def derive(record):
    key,ctx=current_key(record)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    result=deepcopy(ctx['old'])
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v7',partial_lowers=LOWERS,
        source_hashes=ctx['sources'],artifact_hashes=ctx['closure'],current_dependency_closure_binding=digest(ctx['closure']),
        previous_completed_signed_receipt_sha256=OLD_SHA,first_lower_certificate_sha256=LOWER_SHA,
        first_lower_controls_sha256=CONTROLS_SHA,first_lower_certificate_binding=ctx['lower_binding'],
        first_lower_foundation_binding=ctx['foundation_binding'],first_lower_terminal_leaves=ctx['terminal_leaves'],
        complete_first_lower_partition_rechecked=True,completed_leaf_arithmetic_repeated_here=False,
        proof_route='Integrate completed upper(512,384,256) and lower(1,10,10) along the unchanged coordinate-monotone output-strip path',
        inference_from_old_signed_inequality_alone=False,native_cells_excluded_here=0,global_recovery_proved=False)))
    result.pop('first_zero_lower_preserves_strict_order_positivity',None)
    result['first_positive_quantitative_lower_reintegrated']=True
    if current_key(record)[0]!=key:raise ValueError('First lower composition inputs changed')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,certificate):
    try:return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
