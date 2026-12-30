"""Recompose the proved descent path using partial caps (1024,512,512).

The fixed v2 optical receipt already proves the common scalar domain,
positive partials, order-convex physical endpoint comparison and boundary
continuation argument. Its first/third complete derivative proofs are reused
as lemmas only after their exact objects and every transitive source/artifact
are checked. The new second-face certificate is independently replayed in
full. A receipt for a different record, prior, strip or child is not accepted.

This proof does NOT obtain a stronger RHS from the old directed inequality.
It repeats its analytic construction with the newly proved partial bound:
for physical face vectors a,b, Fa>Fb, descend from a along h=(a-b)_+.
While F>Fb, positivity gives Fb<F<=Fa, hence the state stays in the common
output strip. Uniform E1/E2/E3,D and forward margins prevent a physical
boundary exit. The path either reaches Fb or reaches min(a,b); in the latter
case the unchanged physical order-box theorem implies F(min(a,b))<=Fb.
Integrate the now available pointwise bounds (1024,512,512) to the first
hitting time t*<=1. This gives Fa-Fb<=sum_i Mi*max(0,a_i-b_i).
Reverse endpoints for the other sign and add exactly 2*eta for observations.

The underlying fixed hardware, all18 original priors and physical prism order
are unchanged. Optional recheck_ancestor=True invokes the full original v2
gate; a fresh process reproduces its unchanged first/third leaf arithmetic.
The default deliberately reuses the pinned, previously replayed lemmas.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import directed_output_magnitude_v2 as ancestor_gate
import later_partial_upper_512_v4_certificate as second_gate
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.exact_prior import export_prior

ANCESTOR_RECEIPT=HERE/'directed_magnitude_v2_proved/optical_certificate.json'
ANCESTOR_SUMMARY=HERE/'directed_magnitude_v2_proved/summary.json'
ANCESTOR_SHA='8db1afa2360a0ee32098b31fb657a79101a00ecd5a93b3b8394ef22ed3bfab41'
SUMMARY_SHA='e8df82614f877f920042b79efdb061e58ebf2cfc5c5e52e9a27ac639e090cc6c'
ANCESTOR_GATE_SHA='3429964ffe68c4148944cc52e4f395334dae244d2838648aa2d684d81f63ce14'
CAPS=(F(1024),F(512),F(512))
_VERIFIED={}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hashes(value,artifacts):
    """Check every explicit source/artifact map, including nested proof maps."""
    if isinstance(value,dict):
        for key,child in value.items():
            if key=='source_hashes' or key.endswith('artifact_hashes'):
                if not isinstance(child,dict):raise ValueError('Malformed dependency map')
                for name,expected in child.items():
                    if sha(ROOT/name)!=expected:raise ValueError('Changed proof dependency: '+name)
                    if key!='source_hashes':
                        if name in artifacts and artifacts[name]!=expected:raise ValueError('Conflicting proof dependency')
                        artifacts[name]=expected
            else:check_hashes(child,artifacts)
    elif isinstance(value,(tuple,list)):
        for child in value:check_hashes(child,artifacts)


def verified_ancestor(record):
    if sha(ANCESTOR_RECEIPT)!=ANCESTOR_SHA or sha(ANCESTOR_SUMMARY)!=SUMMARY_SHA:
        raise ValueError('Changed completed optical ancestor')
    if sha(Path(ancestor_gate.__file__))!=ANCESTOR_GATE_SHA:raise ValueError('Changed ancestor proof gate')
    receipt=json.loads(ANCESTOR_RECEIPT.read_text());summary=json.loads(ANCESTOR_SUMMARY.read_text())
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if (summary['status']!='COMPLETE_STRONGER_DIRECTED_OPTICAL_BOUND' or
        summary['optical_certificate_sha256']!=ANCESTOR_SHA or summary['gate_source_sha256']!=ANCESTOR_GATE_SHA or
        summary['record_sha256']!=sha(record_path) or digest(json.loads(record_path.read_text()))!=digest(record) or
        summary['new_upper_caps_verified_by_strict_adapters'] is not True or summary['global_recovery_proved'] is not False):
        raise ValueError('Ancestor summary does not describe the completed current problem')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    if (receipt['schema']!='verified_directed_scalar_output_magnitude.v2' or receipt['record_binding']!=digest(record) or
        receipt['model']!='independent_axis' or receipt['clock']!='ideal_k_over_20' or
        ancestor_gate.prior_of(receipt)!=prior or F(receipt['output_strip_abs_upper'])!=radius or
        tuple(map(F,receipt['partial_caps']))!=(F(1024),F(768),F(512)) or
        receipt['necessary_directed_magnitude_proved'] is not True or receipt['global_recovery_proved'] is not False):
        raise ValueError('Incorrect ancestor scope')
    paths=summary['ordered_partial_certificate_paths']
    if len(paths)!=3 or set(paths)!=set(summary['partial_certificate_sha256']):raise ValueError('Changed ancestor children')
    artifacts={str(ANCESTOR_RECEIPT.relative_to(ROOT)):ANCESTOR_SHA,str(ANCESTOR_SUMMARY.relative_to(ROOT)):SUMMARY_SHA,
        str(record_path.relative_to(ROOT)):sha(record_path)}
    children=[]
    for j,name in enumerate(paths):
        expected=summary['partial_certificate_sha256'][name]
        if sha(ROOT/name)!=expected:raise ValueError('Changed ancestor child artifact')
        child=json.loads((ROOT/name).read_text())
        if digest(child)!=receipt['partial_certificate_bindings'][j]:raise ValueError('Ancestor child object changed')
        if child['face_index']!=j or child['complete'] is not True or child['pending_cells']!=0:
            raise ValueError('Incomplete ancestor child')
        artifacts[name]=expected;children.append(child);check_hashes(child,artifacts)
    check_hashes(receipt,artifacts)
    # These rebuild the unchanged positive-order and generic-strip theorem
    # objects without repeating the already completed 74k first-upper tree.
    positive=ancestor_gate.verified_positive_receipt(record)
    generic=ancestor_gate.later.basis(record,2,children[2]['bits'])
    if (digest(positive)!=receipt['positive_order_certificate_binding'] or
        digest(generic)!=receipt['generic_strip_binding']):raise ValueError('Ancestor scalar foundations changed')
    check_hashes(positive,artifacts);check_hashes(generic,artifacts)
    return receipt,children,artifacts


def current_key(record,partial_certificates):
    receipt,old_children,artifacts=verified_ancestor(record)
    for cert in partial_certificates:check_hashes(cert,artifacts)
    return digest((record,partial_certificates,receipt,artifacts,sha(Path(__file__)))),receipt,old_children,artifacts


def derive(record,partial_certificates,*,recheck_ancestor=False):
    if len(partial_certificates)!=3:raise ValueError('Exactly three physical-order caps required')
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong optical record contract')
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    for j,cert in enumerate(partial_certificates):
        if (cert.get('face_index')!=j or cert.get('complete') is not True or cert.get('pending_cells')!=0 or
            cert.get('derivative_coordinate')!='projected_face_sine' or cert.get('all_physical_scalar_states_in_output_strip') is not True or
            cert.get('global_recovery_proved') is not False or ancestor_gate.prior_of(cert)!=prior or
            F(cert['output_strip_abs_upper'])!=radius or F(cert['uniform_partial_upper'])!=CAPS[j]):
            raise ValueError('Partial cap has wrong scope or is incomplete')
    if partial_certificates[1].get('schema')!='recorded_later_scalar_partial_upper_512.v4':
        raise ValueError('Only the complete inverse-correlated second512 proof is supported')
    cache_key,receipt,old_children,artifacts=current_key(record,partial_certificates)
    for j in (0,2):
        if digest(partial_certificates[j])!=receipt['partial_certificate_bindings'][j]:
            raise ValueError('The reused first/third lemma differs from the completed ancestor')
    if recheck_ancestor and digest(ancestor_gate.derive(record,old_children,recheck_positive=True))!=digest(receipt):
        raise ValueError('Full ancestor arithmetic replay changed')
    if cache_key in _VERIFIED:return deepcopy(_VERIFIED[cache_key])
    if not second_gate.verify(record,partial_certificates[1]):raise ValueError('New second512 complete arithmetic replay failed')
    sources=dict(receipt['source_hashes'])
    for name,value in partial_certificates[1]['source_hashes'].items():
        if sha(ROOT/name)!=value or (name in sources and sources[name]!=value):raise ValueError('New cap source versions disagree')
        sources[name]=value
    sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    result=deepcopy(receipt)
    result.update(plain(dict(schema='verified_directed_scalar_output_magnitude.v3',partial_caps=CAPS,
        partial_certificate_bindings=[digest(c) for c in partial_certificates],source_hashes=sources,
        artifact_hashes=artifacts,ancestor_optical_receipt_sha256=ANCESTOR_SHA,ancestor_summary_sha256=SUMMARY_SHA,
        ancestor_partial_certificate_bindings=receipt['partial_certificate_bindings'],
        reused_complete_partial_faces=(0,2),new_complete_partial_face=1,
        new_partial_adapter_schema=partial_certificates[1]['schema'],new_partial_exact_leaf_replay_required=True,
        reused_lemmas_require_current_transitive_bindings=True,
        proof_route='Reintegrate the unchanged proved physical descent path using original first/third partial lemmas and the newly verified second512 lemma',
        inference_from_old_directed_inequality_alone=False,
        necessary_directed_magnitude_proved=True,global_recovery_proved=False)))
    if current_key(record,partial_certificates)[0]!=cache_key:raise ValueError('Proof dependencies changed during exact replay')
    _VERIFIED[cache_key]=deepcopy(result)
    return deepcopy(result)


def verify(record,partial_certificates,certificate):
    try:return digest(derive(record,partial_certificates))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
