"""Signed finite differences from a monotone physical path inside the output strip.

Fix all nuisance hardware and let F(s) be the scalar three-face output. The
completed ancestor proves strict positivity of every partial, the numerical
upper bounds M=(1024,512,512), and uniform positive normal-root, forward and
denominator margins on every physical state with |F|<=R. Its comparable-state
argument also applies to arbitrary endpoints in this strip: the generic-strip
root/direction foundations place their whole ordered comparison box inside the
same domains on which the exact derivative inequalities were proved. This is
not an inference from the narrower wording 'actual record endpoints'.

For physical a,b with F(a)>=F(b), put p=(a-b)_+, n=(b-a)_+. If n=0 the
ordered segment works. If p=0, strict ordering contradicts F(a)>=F(b) unless
a=b. Otherwise c(u,v)=b+u*p-v*n, u,v in[0,1]. Starting at(0,0), continue
F(c(u(v),v))=F(b). Here F_u=grad(F).p>0 and F_v=-grad(F).n<0, hence
u'(v)=-F_v/F_u>0. Uniform strip margins prevent a physical-boundary exit;
compactness and strict positivity keep F_u away from zero on the continued
closed level set. Thus continuation can stop only at u=1 or v=1. A stop at
u=1,v<1 has c>=a with at least one strict coordinate, so generic comparable
ordering gives F(c)>F(a)>=F(b), a contradiction. Reach v=1 at u*<=1;
finish by increasing u to1. This last ordered segment is physical and its
output lies between F(b) and F(a). For equal endpoint outputs it has zero
length by strict ordering. Reversing the construction handles F(a)<F(b).

Every coordinate along this physical path moves monotonically from b to a.
Therefore any uniform m_i<=partial_i F<=M_i gives

 F(a)-F(b) <= sum_i [M_i max(a_i-b_i,0)+m_i min(a_i-b_i,0)].

The quantitative lower vector here is m=(0,0,10). Zero in the first two
coordinates is conservative; their STRICT positivity from the ancestor is
still used for continuation. The new third lower certificate is replayed in
full. The fixed upper receipt is reused only with every current ancestor,
child, source and artifact binding, and is never treated as a numerical fit.

For observed ports k,l, choose e=sign(y_k-y_l) and subtract2eta. With ordered
wedge signs z_i, common amplitudes alpha_i=|sin(ax_i)|>=0 and
h_i=e*z_i*(rotor_i(k)-rotor_i(l)), compatibility requires
 sum_i alpha_i*(M_i max(h_i,0)+m_i min(h_i,0)) >= |y_k-y_l|-2eta.
Because this piecewise-linear coefficient is increasing in h, an outward
upper enclosure of h gives an outer row in the SAME three amplitudes for all
qualified X/Y pairs. No unknown is fixed, no prism permutation is identified,
and this optical theorem itself excludes no native cell.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import directed_output_magnitude_v3 as upper_gate
import later_partial_lower_certificate as lower_gate
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.exact_prior import export_prior

UPPER_PATH=HERE/'directed_magnitude_v3_proved/optical_certificate.json'
UPPER_SUMMARY=HERE/'directed_magnitude_v3_proved/summary.json'
UPPER_SHA='708f02bcb1f35b26410befa6efec9aa6261b21417b55b31c25622c788d45654b'
SUMMARY_SHA='c2d1edd9e7f53399a77f05a57cf6fc68e8b73340b78193197e4b46e7e4365508'
UPPER_GATE_SHA='2a6d6f952a570526928a582279e2a568c0dd016e4471d0eb2c2dc103f2b0e598'
CAPS=(F(1024),F(512),F(512));LOWERS=(F(0),F(0),F(10))
_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified_upper_receipt(record):
    ancestor,_,artifacts=upper_gate.verified_ancestor(record)
    if sha(UPPER_PATH)!=UPPER_SHA or sha(UPPER_SUMMARY)!=SUMMARY_SHA or sha(Path(upper_gate.__file__))!=UPPER_GATE_SHA:
        raise ValueError('Changed completed upper optical receipt')
    receipt=json.loads(UPPER_PATH.read_text());summary=json.loads(UPPER_SUMMARY.read_text())
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    if (summary['status']!='COMPLETE_STRONGER_DIRECTED_OPTICAL_BOUND_V3' or summary['optical_certificate_sha256']!=UPPER_SHA or
        summary['gate_source_sha256']!=UPPER_GATE_SHA or summary['record_sha256']!=sha(record_path) or
        summary['new_second_cap_verified_by_strict_full_exact_adapter'] is not True or summary['global_recovery_proved'] is not False):
        raise ValueError('Upper summary does not describe the completed current problem')
    if (receipt['schema']!='verified_directed_scalar_output_magnitude.v3' or receipt['record_binding']!=digest(record) or
        receipt['model']!='independent_axis' or receipt['clock']!='ideal_k_over_20' or
        upper_gate.ancestor_gate.prior_of(receipt)!=prior or F(receipt['output_strip_abs_upper'])!=radius or
        tuple(map(F,receipt['partial_caps']))!=CAPS or receipt['necessary_directed_magnitude_proved'] is not True or
        receipt['global_recovery_proved'] is not False):raise ValueError('Upper optical scope changed')
    for field in ('positive_order_certificate_binding','generic_strip_binding','qualified_samples_by_axis'):
        if digest(receipt[field])!=digest(ancestor[field]):raise ValueError('Generic strip/positive-order foundation changed')
    paths=summary['ordered_partial_certificate_paths']
    if len(paths)!=3 or set(paths)!=set(summary['partial_certificate_sha256']):raise ValueError('Upper child list changed')
    children=[]
    for j,name in enumerate(paths):
        expected=summary['partial_certificate_sha256'][name]
        if sha(ROOT/name)!=expected:raise ValueError('Upper child artifact changed')
        child=json.loads((ROOT/name).read_text())
        if (digest(child)!=receipt['partial_certificate_bindings'][j] or child['face_index']!=j or
            child['complete'] is not True or child['pending_cells']!=0):raise ValueError('Upper child object changed')
        artifacts[name]=expected;children.append(child);upper_gate.check_hashes(child,artifacts)
    upper_gate.check_hashes(receipt,artifacts)
    artifacts.update({str(UPPER_PATH.relative_to(ROOT)):UPPER_SHA,str(UPPER_SUMMARY.relative_to(ROOT)):SUMMARY_SHA})
    return receipt,children,artifacts


def _scope(record,certificate,upper):
    prior=upper_gate.ancestor_gate.prior_of(upper);radius=F(upper['output_strip_abs_upper'])
    if (certificate.get('schema')!='recorded_later_scalar_partial_lower.v1' or certificate.get('face_index')!=2 or
        certificate.get('complete') is not True or certificate.get('pending_cells')!=0 or certificate.get('pending') or
        certificate.get('status')!='COMPLETE_POINTWISE_PARTIAL_LOWER' or certificate.get('uniform_partial_bound_proved') is not True or
        certificate.get('every_terminal_leaf_arithmetic_replayed') is not True or certificate.get('record_binding')!=digest(record) or
        certificate.get('derivative_coordinate')!='projected_face_sine' or certificate.get('all_physical_scalar_states_in_output_strip') is not True or
        certificate.get('global_recovery_proved') is not False or upper_gate.ancestor_gate.prior_of(certificate)!=prior or
        F(certificate['output_strip_abs_upper'])!=radius or F(certificate['uniform_partial_lower'])!=LOWERS[2]):
        raise ValueError('Third lower certificate is incomplete or has another scalar domain')


def current_key(record,certificate):
    upper,children,artifacts=verified_upper_receipt(record);_scope(record,certificate,upper)
    upper_gate.check_hashes(certificate,artifacts)
    return digest((record,certificate,upper,artifacts,sha(Path(__file__)))),upper,children,artifacts


def derive(record,third_lower_certificate,*,recheck_upper=False):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong optical model/clock')
    key,upper,children,artifacts=current_key(record,third_lower_certificate)
    if recheck_upper and digest(upper_gate.derive(record,children,recheck_ancestor=True))!=digest(upper):
        raise ValueError('Requested upper proof replay changed')
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    if not lower_gate.verify(record,third_lower_certificate):raise ValueError('Complete third lower arithmetic replay failed')
    sources=dict(upper['source_hashes'])
    for name,value in third_lower_certificate['source_hashes'].items():
        if sha(ROOT/name)!=value or (name in sources and sources[name]!=value):raise ValueError('Lower and upper proof sources disagree')
        sources[name]=value
    sources[str(Path(__file__).relative_to(ROOT))]=sha(Path(__file__))
    result=deepcopy(upper)
    result.update(plain(dict(schema='verified_signed_scalar_output_magnitude.v1',source_hashes=sources,artifact_hashes=artifacts,
        upper_optical_receipt_sha256=UPPER_SHA,upper_summary_sha256=SUMMARY_SHA,
        partial_caps=CAPS,partial_lowers=LOWERS,third_lower_certificate_binding=digest(third_lower_certificate),
        third_lower_schema=third_lower_certificate['schema'],third_lower_full_arithmetic_replay_required=True,
        reused_upper_lemmas_require_current_transitive_bindings=True,
        proof_route='Coordinate-monotone level-set continuation inside the common physical output strip, followed by an ordered endpoint segment',
        level_path=dict(positive_increment='p=(a-b)_+',negative_increment='n=(b-a)_+',
            surface='c(u,v)=b+u*p-v*n',implicit_level='F(c(u(v),v))=F(b)',implicit_derivative='du/dv=(grad F dot n)/(grad F dot p)>0',
            physical_continuation='Uniform normal-root/forward/D margins on |F|<=R and compactness prevent a boundary exit or singular implicit derivative',
            forbidden_exit='u=1,v<1 implies c>=a strictly, hence F(c)>F(a)>=F(b)',
            endpoint='Reach v=1; finish u to1 along the physical ordered segment c(u*,1)<=a',
            degenerates='n=0 uses direct ordering; p=0 is incompatible with F(a)>=F(b) unless a=b; equal output gives zero final segment; reverse endpoints for the other output order'),
        signed_finite_difference='F(a)-F(b)<=sum_i[M_i*max(a_i-b_i,0)+m_i*min(a_i-b_i,0)]',
        common_amplitudes='alpha_i=abs(sin(ax_i)), common to every qualified X/Y pair',
        signed_rotor_difference='h_i=observed_sign*wedge_sign_i*(rotor_i(k)-rotor_i(l))',
        necessary_shared_amplitude_row='sum_i alpha_i*(M_i*max(h_i,0)+m_i*min(h_i,0))>=abs(observed_k-observed_l)-2*eta',
        coefficient_upper_enclosure='h->M_i*max(h,0)+m_i*min(h,0) is increasing; substitute any rigorous upper bound on h',
        zero_quantitative_first_second_lowers_do_not_replace_strict_positivity=True,
        generic_strip_comparable_state_bridge_explicit=True,common_hardware_and_physical_order_preserved=True,
        necessary_signed_magnitude_proved=True,native_cells_excluded_here=0,global_recovery_proved=False)))
    if current_key(record,third_lower_certificate)[0]!=key:raise ValueError('Signed proof dependencies changed during replay')
    _VERIFIED[key]=deepcopy(result);return deepcopy(result)


def verify(record,third_lower_certificate,certificate):
    try:return digest(derive(record,third_lower_certificate))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
