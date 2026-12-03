"""Compose three completed scalar partial proofs into qualified pair ordering.

For fixed other hardware, q=c*x+s*B is increasing in incoming x and face
angle: q_x=D/B>0 and q_phi=D>0. On the native cube D>.4785. If two
componentwise ordered face vectors give physical traces, induction keeps
q between its endpoint values. The outgoing angle psi=asin(q)-phi has
psi_x=D/(B*E)>0 and psi_phi=(n*n-1)/(E*(D+E))>0. It therefore stays
between forward endpoint angles. Every point of the order box is physical.

If both observed endpoints qualify, max|q| on that box occurs at an
endpoint; their normal-root floors and the derived direction caps persist.
The three separately checked output partials then imply coordinatewise
monotonic output on this box. Contrapositively, F(k)>F(l) requires at least
one s_i(k)>s_i(l). Observed separation>2*eta guarantees this exact ordering.

The derivative kernels are inequalities in scalar rays, glass, geometry
and source ranges. These domains are identical on both independent axes.
qualified_order_ports proves the same hypotheses independently for every
listed port, allowing the uniform kernel on either qualified axis. This is
not a claim about arbitrary Y ports or arbitrary unobserved optical paths.
"""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import sys,json,hashlib,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'ibex'),str(HERE.parent/'spectral')]
import first_face_certificate as first
import second_face_x_certificate as second
import last_face_monotonicity as third
import qualified_order_ports as qualified
from native_direction_caps import digest,plain
from risley_lattice.validated_arithmetic import DyadicContext

FILES=(HERE.parent/'ibex/first_face/certificate.json',HERE/'second_face_x_certificate.json',
       HERE/'last_face_monotonicity_certificate.json',HERE/'qualified_order_ports_certificate.json')
_VERIFIED={}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def order_box_lemma():
    s,c=DyadicContext(128).sincos_turns(F(18,360))
    if not s.upper<F(31,100) or not c.lower>F(19,20):raise ValueError('Native face comparisons failed')
    if F(13,10)**2-1<=F(83,100)**2:raise ValueError('Native glass root bound failed')
    lower=F(19,20)*F(83,100)-F(31,100)
    if lower<=0:raise ValueError('Normal monotonicity guard failed')
    return dict(native_D_strict_lower=lower,face_sine_abs_upper=F(31,100),face_cosine_lower=F(19,20),
        glass_root_lower=F(83,100),q_derivatives=('D/B','D'),
        angle_derivatives=('D/(B*E)','(n*n-1)/(E*(D+E))'),
        face_sine_derivative_factor='dphi/ds=1/c>0 on the native face interval',
        output_partial_normalization='H=(dP3/dx3)*v3^3; dx3/dphi_i>0 and v3>0',
        ordered_endpoint_normal_components_bound_the_entire_order_box=True,
        forward_endpoint_angles_bound_the_entire_order_box=True,
        qualified_root_floors_inherited=True,critical_limits_only_by_continuity=True,
        no_intermediate_output_bound_assumed=True)


def prepare(record):
    proofs=[json.loads(p.read_text()) for p in FILES]
    p1,p2,p3,ports=proofs
    if (p1.get('schema')!='strict_first_face_comparison_certificate.v1' or p1.get('complete') is not True or
        p1.get('pending_cells')!=0 or p1.get('face_index')!=0 or p1.get('all_three_partials_proved') is not False or
        p1.get('global_recovery_proved') is not False or not first.completed(p1.get('exact_certificate',{}))):
        raise ValueError('Incomplete or overstated first-face certificate')
    if (p2.get('format')!='verified_actual_X_second_face_monotonicity_v1' or p2.get('complete') is not True or
        p2.get('pending_count')!=0 or p2.get('every_terminal_leaf_arithmetic_replayed') is not True or
        p2.get('first_face_partial_proved') is not False or p2.get('unrestricted_native_monotonicity_proved') is not False or
        p2.get('global_recovery_proved') is not False):raise ValueError('Incomplete or overstated second-face certificate')
    if (p3.get('format')!='global_native_third_face_monotonicity_v1' or p3['partition'].get('complete') is not True or
        p3.get('earlier_face_partials_proved') is not False or p3.get('temporal_order_disjunction_proved') is not False or
        p3.get('global_recovery_proved') is not False):raise ValueError('Incomplete or overstated third-face certificate')
    if ports.get('scalar_kernel_domain_is_identical_for_qualified_axes') is not True:
        raise ValueError('Qualified axes do not share the proved scalar domain')
    floors=tuple(map(F,ports['normal_root_closed_lowers']))
    caps=tuple(map(F,ports['outgoing_abs_caps']))
    vertical=tuple(map(F,ports['outgoing_vertical_lowers']))
    if floors!=(F(0),F(1,6),F(2,5)) or caps!=(F(4,5),F(24,25),F(15,16)) or vertical!=(F(3,5),F(7,25),F(7,20)):
        raise ValueError('Unexpected qualified scalar domain')
    if tuple(map(F,p2['root_floors']))!=floors[1:] or tuple(map(F,p2['outgoing_abs_caps']))!=caps:
        raise ValueError('Second-face cover and qualified ports use different domains')
    input_metadata=HERE.parent/'ibex/first_face/input.json'
    first_foundation=json.loads(input_metadata.read_text())['foundations']
    for key,expected in (('normal_root_closed_lowers',floors),('outgoing_abs_caps',caps),('outgoing_vertical_lowers',vertical)):
        if tuple(map(F,first_foundation[key]))!=expected:raise ValueError('First-face cover uses a different '+key)
    if tuple(tuple(map(F,p)) for p in p3['original_prior'])!=tuple(tuple(map(F,p)) for p in ports['original_prior']):
        raise ValueError('Third-face proof uses a different original prior')
    sources={str(Path(__file__).relative_to(ROOT)):sha(__file__)};artifacts={str(p.relative_to(ROOT)):sha(p) for p in FILES}
    for proof in proofs:
        for name,value in proof['source_hashes'].items():
            if sha(ROOT/name)!=value:raise ValueError('Changed proof source: '+name)
            if name in sources and sources[name]!=value:raise ValueError('Inconsistent proof source')
            sources[name]=value
    # Bind descendants too: a cached aggregate must not outlive a changed
    # tree, optical input, recorded checkpoint, or archived arithmetic source.
    for name,value in p1['exact_certificate']['artifact_hashes'].items():
        if sha(ROOT/name)!=value:raise ValueError('Changed first-face replay artifact')
        artifacts[name]=value
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    if sha(record_path)!=p1['exact_certificate']['record_sha256']:raise ValueError('Frozen observation file changed')
    artifacts[str(record_path.relative_to(ROOT))]=sha(record_path)
    binary=HERE.parent/'ibex/binaries'/p1['exact_certificate']['proposer_binary_sha256']
    if sha(binary)!=p1['exact_certificate']['proposer_binary_sha256']:raise ValueError('Archived proposer changed')
    artifacts[str(binary.relative_to(ROOT))]=sha(binary)
    checkpoint=ROOT/p2['checkpoint_file']
    if sha(checkpoint)!=p2['checkpoint_sha256']:raise ValueError('Changed second-face checkpoint')
    artifacts[str(checkpoint.relative_to(ROOT))]=sha(checkpoint)
    markers=[]
    for j,path in enumerate(FILES[:3]):
        markers.append(dict(face_index=j,complete=True,pending_cells=0,
            certificate_file=str(path.relative_to(ROOT)),certificate_sha256=sha(path)))
    axes=[]
    for axis in ports['axis_qualifications']:
        if not axis['qualified_samples']:continue
        axes.append(dict(axis=axis['axis'],qualified_samples=list(axis['qualified_samples']),
            comparison_order_box_proved=True,face_partial_proofs=deepcopy(markers),
            normal_root_closed_lowers=ports['normal_root_closed_lowers'],
            outgoing_abs_caps=ports['outgoing_abs_caps'],outgoing_vertical_lowers=ports['outgoing_vertical_lowers'],
            uniform_scalar_kernel_reused_under_independently_qualified_axis_hypotheses=True))
    proof=dict(schema='verified_qualified_record_order.v1',model='independent_axis',clock='ideal_k_over_20',
        record_binding=digest(record),source_hashes=sources,artifact_hashes=artifacts,
        original_prior=ports['original_prior'],qualified_ports_certificate_binding=digest(ports),
        axis_proofs=axes,order_box_lemma=order_box_lemma(),
        all_qualified_comparison_clauses_proved=True,
        necessary_clause='If sign*(observed[k,axis]-observed[l,axis])>2*eta, at least one sign*(s_i(k)-s_i(l))>0',
        both_endpoints_must_be_explicitly_qualified_on_the_same_axis=True,
        unknown_native_parameters=18,original_broad_priors_retained=True,
        global_recovery_proved=False,candidate_read=False,truth_read=False,
        native_parameter_recovery_or_frequency_localization_claimed=False)
    return plain(proof),proofs


def derive(record):
    proof,children=prepare(record);key=digest(proof)
    if key in _VERIFIED:return deepcopy(_VERIFIED[key])
    p1,p2,p3,ports=children
    if not qualified.verify(record,ports):raise ValueError('Per-port physical qualification failed')
    if not third.verify(p3):raise ValueError('Third-face complete cover failed')
    if not second.verify(record,p2):raise ValueError('Second-face full arithmetic replay failed')
    if not first.verify(record,p1):raise ValueError('First-face full arithmetic replay failed')
    current,_=prepare(record)
    if digest(current)!=key:raise ValueError('Proof inputs changed during arithmetic replay')
    _VERIFIED[key]=deepcopy(proof)
    return deepcopy(proof)


def verify(record,certificate):
    try:
        expected,_=prepare(record)
        if digest(expected)!=digest(certificate):return False
        return digest(derive(record))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,json.JSONDecodeError):return False


def main():
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    start=time.perf_counter();proof=derive(record);path=HERE/'record_order_certificate.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(proof,indent=2)+'\n');assert verify(record,json.loads(path.read_text()))
    controls=[]
    for kind in ('source','record','drop_face','pending','unqualified_Y','order_box','global_claim'):
        bad=deepcopy(proof)
        if kind=='source':bad['source_hashes']['fake']='0'*64
        elif kind=='record':bad['record_binding']='0'*64
        elif kind=='drop_face':bad['axis_proofs'][0]['face_partial_proofs'].pop()
        elif kind=='pending':bad['axis_proofs'][0]['face_partial_proofs'][0]['pending_cells']=1
        elif kind=='unqualified_Y':
            axis=next(a for a in bad['axis_proofs'] if a['axis']==1)
            axis['qualified_samples'].append(next(k for k in range(200) if k not in axis['qualified_samples']))
        elif kind=='order_box':bad['axis_proofs'][0]['comparison_order_box_proved']=False
        else:bad['global_recovery_proved']=True
        assert not verify(record,bad);controls.append(kind)
    returned=derive(record);returned['axis_proofs'].clear();assert verify(record,proof)
    result=dict(status='pass',certificate_sha256=sha(path),qualified_counts=[len(p['qualified_samples']) for p in proof['axis_proofs']],
        three_completed_partial_proofs=True,all_leaf_arithmetic_replayed=True,
        tampering_rejected=controls,cache_mutation_rejected=True,seconds=time.perf_counter()-start,
        globally_certified_parameter_recovery=False)
    (HERE/'record_order_controls.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
