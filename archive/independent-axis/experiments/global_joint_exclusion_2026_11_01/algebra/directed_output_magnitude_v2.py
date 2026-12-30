"""Versioned composition of stronger uniform caps into directed sample differences.

Analytic continuation argument (fixed hardware, one scalar axis).
Let a,b be physical projected-face vectors in the native cube with
Fa,Fb in [-R,R]. Suppose Fa>Fb, and set h=(a-b)_+, c=a-h=min(a,b).
Follow z(t)=a-t*h while F(z(t))>Fb. On this part of the path, the
uniform positive partials imply F is nonincreasing, so Fb<F<=Fa.
Thus |F|<=R follows from the differential inequality; it is not assumed
on an arbitrary connecting segment. The pointwise output-contradiction
theorems then impose E2>1/6,E3>2/5. The universal first-root bound and
the derived positive forward-ray and normal-D bounds keep every radical
and denominator away from the physical boundary. Compactness/continuity
therefore extend this path unless it reaches Fb or t=1.

If t=1 is reached, c<=b and both are physical states in the same strip.
The previously proved physical order-box argument and uniform positive
partials imply F(c)<=F(b), so the path has reached Fb in either case.
Integrating 0<=partial_i F<=M_i to that first hitting time t*<=1 gives

       Fa-Fb <= sum_i M_i max(0,a_i-b_i).

When Fa<=Fb the same inequality is immediate. Apply the statement with
a,b reversed for the other sign. Compatible observation errors at the
two endpoints contribute exactly 2*eta. No physical straight path from
a to b, no independent prism permutation, and no amplitude approximation
are assumed. The path uses the scalar transfer kernel; its face cube is
the same cube covered by the uniform physical/output-strip certificates.

The first/second monotonicity leaves are uniform inequalities on that
ray cube. Their extension from qualified actual endpoints to ANY physical
state in the strip is justified afresh by the generic output-strip margin
certificates, not by relabeling an observation-only theorem.

This gate stays closed until all three cap proofs are complete and fully
replayed. Partial covers and numerical caps cannot authorize exclusions.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent/'ibex'),str(HERE.parent/'spectral')]
from native_direction_caps import plain,digest
import record_order_certificate as order
import pointwise_partial_upper_certificate as later
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext
_VERIFIED={}
POSITIVE_RECEIPT=HERE/'record_order_certificate.json'
POSITIVE_SHA='e1ebf85cddb6abe9b4296ee822592596aca7af1ece5ace861f443b233dadb030'


def verified_positive_receipt(record):
    """Reuse only the exact prior complete proof, checking every descendant.

    The original complete positive-partial arithmetic replay is unchanged.
    order.prepare rechecks all source/artifact hashes and reconstructs its
    entire record-specific theorem. A new cap proof cannot substitute a new
    unsigned positivity result. derive(...,recheck_positive=True) also invokes
    the complete verifier; a warm process can reuse its validated caches.
    Use a new Python process to require another full leaf-arithmetic replay.
    """
    if hashlib.sha256(POSITIVE_RECEIPT.read_bytes()).hexdigest()!=POSITIVE_SHA:
        raise ValueError('Changed completed positive-order receipt')
    positive,_=order.prepare(record)
    if digest(positive)!=digest(json.loads(POSITIVE_RECEIPT.read_text())):
        raise ValueError('Completed positivity receipt no longer matches its current inputs')
    return positive


def current_key(record,certificates):
    # Every cache hit still checks all current transitive positive-proof
    # sources/artifacts. Upper leaves are embedded in the certificate except
    # the explicitly hash-bound first-face tree/input artifacts below.
    positive=verified_positive_receipt(record)
    for cert in certificates:
        for group in ('source_hashes','artifact_hashes'):
            for name,expected in cert.get(group,{}).items():
                if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=expected:
                    raise ValueError('Changed directed-proof '+group+': '+name)
    return digest((record,certificates,positive,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))


def prior_of(certificate):return tuple(tuple(F(v) for v in pair) for pair in certificate['original_prior'])


def derive(record,partial_certificates,*,recheck_positive=False):
    if len(partial_certificates)!=3:raise ValueError('All three complete derivative caps are required')
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong optical observation contract')
    radius=max(abs(F(row[0])) for row in record['positions'])+F(record['eta'])
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    caps=[]
    # Cheap scope rejection precedes expensive exact leaf replay.
    for j,cert in enumerate(partial_certificates):
        if (cert.get('face_index')!=j or cert.get('complete') is not True or
            cert.get('pending_cells')!=0 or cert.get('derivative_coordinate')!='projected_face_sine' or
            cert.get('all_physical_scalar_states_in_output_strip') is not True or
            cert.get('global_recovery_proved') is not False):
            raise ValueError('Incomplete or incorrectly scoped partial cap')
        if F(cert['output_strip_abs_upper'])!=radius or prior_of(cert)!=prior:raise ValueError('Cap strip/prior mismatch')
        upper=F(cert['uniform_partial_upper'])
        if upper<=0:raise ValueError('A positive derivative upper bound is required')
        caps.append(upper)
    cache_key=current_key(record,partial_certificates)
    if recheck_positive and digest(order.derive(record))!=digest(verified_positive_receipt(record)):
        raise ValueError('Positive-partial verification changed')
    if cache_key in _VERIFIED:return deepcopy(_VERIFIED[cache_key])
    try:
        if partial_certificates[0].get('schema')=='exact_first_face_output_strip_upper.v3':
            import first_face_upper_v4_certificate as first
        elif partial_certificates[0].get('schema')=='exact_first_face_output_strip_upper.v2':
            import first_face_upper_v3_certificate as first
        elif partial_certificates[0].get('schema')=='exact_first_face_output_strip_upper.v1':
            import first_face_upper_certificate as first
        else:raise ValueError('Unknown first-face proof adapter')
    except ImportError as error:raise ValueError('First-face complete replay adapter is not available') from error
    if not first.verify(record,partial_certificates[0]):raise ValueError('First-face cap failed complete replay')
    for certificate in partial_certificates[1:]:
        if certificate.get('schema')=='recorded_later_scalar_partial_upper_768.v3':
            import later_partial_upper_768_v3_certificate as adapter
        elif certificate.get('schema')=='recorded_later_scalar_partial_upper_512.v3':
            import later_partial_upper_512_v3_certificate as adapter
        elif certificate.get('schema')=='recorded_later_scalar_partial_upper_512.v2':
            import later_partial_upper_512_v2_certificate as adapter
        elif certificate.get('schema')=='recorded_pointwise_scalar_partial_upper.v1':
            adapter=later
        else:raise ValueError('Unknown later-face proof adapter')
        if not adapter.verify(record,certificate):raise ValueError('Later-face cap failed complete replay')
    positive=verified_positive_receipt(record)
    # Independently bind the common pointwise physical strip/domain. The
    # kernels behind both later caps prove these margins for ANY scalar state.
    generic=later.basis(record,2,partial_certificates[2]['bits'])
    if prior_of(generic)!=prior or F(generic['output_strip_abs_upper'])!=radius:raise ValueError('Generic strip changed')
    if (tuple(map(F,generic['root_closed_lowers']))!=(F(1,6),F(2,5)) or
        min(F(generic['second_root_contradiction_threshold']),F(generic['third_root_contradiction_threshold']))<=radius or
        generic['only_actual_record_points_claimed'] is not False):raise ValueError('Pointwise strip margins do not imply the domain')
    if positive['original_prior']!=plain(prior):raise ValueError('Positive-partial prior changed')
    for axis in positive['axis_proofs']:
        if (axis['comparison_order_box_proved'] is not True or len(axis['face_partial_proofs'])!=3
            or any(p['complete'] is not True or p['pending_cells']!=0 for p in axis['face_partial_proofs'])):
            raise ValueError('Incomplete scalar positivity/order proof')
    # The same uniform scalar domain is being used; every pointwise strip
    # state has these bounds independently of which sample it represents.
    required_caps=(F(4,5),F(24,25),F(15,16));required_vertical=(F(3,5),F(7,25),F(7,20))
    if (tuple(map(F,generic['outgoing_abs_caps']))!=required_caps or
        tuple(map(F,generic['outgoing_vertical_lowers']))!=required_vertical):raise ValueError('Pointwise strip has different direction bounds')
    for axis in positive['axis_proofs']:
        if tuple(map(F,axis['outgoing_abs_caps']))!=required_caps or tuple(map(F,axis['outgoing_vertical_lowers']))!=required_vertical:
            raise ValueError('Positive partials were proved on another ray domain')
    # Uniform first-root and normal-D margins independently close the other
    # potential physical-boundary exits in the continuation argument.
    ctx=DyadicContext(128);I=ctx.interval;S,C=ctx.sincos_turns(F(18,360));X,_=ctx.sincos_turns(F(25,360))
    nlo=min(a for a,b in prior[9:12]);nhi=max(b for a,b in prior[9:12])
    Dfloor=C.lower*I(nlo*nlo-1).sqrt().lower-S.upper
    q1=C*I(X.upper)+S*I(nhi*nhi-X.upper*X.upper).sqrt()
    if Dfloor<=0 or q1.upper*q1.upper>=1-F(3,10)**2:raise ValueError('Uniform boundary margins failed')
    boundary=dict(normal_D_strict_lower=Dfloor,first_normal_root_strict_lower=F(3,10),
        later_normal_root_closed_lowers=(F(1,6),F(2,5)),forward_vertical_closed_lowers=required_vertical,
        boundary_exit_inside_output_strip_impossible=True)
    qualified=[]
    eta=F(record['eta'])
    for axis in (0,1):
        samples=[k for k,row in enumerate(record['positions']) if abs(F(row[axis]))+eta<=radius]
        qualified.append(dict(axis=axis,qualified_samples=samples))
    sources=dict(positive['source_hashes']);artifacts=dict(positive['artifact_hashes'])
    artifacts[str(POSITIVE_RECEIPT.relative_to(ROOT))]=POSITIVE_SHA
    for cert in (*partial_certificates,generic):
        for name,value in cert['source_hashes'].items():
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value:raise ValueError('Changed cap source')
            if name in sources and sources[name]!=value:raise ValueError('Cap source versions disagree')
            sources[name]=value
    sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=plain(dict(schema='verified_directed_scalar_output_magnitude.v2',
        model='independent_axis',clock='ideal_k_over_20',record_binding=digest(record),
        original_prior=prior,output_strip_abs_upper=radius,partial_caps=caps,
        partial_certificate_bindings=[digest(c) for c in partial_certificates],
        positive_order_certificate_binding=digest(positive),generic_strip_binding=digest(generic),
        positive_order_receipt_sha256=POSITIVE_SHA,
        positive_order_dependency='Prior complete exact replay, with every current source/artifact and the full reconstructed theorem checked',
        physical_boundary_margins=boundary,
        source_hashes=sources,positive_order_artifact_hashes=artifacts,
        qualified_samples_by_axis=qualified,derivative_coordinate='projected_face_sine',
        necessary_directed_magnitude_proved=True,
        necessary_inequality='sign*(observed[k,axis]-observed[l,axis])-2*eta <= sum_i M_i*max(0,sign*(s_i(k)-s_i(l)))',
        proof_route='Descend toward componentwise minimum, stopping at the other endpoint output; strip margins prevent physical exit',
        arbitrary_connecting_path_assumed_physical=False,unknown_native_parameters=18,
        original_broad_priors_retained=True,physical_prism_order_retained=True,
        candidate_read=False,truth_read=False,global_recovery_proved=False))
    if current_key(record,partial_certificates)!=cache_key:raise ValueError('Proof inputs changed during complete replay')
    _VERIFIED[cache_key]=deepcopy(result)
    return deepcopy(result)


def verify(record,partial_certificates,certificate):
    try:return digest(derive(record,partial_certificates))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError,ImportError):return False
