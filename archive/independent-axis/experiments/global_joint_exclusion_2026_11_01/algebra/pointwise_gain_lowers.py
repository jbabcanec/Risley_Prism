"""Positive transfer-gain lower bounds on the qualified scalar output strip.

All original native parameters remain free.  For any physical scalar state
with |Y|<=R=max|observed_X|+eta, the already proved pointwise contradictions
give E2>=1/6 and E3>=2/5.  Native geometry independently gives E1>=3/10.

Write c=cos(phi)>0, s=sin(phi), m=s/c, q the exit normal tangential
component, E=sqrt(1-q^2)>0, D=sqrt(n^2-q^2)>E.  Inverse glass rotation
gives B=cD+sq and outgoing vertical v=cE+sq, hence

 A=B*E/(v*D)=(1+m*q/D)/(1+m*q/E).

If m*q<0, the physical denominator is positive and A>=1.  Otherwise
reflection permits q,m>=0. Let a=q/D and b=q/E. Then A decreases with m,
because a<=b, and with n, because a decreases with n. Its q derivative
has numerator m*(a'-b')+m^2*(a'*b-a*b'). Here
 D>=n*E implies a'=n^2/D^3<=1/E^3=b', and
 a'*b-a*b'=-(n^2-1)*q^3/(D^3*E^3)<=0.
Consequently an outer rectangular endpoint gives

 A >= (1+M*sqrt(1-e^2)/sqrt(n_hi^2-1+e^2))
       /(1+M*sqrt(1-e^2)/e),  M=13/40>tan(18 degrees).

No incoming-angle restriction or path-physicality premise is needed by this
last bound. All compared denominators are positive because e>0 and n>1.
The endpoint is evaluated with exact outward dyadic arithmetic. This proves
a helper bound, not a completed first-face derivative cap or global recovery.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json
import pointwise_partial_upper_certificate as foundation
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext

M=F(13,40)
FLOORS=(F(3,10),F(1,6),F(2,5))
LOWERS=(F(59,100),F(41,100),F(17,25))


def endpoint(normal_floor,index_upper,*,bits=128):
    e,n=F(normal_floor),F(index_upper)
    if not 0<e<=1 or n<=1:raise ValueError('Positive normal-root and glass margins required')
    I=DyadicContext(bits).interval;q=I(1-e*e).sqrt();D=I(n*n-1+e*e).sqrt()
    value=(1+M*q/D)/(1+M*q/e)
    return dict(normal_root_lower=e,index_upper=n,normal_tangential_interval=(q.lower,q.upper),
        normal_D_interval=(D.lower,D.upper),transfer_gain_lower_interval=(value.lower,value.upper))


def derive(record,*,bits=128):
    if type(bits) is not int or not 96<=bits<=256:raise ValueError('Exact precision96..256 required')
    base=foundation.basis(record,2,bits);prior=base['original_prior'];R=base['output_strip_abs_upper']
    ctx=DyadicContext(bits);I=ctx.interval;S,C=ctx.sincos_turns(F(18,360));X,_=ctx.sincos_turns(F(25,360))
    if S.upper/C.lower>=M:raise ValueError('Native face tangent cap not proved')
    nlo=min(a for a,b in prior[9:12]);nhi=max(b for a,b in prior[9:12])
    Dfloor=C.lower*I(nlo*nlo-1).sqrt().lower-S.upper
    # The whole native incoming rectangle has q_x,q_phi>0 since D>0.
    # Positive incoming/face extrema make q increase with n as well.
    q1=C*I(X.upper)+S*I(nhi*nhi-X.upper*X.upper).sqrt()
    if Dfloor<=0 or q1.upper*q1.upper>=1-FLOORS[0]**2:raise ValueError('Universal first normal-root floor failed')
    rows=[]
    for j,(e,lower) in enumerate(zip(FLOORS,LOWERS)):
        row=endpoint(e,prior[9+j][1],bits=bits)
        if row['transfer_gain_lower_interval'][0]<=lower:raise ValueError('Proposed gain lower did not close')
        rows.append(dict(physical_prism=j+1,closed_gain_lower=lower,**row))
    source_hashes=dict(base['source_hashes']);source_hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='pointwise_native_transfer_gain_lowers.v1',record_binding=digest(record),
        source_hashes=source_hashes,original_prior=prior,output_strip_abs_upper=R,
        scope='Every physical scalar state on the original native prior with abs(output)<=R',
        generic_strip_foundation_binding=digest(base),
        second_root_contradiction_threshold=base['second_root_contradiction_threshold'],
        third_root_contradiction_threshold=base['third_root_contradiction_threshold'],
        normal_root_closed_lowers=FLOORS,lower_gain_bounds=LOWERS,
        native_tangent_upper=M,proved_native_tangent_upper=S.upper/C.lower,
        native_normal_D_strict_lower=Dfloor,first_normal_root_squared_gap=1-q1.upper*q1.upper-FLOORS[0]**2,
        endpoint_proofs=rows,bits=bits,
        negative_mq_branch_gain_at_least_one=True,positive_mq_branch_endpoint_monotonicity=True,
        incoming_component_cap_not_used_in_gain_comparison=True,
        all18_unknown_native_parameters=True,original_broad_prior_retained=True,
        helper_gain_lower_bounds_proved=True,first_partial_upper_proved_here=False,
        candidate_or_truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


def gain_lowers(record,certificate=None):
    if certificate is None:certificate=derive(record)
    elif not verify(record,certificate):raise ValueError('Changed pointwise gain-lower certificate')
    return tuple(map(F,certificate['lower_gain_bounds']))


if __name__=='__main__':
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    proof=derive(record);out=HERE/'pointwise_gain_lower_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(proof),indent=2)+'\n')
    assert verify(record,json.loads(out.read_text()))
    print(json.dumps(dict(lower_gain_bounds=plain(proof['lower_gain_bounds']),
        endpoint_lower_bounds=[float(p['transfer_gain_lower_interval'][0]) for p in proof['endpoint_proofs']],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)),flush=True)
