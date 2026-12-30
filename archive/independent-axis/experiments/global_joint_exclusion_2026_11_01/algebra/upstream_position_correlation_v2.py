"""Exact inverse-first-ray bounds, retaining the original native hardware box.

For outgoing horizontal u, v=sqrt(1-u^2), define q=c*u+s*v,
E=c*v-s*u, D=sqrt(n^2-q^2), x=c*q-s*D and B=c*D+s*q.
The whole comparison cube |u|<=4/5, |phi|<=18 degrees, native n
has E>0, D>0 and B>0. Thus it is a connected regular inverse extension,
even at algebraic points whose resulting x is outside the native beam range.

  x_u=B*E/(v*D)>0; x_phi=-(D-E)*B/D<0; x_n=-s*n/D.

The smallest possible x is the endpoint (u.lo,+18,n_hi); the largest is
(u.hi,-18,n_hi). Intersect these enclosures with the original +/-sin25
beam bound before computing the sign-aware glass and air slopes. The exact
gain interval [59/100,41/40] then bounds the entire signed source argument.
This is a necessary upstream restriction, not a new independent prior.
"""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import hashlib,json
import upstream_position_correlation as old
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext

Nonphysical=old.Nonphysical
ALO=old.ALO;AHI=old.AHI;UCAP=F(4,5)
native_prior=old.native_prior


@lru_cache(maxsize=16)
def constants(bits,nlo,nhi):
    ctx=DyadicContext(bits);I=ctx.interval
    S,C=ctx.sincos_turns(F(18,360));X,_=ctx.sincos_turns(F(25,360))
    vmin=I(1-UCAP*UCAP).sqrt().lower
    emin=C.lower*vmin-S.upper*UCAP
    dmin=I(nlo*nlo-1).sqrt().lower
    bmin=C.lower*dmin-S.upper
    if not (emin>F(8,25) and dmin>F(83,100) and bmin>F(957,2000)):
        raise ValueError('Inverse comparison rectangle is not certified regular')
    if nlo<=1 or not 0<S.lower<=S.upper<1 or not C.lower>0:
        raise ValueError('Inverse face/index branch changed')
    return S.lower,S.upper,C.lower,C.upper,X.upper,vmin,emin,dmin,bmin,nlo,nhi


def inverse_endpoint(u,face_sign,I,constants_):
    slo,shi,clo,chi,*_=constants_
    s=face_sign*I(slo,shi);c=I(clo,chi);v=I(1-u*u).sqrt();nhi=constants_[-1]
    q=c*u+s*v;D=(I(nhi*nhi)-q*q).sqrt()
    return c*q-s*D


def details(x1):
    nlo,nhi=native_prior()[9];I=x1.context.interval
    cs=constants(x1.context.bits,nlo,nhi);X=cs[4]
    ulo=max(-UCAP,x1.lower);uhi=min(UCAP,x1.upper)
    if ulo>uhi:raise Nonphysical('Outgoing first ray violates the native first-direction bound')
    endpoint_lo=inverse_endpoint(ulo,1,I,cs);endpoint_hi=inverse_endpoint(uhi,-1,I,cs)
    lo=max(-X,endpoint_lo.lower);hi=min(X,endpoint_hi.upper)
    if lo>hi:raise Nonphysical('Inverse first ray has no original native beam')
    Tlo=I(lo)/I(1-lo*lo).sqrt();Thi=I(hi)/I(1-hi*hi).sqrt()
    nglo=nhi if lo>=0 else nlo;nghi=nlo if hi>=0 else nhi
    glo=I(lo)/I(nglo*nglo-lo*lo).sqrt();ghi=I(hi)/I(nghi*nghi-hi*hi).sqrt()
    argument=I(-5+6*Tlo.lower+3*glo.lower,5+6*Thi.upper+3*ghi.upper)
    return dict(outgoing_first_ray=I(ulo,uhi),incoming_beam_sine=I(lo,hi),
        source_argument=argument,Qbar1=I(ALO,AHI)*argument)


def enclosure(x1):return details(x1)['Qbar1']


def derive(record,*,bits=128):
    base=old.derive(record,bits=bits);prior=native_prior()
    cs=constants(bits,*prior[9]);slo,shi,clo,chi,X,vmin,emin,dmin,bmin,nlo,nhi=cs
    hashes=dict(base['source_hashes']);hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='first_ray_upstream_position_inverse_correlation.v2',record_binding=digest(record),source_hashes=hashes,
        original_prior=prior,output_strip_abs_upper=base['output_strip_abs_upper'],bits=bits,
        scope='Every physical scalar state on original native priors in the qualified output strip',
        predecessor_gain_and_native_direction_binding=digest(base),outgoing_first_abs_cap=UCAP,
        inverse_comparison_wedge_sine=(slo,shi),inverse_comparison_wedge_cosine=(clo,chi),
        beam_sine_abs_upper=X,inverse_comparison_vertical_lower=vmin,
        inverse_comparison_E_lower=emin,inverse_comparison_D_lower=dmin,inverse_comparison_B_lower=bmin,
        first_index_interval=(nlo,nhi),first_gain_interval=(ALO,AHI),
        inverse_derivative_identities=('x_u=B*E/(v*D)','x_phi=-(D-E)*B/D','x_n=-s*n/D'),
        extremizing_endpoints=('lower:(u.lo,+18,n_hi)','upper:(u.hi,-18,n_hi)'),
        algebraic_inverse_extension_allows_non_native_x_before_beam_intersection=True,
        incoming_and_glass_slope_sign_cases_retained=True,full_original_source_gap_screen_priors_retained=True,
        cache_contains_only_immutable_rational_constants=True,candidate_or_truth_read=False,
        upstream_position_correlation_proved=True,complete_partial_upper_proved_here=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());proof=derive(record)
    out=HERE/'upstream_position_correlation_v2_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(proof),indent=2)+'\n');assert verify(record,json.loads(out.read_text()))
    I=DyadicContext(96).interval;x=I(F(.4690890654118626));new=details(x);previous=old.details(x)
    print(json.dumps(dict(inverse_physical_margins=[float(proof[k]) for k in ('inverse_comparison_E_lower','inverse_comparison_D_lower','inverse_comparison_B_lower')],
        new_beam_lower=float(new['incoming_beam_sine'].lower),old_beam_lower=float(previous['incoming_beam_sine'].lower),
        new_Q_lower=float(new['Qbar1'].lower),old_Q_lower=float(previous['Qbar1'].lower),global_recovery_proved=False)),flush=True)
