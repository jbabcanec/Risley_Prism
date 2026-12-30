"""Exact Qbar2(u2) correlation on the original native output-strip domain.

The inverse algebra is q=c*u+s*v, E=c*v-s*u, D=sqrt(n^2-q^2),
x=c*q-s*D, B=c*D+s*q, where v=sqrt(1-u^2). The extension allows
E<0 and non-native x; D>0 and B>0 still hold on |u|<=24/25,
|phi|<=18 and the original glass intervals. It therefore retains every
physical inverse while avoiding an unjustified positive-E comparison cube.

x_phi=(E-D)B/D<0 and x_n=-s*n/D. At phi=+18,n_hi, x_u=B*E/(v*D)
changes from positive to negative only at u=cos18; the minimum on any
interval is at an endpoint. At phi=-18 the only stationary point is a
minimum, so the maximum is at an endpoint. Both endpoint evaluations are
used, then x is intersected with the proved first-air bound[-4/5,4/5].

The existing inverse-first-ray lemma encloses Qbar1(x). All original gap,
glass and positive-gain sign cases are retained in
 Qbar2=A2*(Qbar1(x)+gap*x/sqrt(1-x^2)+3*x/sqrt(n2^2-x^2)).
This is a necessary correlation, not an imposed narrower native prior.
"""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import hashlib,json
import upstream_position_correlation_v2 as first
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext

Nonphysical=first.Nonphysical
U2CAP=F(24,25);U1CAP=F(4,5);ALO=F(41,100);AHI=F(16,15);QCAP=F(67,2)

@lru_cache(maxsize=16)
def constants(bits,nlo,nhi):
    ctx=DyadicContext(bits);I=ctx.interval;S,C=ctx.sincos_turns(F(18,360))
    vmin=I(1-U2CAP*U2CAP).sqrt().lower;dmin=I(nlo*nlo-1).sqrt().lower
    bmin=C.lower*dmin-S.upper;factor=C.lower-S.upper/dmin
    if nlo<=1 or not vmin>0 or not dmin>F(83,100) or not bmin>F(957,2000) or factor<=0:
        raise ValueError('Inverse second-stage algebraic extension is not regular')
    return S.lower,S.upper,C.lower,C.upper,vmin,dmin,bmin,factor,nlo,nhi

def endpoint(u,face_sign,I,cs):
    slo,shi,clo,chi,*_=cs;s=face_sign*I(slo,shi);c=I(clo,chi);v=I(1-u*u).sqrt()
    q=c*u+s*v;D=(I(cs[-1]**2)-q*q).sqrt()
    return c*q-s*D

def details(u2):
    prior=first.native_prior();nlo,nhi=prior[10];I=u2.context.interval
    cs=constants(u2.context.bits,nlo,nhi)
    lo=max(-U2CAP,u2.lower);hi=min(U2CAP,u2.upper)
    if lo>hi:raise Nonphysical('Second air ray violates the qualified direction bound')
    low_values=[endpoint(u,1,I,cs) for u in (lo,hi)]
    high_values=[endpoint(u,-1,I,cs) for u in (lo,hi)]
    incoming_lo=max(-U1CAP,min(v.lower for v in low_values))
    incoming_hi=min(U1CAP,max(v.upper for v in high_values))
    if incoming_lo>incoming_hi:raise Nonphysical('No original first-air ray produces the second ray')
    # The existing first-ray lemma repeats the exact first-direction clipping.
    upstream=first.details(I(incoming_lo,incoming_hi));x=upstream['outgoing_first_ray']
    a=max(-U1CAP,x.lower);b=min(U1CAP,x.upper)
    Tlo=I(a)/I(1-a*a).sqrt();Thi=I(b)/I(1-b*b).sqrt()
    nglo=nhi if a>=0 else nlo;nghi=nlo if b>=0 else nhi
    glo=I(a)/I(nglo*nglo-a*a).sqrt();ghi=I(b)/I(nghi*nghi-b*b).sqrt()
    air=I(Tlo.lower,Thi.upper);glass=I(glo.lower,ghi.upper)
    argument=upstream['Qbar1']+I(*prior[13])*air+3*glass
    raw=I(ALO,AHI)*argument;qlo=max(-QCAP,raw.lower);qhi=min(QCAP,raw.upper)
    if qlo>qhi:raise Nonphysical('Correlated second source argument contradicts its prior-wide cap')
    return dict(outgoing_second_ray=I(lo,hi),incoming_first_ray=I(a,b),first_upstream=upstream,
        first_air_slope=air,second_glass_slope=glass,second_source_argument=argument,Qbar2=I(qlo,qhi))

def enclosure(u2):return details(u2)['Qbar2']

def derive(record,*,bits=128):
    predecessor=first.derive(record,bits=bits);prior=first.native_prior()
    lower=first.old.gains.derive(record,bits=bits)
    generic=first.old.gains.foundation.kernel.foundations(record,2,bits=bits)
    upper=first.old.gains.foundation.kernel.gains.derive(bits=128)
    if (any(p['original_prior']!=prior for p in (predecessor,lower,generic,upper)) or
        predecessor['output_strip_abs_upper']!=generic['output_strip_abs_upper'] or
        F(lower['lower_gain_bounds'][1])!=ALO or F(upper['gain_closed_uppers'][1])!=AHI or
        tuple(map(F,generic['outgoing_abs_caps']))!=(U1CAP,U2CAP,F(15,16)) or
        F(generic['rounded_source_argument_bounds'][1])!=QCAP):raise ValueError('Existing uniform upstream hypotheses changed')
    cs=constants(bits,*prior[10]);sources={}
    for proof in (predecessor,lower,generic,upper):
        for name,value in proof['source_hashes'].items():
            if name in sources and sources[name]!=value:raise ValueError('Conflicting source versions')
            sources[name]=value
    sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='two_prism_upstream_position_correlation.v1',record_binding=digest(record),source_hashes=sources,
        original_prior=prior,output_strip_abs_upper=generic['output_strip_abs_upper'],bits=bits,
        scope='Every physical scalar state on the original native prior with abs(output)<=R',
        first_inverse_proof_binding=digest(predecessor),generic_strip_binding=digest(generic),
        second_gain_lower_binding=digest(lower),second_gain_upper_binding=digest(upper),
        outgoing_second_abs_cap=U2CAP,incoming_first_abs_cap=U1CAP,second_index_interval=prior[10],
        second_gain_interval=(ALO,AHI),prior_wide_Qbar2_abs_cap=QCAP,
        inverse_wedge_sine=cs[:2],inverse_wedge_cosine=cs[2:4],inverse_outgoing_vertical_lower=cs[4],
        inverse_D_lower=cs[5],inverse_B_lower=cs[6],inverse_factor_lower=cs[7],
        extension_allows_negative_E_and_non_native_incoming_x=True,
        inverse_identities=('q^2+E^2=1','D^2-E^2=n^2-1','x_phi=(E-D)*B/D','x_n=-s*n/D','x_u=B*E/(v*D)'),
        endpoint_rule='minimum of both +18,n_hi endpoints; maximum of both -18,n_hi endpoints; then clip to first-ray native cap',
        both_endpoints_required_beyond_cos18_turning_point=True,
        source_identity='Qbar2=A2*(Qbar1+gap*T1+3*glass2)',
        signed_source_air_glass_gain_cases_retained=True,full_original_gap_source_index_priors_retained=True,
        helper_correlation_proved=True,complete_partial_upper_proved_here=False,candidate_or_truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False

if __name__=='__main__':
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());proof=derive(record)
    out=HERE/'upstream_two_prism_position_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(proof),indent=2)+'\n');assert verify(record,json.loads(out.read_text()))
    I=DyadicContext(96).interval;x=I(F(.3592950426321199));result=details(x)
    print(json.dumps(dict(inverse_first_ray=[float(result['incoming_first_ray'].lower),float(result['incoming_first_ray'].upper)],
        Qbar2=[float(result['Qbar2'].lower),float(result['Qbar2'].upper)],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        global_recovery_proved=False)))
