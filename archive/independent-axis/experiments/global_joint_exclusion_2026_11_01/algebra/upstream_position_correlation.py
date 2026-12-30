"""Exact first-ray/source-position correlation on the original native prior.

For the first prism u1=x0+s1*(D1-E1). Native E1>=3/10 implies
 D1-E1<=sqrt(n_hi^2-1+(3/10)^2)-3/10 = delta_max.
Thus every x0 compatible with a proposed u1 interval lies in
 [u1.lo-S*delta_max,u1.hi+S*delta_max] intersect [-sin25,sin25].

Qbar1=A1*(source+6*T(x0)+3*g(x0,n1)), with source in[-5,5],
T increasing, and g increasing in x0 and decreasing in n for x0>=0
(increasing in n for x0<=0). The exact certified gain interval
[59/100,41/40] then bounds Qbar1 without discarding the ray correlation.

derive(record) binds the generic qualified-strip and gain proofs once.
enclosure(x1) takes a DyadicInterval and returns a DyadicInterval in the
same context; constants are cached by precision and original binary prior.
An empty upstream beam range raises the existing Nonphysical exception.
No earlier proof source is changed and no fitted/candidate prior is used.
"""
from fractions import Fraction as F
from pathlib import Path
from functools import lru_cache
import hashlib,json
import pointwise_gain_lowers as gains
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext

Nonphysical=gains.foundation.kernel.air.base.Nonphysical
ALO=F(59,100);AHI=F(41,40);ELO=F(3,10)


@lru_cache(maxsize=1)
def native_prior():
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    expected=((-F(7,2),F(7,2)),)*3+((-F(18),F(18)),)*6+((F(1.3),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))+((-F(25),F(25)),)*2+((-F(5),F(5)),)*2
    if prior!=expected:raise ValueError('Exact original native prior required')
    return prior


@lru_cache(maxsize=16)
def constants(bits,nlo,nhi):
    ctx=DyadicContext(bits);I=ctx.interval;S,C=ctx.sincos_turns(F(18,360));X,_=ctx.sincos_turns(F(25,360))
    Dlower=C.lower*I(nlo*nlo-1).sqrt().lower-S.upper
    q1=C*I(X.upper)+S*I(nhi*nhi-X.upper*X.upper).sqrt()
    if Dlower<=0 or q1.upper*q1.upper>=1-ELO*ELO:raise ValueError('Native first root floor failed')
    delta=I(nhi*nhi-1+ELO*ELO).sqrt().upper-ELO
    endpoint=gains.endpoint(ELO,nhi,bits=bits)
    if endpoint['transfer_gain_lower_interval'][0]<=ALO:raise ValueError('First gain lower failed')
    return S.upper,X.upper,delta,S.upper*delta,nlo,nhi,Dlower,1-q1.upper*q1.upper-ELO*ELO


def details(x1):
    prior=native_prior();nlo,nhi=prior[9];I=x1.context.interval
    S,X,delta,bump,_,_,_,_=constants(x1.context.bits,nlo,nhi)
    lo=max(-X,x1.lower-bump);hi=min(X,x1.upper+bump)
    if lo>hi:raise Nonphysical('No original first-prism beam can produce this outgoing ray')
    Tlo=I(lo)/I(1-lo*lo).sqrt();Thi=I(hi)/I(1-hi*hi).sqrt()
    nglo=nhi if lo>=0 else nlo;nghi=nlo if hi>=0 else nhi
    glo=I(lo)/I(nglo*nglo-lo*lo).sqrt();ghi=I(hi)/I(nghi*nghi-hi*hi).sqrt()
    argument=I(-5+6*Tlo.lower+3*glo.lower,5+6*Thi.upper+3*ghi.upper)
    Q=I(ALO,AHI)*argument
    return dict(incoming_beam_sine=I(lo,hi),source_argument=argument,Qbar1=Q)


def enclosure(x1):return details(x1)['Qbar1']


def derive(record,*,bits=128):
    prior=native_prior();proof=gains.derive(record,bits=bits)
    if proof['original_prior']!=prior or F(proof['lower_gain_bounds'][0])!=ALO:raise ValueError('Gain source scope mismatch')
    upper=gains.foundation.kernel.gains.derive(bits=128)
    if upper['original_prior']!=prior or F(upper['gain_closed_uppers'][0])!=AHI:raise ValueError('First gain upper scope mismatch')
    S,X,delta,bump,nlo,nhi,Dlower,rootgap=constants(bits,*prior[9])
    hashes=dict(proof['source_hashes']);hashes.update(upper['source_hashes']);hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(schema='first_ray_upstream_position_correlation.v1',record_binding=digest(record),source_hashes=hashes,
        original_prior=prior,output_strip_abs_upper=proof['output_strip_abs_upper'],bits=bits,
        scope='Every physical scalar state on original native priors in the qualified output strip',
        first_normal_root_lower=ELO,first_normal_D_lower=Dlower,first_normal_root_squared_gap=rootgap,
        wedge_sine_upper=S,beam_sine_abs_upper=X,first_normal_gap_upper=delta,first_horizontal_increment_abs_upper=bump,
        first_index_interval=(nlo,nhi),first_gain_interval=(ALO,AHI),
        gain_lower_proof_binding=digest(proof),gain_upper_proof_binding=digest(upper),
        exact_identity='u1=x0+s1*(D1-E1); Qbar1=A1*(source+6*x0/sqrt(1-x0^2)+3*x0/sqrt(n1^2-x0^2))',
        incoming_and_glass_slope_sign_cases_retained=True,full_original_source_gap_screen_priors_retained=True,
        cache_contains_only_immutable_rational_constants=True,candidate_or_truth_read=False,
        upstream_position_correlation_proved=True,complete_partial_upper_proved_here=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError,OSError):return False


if __name__=='__main__':
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text());proof=derive(record)
    out=HERE/'upstream_position_correlation_certificate.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(proof),indent=2)+'\n');assert verify(record,json.loads(out.read_text()))
    I=DyadicContext(96).interval;test=enclosure(I(F(.4690890654118626)))
    print(json.dumps(dict(gain_interval=plain(proof['first_gain_interval']),
        first_horizontal_increment_abs_upper=float(proof['first_horizontal_increment_abs_upper']),
        counterexample_ray_Q_interval=[float(test.lower),float(test.upper)],global_recovery_proved=False)),flush=True)
