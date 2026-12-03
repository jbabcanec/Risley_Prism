"""Record-bound last normalized exit-root margins from signed propagation.

Assume the third normal exit root e<=ecap and reflect its tangential q>=0.
Then q>=sqrt(1-ecap^2), incoming x2=c*q-s*D has a positive lower bound,
and x1>=x2-sin18*sqrt(n2^2-1). Propagate signed lower position bounds
using the proved stage gains, correct signed distance endpoints and glass
index endpoints. This gives the third source argument P2+3*tglass>=-L.

For r=tan(phi3), the forward branch means r*q+e>0. Since the outgoing
slope is positive, d>=50 implies Y>=50*T-L*A=F(r), where
F(r)=[50*q-L*e-r*e*(50+L*q/D)]/(r*q+e).
Its r derivative is -[50+L*e*q*(e/D-1)]/(r*q+e)^2<0 when
50-L*ecap>0. Thus r may be replaced by its positive upper M=13/40
without assuming the actual last face is positive.

At M, T>=T(qmin,ecap), and
A<=min(1,ecap*(1+M/sqrt(n3lo^2-1))/(ecap+M*qmin)).
The resulting reflected output lower contradicts |observed|+eta. This
proves a NORMAL EXIT ROOT margin, unlike native_direction_caps' outgoing
vertical margin. Only actual sampled physicality is used, not path travel.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import native_stage_gain_caps as gains
from native_direction_caps import HERE,ROOT,plain,digest
from risley_lattice.exact_prior import NATIVE_NAMES
from risley_lattice.validated_arithmetic import DyadicContext

CAPS=(F(2,5),F(7,50))


def q(value):
    if isinstance(value,bool):raise ValueError('Boolean is not a coordinate')
    return F(value)


def validate_record(record,prior):
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong model or clock')
    if tuple(record['native_parameter_names'])!=tuple(NATIVE_NAMES):raise ValueError('Changed native coordinate order')
    lower=tuple(map(q,record['prior_lower']));upper=tuple(map(q,record['prior_upper']))
    if len(lower)!=18 or len(upper)!=18 or tuple(zip(lower,upper))!=prior:raise ValueError('Original native prior changed')
    count=record['n_samples'];eta=q(record['eta'])
    if type(count) is not int or count<1 or len(record['positions'])!=count or eta<0:raise ValueError('Invalid record dimensions or allowance')
    rows=tuple(tuple(map(q,row)) for row in record['positions'])
    if any(len(row)!=2 for row in rows):raise ValueError('Two axes per sample required')
    return rows,eta


def output_lower(ecap,prior,stage_gains,*,bits=128):
    ecap=q(ecap)
    if not 0<ecap<F(1,2):raise ValueError('Strict cap between0 and1/2 required')
    ctx=DyadicContext(bits);I=ctx.interval
    S=ctx.sincos_turns(F(18,360))[0].upper
    C=(1-I(S*S)).sqrt().lower
    beam_s,beam_c=ctx.sincos_turns(F(25,360));beam_tan=(beam_s/beam_c).upper
    qmin=(1-I(ecap*ecap)).sqrt().lower
    Dmax=I(prior[11][1]**2-qmin*qmin).sqrt().upper
    x2=C*qmin-S*Dmax
    x1=x2-S*I(prior[10][1]**2-1).sqrt().upper
    if not -1<x1<1 or not 0<x2<1:raise ValueError('Signed upstream ray bounds failed')
    def air_lower(x):return (I(x)/(1-I(x*x)).sqrt()).lower
    def glass_lower(x,stage):
        index=prior[9+stage][1 if x>=0 else 0]
        return (I(x)/I(index*index-x*x).sqrt()).lower,index
    P0=min(prior[16][0],prior[17][0])-6*beam_tan
    g1,n1=glass_lower(-beam_s.upper,0);T1=air_lower(x1)
    arg1=P0+3*g1;gap1=prior[13][0 if T1>=0 else 1]
    P1=stage_gains[0]*min(arg1,F(0))+gap1*T1
    g2,n2=glass_lower(x1,1);T2=air_lower(x2)
    arg2=P1+3*g2;P2=stage_gains[1]*min(arg2,F(0))+prior[13][0]*T2
    g3,n3=glass_lower(x2,2);source=P2+3*g3;L=max(F(0),-source)
    M=F(13,40);distance=prior[12][0]
    if qmin-M*ecap<=0 or distance-L*ecap<=0:raise ValueError('Terminal positivity/monotonicity failed')
    T=(I(qmin-M*ecap)/I(M*qmin+ecap)).lower
    Dfloor=I(prior[11][0]**2-1).sqrt().lower
    A=min(F(1),(I(ecap)*(1+I(M)/I(Dfloor))/I(ecap+M*qmin)).upper)
    bound=distance*T-L*A
    return dict(hypothetical_normal_exit_upper=ecap,reflected_tangential_lower=qmin,
        face_sine_abs=S,face_cosine_lower=C,normal_D_upper=Dmax,
        reflected_second_outgoing_lower=x2,reflected_first_outgoing_lower=x1,
        initial_position_lower=P0,first_glass_lower=g1,first_glass_index_endpoint=n1,
        first_air_slope_lower=T1,first_source_argument_lower=arg1,first_gap_endpoint=gap1,
        first_position_lower=P1,second_glass_lower=g2,second_glass_index_endpoint=n2,
        second_air_slope_lower=T2,second_source_argument_lower=arg2,second_gap_endpoint=prior[13][0],
        second_position_lower=P2,third_glass_lower=g3,third_glass_index_endpoint=n3,
        terminal_source_argument_lower=source,terminal_source_loss_upper=L,
        terminal_face_slope_comparison=M,terminal_distance_lower=distance,
        terminal_comparison_forward_denominator_lower=M*qmin,
        terminal_slope_numerator_lower=qmin-M*ecap,
        negative_r_derivative_bracket_lower=distance-L*ecap,
        terminal_D_lower=Dfloor,terminal_slope_lower=T,terminal_gain_upper=A,
        reflected_output_lower=bound,actual_last_face_sign_restricted=False,
        hypothetical_critical_exit_zero_retained=True)


def derive(record,*,bits=128):
    proof=gains.derive(bits=bits);prior=proof['original_prior'];rows,eta=validate_record(record,prior)
    ports=[];axes=[]
    for axis,ecap in enumerate(CAPS):
        bound=output_lower(ecap,prior,proof['gain_closed_uppers'],bits=bits)
        radius=max(abs(row[axis]) for row in rows)+eta
        gap=bound['reflected_output_lower']-radius
        if gap<=0:raise ValueError('Terminal root cap not contradicted by this record')
        axes.append(dict(axis=axis,strict_normal_exit_root_lower=ecap,closed_outer_lower=ecap,
            exact_compatible_output_radius=radius,exact_contradiction_gap=gap,proof=bound))
        ports.extend(dict(sample=k,axis=axis,time=F(k,20),normal_exit_root_lower=ecap) for k in range(len(rows)))
    hashes=dict(proof['source_hashes']);hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(format='record_terminal_normal_exit_margins_v1',model='independent_axis',clock='ideal_k_over_20',bits=bits,
        canonical_record_sha256=digest(record),exact_eta=eta,n_samples=len(rows),original_prior=prior,
        source_hashes=hashes,stage_gain_certificate_binding=digest(proof),stage_gain_caps=proof['gain_closed_uppers'],
        axes=tuple(axes),ports=tuple(ports),qualified_ports=len(ports),
        normalized_quantity='positive normal exit root chi of third physical prism; not outgoing vertical',
        only_actual_sample_physicality_used=True,no_homotopy_margin_claimed=True,
        all18_native_parameters_free=True,all_last_face_signs_retained=True,
        travel_sign_assumption_added=False,candidate_read=False,truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def select_ports(record,certificate,indices):
    if not verify(record,certificate):raise ValueError('Changed terminal-root source/record/certificate')
    indices=tuple(indices)
    if len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<record['n_samples'] for k in indices):raise ValueError('Invalid sample selection')
    chosen=set(indices)
    return tuple(dict(p) for p in certificate['ports'] if p['sample'] in chosen)
