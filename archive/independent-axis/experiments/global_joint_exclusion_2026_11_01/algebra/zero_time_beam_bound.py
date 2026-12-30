"""Native-prior t0 Y envelope and a direct global lower beam-angle bound.

The small t0 Y faces come from BOTH native wedge and phase bounds, not from
small unknown wedges: |s_i|<=sin18². The complete original prior is retained.
For each stage, bound the entire symmetric incoming/face/index rectangle.
Prove D>0, |q|<1 and positive outgoing vertical BEFORE monotone comparison.
The outgoing ray maximum is then the positive endpoint (X,smax,nmax).

To refute beta_y<=b, use its SIGNED ray upper initialized at sin b. Positive
endpoint face/index bounds propagate a signed ray upper. Position advances
with A*argument <= Amax*max(argument_upper,0). For a negative outgoing slope
upper, multiply by the MINIMUM distance, not its maximum. These inequalities
preserve negative contributions safely and impose no internal travel sign.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
from native_signed_cone import HERE,ROOT,plain,digest,q,derive as validate_original_record
from risley_lattice.validated_arithmetic import DyadicContext

GAIN_CAPS=(F(1093,1000),F(1117,1000),F(1149,1000))

def source_hashes():
    paths=(Path(__file__),HERE/'native_signed_cone.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/fmodel.py',
        ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}

def prior_envelope(prior,bits=128):
    ctx=DyadicContext(bits);I=ctx.interval
    sine18=ctx.sincos_turns(F(1,20))[0]
    face=sine18.upper**2  # exact OUTER rational projected-sine cap.
    c=(1-I(face*face)).sqrt();cmin=c.lower
    X=ctx.sincos_turns(F(5,72))[0].upper
    stages=[]
    for i in range(3):
        nlo,nhi=prior[9+i]
        Bmin=I(nlo*nlo-X*X).sqrt().lower
        Dmin=cmin*Bmin-face*X
        assert Dmin>0  # q is increasing in x and s before transmission assumed.
        B=I(nhi*nhi-X*X).sqrt()
        tangent=I(X)*c+I(face)*B
        qmax=tangent.upper;assert qmax<1
        exit_min=(1-I(qmax*qmax)).sqrt().lower
        forward_min=cmin*exit_min-face*qmax;assert forward_min>0
        # Exact algebraic endpoint enclosure; its endpoint is in the just-
        # proved physical rectangle. No sampled parameter maximization.
        endpoint_exit=(1-tangent*tangent).sqrt()
        outgoing=tangent*c-I(face)*endpoint_exit
        Xout=outgoing.upper;assert X<Xout<1
        vertical=(1-I(Xout*Xout)).sqrt().lower
        glass_slope=(I(X)/I(Bmin)).upper
        air_slope=(I(Xout)/I(vertical)).upper
        m=(I(face)/I(cmin)).upper
        denominator_lower=1-m*glass_slope;assert denominator_lower>0
        gain=(1+m*air_slope)/denominator_lower
        assert gain<GAIN_CAPS[i]
        # D-E is decreasing as E increases on the retained positive root.
        kappa=nhi*nhi-1
        delta=(I(kappa)/(I(kappa+exit_min*exit_min).sqrt()+exit_min)).upper
        stages.append(dict(prism=i,incoming_horizontal_abs=X,face_sine_abs=face,
            face_cosine_lower=cmin,entry_root_lower=Bmin,normal_pretransmission_lower=Dmin,
            transmitted_sine_abs=qmax,exit_root_lower=exit_min,
            direct_forward_lower=forward_min,outgoing_horizontal_abs=Xout,
            outgoing_vertical_lower=vertical,glass_slope_abs=glass_slope,
            outgoing_slope_abs=air_slope,face_slope_abs=m,
            transfer_denominator_lower=denominator_lower,gain_upper_derived=gain,
            gain_upper_rounded=GAIN_CAPS[i],normal_gap_upper=delta))
        X=Xout
    return dict(bits=bits,t0_y_face_sine_abs=face,stages=tuple(stages),
        gain_caps=GAIN_CAPS,all_prior_Y_stage_rectangles_physical=True,
        monotonicity='q_x=D/B>0,q_s=D/c>0; after physicality u_x=v*D/(B*E)>0,u_s=v*(D-E)/(c*E)>0,u_n=v*n*s/(B*E)',
        actual_or_hypothetical_parameter_point_evaluated=False)

def upper_under_beam(envelope,prior,beam_upper=F(-5,4)):
    b=q(beam_upper)
    if not prior[15][0]<=b<=prior[15][1]:raise ValueError('Hypothetical beam upper outside native prior')
    ctx=DyadicContext(envelope['bits']);I=ctx.interval
    face=envelope['t0_y_face_sine_abs'];c=(1-I(face*face)).sqrt()
    beam,beam_cos=ctx.sincos_turns(b/360)
    incoming=beam.upper
    position=(I(5)+6*beam/beam_cos).upper
    rows=[]
    for i in range(3):
        nlo,nhi=prior[9+i]
        # Incoming upper may be negative; the previously proved symmetric
        # prior envelope justifies the monotone optical comparison throughout.
        B=I(nhi*nhi-incoming*incoming).sqrt()
        tangent=I(incoming)*c+I(face)*B
        exit_root=(1-tangent*tangent).sqrt()
        outgoing=tangent*c-I(face)*exit_root
        horizontal=outgoing.upper
        vertical=(1-I(horizontal*horizontal)).sqrt()
        slope=(I(horizontal)/vertical).upper
        glass_index=nlo if incoming>=0 else nhi
        glass=(I(incoming)/I(glass_index*glass_index-incoming*incoming).sqrt()).upper
        argument=position+3*glass
        source_part=GAIN_CAPS[i]*max(argument,F(0))
        lo_distance,hi_distance=prior[12] if i==2 else prior[13]
        distance=hi_distance if slope>=0 else lo_distance
        next_position=source_part+distance*slope
        rows.append(dict(prism=i,incoming_upper=incoming,outgoing_upper=horizontal,
            outgoing_slope_upper=slope,glass_slope_upper=glass,
            signed_position_argument_upper=argument,nonnegative_source_term_upper=source_part,
            distance_endpoint=distance,distance_endpoint_rule='upper' if slope>=0 else 'lower',
            position_upper=next_position))
        incoming=horizontal;position=next_position
    return dict(hypothetical_native_beam_upper=b,initial_position_upper=(I(5)+6*beam/beam_cos).upper,
        stages=tuple(rows),final_output_upper=position)

def derive(record,beam_upper=F(-5,4),bits=128):
    base=validate_original_record(record);prior=base['original_prior']
    envelope=prior_envelope(prior,bits)
    bound=upper_under_beam(envelope,prior,beam_upper)
    lower=q(record['positions'][0][1])-q(record['eta'])
    gap=lower-bound['final_output_upper']
    if gap<=0:raise ValueError('Hypothetical beam region not contradicted')
    return dict(format='global_native_beam_lower_from_t0_y_v1',model='independent_axis',clock='ideal_k_over_20',
        sample_index=0,axis=1,record_binding=digest(record),exact_eta=q(record['eta']),
        original_prior=prior,source_hashes=source_hashes(),prior_Y_envelope=envelope,
        hypothetical_region_bound=bound,actual_output_lower=lower,exact_contradiction_gap=gap,
        native_coordinate_index=15,strict_native_lower=q(beam_upper),closed_outer_lower=q(beam_upper),
        excluded_full_native_prior_volume_fraction=(q(beam_upper)-prior[15][0])/(prior[15][1]-prior[15][0]),
        all_other17_native_parameters_free=True,all_phases_and_wedge_signs_free=True,
        source_position_sign_not_assumed=True,travel_direction_not_assumed=True,
        candidate_read=False,truth_read=False,global_recovery_proved=False)

def verify(record,certificate):
    try:return digest(derive(record,q(certificate['strict_native_lower']),certificate['prior_Y_envelope']['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False

class ZeroTimeBeamContractor:
    def __init__(self,record,certificate=None):
        if certificate is None:certificate=derive(record)
        if not verify(record,certificate):raise ValueError('Invalid global beam certificate')
        self.certificate=certificate;self.binding=digest(certificate)
        self.prior=tuple(tuple(map(q,p)) for p in certificate['original_prior'])
        self.lower=q(certificate['closed_outer_lower'])
    def contract(self,cell):
        box=tuple(tuple(map(q,p)) for p in cell)
        if len(box)!=18 or any(len(p)!=2 for p in box) or any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(box,self.prior)):
            raise ValueError('Original native18 cell required')
        if box[15][1]<=self.lower:
            return dict(status='excluded',before=box,after=None,certificate_binding=self.binding,
                reason='t0_y_amplitude_contradicts_whole_beam_region')
        after=list(box);after[15]=(max(box[15][0],self.lower),box[15][1]);after=tuple(after)
        return dict(status='contracted' if after!=box else 'retained',before=box,after=after,
            certificate_binding=self.binding,reason='proved_global_native_beam_y_lower')
