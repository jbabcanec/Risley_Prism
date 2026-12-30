"""Full-prior X ray margins for the FIRST TWO opposing near-colliding prisms.

For cos-rotors with signed speed relation N2≈sigma*N1, phase conjugation
gives two rotors whose phase separation has absolute value at most72deg.
Their wedge signs oppose. For an upper ray bound, replace each negative
projected face by zero and maximize the beam/index endpoints. One positive
face alone is bounded by (S,0) or (0,S). If both faces are positive, they
straddle a rotor zero and are bounded by
  s1=S*sin(alpha), s2=S*sin(72deg-alpha), 0<=alpha<=72deg.
The one-dimensional exact cover below proves the whole comparison frontier
transmitted/forward with |q2|<sqrt(8/9) and |u2|<81/100. Reflection supplies
the lower bound. No stage-two physicality assumption is used to prove q2;
q2's bound first establishes the physical rectangle needed for outgoing
ray monotonicity. Physical prism ordering is fixed: this is not a theorem
about the last two prisms or a nonadjacent pair.
"""
from fractions import Fraction as F
from pathlib import Path
from copy import deepcopy
import hashlib,json
import native_direction_caps as native
from native_direction_caps import ROOT,HERE,digest,plain
from risley_lattice.validated_arithmetic import DyadicContext


def derive(*,bits=128):
    base=native.derive(bits=bits);prior=base['original_prior'];ctx=DyadicContext(bits);I=ctx.interval
    S=base['first']['face_sine_abs'];X=base['first']['incoming_abs'];D=F(1,5)
    n1=prior[9][1];n2=prior[10][1];U=F(81,100);normal=F(1,3)
    def sine(lo,hi):
        if not 0<=lo<=hi<=F(1,4):raise ValueError('Monotone sine interval required')
        return I(ctx.sincos_turns(lo)[0].lower,ctx.sincos_turns(hi)[0].upper)
    def ray(s1,s2):
        c1=(1-s1*s1).sqrt();B1=I(n1*n1-X*X).sqrt();q1=c1*X+s1*B1
        q1=I(max(F(0),q1.lower),min(q1.upper,base['first']['transmitted_sine_abs']))
        E1=(1-q1*q1).sqrt();u1=c1*q1-s1*E1
        u1=I(max(X,u1.lower),min(F(4,5),u1.upper))
        c2=(1-s2*s2).sqrt();B2=(I(n2*n2)-u1*u1).sqrt();q2=c2*u1+s2*B2
        result=dict(q2_upper=q2.upper)
        if q2.upper*q2.upper>=1-normal*normal:return result
        E2=(1-q2*q2).sqrt();u2=c2*q2-s2*E2
        result['u2_upper']=u2.upper
        result['closed']=u2.upper<U
        return result
    singles=[]
    for name,a,b in (('only_first_positive',S,F(0)),('only_second_positive',F(0),S)):
        value=ray(I(a),I(b))
        if value.get('closed') is not True:raise ValueError('Single-face comparison failed')
        singles.append(dict(case=name,**value))
    rows=[];stack=[('',F(0),D)]
    while stack:
        path,lo,hi=stack.pop();value=ray(S*sine(lo,hi),S*sine(D-hi,D-lo))
        if value.get('closed') is True:
            rows.append(dict(path=path,interval=(lo,hi),kind='closed',**value));continue
        if len(path)>=20 or len(rows)>=8192:raise ValueError('Bounded one-dimensional proof did not close')
        mid=(lo+hi)/2;rows.append(dict(path=path,interval=(lo,hi),kind='split',midpoint=mid))
        stack.extend(((path+'1',mid,hi),(path+'0',lo,mid)))
    leaves=[row for row in rows if row['kind']=='closed'];qmax=max([r['q2_upper'] for r in leaves]+[r['q2_upper'] for r in singles])
    umax=max([r['u2_upper'] for r in leaves]+[r['u2_upper'] for r in singles])
    # A uniform transmitted sine cap below cos18 gives forwardness before
    # the refined outgoing cap is invoked; there is no branch bootstrap.
    forward=base['first']['face_cosine_lower']*normal-S*qmax
    if forward<=0 or not qmax*qmax<1-normal*normal or not umax<U:raise ValueError('Final physical comparison failed')
    vertical=(1-I(U*U)).sqrt().lower
    if vertical<=F(29,50):raise ValueError('Rounded outgoing vertical cap failed')
    sources=dict(base['source_hashes']);sources[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result=dict(schema='opposing_first_pair_X_torus_margin.v1',bits=bits,model='independent_axis',
        original_prior=prior,source_hashes=sources,native_direction_binding=digest(base),
        ordered_prism_indices=(0,1),axis=0,opposing_wedge_signs_required=True,
        signed_speed_branches=(-1,1),relative_cos_rotor_phase_abs_upper_turns=D,
        first_beam_horizontal_upper=X,wedge_sine_upper=S,glass_endpoint_choices=(n1,n2),
        comparison_singles=singles,comparison_rows=rows,closed_leaves=len(leaves),pending_cells=0,
        second_normal_tangential_abs_upper=qmax,second_outgoing_horizontal_abs_upper=umax,
        second_normal_exit_root_strict_lower=normal,second_outgoing_abs_strict_cap=U,
        second_outgoing_vertical_strict_lower=F(29,50),comparison_forward_lower=forward,
        whole_common_phase_torus_physical_for_first_two=True,
        arbitrary_third_prism_transmission_claimed=False,
        joint_first_pair_wedge_scaling_preserves_margins=True,
        all18_original_native_parameters_unknown=True,
        no_claim_for_last_two_or_nonadjacent_pairs=True,
        all_complementary_speed_wedge_phase_regions_retained=True,
        observations_read=False,candidate_read=False,truth_read=False,global_recovery_proved=False)
    audit_partition(result)
    return result


def audit_partition(certificate):
    pending={'':(F(0),F(certificate['relative_cos_rotor_phase_abs_upper_turns']))};total=F(0);count=0
    for row in certificate['comparison_rows']:
        path=row['path'];interval=tuple(map(F,row['interval']))
        if pending.pop(path,None)!=interval:raise ValueError('Changed/repeated pair-cover parent')
        lo,hi=interval
        if row['kind']=='split':
            mid=F(row['midpoint'])
            if not lo<mid<hi:raise ValueError('Invalid pair-cover split')
            pending[path+'0']=(lo,mid);pending[path+'1']=(mid,hi)
        elif row['kind']=='closed':
            if F(row['q2_upper'])**2>=F(8,9) or F(row['u2_upper'])>=F(81,100):raise ValueError('False closed pair leaf')
            total+=hi-lo;count+=1
        else:raise ValueError('Unknown pair leaf')
    if pending or total!=F(1,5) or count!=certificate['closed_leaves'] or certificate['pending_cells']!=0:
        raise ValueError('Incomplete pair phase cover')
    return True


def verify(certificate):
    try:return digest(derive(bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def record_region(record,certificate,*,detuning=F(1,100)):
    if not verify(certificate):raise ValueError('Changed pair theorem')
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Wrong model/clock')
    if record.get('n_samples')!=len(record['positions']) or len(record['positions'])<2:raise ValueError('Wrong sample count')
    prior=certificate['original_prior']
    if tuple(map(F,record['prior_lower']))!=tuple(F(p[0]) for p in prior) or tuple(map(F,record['prior_upper']))!=tuple(F(p[1]) for p in prior):
        raise ValueError('Changed original prior')
    detuning=F(detuning);T=F(len(record['positions'])-1,20)
    if detuning<0 or F(1,10)+T*detuning>F(1,5):raise ValueError('Detuning/time range exceeds the phase theorem')
    return dict(schema='first_pair_margin_record_region.v1',record_binding=digest(record),pair_theorem_binding=digest(certificate),
        axis=0,ordered_prism_indices=(0,1),wedge_condition='ax1*ax2<=0',
        speed_condition='for sigma in {-1,+1}: abs(N2-sigma*N1)<=detuning',
        signed_branches=(-1,1),detuning=detuning,time_interval=(F(0),T),
        full_native_phase_interval_retained=True,relative_phase_turns_upper=F(1,10)+T*detuning,
        second_normal_exit_root_strict_lower=F(1,3),second_outgoing_abs_strict_cap=F(81,100),
        second_outgoing_vertical_strict_lower=F(29,50),
        first_pair_coupled_scaling_valid=True,arbitrary_third_prism_transmission_claimed=False,
        no_native_region_excluded_yet=True,global_recovery_proved=False)


if __name__=='__main__':
    import time
    started=time.perf_counter();proof=derive();assert verify(proof);fine=derive(bits=192)
    assert fine['second_normal_exit_root_strict_lower']==proof['second_normal_exit_root_strict_lower']
    rejected=[]
    for key,value in [('relative_cos_rotor_phase_abs_upper_turns',F(1,4)),('ordered_prism_indices',(1,2)),
            ('second_normal_exit_root_strict_lower',F(1,2)),('second_outgoing_abs_strict_cap',F(4,5)),
            ('pending_cells',1),('axis',1),('global_recovery_proved',True)]:
        bad=deepcopy(proof);bad[key]=value;assert not verify(bad);rejected.append(key)
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    region=record_region(record,proof)
    try:record_region(record,proof,detuning=F(3,100))
    except ValueError:rejected.append('wide_touching_collision_cell')
    else:raise AssertionError('Unqualified detuning accepted')
    for name,value in [('signed_first_pair_margin_certificate.json',proof),('signed_first_pair_margin_region.json',region)]:
        path=HERE/name
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(plain(value),indent=2)+'\n',encoding='utf-8')
    controls=dict(status='PASS',precisions_replayed=(128,192),closed_leaves=proof['closed_leaves'],
        q2_upper=float(proof['second_normal_tangential_abs_upper']),u2_upper=float(proof['second_outgoing_horizontal_abs_upper']),
        exact_partition_complete=True,tampering_rejected=rejected,seconds=time.perf_counter()-started,
        no_native_region_excluded_yet=True,global_recovery_proved=False)
    (HERE/'signed_first_pair_margin_controls.json').write_text(json.dumps(plain(controls),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(plain(controls)),flush=True)
