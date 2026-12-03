"""Stronger native amplitude necessities using proved stage-specific gains.

The old certificates remain frozen. This module binds the all-time gains
(41/40,16/15,6/5), first two direction caps, and the original signed prefix
increment. Recursive clipping produces C0..C3 that still bound actual rays.

Four terminal-pair templates use universally proved caps z0=17/40,z1=4/5.
Their necessities only need max(C2-z2,C3-z3)>=0. Including a clipped C1-z1
term would make that closed inequality vacuous at equality, so indices0/1
are explicitly omitted. Common-cap rows use all four indices.
"""
from fractions import Fraction as F
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import hashlib,sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'algebra'))
import separate_prefix_amplitude as old
import native_stage_gain_caps as stages
import native_direction_caps as direction
from risley_lattice.exact_prior import NATIVE_NAMES
from risley_lattice.validated_arithmetic import DyadicContext

q=old.q;plain=old.plain;digest=old.digest
HEADS=tuple((F(17,40),F(4,5),z2) for z2 in (F(0),F(1,10),F(3,10),F(3,5)))


@lru_cache(maxsize=1)
def _foundations():
    gain=stages.derive(bits=128);ray=direction.derive(bits=128)
    assert gain['original_prior']==ray['original_prior']
    assert ray['first']['incoming_abs']<HEADS[0][0] and ray['first']['strict_outgoing_abs_cap']<=HEADS[0][1]
    return gain,ray


def foundations():
    gain,ray=_foundations()
    # A cached proof must not survive an edited frozen dependency silently.
    for key,value in {**gain['source_hashes'],**ray['source_hashes']}.items():
        if hashlib.sha256((ROOT/key).read_bytes()).hexdigest()!=value:raise ValueError('Frozen gain/direction source changed')
    return deepcopy(gain),deepcopy(ray)


def output_upper(thresholds,prior,gain_caps,*,bits=96,details=False):
    z=tuple(map(q,thresholds));gs=tuple(map(q,gain_caps))
    if len(z)!=4 or any(not -1<v<1 for v in z) or len(gs)!=3 or min(gs)<=0:raise ValueError('Four interior caps and three positive gains required')
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 dyadic bits required')
    position=F(5)+6*old.air_upper(z[0],bits);initial=position;rows=[]
    for j,G in enumerate(gs):
        glass=old.glass_upper(z[j],prior[9+j],bits);argument=position+3*glass
        source=G*max(argument,F(0));lo,hi=prior[12] if j==2 else prior[13]
        distance=hi if z[j+1]>=0 else lo;slope=old.air_upper(z[j+1],bits)
        position=source+distance*slope
        if details:rows.append(dict(prism=j,gain_upper=G,glass_slope_upper=glass,argument_upper=argument,
            source_term_upper=source,distance_endpoint=distance,air_slope_upper=slope,position_upper=position))
    return dict(initial_position_upper=initial,stages=tuple(rows),output_upper=position) if details else position


def derive(record,*,grid=4096,bits=96):
    if type(grid) is not int or not 4<=grid<=65536 or grid%4:raise ValueError('Bounded threshold grid divisible by4 required')
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 dyadic bits required')
    gain,ray=foundations();prior=gain['original_prior'];gs=gain['gain_closed_uppers']
    if record.get('model')!='independent_axis' or record.get('clock')!='ideal_k_over_20':raise ValueError('Original independent-axis clock/model required')
    if tuple(record['native_parameter_names'])!=tuple(NATIVE_NAMES):raise ValueError('Changed parameter order')
    if tuple(zip(map(q,record['prior_lower']),map(q,record['prior_upper'])))!=prior:raise ValueError('Changed original prior')
    y=tuple(tuple(map(q,row)) for row in record['positions']);eta=q(record['eta'])
    if type(record['n_samples']) is not int or len(y)!=record['n_samples'] or len(y)<1 or any(len(row)!=2 for row in y) or eta<0:raise ValueError('Invalid complete record')
    zero_bases=tuple(output_upper(head+(F(0),),prior,gs,bits=bits) for head in HEADS)
    uniform_cache={}
    def uniform(z):
        if z not in uniform_cache:uniform_cache[z]=output_upper((z,)*4,prior,gs,bits=bits)
        return uniform_cache[z]
    def terminal(index,z):return zero_bases[index]+(prior[12][1] if z>=0 else prior[12][0])*old.air_upper(z,bits)
    ports=[];common_count=0;pair_count=0
    for k,row in enumerate(y):
        for axis,observed in enumerate(row):
            sign=1 if observed>=0 else -1;lower=sign*observed-eta
            if uniform(F(0))<lower:
                lo,hi=0,grid//2
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if uniform(F(mid,grid))<lower:lo=mid
                    else:hi=mid-1
                z=F(lo,grid);upper=uniform(z)
                ports.append(dict(sample=k,axis=axis,sign=sign,time=F(k,20),kind='common',template_index=-1,
                    thresholds=(z,)*4,active_prefix_indices=(0,1,2,3),record_reflected_lower=lower,
                    proved_output_upper=upper,exact_contradiction_gap=lower-upper));common_count+=1
            for index,head in enumerate(HEADS):
                lo,hi=-3*grid//4,grid//2
                if terminal(index,F(lo,grid))>=lower:continue
                while lo<hi:
                    mid=(lo+hi+1)//2
                    if terminal(index,F(mid,grid))<lower:lo=mid
                    else:hi=mid-1
                z=F(lo,grid);upper=terminal(index,z)
                ports.append(dict(sample=k,axis=axis,sign=sign,time=F(k,20),kind='terminal_pair',template_index=index,
                    thresholds=head+(z,),active_prefix_indices=(2,3),universally_bounded_inactive_prefix_indices=(0,1),
                    record_reflected_lower=lower,proved_output_upper=upper,exact_contradiction_gap=lower-upper));pair_count+=1
    hashes={**gain['source_hashes'],**ray['source_hashes']}
    for path in (Path(__file__),Path(old.__file__)):hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(format='stage_gain_clipped_prefix_position_ports_v1',model='independent_axis',clock='ideal_k_over_20',
        canonical_record_sha256=digest(record),exact_eta=eta,n_samples=len(y),grid=grid,bits=bits,original_prior=prior,
        source_hashes=hashes,stage_gain_certificate_binding=digest(gain),direction_certificate_binding=digest(ray),
        gain_caps=gs,clip_caps=ray['signed_prefix_clip_caps'],prefix_clipping_rule=ray['clip_rule'],
        initial_prefix='C0=sign*sin(beta_axis)',
        increment_upper='sqrt(ng_i^2-1)*max(sign*s_i,0)+(ng_i-1)*min(sign*s_i,0)',
        positive_part='(s+abs(s))/2',negative_part='(s-abs(s))/2',min_formula='(a+b-abs(a-b))/2',max_formula='(a+b+abs(a-b))/2',
        strict_necessary_relation='OR_(j in active_prefix_indices)(Cj>thresholds[j])',
        closed_outer_relation='max_(j in active_prefix_indices)(Cj-thresholds[j])>=0',
        inactive_cap_justification='actual initial horizontal<=sin25<17/40 and first outgoing absolute horizontal<4/5, independently of loose prefix expressions',
        universal_head_templates=HEADS,ports=tuple(ports),common_ports=common_count,terminal_pair_ports=pair_count,
        only_actual_sample_physicality_used=True,no_extra_decision_variables=True,all18_native_parameters_free=True,
        source_geometry_and_index_ranges_not_profiled=True,candidate_read=False,truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,grid=certificate['grid'],bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def select_ports(record,certificate,indices):
    if not verify(record,certificate):raise ValueError('Changed stage-prefix source/record/certificate')
    indices=tuple(indices)
    if len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<record['n_samples'] for k in indices):raise ValueError('Invalid sample selection')
    wanted=set(indices)
    return tuple(dict(p) for p in certificate['ports'] if p['sample'] in wanted)


def clipped_prefix_enclosure(cell,sample,axis,sign,*,bits=96):
    """Conservative control enclosure; interval subtraction may lose correlation."""
    raw=old.cell_prefix_enclosure(cell,sample,axis,sign,bits=bits);ctx=DyadicContext(bits);I=ctx.interval
    if raw[1][1]<=F(4,5) and raw[2][1]<=F(124,125):return raw
    values=[I(*raw[0])];caps=(None,F(4,5),F(124,125),None)
    for j in range(1,4):
        increment=I(raw[j][0]-raw[j-1][1],raw[j][1]-raw[j-1][0])
        value=values[-1]+increment
        if caps[j] is not None:value=I(min(value.lower,caps[j]),min(value.upper,caps[j]))
        values.append(value)
    return tuple((v.lower,v.upper) for v in values)
