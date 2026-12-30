"""Data-bound native necessities from separate signed ray-prefix caps.

For existing native signed prefix uppers B0..B3, suppose simultaneously
Bj<=zj, each -1<zj<1. Monotonic air/glass slope bounds and the positive
transfer gain0<A<=11/8 imply the signed positional recurrence below.
If U(z)<sigma*observed-eta, at least one Bj>zj is necessary. Closing this
to max_j(Bj-zj)>=0 gives a safe native outer cut, with no optical-state
unknowns. Templates are conditional cap hypotheses, not asserted global
ray bounds. Only physicality at the actual observed sample is used.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib,sys

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE.parent/'algebra'))
import prefix_amplitude_cuts as prefix
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.exact_prior import export_prior

q=prefix.q;digest=prefix.digest;plain=prefix.plain
G=F(11,8)
# Explicit bounded rational design; no candidate or generator parameters.
HEADS=(
    (F(1,10),F(2,5),F(0)),
    (F(1,5),F(1,2),F(1,20)),
    (F(1,5),F(1,2),F(1,5)),
    (F(1,5),F(1,2),F(1,4)),
    (F(3,10),F(3,5),F(1,10)),
    (F(43,100),F(7,10),F(3,20)),
    (F(43,100),F(43,50),F(1,4)),
    (F(1,5),F(1,10),F(1,2)),
    (F(43,100),F(1,4),F(7,10)),
    (F(0),F(7,10),F(0)),
    (F(1,5),F(7,10),F(0)),
    (F(43,100),F(43,50),F(0)),
)


def sources(base):
    result=dict(base['source_hashes'])
    result[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


@lru_cache(maxsize=32768)
def air_upper(z,bits):
    z=q(z)
    if not -1<z<1:raise ValueError('Strictly internal horizontal cap required')
    I=DyadicContext(bits).interval
    return (I(z)/(1-I(z*z)).sqrt()).upper


def glass_upper(z,interval,bits):
    z=q(z);n=q(interval[0] if z>=0 else interval[1]);I=DyadicContext(bits).interval
    return (I(z)/I(n*n-z*z).sqrt()).upper


def output_upper(thresholds,prior,*,bits=96,details=False):
    thresholds=tuple(map(q,thresholds))
    if len(thresholds)!=4 or any(not -1<z<1 for z in thresholds):raise ValueError('Four caps strictly between-1 and1 required')
    if type(bits) is not int or bits<64:raise ValueError('At least64 dyadic bits required')
    position=F(5)+6*air_upper(thresholds[0],bits);initial=position;rows=[]
    for j in range(3):
        glass=glass_upper(thresholds[j],prior[9+j],bits)
        argument=position+3*glass
        source=G*max(argument,F(0))
        lo,hi=prior[12] if j==2 else prior[13]
        distance=hi if thresholds[j+1]>=0 else lo
        slope=air_upper(thresholds[j+1],bits)
        position=source+distance*slope
        if details:rows.append(dict(prism=j,incoming_cap=thresholds[j],outgoing_cap=thresholds[j+1],
            glass_slope_upper=glass,argument_upper=argument,nonnegative_source_upper=source,
            distance_endpoint=distance,air_slope_upper=slope,position_upper=position))
    return dict(initial_position_upper=initial,stages=tuple(rows),output_upper=position) if details else position


def derive(record,*,grid=4096,bits=96):
    if type(grid) is not int or not 4<=grid<=65536 or grid%4:raise ValueError('Bounded threshold grid divisible by4 required')
    if type(bits) is not int or bits<64:raise ValueError('At least64 dyadic bits required')
    base=prefix.derive(record);prior=tuple(tuple(map(q,p)) for p in base['original_prior'])
    old={(p['sample'],p['axis'],p['sign']):q(p['threshold']) for p in base['ports']}
    eta=q(record['eta']);ports=[];discarded_uniform=0;discarded_template=0
    # The first two transfers are constant for each head. The third source
    # term is independent of z3, so each search only changes a scalar slope.
    zero_bases=tuple(output_upper(head+(F(0),),prior,bits=bits) for head in HEADS)
    def bound(template,z):
        return zero_bases[template]+(prior[12][1] if z>=0 else prior[12][0])*air_upper(z,bits)
    for k,row in enumerate(record['positions']):
        for axis,value in enumerate(row):
            value=q(value);sign=1 if value>=0 else -1;lower=sign*value-eta
            candidates=[]
            for index,head in enumerate(HEADS):
                low,high=-3*grid//4,grid//2
                if bound(index,F(low,grid))>=lower:continue
                while low<high:
                    middle=(low+high+1)//2
                    if bound(index,F(middle,grid))<lower:low=middle
                    else:high=middle-1
                thresholds=head+(F(low,grid),);upper=bound(index,thresholds[3])
                assert upper<lower
                uniform=old.get((k,axis,sign))
                if uniform is not None and all(z<=uniform for z in thresholds):
                    discarded_uniform+=1;continue
                candidates.append(dict(sample=k,axis=axis,sign=sign,time=F(k,20),template_index=index,
                    thresholds=thresholds,record_reflected_lower=lower,proved_output_upper=upper,
                    exact_contradiction_gap=lower-upper,old_uniform_threshold=uniform))
            for i,p in enumerate(candidates):
                if any(i!=j and all(a<=b for a,b in zip(p['thresholds'],other['thresholds']))
                    and p['thresholds']!=other['thresholds'] for j,other in enumerate(candidates)):
                    discarded_template+=1;continue
                ports.append(p)
    return dict(format='separate_signed_prefix_position_ports_v1',model='independent_axis',clock='ideal_k_over_20',
        canonical_record_sha256=digest(record),exact_eta=eta,n_samples=record['n_samples'],grid=grid,bits=bits,
        source_hashes=sources(base),ordered_prefix_certificate_binding=digest(base),original_prior=prior,
        templates=HEADS,terminal_cap_search_interval=(F(-3,4),F(1,2)),
        gain_upper=G,source_position_upper=F(5),initial_distance=F(6),glass_thickness=F(3),
        signed_prefix_definition=base['increment_upper'],initial_prefix=base['initial_prefix'],
        ports=tuple(ports),ports_count=len(ports),discarded_dominated_by_uniform=discarded_uniform,
        discarded_dominated_by_another_template=discarded_template,
        strict_necessary_relation='OR_j(Bj>thresholds[j])',
        closed_outer_relation='max_j(Bj-thresholds[j])>=0',prefix_indices=(0,1,2,3),
        max_formula='(a+b+abs(a-b))/2',
        cap_hypotheses_are_conditional=True,all18_native_parameters_free=True,
        no_extra_decision_variables=True,only_actual_sample_physicality_used=True,
        all_unexcluded_prefix_configurations_retained=True,
        candidate_read=False,truth_read=False,global_recovery_proved=False)


def verify(record,certificate):
    try:return digest(derive(record,grid=certificate['grid'],bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def select_ports(record,certificate,indices):
    if not verify(record,certificate):raise ValueError('Changed record/source/tuple certificate')
    indices=tuple(indices)
    if len(set(indices))!=len(indices) or any(type(k) is not int or not 0<=k<record['n_samples'] for k in indices):raise ValueError('Invalid sample indices')
    selected=set(indices)
    return tuple(dict(p) for p in certificate['ports'] if p['sample'] in selected)


def cell_prefix_enclosure(cell,sample,axis,sign,*,bits=96):
    """Direct native interval control, not an optical fit or existence claim."""
    cell=tuple(tuple(map(q,p)) for p in cell)
    if len(cell)!=18 or any(len(p)!=2 or p[0]>p[1] for p in cell):raise ValueError('Native18 interval control required')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(cell,prior)):raise ValueError('Cell outside original native prior')
    if type(sample) is not int or sample<0 or axis not in (0,1) or sign not in (-1,1):raise ValueError('Sample, axis and sign required')
    ctx=DyadicContext(bits);I=ctx.interval
    # Native angle intervals lie in[-25,25] or[-18,18], where sine increases.
    def sine_degrees(interval):
        lo,hi=interval
        if not -25<=lo<=hi<=25:raise ValueError('Native monotone-angle interval required')
        return I(ctx.sincos_turns(lo/360)[0].lower,ctx.sincos_turns(hi/360)[0].upper)
    def rotor_sine(lo,hi):
        if hi-lo>=1:return I(-1,1)
        a,b=ctx.sincos_turns(lo)[0],ctx.sincos_turns(hi)[0]
        lower=max(F(-1),min(a.lower,b.lower));upper=min(F(1),max(a.upper,b.upper))
        # Exact containment of a quarter-turn maximum/minimum, including
        # endpoints; there is no floating-point trigonometric sign test.
        if (lo-F(1,4)).__ceil__()<=(hi-F(1,4)).__floor__():upper=F(1)
        if (lo-F(3,4)).__ceil__()<=(hi-F(3,4)).__floor__():lower=F(-1)
        return I(lower,upper)
    beam=sign*sine_degrees(cell[14+axis]);prefixes=[beam];value=beam
    for j in range(3):
        lo=F(sample,20)*cell[j][0]+cell[j+6][0]/360;hi=F(sample,20)*cell[j][1]+cell[j+6][1]/360
        shift=F(1,4) if axis==0 else F(0)
        r=sign*sine_degrees(cell[3+j])*rotor_sine(lo+shift,hi+shift)
        high=(I(*cell[9+j])*I(*cell[9+j])-1).sqrt();low=I(*cell[9+j])-1
        positive=I(max(F(0),r.lower),max(F(0),r.upper));negative=I(min(F(0),r.lower),min(F(0),r.upper))
        value=value+high*positive+low*negative;prefixes.append(value)
    return tuple((p.lower,p.upper) for p in prefixes)
