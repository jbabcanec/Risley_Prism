"""Finite-sample, reverse-prism total-degree Taylor remainder experiment.

Unlike a whole-torus homotopy, this proof follows the ordered removal paths
(s1,s2,lambda*s3), (s1,lambda*s2,0), (lambda*s1,0,0). On each varying prism
q(s)=a*sqrt(1-s*s)+sqrt(n*n-a*a)*s is strictly increasing because q'=T/c>0.
Thus its transmitted root is at least the smaller endpoint root; downstream
flat prisms preserve that outgoing ray. Upstream actual roots inherit the
original observed-output margin. No physical connecting torus is assumed.

Total-degree d telescoping has one remainder for every alpha with |alpha|=d+1.
If the first nonzero alpha index is j, evaluate D^alpha/alpha! on the removal
path for prism j: earlier prisms actual, that prism scaled by lambda in[0,1],
later prisms flat. The variables are tau_i multiplying the ACTUAL face sines,
so their powers/amplitudes are already included in the jet coefficient.
Coefficients of the approximating polynomial are all at(0,0,0), and are
homogeneous in the actual rotor values. Hence its usual finite Fourier
support is retained, with a sample-dependent remainder instead of a torus one.

The interval jet clips only constant coefficients to independently proved
physical enclosures. It never differentiates a clip, changes a higher jet
coefficient, or assumes the complete independent interval box is physical.
All bounds are necessary on the specified actual-compatible removal paths.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fourier_cell as fc
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.optical_margin_sharpening_2026_09_27 import (
    OUTER_U_ABS,OUTER_T_LOWER,OUTER_GLASS_SLOPE,OUTER_SLOPE_CAP,GAIN_CAP)
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude

ZERO=(0,0,0)


@lru_cache(maxsize=8)
def enhanced_second_theorem(bits):
    from critical_second_margin import theorem
    proof=theorem(F(1,6),bits)
    return (proof['unit_second_exit_threshold'],
            proof['absolute_output_lower_if_unit_second_root_at_most_threshold'])


@lru_cache(maxsize=16)
def indices(order):
    return tuple(sorted((a for a in product(range(order+1),repeat=3) if sum(a)<=order),
                        key=lambda a:(sum(a),a)))


@lru_cache(maxsize=2048)
def splits(alpha):
    return tuple((b,tuple(a-c for a,c in zip(alpha,b)))
                 for b in product(*(range(a+1) for a in alpha)))


class Jet:
    def __init__(self,context,order,coefficients):
        self.ctx,self.order=context,order
        zero=context.interval(0)
        self.c={a:coefficients.get(a,zero) for a in indices(order)}
    @classmethod
    def constant(cls,context,order,value):
        if not hasattr(value,'lower'):value=context.interval(value)
        return cls(context,order,{ZERO:value})
    def cast(self,x):
        if isinstance(x,Jet):
            if x.order!=self.order or x.ctx.bits!=self.ctx.bits:raise ValueError('Mixed jets')
            return x
        return self.constant(self.ctx,self.order,x)
    def __add__(self,x):
        x=self.cast(x);return Jet(self.ctx,self.order,{a:self.c[a]+x.c[a] for a in self.c})
    __radd__=__add__
    def __neg__(self):return Jet(self.ctx,self.order,{a:-v for a,v in self.c.items()})
    def __sub__(self,x):return self+-self.cast(x)
    def __rsub__(self,x):return self.cast(x)+-self
    def __mul__(self,x):
        x=self.cast(x)
        return Jet(self.ctx,self.order,{a:sum((self.c[b]*x.c[c] for b,c in splits(a)),self.ctx.interval(0)) for a in self.c})
    __rmul__=__mul__
    def __truediv__(self,x):
        x=self.cast(x);out={}
        for a in self.c:
            other=sum((x.c[b]*out[c] for b,c in splits(a) if b!=ZERO),self.ctx.interval(0))
            out[a]=(self.c[a]-other)/x.c[ZERO]
        return Jet(self.ctx,self.order,out)
    def __rtruediv__(self,x):return self.cast(x)/self
    def clip(self,lo,hi,label,log):
        old=self.c[ZERO];lo=max(F(lo),old.lower);hi=min(F(hi),old.upper)
        if lo>hi:raise ArithmeticError('Empty necessary path enclosure: '+label)
        out=dict(self.c);out[ZERO]=self.ctx.interval(lo,hi)
        log.append(dict(label=label,constant_interval=(lo,hi)))
        return Jet(self.ctx,self.order,out)
    def sqrt(self,lo,hi,label,log):
        # Intersect the zero coefficient with proved squared root bounds before
        # taking sqrt. All higher input coefficients remain exactly the same.
        arg=self.clip(F(lo)**2,F(hi)**2,label+':radicand',log)
        out={ZERO:arg.c[ZERO].sqrt()}
        for a in indices(self.order)[1:]:
            other=sum((out[b]*out[c] for b,c in splits(a) if b!=ZERO and c!=ZERO),self.ctx.interval(0))
            out[a]=(arg.c[a]-other)/(2*out[ZERO])
        return Jet(self.ctx,self.order,out).clip(lo,hi,label+':root',log)


def trace_path(radius,active,order,bits=96,*,enhanced_second=False):
    """All-native-prior derivative jets on one justified ordered removal path."""
    if type(active) is not int or active not in (0,1,2):raise ValueError('Prism index0..2 required')
    if type(order) is not int or not 1<=order<=5:raise ValueError('Probe jet order1..5 required')
    radius=F(radius)
    if radius<0:raise ValueError('Nonnegative actual-output bound required')
    ctx=DyadicContext(bits);I=ctx.interval;J=lambda x:Jet.constant(ctx,order,x)
    # Verified scalar trig enclosures, not rounded assumptions about radians.
    assert ctx.sincos_turns(F(1,20))[0].upper<F(31,100)
    assert ctx.sincos_turns(F(5,72))[0].upper<F(43,100)
    root=exit_margins_from_amplitude(radius)
    if type(enhanced_second) is not bool:raise ValueError('enhanced_second must be boolean')
    second=root['second_chi_lower'];second_theorem=None
    if enhanced_second:
        margin,threshold=enhanced_second_theorem(bits)
        if radius<threshold:second=max(second,margin);second_theorem=(margin,threshold)
    actual=(F(213,1000)/F(211,200),second,root['third_chi_lower'])
    if min(actual)<=0:raise ValueError('No positive whole-record actual exit-root margin')
    # b=(w*a+Delta*q)/(w+Delta), w=(E+v)/(1+c)>0, Delta=T-E>0.
    # Hence b lies between incoming a and tangential q. A second unit root
    # >=1/6 gives |q2|<=sqrt35/6; |a1|<=.86, so v2>=1/6. This is a
    # direction bound, NOT a claim that the third exit root is>=1/6.
    enhanced_direction=second>=F(1,6)
    stage_vertical=(OUTER_T_LOWER[0],F(1,6) if enhanced_direction else OUTER_T_LOWER[1],OUTER_T_LOWER[2])
    incoming_vertical=(F(89,100),stage_vertical[0],stage_vertical[1])
    # The independently checked universal transfer-gain theorem applies at
    # all prisms on this same transmitted forward branch (n>=13/10).
    gain_caps=(F(11,8),)*3 if enhanced_second else GAIN_CAP
    # An actual or partly removed prism retains the original stage bounds.
    # At later flat centers, the incoming ray is the active stage's output.
    roots=tuple(actual[i] if i<active else min(actual[i],incoming_vertical[i])
                if i==active else stage_vertical[active] for i in range(3))
    # Actual output gives |T3| <= (R+A3*(P2cap+3*tg3cap))/50.
    # If it certifies v3>=.09, monotonic outgoing angle along last-prism
    # removal preserves min(v3_actual,v2_flat)>=.09. This is endpoint
    # conditioning, not an assumption that the path's outputs remain bounded.
    pcap=F(8)
    for i in (0,1):
        slope=F(6) if i==1 and enhanced_direction else OUTER_SLOPE_CAP[i]
        pcap=gain_caps[i]*(pcap+3*OUTER_GLASS_SLOPE[i])+15*slope
    final_tangent_cap=(radius+gain_caps[2]*(pcap+3*OUTER_GLASS_SLOPE[2]))/50
    vertical=tuple(stage_vertical[min(i,active)] for i in range(3))
    for candidate_floor in (F(1,6),F(9,100)):
        if active==2 and candidate_floor<=stage_vertical[1] and candidate_floor**2*(1+final_tangent_cap**2)<=1:
            vertical=vertical[:2]+(max(vertical[2],candidate_floor),)
    tau=[]
    for i in range(3):
        coeff={ZERO:I(1) if i<active else I(0,1) if i==active else I(0)}
        unit=tuple(int(j==i) for j in range(3));coeff[unit]=I(1)
        tau.append(Jet(ctx,order,coeff))
    # s_actual is an unknown signed effective sine, shared throughout its path.
    face=[J(I(-F(31,100),F(31,100)))*v for v in tau]
    glass=[J(I(F(1.3),F(1.8))) for _ in range(3)]
    beam=J(I(-F(43,100),F(43,100)));source=J(I(-5,5))
    d,g=J(I(50,200)),J(I(2,15));log=[]
    v0=(1-beam*beam).sqrt(F(89,100),1,'beam_vertical',log)
    air=beam;position=source+6*beam/v0
    for i,(s,n,length) in enumerate(zip(face,glass,(g,g,d))):
        prefix=f'prism{i}:'
        c=(1-s*s).sqrt(F(95,100),1,prefix+'face_cosine',log)
        B=(n*n-air*air).sqrt((F(61,50),F(97,100),F(167,200))[i],F(1801,1000),prefix+'entry',log)
        q=(air*c+B*s).clip(-1,1,prefix+'transmitted_sine',log)
        R=(1-q*q).sqrt(roots[i],1,prefix+'exit',log)
        T=(B*c-air*s).clip(F(83,100),F(1801,1000),prefix+'normal',log)
        outcap=OUTER_U_ABS[min(i,active)]
        if enhanced_second:outcap=min(outcap,I(1-vertical[i]**2).sqrt().upper)
        out=(air+(n*n-1)*s/(T+R)).clip(-outcap,outcap,prefix+'air_horizontal',log)
        v=(1-out*out).sqrt(vertical[i],1,prefix+'air_vertical',log)
        tg=(air/B).clip(-OUTER_GLASS_SLOPE[i],OUTER_GLASS_SLOPE[i],prefix+'glass_slope',log)
        m=s/c;tout=out/v
        denominator=(1-m*tg).clip(F(1)-F(1,3)*OUTER_GLASS_SLOPE[i],
                                  F(1)+F(1,3)*OUTER_GLASS_SLOPE[i],prefix+'position_denominator',log)
        # Keep the exact same positional recurrence as the existing audited
        # Taylor source. Physical gain caps constrain its constant only.
        gain=((1-m*tout)/denominator).clip(0,gain_caps[i],prefix+'gain',log)
        position=(position+3*tg)*gain+length*tout
        air=out
    chosen={a:max(abs(v.lower),abs(v.upper)) for a,v in position.c.items()
            if sum(a)==order and a[active]>0 and all(a[j]==0 for j in range(active))}
    return dict(active_prism=active,jet_order=order,path_exit_root_lowers=roots,
                path_air_vertical_lowers=vertical,actual_final_tangent_cap=final_tangent_cap,
                enhanced_second_theorem_used=second_theorem,
                convex_second_direction_improvement=enhanced_direction,all_prism_gain_caps=gain_caps,
                selected_scaled_derivative_caps=tuple(chosen.items()),contribution_upper=sum(chosen.values(),F(0)),
                constant_physical_clips=log,center_position_interval=(position.c[ZERO].lower,position.c[ZERO].upper))


def record_remainder(record,*,axis=0,polynomial_degree=1,bits=96,enhanced_second=False):
    y,eta=fc.record_contract(record)
    if type(axis) is not int or axis not in (0,1):raise ValueError('Axis0/1 required')
    radius=max(abs(row[axis])+eta for row in y)
    parts=tuple(trace_path(radius,j,polynomial_degree+1,bits,enhanced_second=enhanced_second) for j in (0,1,2))
    order=polynomial_degree+1
    wanted={a for a in indices(order) if sum(a)==order}
    got=[a for part in parts for a,cap in part['selected_scaled_derivative_caps']]
    assert len(got)==len(set(got)) and set(got)==wanted
    return dict(schema='ordered_prism_taylor.v1',record_binding=fc.digest(dict(y=y,eta=eta)),
        axis=axis,sample_count=len(y),pointwise_allowance=eta,maximum_compatible_output_amplitude=radius,
        polynomial_degree=polynomial_degree,parts=parts,
        enhanced_second_margin_enabled=enhanced_second,
        remainder_upper=sum((p['contribution_upper'] for p in parts),F(0)),
        full_native_wedge_prior_retained=True,all18_parameters_unknown=True,
        whole_torus_physicality_assumed=False,global_recovery_proved=False,
        scope='Necessary finite-record approximation remainder for every original-prior compatible system')
