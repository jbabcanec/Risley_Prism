"""Uniform full-hardware Jacobian bounds in five flat-feature coordinates.

Every evaluation is a parameter box with all rotor states in[-1,1]. Free
hardware may vary between boxes; no sampled optical observation is formed.
The bound preserves the five-coordinate physical change of variables and
the collective feature-extraction norm, rather than bounding five rows
independently. Exact feature solvability/existence is a separate question.
"""
from fractions import Fraction as F

from .affine_validated_arithmetic import ArithmeticDual
from .global_hardware_tail import _axis_with_margins
from .physical_feature_bounds import DualSeries
from .validated_arithmetic import Dyadic,DyadicContext
from .constructive_rotor_tolerances import _sqrt_upper
from .observable_hardware_route import GAIN_LOWER,TANGENT_OUTER


def _abs(value):return max(abs(value.lower),abs(value.upper))


def axis_defect_box(geometry_box,beam_sine_box,wedge_sine_upper,*,bits=96):
    """One-axis D(F-P1) and physical feature inverse on a complete box.

    Geometry box=(n1,n2,n3,d,g). Beam sigma is nonnegative; simultaneous
    reflection of A,p,sigma proves identical absolute derivative bounds on
    the negative beam box. Sources cover[-5,5], wedges[-a,a], and all three
    rotor states cover[-1,1]. The opposite axis is not evaluated.
    """
    if len(geometry_box)!=5:raise ValueError('Expected five geometry intervals')
    ctx=DyadicContext(bits);I=ctx.interval;a=F(wedge_sine_upper)
    lo,hi=map(F,beam_sine_box)
    if not 0<a<1 or lo<0 or lo>hi or hi>=1:raise ValueError('Invalid wedge or beam box')
    geom=[I(*pair) for pair in geometry_box]
    exact_geometry=tuple(tuple(map(F,pair)) for pair in geometry_box)
    native=((F(13,10),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))
    if any(not low<=a0<=a1<=high for (a0,a1),(low,high) in zip(exact_geometry,native)):
        raise ValueError('The geometry box leaves the proved native prior')
    shape=[I(-a,a)]*3+geom+[I(-5,5),I(0),I(lo,hi),I(0)]
    coerce=lambda v:v if isinstance(v,Dyadic) else I(v)
    const=lambda v:ArithmeticDual.constant(v,4,coerce)
    indices=(0,1,2,8)
    beta=[ArithmeticDual.parameter(v,indices.index(i),4,coerce) if i in indices else const(v)
          for i,v in enumerate(shape)]
    zero=const(0);series=DualSeries([zero]*3)
    tau=DualSeries([const(I(0,1)),const(1),zero])
    params=[series.constant(v) for v in beta]
    rotors=[series.constant(I(-1,1)) for _ in range(3)]
    margins={}
    coefficient=_axis_with_margins(params,rotors,tau,0,margins).coefficients[2]
    derivative=tuple(_abs(v) for v in coefficient.d)
    n=shape[3:6];d,g=shape[6:8];p=shape[8];sigma=shape[10]
    t=sigma/(1-sigma*sigma).sqrt();H=1+t*t
    if t.upper>TANGENT_OUTER:raise ValueError('The beam box leaves the proved tangent range')
    k=[(nn*nn+(nn*nn-1)*t*t).sqrt() for nn in n]
    gains=[];couplings=[]
    for i in range(3):
        air=d+(2-i)*g
        upstream=p+t*(6+i*g+sum((3/kk for kk in k[:i+1]),I(0)))
        G=(k[i]-1)*(air*H+sum((3*(kj*kj+t*t)/(kj*kj*kj) for kj in k[i+1:]),I(0))
                         -upstream*t/k[i])
        gain_lower=max(G.lower,GAIN_LOWER)
        if gain_lower>G.upper:raise ValueError('Physical gain enclosure is inconsistent')
        gains.append(gain_lower)
        couplings.append(a*_abs((k[i]-1)*t/k[i])/gain_lower)
    return dict(geometry_box=tuple(tuple(map(F,pair)) for pair in geometry_box),
        beam_sine_box=(lo,hi),wedge_sine_upper=a,
        physical_derivative_remainder=derivative,
        physical_value_remainder=_abs(coefficient.v),
        x_leading_gain_lower=tuple(gains),wedge_derivative_wrt_C_upper=tuple(couplings),
        minimum_physical_margin=min(margins.values()),optical_record_evaluations=0)


def feature_pair_bound(x_box,y_box,*,gram_lower=F(17,50)):
    """Unweighted Euclidean derivative norm after collective extraction.

    z=(Cx,Cy,lx1,lx2,lx3). At fixed seven free hardware coordinates,
    dA_i/dl_i=1/Gxi, dA_i/dCx=A_i*(kxi-1)*tx/(kxi*Gxi),
    dpx/dCx=dpy/dCy=1. P1's extracted selected features are exactly z.

    The complete X feature operator has norm<=sqrt(2/gram), while the
    Y constant extractor has norm<=1/sqrt(gram). Hence q^2 is bounded by
    (2*||Rx||_2^2+||Ry||_2^2)/gram; no duplicate linear-row factors occur.
    """
    if x_box['geometry_box']!=y_box['geometry_box']:
        raise ValueError('Axis boxes must cover the same physical geometry')
    gamma=F(gram_lower)
    if gamma<=0:raise ValueError('Expected a positive extracted design Gram bound')
    dx=x_box['physical_derivative_remainder'];dy=y_box['physical_derivative_remainder']
    G=x_box['x_leading_gain_lower'];b=x_box['wedge_derivative_wrt_C_upper']
    rx=(dx[3]+sum((dx[i]*b[i] for i in range(3)),F(0)),F(0))+tuple(dx[i]/G[i] for i in range(3))
    ry=(sum((dy[i]*b[i] for i in range(3)),F(0)),dy[3])+tuple(dy[i]/G[i] for i in range(3))
    q2=(2*sum((v*v for v in rx),F(0))+sum((v*v for v in ry),F(0)))/gamma
    return dict(native_remainder_feature_derivative_rows=(rx,ry),
        squared_contraction_upper=q2,contraction_upper=_sqrt_upper(q2),
        collective_extraction_gram_lower=gamma,
        norm='Euclidean five-feature norm; collective X extraction plus Y constant',
        exact_flat_features_identified_with_data=False,
        inverse_existence_or_data_feasibility_proved=False,optical_record_evaluations=0)


def geometry_feature_certificate(geometry_box,wedge_sine_upper,*,beam_parts=8,bits=96,
                                 gram_lower=F(17,50)):
    """Cover both independent full beam ranges by reusable one-axis boxes."""
    if not isinstance(beam_parts,int) or beam_parts<1:raise ValueError('Invalid beam partition')
    ctx=DyadicContext(bits)
    sine_upper=ctx.sincos_turns(F(25,360))[0].upper
    boxes=[axis_defect_box(geometry_box,(sine_upper*i/beam_parts,sine_upper*(i+1)/beam_parts),
                          wedge_sine_upper,bits=bits) for i in range(beam_parts)]
    worst=None;pair=None
    for i,x in enumerate(boxes):
        for j,y in enumerate(boxes):
            row=feature_pair_bound(x,y,gram_lower=gram_lower)
            if worst is None or row['squared_contraction_upper']>worst['squared_contraction_upper']:
                worst=row;pair=(i,j)
    return dict(geometry_box=boxes[0]['geometry_box'],wedge_sine_upper=F(wedge_sine_upper),
        beam_partitions=beam_parts,worst_beam_pair=pair,certificate=worst,
        all_independent_beam_signs_covered_by_axis_reflection=True,
        minimum_physical_margin=min(row['minimum_physical_margin'] for row in boxes),
        axis_boxes=boxes,optical_record_evaluations=0)
