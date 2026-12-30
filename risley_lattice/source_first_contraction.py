"""Source-first three-wedge contraction from saved physical box bounds.

Each fitted DC is affine in its own source. Exact scalar elimination and
clipping keeps sources in[-5,5]. The remaining rectangle in normalized
wedge coordinates has a sharper contraction than the five-feature map.
This is a different projected map, with a separate noise calculation.
"""
from fractions import Fraction as F

from .validated_arithmetic import DyadicContext
from .constructive_rotor_tolerances import _sqrt_upper
from .observable_hardware_route import GAIN_LOWER,TANGENT_OUTER


def rational(value):return F(value['exact']) if isinstance(value,dict) else F(value)


def source_first_axis_bound(axis_box,*,gram_lower=F(18,25),bits=96):
    """Bound the three-wedge projected-map derivative on one saved axis box.

    v_i=G_i(p=0)*A_i; source p(v) is the clipped solution of the fitted DC.
    At unclipped points p'_v=-(P0 R_A/G0)/(1+P0 R_p), and at clipped points
    it vanishes almost everywhere. Continuity gives the global bound.
    The physical derivative enclosures must be independently certified.
    """
    ctx=DyadicContext(bits);I=ctx.interval
    geometry=tuple(tuple(map(rational,pair)) for pair in axis_box['geometry_box'])
    native=((F(13,10),F(1.8)),)*3+((F(50),F(200)),(F(2),F(15)))
    if len(geometry)!=5 or any(not a<=lo<=hi<=b for (lo,hi),(a,b) in zip(geometry,native)):
        raise ValueError('Geometry leaves the certified native prior')
    shape=[I(*pair) for pair in geometry];n=shape[:3];d,g=shape[3:]
    slo,shi=map(rational,axis_box['beam_sine_box'])
    if not 0<=slo<=shi<1:raise ValueError('Expected a nonnegative reflected beam box')
    sigma=I(slo,shi);t=sigma/(1-sigma*sigma).sqrt();H=1+t*t
    if t.upper>TANGENT_OUTER:raise ValueError('Beam leaves the proved gain domain')
    k=[(nn*nn+(nn*nn-1)*t*t).sqrt() for nn in n]
    gain0=[];beta=[]
    for i in range(3):
        air=d+(2-i)*g
        upstream0=t*(6+i*g+sum((3/kk for kk in k[:i+1]),I(0)))
        G0=(k[i]-1)*(air*H+sum((3*(kk*kk+t*t)/(kk*kk*kk) for kk in k[i+1:]),I(0))
                         -upstream0*t/k[i])
        lower=max(G0.lower,GAIN_LOWER)
        if lower>G0.upper:raise ValueError('Inconsistent zero-source gain interval')
        gain0.append(lower)
        value=(k[i]-1)*t/k[i];beta.append(max(abs(value.lower),abs(value.upper)))
    derivative=tuple(map(rational,axis_box['physical_derivative_remainder']))
    a=rational(axis_box['wedge_sine_upper']);gamma=F(gram_lower)
    if len(derivative)!=4 or min(derivative)<0 or a<=0 or gamma<=0:
        raise ValueError('Invalid physical derivative or sampling bounds')
    k0=_sqrt_upper(1/gamma);kL=_sqrt_upper(2/gamma)
    r=tuple(derivative[i]/gain0[i] for i in range(3))
    h=_sqrt_upper(sum((v*v for v in r),F(0)));rp=derivative[3]
    m=1-k0*rp
    if m<=0:raise ValueError('Fitted-DC source coefficient is not certified positive')
    source_gradient=k0*h/m
    source_vector=a*_sqrt_upper(sum((v*v for v in beta),F(0)))
    gain_variation=max(5*b/G for b,G in zip(beta,gain0))
    remainder_term=kL*h
    feedback=(source_vector+kL*rp)*source_gradient
    q=gain_variation+remainder_term+feedback
    return dict(contraction_upper=q,projected_three_wedge_contraction_certified=q<1,
        zero_source_gain_lower=tuple(gain0),gain_source_slope_absolute_upper=tuple(beta),
        normalized_wedge_remainder_derivative=r,normalized_wedge_remainder_norm=h,
        source_remainder_derivative=rp,source_coefficient_lower=m,
        clipped_source_wedge_jacobian_norm_upper=source_gradient,
        leading_gain_variation_term=gain_variation,linear_remainder_term=remainder_term,
        source_feedback_term=feedback,leading_source_feedback_vector_norm=source_vector,
        fitted_DC_target_to_linear_map_gain=(source_vector+kL*rp)/m,
        fitted_DC_target_to_source_gain=1/m,
        linear_feature_noise_multiplier=F(1),
        normalized_wedge_domain='v_i in[-Amax*G_i(0), Amax*G_i(0)]',
        source_domain=(-F(5),F(5)),source_target_may_be_arbitrary=True,
        distinct_from_five_feature_projected_map=True,
        physical_source_affinity_and_feature_extraction_required=True,
        full_record_compatibility_or_free_hardware_recovery_proved=False,
        optical_record_evaluations=0)
