"""Global speed-resonance exclusions from actual temporal nonperiodicity.

Two endpoint traces suffice: no physical intermediate-time path is assumed.
At both endpoints the SAME unknown optics, geometry and source are retained.
For |Y|<=R, the established output theorem gives positive E2/E3; E1 has a
prior margin. Difference propagation uses only the following exact identities:

  Q=sqrt(1+W²), B=sqrt(n²-x²), S=Q*x+U*B, r=1+a²,
  E=sqrt(r-S²), u=(Q*S-U*E)/r, t=(U*S+Q*E)/r,
  D=Q*B-U*x, A=B*E/(t*D), tg=x/B, T=u/t,
  P_next=A*(P+3*tg)+G*T.

r and every nonrotor parameter are common to both endpoints. For a product
AB, |delta(AB)|<=cap(A)*delta(B)+cap(B)*delta(A). For A/B with positive
B>=b, |delta(A/B)|<=(delta(A)+cap(A/B)*delta(B))/b. Square-root differences
use their exact sum denominator. The proof therefore remains valid even if
the continuous physical branch fails between the two measured times.

The resulting rational vector C satisfies |delta Y|<=sum C_i*delta_i when
|delta U_i|,|delta W_i|<=delta_i. A shared rotor gives
delta_i<=2/3*|sin(pi*N_i*lag/20)| on the full original wedge prior.
Observed nonperiodicity then excludes a complete family of simultaneous
speed-resonance boxes. All phases and all other fifteen parameters are free.
This is a necessary cut, never a complete inverse or global YES certificate.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt

from risley_lattice.optical_margin_sharpening_2026_09_27 import (
    OUTER_U_ABS, OUTER_T_LOWER, OUTER_GLASS_SLOPE, OUTER_SLOPE_CAP, GAIN_CAP)
from risley_lattice.output_transmission_refinement_2026_09_27 import exit_margins_from_amplitude


ZERO = (F(0),)*3
Q_CAP = F(211,200)
N_CAP = F(1801,1000)
WEDGE_CAP = F(1,3)
D_LOWER, D_CAP = F(83,100), F(19,10)
B_LOWER = (F(61,50),F(97,100),F(167,200))
INCOMING_X_CAP = (F(4473,10000),)+OUTER_U_ABS[:2]
PI_UPPER = F(22,7)


def exact(value):
    if isinstance(value,bool) or not isinstance(value,(int,F)):
        raise ValueError('Exact int/Fraction input required')
    return F(value)


def add(*vectors):
    return tuple(sum((v[j] for v in vectors),F(0)) for j in range(3))


def scale(value, vector):
    return tuple(value*v for v in vector)


def sqrt_upper(value,bits=80):
    value=exact(value)
    if value<0:
        raise ValueError('Nonnegative square root required')
    grid=1<<bits
    num=value.numerator*grid*grid
    root=isqrt(num//value.denominator)
    if root*root*value.denominator<num:
        root+=1
    result=F(root,grid)
    assert result*result>=value
    return result


@lru_cache(maxsize=256)
def difference_envelope(output_abs_cap):
    """Exact rational C for every compatible endpoint pair with |Y|<=R.

    The final slope cap additionally follows from Y=A*(P+3*tg)+d*T,
    d>=50, and the prior bounds on all upstream positions; this substantially
    improves the prior-only final vertical-direction margin.
    """
    radius=exact(output_abs_cap)
    if radius<0:
        raise ValueError('Nonnegative output cap required')
    margins=exit_margins_from_amplitude(radius)
    e_lower=(F(213,1000),margins['second_E_lower'],margins['third_E_lower'])
    if min(e_lower)<=0:
        return dict(status='unresolved',reason='endpoint_root_margin_not_positive',output_abs_cap=radius)
    dx,dp=ZERO,ZERO
    pcap=F(8)  # source<=5 and initial drift 6*|beam tangent|<=3.
    stages=[]
    for j in range(3):
        unit=tuple(F(i==j) for i in range(3))
        dq=scale(WEDGE_CAP,unit)  # |W_s+W_t|/(Q_s+Q_t)<=1/3.
        db=scale(INCOMING_X_CAP[j]/B_LOWER[j],dx)
        ds=add(scale(Q_CAP,dx),scale(INCOMING_X_CAP[j],dq),
               scale(N_CAP,unit),scale(WEDGE_CAP,db))
        de=scale(Q_CAP/e_lower[j],ds)
        # r is constant at the two endpoints and r>=1.
        du=add(scale(Q_CAP,ds),scale(Q_CAP,dq),
               scale(WEDGE_CAP,de),scale(Q_CAP,unit))
        dt=add(scale(WEDGE_CAP,ds),scale(Q_CAP,unit),
               scale(Q_CAP,de),scale(Q_CAP,dq))
        dd=add(scale(Q_CAP,db),scale(N_CAP,dq),
               scale(WEDGE_CAP,dx),scale(INCOMING_X_CAP[j],unit))
        before_cap=pcap+3*OUTER_GLASS_SLOPE[j]
        slope_cap=OUTER_SLOPE_CAP[j]
        vertical_lower=OUTER_T_LOWER[j]
        if j==2:
            # Both endpoints obey this absolute-output cap. Since the signed
            # denominator d is >=50, no cancellation assumption is needed.
            slope_cap=min(slope_cap,(radius+GAIN_CAP[j]*before_cap)/50)
            vertical_lower=max(vertical_lower,1/sqrt_upper(1+slope_cap*slope_cap))
        denominator_lower=vertical_lower*D_LOWER
        dden=add(dd,scale(D_CAP,dt))
        dbe=add(scale(N_CAP,de),scale(Q_CAP,db))
        da=scale(1/denominator_lower,add(dbe,scale(GAIN_CAP[j],dden)))
        dtg=scale(1/B_LOWER[j],add(dx,scale(OUTER_GLASS_SLOPE[j],db)))
        dslope=scale(1/vertical_lower,add(du,scale(slope_cap,dt)))
        gap_cap=F(15 if j<2 else 200)
        next_dp=add(scale(GAIN_CAP[j],add(dp,scale(F(3),dtg))),
                    scale(before_cap,da),scale(gap_cap,dslope))
        next_cap=GAIN_CAP[j]*before_cap+gap_cap*slope_cap
        stages.append(dict(prism=j+1,incoming_position_cap=pcap,
            incoming_x_cap=INCOMING_X_CAP[j],B_lower=B_LOWER[j],E_lower=e_lower[j],
            vertical_lower=vertical_lower,slope_cap=slope_cap,transfer_gain_cap=GAIN_CAP[j],
            output_position_difference_coefficients=next_dp,
            output_position_abs_cap=radius if j==2 else next_cap))
        dx,dp,pcap=du,next_dp,next_cap
    assert all(c>0 for c in dp)
    return dict(status='ready',output_abs_cap=radius,coefficients=dp,
        sine_coefficients=scale(F(2,3),dp),stages=stages,
        endpoint_only=True,intermediate_physical_path_required=False,
        fixed_physical_parameters=0,physical_order_preserved=True)


def pair_cut(left,right,eta,lag,output_abs_cap):
    """Closed resonance boxes are excluded with an explicit positive gap."""
    left,right,eta=map(exact,(left,right,eta))
    if eta<0 or type(lag) is not int or lag<1:
        raise ValueError('Nonnegative allowance and positive integer lag required')
    radius=exact(output_abs_cap)
    if max(abs(left),abs(right))+eta>radius:
        raise ValueError('Amplitude cap does not contain the two observation bands')
    envelope=difference_envelope(radius)
    if envelope['status']!='ready':
        return envelope
    required=abs(right-left)-2*eta
    if required<=0:
        return dict(status='unresolved',reason='no_proved_temporal_difference')
    coefficient_sum=sum(envelope['sine_coefficients'],F(0))
    # Using half the available gap permits a closed box exclusion with strict
    # positive slack. No rounding near the acceptance boundary is involved.
    sine_cap=required/(2*coefficient_sum)
    phase_distance=sine_cap/PI_UPPER
    assert 0<phase_distance<F(1,2)
    native_halfwidth=20*phase_distance/lag
    assert required-coefficient_sum*PI_UPPER*phase_distance>0
    return dict(status='excluded_speed_regions',lag=lag,
        observations=(left,right),eta=eta,output_abs_cap=radius,
        required_model_difference=required,sine_sum_coefficient=coefficient_sum,
        excluded_sine_cap=sine_cap,resonance_phase_halfwidth=phase_distance,
        native_speed_halfwidth=native_halfwidth,
        contradiction_gap=required-coefficient_sum*PI_UPPER*phase_distance,
        zero_speed_box=((-native_halfwidth,native_halfwidth),)*3,
        family='For any integers m1,m2,m3, intersect |N_i-20*m_i/lag|<=native_speed_halfwidth with the original prior',
        other_fifteen_parameters_restricted=False,full18_recovery=False)


def verify_pair_cut(proof):
    """Recompute all scalar proof obligations; no imported status is trusted."""
    try:
        a,b=proof['observations']
        expected=pair_cut(a,b,proof['eta'],proof['lag'],proof['output_abs_cap'])
        return expected==proof
    except (KeyError,TypeError,ValueError,ArithmeticError):
        return False
