"""Calibrate an exact Snell pair and certify positive disk tracking from rest.

Same centered bench, clear aperture, motor limits and geometric distances
as optical_tracking. The final wedge magnitude is a design variable here.
"""
from fractions import Fraction as Q
import json

if __package__:
    from . import optical_tracking as opt
    from .game import PI_HIGH, slew_time_upper
else:
    import optical_tracking as opt
    from game import PI_HIGH, slew_time_upper


def boresight(slope, first_slope=opt.SLOPE):
    poses = [(opt.ONE,opt.ZERO),(opt.ONE,opt.ZERO),(-opt.ONE,opt.ZERO)]
    xy,_ = opt.trace(poses,(1,2),(0,first_slope,slope))
    return xy[0]


def calibrated_slopes(bits=25,first_slope=opt.SLOPE):
    """A sign-changing bracket encloses a fixed design that hits the origin."""
    lo,hi = first_slope,first_slope*Q(6,5)
    if boresight(lo,first_slope).lower <= 0 or boresight(hi,first_slope).upper >= 0:
        raise ArithmeticError("slope bracket does not certify opposite signs")
    for _ in range(bits):
        mid = (lo+hi)/2
        gap = boresight(mid,first_slope)
        if gap.lower>0:
            lo = mid
        elif gap.upper<0:
            hi = mid
        else:
            break
    return lo,hi


def unit(mid,half):
    """Dyadic enclosure of a rotation within four radians of zero."""
    c,s=opt.small_rotor(opt.CTX,opt.CTX.interval(mid/4))
    for _ in range(2):
        c,s=c*c-s*s,2*c*s
    delta=opt.CTX.interval(-half,half)
    return c+delta,s+delta


def certify(epsilon=Q(1,100),radius=Q(1,2),omega=Q(2,5),accel=Q(1),
            *, travel=Q(13,100),parts=64,first_slope=opt.SLOPE):
    """Return bounds valid for every target path and one fixed pair of wedges."""
    epsilon,radius,omega,accel,travel = map(Q,(epsilon,radius,omega,accel,travel))
    if min(epsilon,radius,omega,accel,travel,parts)<=0:
        raise ValueError("field, tolerances, limits, travel and subdivisions must be positive")
    first_slope=Q(first_slope)
    lo,hi = calibrated_slopes(first_slope=first_slope)
    slope = opt.CTX.interval(lo,hi)
    slopes = (0,first_slope,slope)
    axes = [(opt.Jet(opt.ONE),opt.Jet(opt.ZERO))]*2
    half = travel/(2*parts)
    cross_rate,max_face2,radial_rate = Q(0),Q(0),None
    for i in range(parts):
        mid = (2*i+1)*half
        c,s=unit(mid,half)
        c,s=opt.Jet(c,(-s,opt.ZERO)),opt.Jet(s,(c,opt.ZERO))
        (x,y),face2 = opt.trace([*axes,(-c,s)],(1,2),slopes)
        # H(u) = Rot(u/2) h(u), where h is the hit with relative phase pi-u.
        # H' = Rot(u/2) [h' + Rot(pi/2) h/2].
        c,s = unit(mid/2,half/2)
        dx,dy = x.d[0]-y.v/2,y.d[0]+x.v/2
        cross_rate = max(cross_rate,opt.magnitude(c*dx-s*dy))
        lower = (s*dx+c*dy).lower
        radial_rate = lower if radial_rate is None else min(radial_rate,lower)
        max_face2 = max(max_face2,face2)
    # Im H(0) is identically zero by planar symmetry for every bracketed slope.
    bias = opt.magnitude(boresight(slope,first_slope))+travel*cross_rate
    c,s=unit(travel,0)
    (x,y),_=opt.trace([(opt.ONE,opt.ZERO),(opt.ONE,opt.ZERO),(-c,s)],(1,2),slopes)
    c,s=unit(travel/2,0)
    span=(s*x+c*y).lower
    if span < radius or cross_rate>=radial_rate:
        raise ArithmeticError("the disk or the radial branch was not certified")
    duration = slew_time_upper(PI_HIGH,omega,accel)+slew_time_upper(travel/2,omega,accel)
    eta = cross_rate/radial_rate
    curve_factor = (1+eta**2)/(1-eta**2)
    twist_factor = 2*eta/(1-eta**2)
    # Both estimates follow the true curved optical branch for the exactly
    # calibrated design. The twist bound controls the rotation on each stroke.
    calibrated_lower = epsilon/((2+2*min(curve_factor,twist_factor))*duration)
    return dict(first_slope=first_slope,slope_lo=lo,slope_hi=hi, radial_span_lower=span,
                deviation_upper=bias,face_radius_squared_upper=max_face2,
                period_upper=duration, normalized_curve_lipschitz_upper=curve_factor,
                normalized_twist_upper=twist_factor,
                uniform_speed_lower=calibrated_lower,
                speed_lower=calibrated_lower)


if __name__ == "__main__":
    print(json.dumps({k:str(v) for k,v in certify().items()},indent=2))
