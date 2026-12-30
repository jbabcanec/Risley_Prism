"""Extend the three-wedge tracking policy to its own closed static field."""
from fractions import Fraction as Q
from functools import lru_cache
import json

from extension import bounds, verify_optics
from optical_tracking import CTX, MOUNTS, Jet, ZERO, ONE, magnitude, trace, norm2_upper, outward
from radial_optics import fixed_first_disk, full_triple_field
from timed_trace import small_rotor, small_atan


@lru_cache(maxsize=1)
def joining_angles():
    # At the previous annular curve's s=1.2, q2=a, q3=b.
    a=CTX.pi()-2*small_atan(CTX,1/MOUNTS[1])-Q(6,5)
    b=-CTX.pi()-2*small_atan(CTX,1/MOUNTS[2])+Q(6,5)
    if not (a.lower>0 and b.upper<0 and (a-b).upper<CTX.pi().lower and
            (a+b).lower>0 and (a+2*b).upper<0):
        raise ArithmeticError("unexpected join orientation")
    return a,b


def edge_shape(left,right):
    t=CTX.interval(left,right)
    a,b=joining_angles()
    d=a+b
    angles=((a*(1-t),-a,ZERO),
            ((1-t)*(b+d*t),a-2*d*t,-2*d))
    poses=[(Jet(ONE),Jet(ZERO))]
    for q,v,g in angles:
        c,s=small_rotor(CTX,q/2)
        c,s=c*c-s*s,2*c*s
        poses.append((Jet(c,(-s*v,ZERO),(-c*v*v-s*g,ZERO,ZERO)),
                      Jet(s,(c*v,ZERO),(-s*v*v+c*g,ZERO,ZERO))))
    (x,y),face2=trace(poses,(0,1,2))
    return x,y,((ZERO,ZERO),*((v,g) for _,v,g in angles)),face2


def bearing_derivatives(x,y):
    rr=x*x+y*y
    beta=(x.v*y.d[0]-y.v*x.d[0])/rr.v
    beta2=(x.v*y.h[0]-y.v*x.h[0]-beta*rr.d[0])/rr.v
    return rr.sqrt(),beta,beta2


def radius_at(t):
    x,y,_,_=edge_shape(t,t)
    return (x.v*x.v+y.v*y.v).sqrt()


@lru_cache(maxsize=8)
def edge_certificate(epsilon=Q(1,100),stop=Q(241,250),parts=256):
    """Cover the edge annulus, spending at most half epsilon on radial shrink."""
    epsilon,stop=map(Q,(epsilon,stop))
    if epsilon<=0 or not 0<stop<1 or parts<1:
        raise ValueError("positive tolerance, subdivisions and an interior trim are required")
    maximum,_=full_triple_field()
    required=maximum[1]-epsilon/2
    endpoint=radius_at(stop).lower
    if endpoint<required:
        raise ArithmeticError("the radial edge chart falls short of the trimmed field")
    first,second,aperture=Q(0),Q(0),Q(0)
    for i in range(parts):
        x,y,derivatives,face=edge_shape(stop*i/parts,stop*(i+1)/parts)
        aperture=max(aperture,face)
        r,bearing,curvature=bearing_derivatives(x,y)
        v,g=r.d[0],r.h[0]
        if v.lower<=0 or x.v.lower<=0:
            raise ArithmeticError("the radial or angular branch was not separated")
        for q1,q2 in derivatives:
            a=(q1-bearing)/v
            b=(q2-curvature-a*g)/(v*v)
            inv=1/r.v.lower
            first=max(first,norm2_upper([magnitude(a),inv]))
            second=max(second,inv**2+max(magnitude(b),magnitude(a)*inv))
    return dict(first=first,second=second,stop_radius_lower=endpoint,face2=aperture,
                native_radius_upper=maximum[1])


def startup_certificate(opt,eps,omega,gamma):
    """Exact-initial-hit inward acquisition, followed by a safely delayed policy."""
    trim=eps/2
    # If the contracted initial point is at most 2 mm, it starts on the
    # inner controller's inverse sheet. Extend that same sheet over the
    # entire startup segment, even if its outer endpoint exceeds 2 mm.
    if 2+trim>Q(5,2):
        raise ArithmeticError("central startup can exceed the extended inverse sheet")
    central=fixed_first_disk(Q(5,2))
    t_min=Q(94,100)
    if radius_at(t_min).upper>=opt["stop_radius_lower"]-trim:
        raise ArithmeticError("inner edge of the startup parameter region is too high")
    params1,params2=Q(0),Q(0)
    for i in range(24):
        left=t_min+(1-t_min)*Q(i,24)
        right=t_min+(1-t_min)*Q(i+1,24)
        x,y,derivatives,_=edge_shape(left,right)
        if x.v.lower<=0:
            raise ArithmeticError("startup bearing crosses the chosen angular cut")
        _,beta,beta2=bearing_derivatives(x,y)
        for d,dd in derivatives:
            params1=max(params1,magnitude(d-beta))
            params2=max(params2,magnitude(dd-beta2))
    # Smoothstep H(u)=3u²−2u³ traverses each one-dimensional interval
    # rest-to-rest. Use radial parameter away from the aligned rim and
    # the original nonsingular shape parameter t in its neighborhood.
    time=Q(2,3)
    delta=1-t_min
    radial1=max(Q(668,1000),central["first"],opt["first"])
    radial2=max(Q(520,1000),central["second"],opt["second"])
    startup_v=Q(3,2)*max(radial1*trim,params1*delta)/time
    startup_a=max(6*radial1*trim+Q(9,4)*radial2*trim**2,
                  6*params1*delta+Q(9,4)*params2*delta**2)/time**2
    if startup_v>omega or startup_a>gamma:
        raise ArithmeticError("exact-hit startup exceeds a motor cap")
    return time,startup_v,startup_a


def benchmark(*,replay_optics=True):
    if replay_optics:
        verify_optics()
    opt=edge_certificate()
    policy=bounds()
    eps,omega,gamma=Q(1,100),Q(2,5),Q(1)
    L=max(policy["speed"],opt["first"])
    A=max(policy["acceleration"],opt["first"])
    C=max(policy["curvature"],opt["second"])
    # Half the position error is reserved for averaging, yielding B_eff <= 2V²/eps.
    from game import sqrt_bounds
    v=min(omega/L,sqrt_bounds(gamma/(2*A/eps+C))[0])
    time,sv,sa=startup_certificate(opt,eps,omega,gamma)
    v_exact=Q(7,1000)
    smooth_budget=eps/2-time*v_exact
    if (smooth_budget<=0 or L*v_exact>omega or
        (A/smooth_budget+C)*v_exact**2>gamma):
        raise ArithmeticError("delayed native-rim policy exceeds a motor cap")
    return {"native_radius_upper_mm":outward(opt["native_radius_upper"],"up",9),
            "trimmed_radius_proved_mm":outward(opt["stop_radius_lower"],"down"),
            "speed_guarantee_mm_s":outward(v,"down",8),
            "exact_initial_hit_speed_mm_s":str(v_exact),
            "exact_initial_hit_delay_s":str(time),
            "startup_speed_upper_rad_s":outward(sv,"up"),
            "startup_acceleration_upper_rad_s2":outward(sa,"up"),
            "edge_gradient_upper":outward(opt["first"],"up"),
            "edge_curvature_upper":outward(opt["second"],"up")}


if __name__=="__main__":
    print(json.dumps(benchmark(),indent=2))
