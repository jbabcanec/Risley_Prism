"""Exact motor relations and reproducible whole-field tracking comparisons."""
from fractions import Fraction as Q
import argparse
import json
from pathlib import Path
import sys

# The optical replay scripts are also executable directly from the repository.
HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import game
import optical_tracking
import tuned_pair


def motor_displacements(v0,v1,seconds,rate_cap,accel_cap):
    """Exact unwrapped displacement interval on one edge of a target tree.

    Endpoint speeds are prescribed. An empty result means no allowed motor
    path can have those endpoint speeds. Equality with a limit is admitted.
    """
    v0,v1,h,w,g = map(Q,(v0,v1,seconds,rate_cap,accel_cap))
    if min(h,w,g)<0:
        raise ValueError("negative time or actuator cap")
    if max(abs(v0),abs(v1))>w or abs(v1-v0)>g*h:
        return None
    if g==0:
        return (v0*h,v0*h)
    def greatest(start,end):
        peak = min(w,(start+end+g*h)/2)
        return peak*h-((peak-start)**2+(peak-end)**2)/(2*g)
    return -greatest(-v0,-v1),greatest(v0,v1)


def planar_accelerated(k,radius,scale,speed,target_accel):
    """Outward shaft derivative bounds for the equal-kick horizontal lift.

    Track scale*target in a nonsingular centered disk. Each input and report
    bound uses rational arithmetic. A scale below unity spends screen error.
    """
    k,R,lam,V,B = map(Q,(k,radius,scale,speed,target_accel))
    if k<=0 or min(R,V,B)<0 or not 0<lam<=1 or lam*R>=k:
        raise ValueError("requires positive kick, nonnegative motion and scaled radius below one kick")
    r,v,b = lam*R/k,lam*V/k,lam*B/k
    sigma = game.sqrt_bounds((3-2*r-r*r)/2)[0]
    if sigma<=0:
        raise ArithmeticError("insufficient lower square-root precision")
    gain = game.sqrt_bounds(2)[1]
    return dict(error=(1-lam)*R, speed=v/sigma,accel=b/sigma+gain*v*v/sigma**3)


def decimal_bound(value,up,places=8):
    scale=10**places
    scaled=Q(value)*scale
    n=scaled.__ceil__() if up else scaled.__floor__()
    digits=f"{abs(n):0{places+1}d}"
    return ("-" if n<0 else "")+digits[:-places]+"."+digits[-places:]


def pair_winding_upper(radius,epsilon,omega,target_accel):
    """Rounded-square obstruction under this benchmark's coordinate tolerance."""
    corner=Q(27,10**6)
    cap=omega*(4*epsilon/game.PI_LOW+corner)
    available=game.sqrt_bounds(target_accel*corner)[0]
    # Serving the static point (radius,0) requires some output of norm
    # at least radius-epsilon. Failure to serve it already excludes tracking.
    if cap>=available or not game.square_loop_obstruction(
            epsilon,corner,omega,(cap+available)/2,target_accel,radius-epsilon,radius):
        raise ArithmeticError("the relative-winding conditions do not hold")
    return cap


def matched_disk():
    """Prove bounds for the .50 mm disk under a single matched specification."""
    radius,eps,omega,gamma,accel = Q(1,2),Q(1,100),Q(2,5),Q(1),Q(1)
    maximum=Q(1)
    section=optical_tracking.triple_section()
    if (maximum**2!=2*accel*radius or section["radius"]<radius or
        section["first"]*maximum>omega or
        section["first"]*accel+section["second"]*maximum**2>gamma):
        raise ArithmeticError("the triple failed to certify the entire physically attained speed range")
    pairs=optical_tracking.pair_cover()
    if any(e["radius2"]<=2*eps**2 for e in pairs.values()):
        raise ArithmeticError("the static central-hole certificate failed")
    upper=pair_winding_upper(radius,eps,omega,accel)
    radial_upper=omega*eps
    if not (2*eps<radius-eps and omega**2*eps<accel):
        raise ArithmeticError("the Euclidean winding obstruction failed")
    lower=tuned_pair.certify(eps,radius,omega,gamma)["speed_lower"]
    return dict(
        conditions=dict(field_radius_mm=str(radius),epsilon_mm=str(eps),
                        motor_rate_rad_s=str(omega),motor_accel_rad_s2=str(gamma),
                        target_accel_mm_s2=str(accel),clear_radius_mm=str(optical_tracking.CLEAR)),
        stock_pair="fails a stationary target at the center, all three placements",
        triple_attainable_max_mm_s=str(maximum),
        calibrated_pair_lower_mm_s=decimal_bound(lower,False),
        any_centered_pair_upper_mm_s=decimal_bound(upper,True),
        best_design_gain_lower=decimal_bound(maximum/upper,False),
        best_design_gain_upper=decimal_bound(maximum/lower,True),
        euclidean_tolerance_pair_upper_mm_s=decimal_bound(radial_upper,True),
        euclidean_tolerance_gain_lower=decimal_bound(maximum/radial_upper,False))


def wide_disk():
    """9.9-mm disk, including the full native equal-pair radial reach."""
    from extension_exact import benchmark
    from radial_optics import pair_field
    from triple_upper import whole_disk_upper
    radius,eps,omega,gamma,accel=Q(99,10),Q(1,100),Q(2,5),Q(1),Q(1)
    lower_three=Q(benchmark(replay_optics=True)["screen_speed_mm_s"])
    upper_three=whole_disk_upper(radius,eps,omega,accel)["speed_upper"]
    upper_two=pair_winding_upper(radius,eps,omega,accel)
    lower_two=tuned_pair.certify(eps,radius,omega,gamma,first_slope=Q(2,25),
                                  travel=Q(51,20))["speed_lower"]
    radial_limits=[pair_field(active) for active in ((0,1),(0,2),(1,2))]
    farthest=max(d["outer"][1] for d in radial_limits)
    if farthest>radius or min(d["inner"][0] for d in radial_limits)<=game.sqrt_bounds(2)[1]*eps:
        raise ArithmeticError("expected centered hole and complete native pair field containment")
    return dict(radius_mm=str(radius), native_pair_outer_enclosure_mm=decimal_bound(farthest,True),
                retuned_pair_lower_mm_s=decimal_bound(lower_two,False),
                any_centered_pair_upper_mm_s=decimal_bound(upper_two,True),
                specified_triple_lower_mm_s=decimal_bound(lower_three,False),
                specified_triple_upper_mm_s=decimal_bound(upper_three,True),
                gain_over_best_centered_pair_lower=decimal_bound(lower_three/upper_two,False),
                specified_triple_to_best_pair_gain_upper=decimal_bound(upper_three/lower_two,True))


def native_disk():
    """Use the triple's actual outer radius for both the pair and the triple."""
    from native_edge import benchmark
    from radial_optics import full_triple_field
    from rim_upper import rim_obstruction
    from triple_upper import whole_disk_upper
    (rlo,rhi),_ = full_triple_field()
    eps,omega,gamma,accel=Q(1,100),Q(2,5),Q(1),Q(1)
    pair=tuned_pair.certify(eps,rhi,omega,gamma,first_slope=Q(11,100),travel=Q(51,20))
    cap=pair_winding_upper(rlo,eps,omega,accel)
    native=benchmark()
    tolerant=Q(native["speed_guarantee_mm_s"])
    exact=Q(native["exact_initial_hit_speed_mm_s"])
    rim=rim_obstruction(eps,0,Q(11,50),accel,gamma)
    if rim is None:
        raise ArithmeticError("expected a strict exact-acquisition obstruction")
    return dict(radius_lower_mm=decimal_bound(rlo,False,9),radius_upper_mm=decimal_bound(rhi,True,9),
                retuned_pair_lower_mm_s=decimal_bound(pair["speed_lower"],False),
                any_centered_pair_upper_mm_s=decimal_bound(cap,True),
                tolerant_start_triple_lower_mm_s=decimal_bound(tolerant,False),
                tolerant_start_triple_upper_mm_s=decimal_bound(
                    whole_disk_upper(rlo,eps,omega,accel)["speed_upper"],True),
                tolerant_start_gain_lower=decimal_bound(tolerant/cap,False),
                exact_start_triple_lower_mm_s=decimal_bound(exact,False),
                exact_start_triple_upper_mm_s=decimal_bound(rim["speed_upper"],True),
                exact_start_gain_lower=decimal_bound(exact/cap,False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field",choices=("all","wide","central","native"),default="all")
    field=parser.parse_args().field
    report={}
    if field in ("central","all"):
        report["central_disk"]=matched_disk()
    if field in ("wide","all"):
        report["whole_field"]=wide_disk()
    if field in ("native","all"):
        report["native_field"]=native_disk()
    print(json.dumps(report,indent=2))
