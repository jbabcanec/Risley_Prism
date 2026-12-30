"""Global winding obstruction for the fixed native, three-active-wedge bench."""

from fractions import Fraction as Q
import json

if __package__:
    from . import game, optical_tracking as opt
else:
    import game
    import optical_tracking as opt


def native_cut():
    """Enclose every three-shaft pose in the rotating frame of the first shaft."""
    wide = opt.CTX.interval(-1, 1)
    xaxis = (opt.ONE, opt.ZERO)
    poses = (xaxis, (wide, wide), (wide, wide))
    (x, _), aperture = opt.trace(poses, (0, 1, 2))
    (opposed, y), _ = opt.trace((xaxis, (-opt.ONE, opt.ZERO), (-opt.ONE, opt.ZERO)),
                                 (0, 1, 2))
    if y.lower or y.upper or opposed.upper >= 0:
        raise ArithmeticError("the opposed negative-ray control failed")
    return dict(cut_radius_upper=max(Q(0),-x.lower), opposed_radius_lower=-opposed.upper,
                face_radius_squared_upper=aperture)


def whole_disk_upper(radius, epsilon, omega, target_accel, *, coordinate_error=True):
    """Conservative continuous-target speed ceiling, if the large disk admits the loop."""
    radius, eps, omega, accel = map(Q, (radius,epsilon,omega,target_accel))
    if min(radius,eps,omega,accel) < 0:
        raise ValueError("negative field, tolerance or motion limit")
    proof = native_cut()
    cut = proof["cut_radius_upper"]
    if coordinate_error:
        field_needed = cut + game.sqrt_bounds(2)[1]*eps
        speed = omega*(cut+4*eps/game.PI_LOW)
        accel_needed = speed**2/cut
    else:
        field_needed = cut+eps
        speed = omega*field_needed
        accel_needed = omega**2*field_needed
    if radius <= field_needed or accel <= accel_needed:
        raise ValueError("this field or acceleration budget does not admit the winding obstruction")
    return proof | dict(field_threshold_upper=field_needed, acceleration_threshold_upper=accel_needed,
                        speed_upper=speed)


def checks():
    report = whole_disk_upper(5, Q(1,100), Q(2,5), 1)
    assert report["cut_radius_upper"] < Q(3940068193,10**9)
    assert report["opposed_radius_lower"] > Q(3847232,10**6)
    assert report["face_radius_squared_upper"] < Q(125366,10**5)
    assert report["speed_upper"] < Q(1581121,10**6)
    assert report["acceleration_threshold_upper"] < Q(635,1000)
    try:
        whole_disk_upper(Q(1,2), Q(1,100), Q(2,5), 1)
    except ValueError:
        pass
    else:
        raise AssertionError("large-field bound was applied to the small disk")
    return report


if __name__ == "__main__":
    print(json.dumps({k:opt.outward(v,"down" if k.endswith("_lower") else "up",9)
                      for k,v in checks().items()},indent=2))
