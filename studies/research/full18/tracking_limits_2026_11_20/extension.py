"""Certified causal handoff between a parked-wedge disk and a rotating annular inverse."""
from fractions import Fraction as Q
from functools import lru_cache
import argparse
import json

from optical_tracking import norm2_upper, outward
from radial_optics import fixed_first_disk, ring_certificate


def bounds():
    """Outward rational bounds on the construction in extension.md, in mm and radians."""
    R,lock,activate,release,window = Q(2),Q(3,2),Q(1,2),Q(2,5),Q(1,10)
    pi_hi = Q(355,113)
    first_c,second_c = Q(507,1000),Q(1097,1000)
    first_b,second_b = Q(17,1000),Q(22,1000)
    # Raw gauge, including the taper that removes the initial orientation offset.
    raw = max(norm2_upper([1/activate,first_b+pi_hi/(lock-activate)]),
              norm2_upper([1/release,first_b]))
    # On the final taper the raw reference is exactly the desired outer bearing.
    polar = norm2_upper([1/lock,first_b])
    polar2 = 1/lock**2+first_b/lock+second_b
    diff = raw*window/2
    d1,d2 = Q(3,2)/(R-lock),Q(6)/(R-lock)**2
    speed = raw+d1*diff
    accel_target = polar+d1*diff
    accel_speed = max(polar2,2*raw/window)+diff*(d1/lock+d2)+2*d1*(raw+polar)
    rotated_speed = 1+R*speed
    shaft_speed = speed + first_c*rotated_speed
    shaft_accel = accel_target + first_c*(1+R*accel_target)
    shaft_curvature = (accel_speed + first_c*(R*accel_speed+2*speed+R*speed**2)
                       + second_c*rotated_speed**2)
    return dict(speed=max(shaft_speed,Q(668,1000)),acceleration=max(shaft_accel,Q(668,1000)),
                curvature=max(shaft_curvature,Q(520,1000)),raw=raw)


@lru_cache(maxsize=1)
def verify_optics():
    """Replay the physical premises, including the shared sheet and the entire radial extent."""
    disk = fixed_first_disk(Q(2))
    ring = ring_certificate(Q(1,5),Q(6,5),192)
    if not (disk['first'] <= Q(507,1000) and disk['second'] <= Q(1097,1000)
            and ring['inner'] < 2 and ring['outer'] > Q(99,10)
            and ring['bearing_first'] <= Q(17,1000)
            and ring['bearing_second'] <= Q(22,1000)
            and ring['first'] <= Q(668,1000) and ring['second'] <= Q(520,1000)):
        raise ArithmeticError("optical handoff premises failed")
    return disk,ring


def benchmark():
    b=bounds()
    eps,omega,accel,v = Q(1,100),Q(2,5),Q(1),Q(396,10000)
    # Positive tolerance is spent on causal averaging of screen targets.
    required_speed = b['speed']*v
    required_accel = (b['acceleration']/eps+b['curvature'])*v*v
    if required_speed>omega or required_accel>accel:
        raise ArithmeticError("chosen speed exceeds the certified motor budgets")
    return {'radius_mm':'9.9','screen_speed_mm_s':str(v),
            'shaft_speed_upper_rad_s':outward(required_speed,'up'),
            'shaft_acceleration_upper_rad_s2':outward(required_accel,'up'),
            'position_gradient_upper':outward(b['speed'],'up'),
            'acceleration_coefficient_upper':outward(b['acceleration'],'up'),
            'speed_squared_coefficient_upper':outward(b['curvature'],'up')}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-optics",action="store_true",help="also replay the full optical interval covers")
    if parser.parse_args().replay_optics:
        verify_optics()
    print(json.dumps(benchmark(),indent=2))
