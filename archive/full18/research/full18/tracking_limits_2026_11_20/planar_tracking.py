"""Global speed laws for the equal-kick paraxial model on a centered disk.

One kick has screen length a; each shaft cap is in radians per second.
The optical proofs, initialization semantics, and hypotheses are in planar.md.
"""
from math import acos, atan2, cos, hypot, pi, sin, sqrt


FULL_DISK_RATE_COST = (8/sqrt(15)) * (5 + 8*pi/3)


def triple_all_configurations_speed(a, field_radius, motor_speed):
    """Sharp pure-rate speed for any acquired configuration on 0 < R <= 2a."""
    if not (a > 0 and 0 < field_radius <= 2*a and motor_speed >= 0):
        raise ValueError("expected a positive kick, a nonempty shared disk, and a nonnegative speed")
    if field_radius >= a:
        return 0.0
    return a*motor_speed*sqrt(4-(1+field_radius/a)**2)


def full_disk_policy_speed(a, motor_speed):
    if a <= 0 or motor_speed < 0:
        raise ValueError("invalid kick length or motor speed")
    return a*motor_speed/FULL_DISK_RATE_COST


def full_disk_smoothed_speed(a, motor_speed, motor_acceleration, epsilon):
    if a <= 0 or min(motor_speed,motor_acceleration,epsilon) < 0:
        raise ValueError("invalid kick length, motor limit or tolerance")
    return full_disk_policy_speed(a,min(motor_speed,sqrt(epsilon*motor_acceleration/(3*a))))


def inner_rates(phases, target_velocity, a, motor_speed):
    """Causal three-shaft rate lift on |z|<a. Angles and target velocity use radians and screen units.

    Find the interval of feasible null-space velocities. All its points give the
    same screen velocity. The midpoint makes a continuous, bounded control.
    Floating computations here illustrate the formulas; the proof is analytic.
    """
    columns = [(-a*sin(q),a*cos(q)) for q in phases]
    if len(columns)!=3 or a<=0 or motor_speed<0:
        raise ValueError("expected three phases, positive kick and nonnegative speed")
    def cross(u,v):
        return u[0]*v[1]-u[1]*v[0]
    k = [cross(columns[(j+1)%3],columns[(j+2)%3]) for j in range(3)]
    if any(v==0 for v in k):
        raise ValueError("inner chart requires pairwise independent columns")
    # A particular solution with the third angular velocity zero.
    b = [cross(target_velocity,columns[1])/k[2],cross(columns[0],target_velocity)/k[2],0.]
    widths = [sorted(((-motor_speed-u)/v,(motor_speed-u)/v)) for u,v in zip(b,k)]
    lo,hi = max(row[0] for row in widths),min(row[1] for row in widths)
    if lo>hi+1e-12*max(1,abs(lo),abs(hi)):
        raise ValueError("requested velocity outside the motor velocity image")
    return tuple(u+v*((lo+hi)/2) for u,v in zip(b,k))


def pair_residual_angles(z, director):
    """Complete a normalized triple with an already chosen director angle."""
    x,y = z[0]-cos(director),z[1]-sin(director)
    s = hypot(x,y)
    if not 0<s<2:
        raise ValueError("the two residual shafts require a regular residual")
    theta,beta = atan2(y,x),acos(s/2)
    return director,theta+beta,theta-beta


def rate_limited_director(target_angle, radius, side, offset):
    """Active-state formula. The target angle has a continuous lift during this excursion."""
    if side not in (-1,1):
        raise ValueError("the director offset side must be +1 or -1")
    fraction = max(0,min(1,4*radius-1))
    return target_angle+side*pi/3+(1-fraction)*offset


def enter_director(target_angle,held_angle):
    """Choose the closer outer branch and preserve the actual held orientation modulo one turn."""
    angles = {s:(held_angle-target_angle-s*pi/3+pi)%(2*pi)-pi for s in (-1,1)}
    side = min(angles,key=lambda s:abs(angles[s]))
    return side,angles[side]
