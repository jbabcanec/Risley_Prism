"""Bound the displacement of two rays from the same scanner at any two times."""

from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
from observable_guards import cover

WEDGE = Q(13, 40)
H_MIN = Q(83, 100)
KICK_COEFFICIENT = Q(3, 2)
SOURCE = Q(283, 40)
KIND = "snell_endpoint_motion_v1"


def rounded_up(x, bits=64):
    """Round a nonnegative rational upward with relative dyadic precision."""
    x = Q(x)
    if not x:
        return x
    shift = bits + x.denominator.bit_length() - x.numerator.bit_length()
    unit = Q(2) ** -shift
    return -(-x // unit) * unit


def sqrt_up(x):
    x = Q(x)
    if not x:
        return x
    shift = 68 + (x.denominator.bit_length() - x.numerator.bit_length()) // 2
    unit = Q(2) ** -shift
    scaled = x / (unit * unit)
    k = isqrt(scaled.numerator // scaled.denominator)
    return unit * (k if k*k == scaled else k+1)


def exit_radius(excess, flat_z):
    # At the tilted exit z <= flat_z+3+WEDGE*|e|. The source-to-exit
    # chord length is <= z+excess because all remaining axial travel is positive.
    return rounded_up(SOURCE + WEDGE*excess +
                      sqrt_up(excess**2*(1+WEDGE**2) + 2*excess*(flat_z+3+WEDGE*SOURCE)))


@lru_cache(maxsize=128)
def displacement(radius, duration):
    """Uniform upper bound conditional only on the two endpoint radii.

    Both inputs are nonnegative exact rationals. No physical interpolation
    or transmission between the two observation times is required.
    """
    if radius < 0 or duration < 0:
        raise ValueError("nonnegative radius and elapsed time required")
    if not duration:
        return Q(0)
    face_change = min(2*WEDGE, 2*Q(22,7)*Q(7,2)*WEDGE*duration)
    worst = Q(0)
    for d_lo in range(50,200,10):
        d_hi = d_lo+10
        action = Q(111,2) + sqrt_up(d_hi*d_hi+radius*radius)
        # Trial through the axial vertices; subtract the same total axial
        # length before maximizing so neither common gap enters the excess.
        excess = Q(21,2) + sqrt_up(d_lo*d_lo + radius*radius)-d_lo
        pos_radius = Q(13)
        position = momentum = Q(0)
        for j, (flat_z, axial_max, axial_floor) in enumerate(
                ((6,18,Q(1,5)),(24,18,Q(1,76)),(42,3+d_hi,Q(1,17500)))):
            at_exit = min(exit_radius(excess,flat_z),pos_radius+axial_max/H_MIN)
            normal_floor = Q(0)
            if j < 2 and radius <= (24,34)[j]:
                cover(j+1)
                normal_floor = Q(7,200)
                axial_floor = max(axial_floor,Q(17,50))
            if j < 2 and radius <= (9,32)[j]:
                normal_floor = Q(9,100)
                axial_floor = max(axial_floor,Q(39,100))
            if j == 2:
                normal_floor = max(Q(0),(d_lo-WEDGE*radius)/action)
                axial_floor = max(axial_floor,(d_lo-WEDGE*at_exit)/action)
                if radius <= 9:
                    normal_floor = max(normal_floor,Q(7,32))
                    axial_floor = max(axial_floor,Q(1,4))
            # At both endpoints P=H-u.q, R^2=P^2-(1+r^2)(n^2-1).
            # The shared r,n remove the constant term from the difference.
            delta_h = momentum/H_MIN
            delta_p = delta_h + WEDGE*momentum + face_change
            delta_kick = min(KICK_COEFFICIENT, sqrt_up(2*(Q(9,5)+WEDGE)*delta_p))
            if normal_floor:
                delta_kick = min(delta_kick, KICK_COEFFICIENT*delta_p/normal_floor)
            outgoing = rounded_up(min(2, momentum + KICK_COEFFICIENT*face_change + WEDGE*delta_kick))
            delta_z = min(1,delta_h+delta_kick)

            glass_max = min(action,axial_max/H_MIN)
            glass_change = (WEDGE*position + pos_radius*face_change + glass_max*delta_p)/(H_MIN-WEDGE)
            exit_change = min(2*at_exit,position + glass_max*momentum + glass_change)
            air_max = min(action,axial_max/axial_floor)
            air_change = (WEDGE*exit_change + at_exit*face_change + air_max*delta_z)/axial_floor
            pos_radius = rounded_up(at_exit+air_max)
            position = rounded_up(min(2*pos_radius, exit_change+air_max*outgoing+air_change))
            momentum = outgoing
        worst = max(worst,position)
    return min(worst,2*radius)


def checked(times, pairs, epsilon, i, j):
    if any(type(k) is not int or not 0 <= k < len(times) for k in (i,j)) or i >= j:
        return None
    distance = max(abs(a-b) for a,b in zip(pairs[i],pairs[j])) - 2*epsilon
    if distance <= 0:
        return None
    radius = sqrt_up(max(sum((abs(a)+epsilon)**2 for a in pairs[k]) for k in (i,j)))
    upper = displacement(radius,abs(times[j]-times[i]))
    if distance <= upper:
        return None
    return {"kind":KIND, "rows":[i,j], "required_displacement_lower":str(distance),
            "permitted_displacement_upper":str(upper), "endpoint_radius_upper":str(radius)}


def find(times,pairs,epsilon):
    # Long gaps make this two-ray relaxation weak. The verifier accepts
    # any pair; this cutoff is only a choice of where to spend search time.
    order = sorted(range(len(times)),key=times.__getitem__)
    for a,b in zip(order,order[1:]):
        if times[b]-times[a] > Q(1,10**5):
            continue
        proof = checked(times,pairs,epsilon,*sorted((a,b)))
        if proof:
            return proof
    return None
