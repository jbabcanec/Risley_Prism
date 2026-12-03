"""Full-prior spectral support on a uniformly spaced run of actual measurements."""

from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt


KICK = Q(93, 200)
FIRST_KERNEL = Q(9, 2)
SECOND_KERNEL = Q(9, 4)
VERTEX_COST = Q(111, 2)


def sqrt_upper(value, bits=85):
    scaled = value * (1 << (2*bits))
    n = isqrt(scaled.numerator // scaled.denominator)
    if n*n != scaled:
        n += 1
    return Q(n, 1 << bits)


@lru_cache(maxsize=None)
def optical_support(size):
    """Positive-part Fourier bound for one unit rotor over the selected rows."""
    second_moment = size*(size+SECOND_KERNEL)/2
    return (FIRST_KERNEL+sqrt_upper(second_moment))/2


def projection_slabs(radius2, chord_lower, cone, fundamental):
    """Yield d slab, upper A, and upper rotor support for a shared probe.

    radius2 bounds every true squared spot norm. chord_lower bounds
    |F_i-b| from below for every selected spot and every source in its prior.
    cone bounds sum positive directional projections of a unit rotor, and
    fundamental bounds its signed sum, uniformly in its speed and phase.
    """
    peak = sqrt_upper(radius2)
    fundamental = min(cone, fundamental)
    for lo in range(190, 49, -10):
        hi = lo+10
        upper = VERTEX_COST+sqrt_upper(hi*hi+radius2)
        lower = max(chord_lower, Q(5*(19+lo),9))
        air = max(Q(0), (lo-Q(13,40)*peak)/(Q(263,250)*upper))
        floors = max(air,1-30/lower) + max(air,1-120/lower) + air
        available = KICK*(3*cone-Q(8,15)*floors*(cone-fundamental))
        yield (lo, hi, upper, available)


def full_prior_projection_upper(radius2, chord_lower, cone, fundamental):
    """Screen-unit upper for a balanced probe with nonnegative individual projections."""
    return max(upper*available for _, _, upper, available in
               projection_slabs(radius2, chord_lower, cone, fundamental))


def distance_slabs(size, radius2, chord_lower, observed):
    """Check this one spectral inequality for the complete final-distance prior."""
    weakest = None
    for lo, hi, upper, available in projection_slabs(
            radius2, chord_lower, optical_support(size), min(Q(size), FIRST_KERNEL)):
        required = observed/upper
        gap = required-available
        if gap <= 0:
            return None
        if weakest is None or gap < weakest[0]:
            weakest = gap, lo, hi, required, available
    return weakest


def directions(first, sense):
    x, y = first
    return ((x,y), (-sense*y,sense*x), (-x,-y), (sense*y,-sense*x))


def row_bounds(pair, epsilon, direction):
    x, y = pair
    a, b = direction
    weight = abs(a)+abs(b)
    projected = a*x+b*y-epsilon*weight
    return projected, projected >= 5*weight, (abs(x)+epsilon)**2+(abs(y)+epsilon)**2


def _check_rows(times, pairs, eps, idx, first, sense):
    m = len(idx)
    if m < 4 or m % 4 or sense not in (-1,1) or sum(c*c for c in first) != 1:
        return None
    h = times[idx[1]]-times[idx[0]]
    if not 0 < h <= Q(1,20):
        return None
    dirs = directions(first, sense)
    total, radius2, chord_lower = Q(0), Q(0), None
    for k, j in enumerate(idx):
        if times[j] != times[idx[0]] + k*h:
            return None
        projection, passes, r2 = row_bounds(pairs[j], eps, dirs[k % 4])
        if not passes:
            return None
        total += projection
        radius2 = max(radius2, r2)
        distance = max(map(abs,pairs[j]))-eps-5
        chord_lower = distance if chord_lower is None else min(chord_lower,distance)
    separation = distance_slabs(m, radius2, chord_lower, total)
    if separation is None:
        return None
    gap, lo, hi, required, upper = separation
    return {"kind":"quarter_turn_spectral_support_v1", "rows":list(idx),
            "first_direction":[str(c) for c in first], "sense":sense,
            "step":str(h), "minimum_proved_gap":str(gap),
            "weakest_screen_distance_interval":[lo,hi],
            "required_projection_at_weakest_slab":str(required),
            "available_projection_at_weakest_slab":str(upper)}


def verify_oscillation(times, pairs, epsilon, proof):
    """Recompute bounds from original times and both coordinates of each row."""
    try:
        if proof["kind"] != "quarter_turn_spectral_support_v1" or type(proof["sense"]) is not int:
            return False
        idx = proof["rows"]
        if (not isinstance(idx,list) or any(type(j) is not int or not 0 <= j < len(times) for j in idx)
                or len(set(idx)) != len(idx) or epsilon < 0):
            return False
        first = tuple(Q(c) for c in proof["first_direction"])
        if len(first) != 2:
            return False
        return proof == _check_rows(times, pairs, Q(epsilon), idx, first, proof["sense"])
    except (KeyError, ValueError, TypeError, ZeroDivisionError, IndexError):
        return False


def uniform_runs(times):
    order = sorted(range(len(times)), key=times.__getitem__)
    start = 0
    while start+3 < len(order):
        step = times[order[start+1]]-times[order[start]]
        end = start+2
        while end < len(order) and times[order[end]]-times[order[end-1]] == step:
            end += 1
        if 0 < step <= Q(1,20) and end-start >= 4:
            yield order[start:end]
        start = end-1


def candidate_windows(good):
    # Inspect the longest aligned runs first, then localized geometric scales.
    start = 0
    while start < len(good):
        if not good[start]:
            start += 1
            continue
        end = start+1
        while end < len(good) and good[end]:
            end += 1
        n = (end-start)//4*4
        if n:
            yield start, n
        length = 4
        while length < n:
            for j in range(start, end-length+1, max(1,length//2)):
                yield j, length
            length *= 2
        start = end


def oscillation_no(times, pairs, epsilon):
    """A certified NO or None. The caller supplies normalized exact inputs."""
    eps = Q(epsilon)
    if len(times) != len(pairs) or eps < 0:
        raise ValueError("expected matching planar measurements and a nonnegative allowance")
    # Even at unit downstream fractions the upper bound at d=200 is at
    # least 3*K*(1-8/15)/(2*sqrt(2)) per row, times 255.5 in screen units.
    if not pairs or max(abs(x)+abs(y) for x,y in pairs) <= 55:
        return None
    seeds = [(Q(1),Q(0)), (Q(4,5),Q(3,5)), (Q(3,5),Q(4,5))]
    axes = [d for seed in seeds for d in directions(seed, 1)]
    for block in uniform_runs(times):
        for axis in axes:
            for sense in (1,-1):
                dirs = directions(axis, sense)
                summary = [row_bounds(pairs[j],eps,dirs[k%4]) for k,j in enumerate(block)]
                acc = [Q(0)]
                for projection, _, _ in summary:
                    acc.append(acc[-1]+projection)
                for k, n in candidate_windows([row[1] for row in summary]):
                    observed = acc[k+n]-acc[k]
                    if observed <= (VERTEX_COST+200)*3*KICK*Q(7,15)*optical_support(n):
                        continue
                    peak = max(row[2] for row in summary[k:k+n])
                    chord = min(max(map(abs,pairs[j])) for j in block[k:k+n])-eps-5
                    if distance_slabs(n,peak,chord,observed) is None:
                        continue
                    proof = _check_rows(times, pairs, eps, block[k:k+n], dirs[k%4], sense)
                    if proof is not None:
                        return proof
    return None
