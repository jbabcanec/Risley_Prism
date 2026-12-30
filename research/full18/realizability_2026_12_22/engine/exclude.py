"""Whole-prior necessary conditions. A None result makes no feasibility claim.

All decisions use integers or fractions. See exclusion.md for the proofs and
test_exclude.py for generation of the derivative bounds. Native lengths are
in model units, times in seconds.
"""

from fractions import Fraction as Q
from math import factorial, isqrt

# Upper bounds on norms of derivatives with respect to time, from order
# zero to 24. The series bound is for the analytic continuation, even at
# unsampled phases at which the propagation lengths would not be physical.
DERIVATIVE = (
    224, 7747, 269017, 25570406, 2430501067, 420672915107, 72810378049248,
    18125863155709236, 4512363813264043832, 1470354793760841603324,
    479115450128484479677311, 193232541869799846612131199,
    77932813954237530328854149121, 37487461573451680985659700344858,
    18032324304961194852037582548847767, 10077931213108824068080823476833455944,
    5632368618626153264023788484708198995503,
    3586965959458266122897170829968580577575340,
    2284354179476753100099454498840716795150310120,
    1633092118257349264313922242522759921953672557571,
    1167502785108904717764933447963946423589020639051655,
    925864462649851190280182847431180928730269056811377234,
    734238079884268283692261955371425401013162796931264625771,
    639679852662654896722803006495726245976681861305141201205850,
    557299226385824435762244108638274854485410922577009263015956094,
)
UNIT = 10**12  # position and duration scales


def _no(kind, reason, **detail):
    return {"kind": kind, "name": kind, "reason": reason, **detail}


def _sq(x, y, r):
    """Squared norm lower bound after any coordinate-wise error <= r."""
    return max(0, abs(x)-r)**2 + max(0, abs(y)-r)**2


def _lower_root(x, k):
    """A lower k-th root of a nonnegative integer, 12 significant bits."""
    if k == 2:
        return isqrt(x)
    if x == 0:
        return 0
    bits = (x.bit_length()+k-1)//k
    h = 0
    for j in range(bits-1, max(-1, bits-13), -1):
        a = h + (1 << j)
        if a**k <= x:
            h = a
    return h


def _group(points, eps, times):
    """For each equal time, intersect axis boxes exactly."""
    ids = []
    for i in sorted(range(len(times)), key=times.__getitem__):
        if ids and times[i] == times[ids[-1]]:
            for j in (0, 1):
                a, b = rows[2*j:2*j+2]
                if points[i][j] < points[a][j]:
                    a = rows[2*j] = i
                if points[i][j] > points[b][j]:
                    b = rows[2*j+1] = i
                if points[b][j] - points[a][j] > 2*eps:
                    return [], _no("simultaneous", "Disjoint bands at one time.",
                                   rows=[a, b], axis=j)
        else:
            ids.append(i)
            rows = [i]*4
    return ids, None


def _spread(p, r):
    # Extreme points in selected directions. This is only a subset of
    # all pairs, used to keep the work linear.
    support = set()
    for a, b in ((1, 0), (0, 1), (1, 1), (1, -1)):
        key = lambda i: a*p[i][0]+b*p[i][1]
        support.add(min(range(len(p)), key=key))
        support.add(max(range(len(p)), key=key))
    best = 0
    pair = (0, 0)
    for i in sorted(support):
        for j in sorted(support):
            d2 = _sq(p[i][0]-p[j][0], p[i][1]-p[j][1], 2*r)
            if d2 > best:
                best, pair = d2, (i, j)
    return best, pair


def _fixed(p, r, times, ids):
    # One representative from each time suffices for necessary conditions.
    ts = [times[i] for i in ids]
    if len(ts) < 2:
        return None
    x = [p[i][0] for i in ids]
    y = [p[i][1] for i in ids]
    h = ts[1]-ts[0]
    min_h = h
    uniform = True
    for a,b in zip(ts,ts[1:]):
        gap = b-a
        if gap != h:
            uniform = False
            min_h = min(min_h, gap)
    radius = None if uniform else [r]*len(ts)
    max_k = min(len(ts)-1, len(DERIVATIVE)-1 if uniform else 6)
    # Every normalized k-th center difference has norm at most
    # 2^(k-1)*diameter/min_gap^k, including nonuniform grids.
    width2 = (max(x)-min(x))**2 + (max(y)-min(y))**2
    while max_k and (width2 << (2*max_k-2)) <= (DERIVATIVE[max_k]*UNIT*min_h**max_k)**2:
        max_k -= 1
    for k in range(1, max_k+1):
        bound = DERIVATIVE[k]*UNIT
        # Choosing this witness gives exact replay with the row IDs.
        if uniform:
            # Delta^k f / h^k is an average of f^(k).
            x = [b-a for a,b in zip(x,x[1:])]
            y = [b-a for a,b in zip(y,y[1:])]
            rr = r << k
            cap = (bound*h**k)**2
            # Integer lower bounds only need the floor.
            cap = cap // 1
            for i, (a, b) in enumerate(zip(x,y)):
                if _sq(a,b,rr) > cap:
                    return _no("finite_difference", "Time differences exceed the derivative bound.",
                               rows=ids[i:i+k+1],
                               order=k, derivative_upper=DERIVATIVE[k])
        else:
            # Newton divided differences multiplied by k!, including
            # outward propagation of the independent coordinate bands.
            for i in range(len(ts)-k):
                scale = Q(k)/(ts[i+k]-ts[i])
                x[i] = (x[i+1]-x[i])*scale
                y[i] = (y[i+1]-y[i])*scale
                radius[i] = (radius[i+1]+radius[i])*scale
                if _sq(x[i],y[i],radius[i]) > bound**2:
                    return _no("divided_difference", "Divided differences exceed the derivative bound.",
                               rows=ids[i:i+k+1],
                               order=k, derivative_upper=DERIVATIVE[k])
    return None


def _deviation(a, b, c, r):
    """Lower bound on distance of middle point to the endpoint chord."""
    u, v = c[0]-a[0], c[1]-a[1]
    s, t = b[0]-a[0], b[1]-a[1]
    dot = u*s + v*t
    n = u*u + v*v
    if dot <= 0:
        d = isqrt(s*s+t*t)
    elif dot >= n:
        d = isqrt((s-u)**2+(t-v)**2)
    else:
        d = isqrt((u*t-v*s)**2 // n)
    # Subtract the errors of the point and of the interpolant.
    return max(0, d - isqrt(8*r*r) - 1)


def _ordered_duration(p, r):
    """Lower bound in UNIT ticks, using disjoint contiguous subpaths."""
    best = [0]
    for i in range(1, len(p)):
        x, y = p[i]
        a, b = p[i-1]
        length = isqrt(_sq(x-a,y-b,2*r))
        cost = best[-1] + length//DERIVATIVE[1]
        if i >= 2:
            dev = _deviation(p[i-2],p[i-1],p[i],r)
            cost = max(cost, best[-2]+isqrt(8*dev*UNIT//DERIVATIVE[2]))
        best.append(cost)
    result = best[-1]
    # Robust alternating excursions on a subsequence of turning points.
    for axis in (0,1):
        seq = []
        for row in p:
            x = row[axis]
            if not seq or x != seq[-1]:
                if len(seq) > 1 and (x-seq[-1])*(seq[-1]-seq[-2]) > 0:
                    seq.pop()
                seq.append(x)
        costs = [0]
        for i in range(1,len(seq)):
            lower = costs[-1]
            high, low = max(seq[i],seq[i-1]), min(seq[i],seq[i-1])
            for k in range(2,min(24,i)+1):
                if seq[i-k] > seq[i-k+1]:
                    high = min(high, seq[i-k])
                else:
                    low = max(low, seq[i-k])
                delta = high - low - 2*r
                if delta <= 0:
                    break
                if k in (2,3,4,6,8,12,16,24):
                    power = delta*factorial(k)*(4*UNIT)**(k-1)//DERIVATIVE[k]
                    lower = max(lower, costs[i-k]+_lower_root(power,k))
            costs.append(lower)
        result = max(result, costs[-1])
    return result


def _packing(p, r, diameter):
    """Any order must visit a separated subset at each tested scale."""
    best = 0
    for i in range(18):
        h = diameter >> i
        if h <= 2*r:
            break
        # A selected cell reserves itself and each adjacent cell.
        # Encode a bounded grid in scalar integer keys.
        stride = 2*(217*UNIT//h+3)+1
        taken = set()
        count = 0
        for x,y in p:
            key = (x//h)*stride + (y//h)
            if key not in taken:
                count += 1
                for z in (key-stride,key,key+stride):
                    taken.update((z-1,z,z+1))
        best = max(best,(count-1)*(h-2*r))
    return best


def exclusion(points, epsilon, deadline, ordered, times, prior):
    """Return a replayable NO explanation, or None. Indices are zero-based."""
    if prior not in ("december","october"):
        raise ValueError("unknown prior")
    if not points:
        return None
    if times is None and deadline == 0 and len(points) > 1:
        return _no("zero_deadline", "Distinct exposure times cannot fit in zero duration.")
    if times is not None:
        ids, rejection = _group(points,epsilon,times)
        if rejection:
            return rejection
    # Enlarge by one grid unit to cover downward rounding of the center.
    p = [(x*UNIT//1,y*UNIT//1) for x,y in points]
    r = -(-epsilon*UNIT//1) + 1
    radius = 217 if prior == "december" else 4000000
    for i, (x,y) in enumerate(p):
        if _sq(x,y,r) > (radius*UNIT)**2:
            return _no("radius", "A band misses the global reachable disk.",
                       row=i, radius_upper=radius)
    if prior == "october" or len(p) < 2:
        return None
    spread2, pair = _spread(p,r)
    if spread2 > (395*UNIT)**2:
        return _no("spread", "Two bands exceed the diameter of a single scanner.",
                   rows=list(pair), diameter_upper=395)
    if times is not None:
        return _fixed(p,r,times,ids)
    if deadline is None:
        return None
    available = deadline*UNIT
    if spread2 > (DERIVATIVE[1]*available)**2:
        return _no("flight", "Two bands are too far apart for the available time.",
                   rows=list(pair), speed_upper=DERIVATIVE[1])
    if ordered:
        needed = _ordered_duration(p,r)
        if needed > available:
            return _no("ordered_duration", "Motion and curvature require a longer scan.",
                       lower_picoseconds=needed)
    else:
        length = _packing(p,r,isqrt(spread2))
        if length > DERIVATIVE[1]*available:
            return _no("packing", "A separated subset requires a longer path in every order.",
                       lower_length_scaled=length, unit=UNIT, speed_upper=DERIVATIVE[1])
    return None
