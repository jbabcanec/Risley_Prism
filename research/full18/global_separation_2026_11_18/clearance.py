"""Authorize a common physical guard floor by an input-dependent CAD bound.

Zero denotes the original strict tests. A positive floor is authorized only
when the rational graph could have no nonempty positive slack interval ending
below it. Large projection heights are compared with the proposed floor's
denominator, stopping before the integers become enormous.
"""

from math import lcm

if __package__:
    from . import row_oracle
else:
    import row_oracle

optics = row_oracle.optical_graph


def _multiply(a, b, cap):
    """Return a*b if at most cap, or cap+1; all arguments are nonnegative."""
    if a==0 or b==0:
        return 0
    if a.bit_length()+b.bit_length()-1 > cap.bit_length():
        return cap+1
    return min(cap+1,a*b)


def _power(base, exponent, cap):
    result = 1
    while exponent:
        if exponent & 1:
            result = _multiply(result,base,cap)
            if result > cap:
                return cap+1
        exponent >>= 1
        if exponent:
            base = _multiply(base,base,cap)
            if base > cap:
                return cap+1
    return result


def _height_fits(degree, height, variables, cap):
    """Compare the iterated projection norm bound to cap, exactly up to saturation."""
    if degree < 1 or height < 1 or variables < 0:
        raise ValueError("expected positive format bounds and a nonnegative dimension")
    if height > cap:
        return False
    for _ in range(variables):
        order = 4*degree
        # The exponential factor alone is >= 2**order.
        if order >= cap.bit_length():
            return False
        base = _multiply(2*degree,_multiply(height,height,cap),cap)
        height = _power(base,order,cap)
        if height > cap:
            return False
        for factor in range(2,order+1):
            height = _multiply(height,factor,cap)
            if height > cap:
                return False
        degree = 8*degree**2
    return True


def _format(graph, first_rows):
    """Degree and integer coefficient 1-norm after adding one fresh slack s."""
    # Include s>=0 and 1-s>=0. A full graph traces the first occurrence of
    # each timestamp, even if another observation later shares its rays.
    physical = set()
    if first_rows:
        physical.add("incident_axial")
        for index in first_rows:
            for label in row_oracle.PHYSICAL_GUARDS:
                if label.startswith("k0_"):
                    physical.add(f"k{index}_"+label[3:])
    remaining = physical.copy()
    degree, height = 1,2
    for (relation,poly),label in zip(graph.atoms,graph.labels,strict=True):
        shifted = label in physical
        if shifted:
            if relation != "gt" or label not in remaining:
                raise ValueError("unexpected physical guard in the joint graph")
            remaining.remove(label)
        elif relation == "gt" and not row_oracle._clock_branch(label):
            raise ValueError("unclassified strict inequality in the joint graph")
        den = lcm(*(v.denominator for v in poly.values()))
        # Clear denominators AFTER subtracting s. Its coefficient -1 adds
        # den to the integer norm of each shifted physical guard.
        norm = den if shifted else 0
        for monomial, coefficient in poly.items():
            degree = max(degree,sum(exponent for _,exponent in monomial))
            norm += abs(coefficient.numerator)*(den//coefficient.denominator)
        height = max(height,norm)
    if remaining:
        raise ValueError("missing physical guards in the joint graph")
    return degree,height,len(graph.variables)


def authorized_clearance(times, pairs, eps, s):
    """Whether this physical clearance may be used in a global NO certificate.

    The closed-band/closed-prior parts and strict principal clock selectors
    retain the original graph definitions. If a strictly physical scanner
    exists, the calculation guarantees that at least one scanner survives
    every authorized positive floor. The inputs are finite exact rationals.
    """
    times = tuple(map(optics.exact,times))
    pairs = tuple(tuple(map(optics.exact,p)) for p in pairs)
    eps, floor = optics.exact(eps), optics.exact(s)
    if len(times)!=len(pairs) or any(len(p)!=2 for p in pairs) or eps<0:
        raise ValueError("expected a timed planar record and nonnegative epsilon")
    if floor == 0:
        return True
    if not 0 < floor <= 1:
        return False
    # For final norm H, any positive nonzero root is >= 1/(1+H).
    # Demand floor <= 1/(2+2H) to stay strictly below every such root.
    cap = floor.denominator//(2*floor.numerator)-1
    if not _height_fits(1,2,len(optics.NATIVE),cap):
        return False
    seen, first_rows = set(), []
    for index,t in enumerate(times):
        if t not in seen:
            seen.add(t)
            first_rows.append(index)
    graph = optics.build_graph(times,pairs,eps)
    degree,height,variables = _format(graph,first_rows)
    return _height_fits(degree,height,variables,cap)
