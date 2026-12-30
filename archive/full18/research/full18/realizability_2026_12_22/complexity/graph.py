"""Graph reduction for the December timed problem. All constants are rational.

Run with python -B -m research.full18.realizability_2026_12_22.complexity.graph
from the repository root. The checker verifies the optical, arithmetic and
counting inequalities. Graph colouring hardness is a separate theorem.
"""
from fractions import Fraction as Q
from math import comb

if __package__ and "." in __package__:
    from ..engine import Problem
    from ..engine.exclude import DERIVATIVE
    from ..engine.proof import witness
else:  # direct execution or unittest discovery from the enclosing note
    if not __package__:
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from engine import Problem
    from engine.exclude import DERIVATIVE
    from engine.proof import witness


K = 64
B = 256
M = 1 << 18
V = Q(7, 2)
SLOPE = Q(1, 20000)
N = Q(3, 2)
GAPS = (5, 5, 100)
CENTER, EDGE = Q(".01745"), Q("-.00375")
EPS, GAP = Q(".01"), Q(".0005")
YES, NO = EPS-GAP, EPS+GAP


def _edges(n, edges):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive vertex count")
    result = set()
    for i,j in edges:
        if (type(i) is not int or type(j) is not int or i == j or
                not 0 <= i < n or not 0 <= j < n):
            raise ValueError("expected distinct vertex indices from 0 through n-1")
        result.add((min(i,j),max(i,j)))
    return result


def build_problem(n, edges, epsilon=EPS):
    """A chronological record with two anchor rows and two rows per edge."""
    edges = _edges(n,edges)
    center = B**n
    rows = [(0,CENTER),(center,CENTER)]
    for i,j in edges:
        t = B**j - B**i
        rows.extend([(center-t,EDGE),(center+t,EDGE)])
    rows.sort()
    return Problem([(x,0) for _,x in rows],epsilon,times=[t for t,_ in rows])


def scanner(colors):
    """Encode one base-four digit per motor in each successive speed byte."""
    colors = tuple(colors)
    if not colors or any(type(k) is not int or not 0 <= k < K for k in colors):
        raise ValueError("expected integer colors from 0 through 63")
    speeds = []
    for digit in (1,4,16):
        value = 0
        for k in colors:
            value = B*value + 64*((k//digit) % 4)
        speeds.append(Q(value,B**len(colors)))
    return tuple(speeds) + (SLOPE,)*3 + (Q(0),)*3 + (N,)*3 + (100,5,0,0,0,0)


def coloring_witness(n, edges, colors):
    """Construct and strictly replay the smaller-tolerance YES certificate."""
    colors = tuple(colors)
    edges = _edges(n,edges)
    if len(colors) != n or any(colors[i]==colors[j] for i,j in edges):
        raise ValueError("supply one proper color per vertex")
    p = build_problem(n,edges,YES)
    proof = witness(p,scanner(colors),p.times,96)
    if proof is None:
        raise ArithmeticError("strict scanner replay failed")
    return p,proof


def induced_coloring(n, speeds):
    """Return the phase-cell color of each vertex for three rational speeds."""
    speeds = tuple(map(Q,speeds))
    if len(speeds)!=3 or type(n) is not int or n<1:
        raise ValueError("expected a positive vertex count and three speeds")
    return tuple(tuple((v*B**i % 1)*M // 1 for v in speeds) for i in range(n))


def _require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def optical_error_bound():
    """Bound all phases, without sampling any optics or assuming small error.

    Compare the actual screen point with the sum of the first-order
    transverse momenta with axial coefficients 2 and G. Induct on stages.
    All bounds here are Euclidean, including transverse momentum q.
    """
    q, p = Q("1e-4"), Q(".02")
    h_err = Q("1e-8")
    _require((N-h_err)**2 < N*N-q*q, "glass axial momentum")
    inc_err = h_err + SLOPE*q
    inc_lo = N-inc_err
    # D = inc^2 - (1+r^2)(n^2-1). Bound |sqrt(D)-1| by |D-1|.
    contrast = N*N-1
    disc_err = inc_err*(2*N+inc_err) + SLOPE**2*contrast
    _require(inc_lo>0 and disc_err<Q("5e-8"), "forward transmission")
    # k = contrast/(inc + sqrt(D)), contrast = (n-1)(n+1).
    kick_err = (N-1)*(inc_err+disc_err)/(inc_lo+1-disc_err)
    z_err = h_err + kick_err
    _require(kick_err<Q("2e-8") and z_err<Q("3e-8"), "kick and axial error")
    _require(3*SLOPE*(N-1+kick_err)<q, "momentum induction")
    momentum_err = 3*SLOPE*kick_err
    # gamma = (3+u.P)/inc, beta = (G-u.exit)/z.
    glass_err = (SLOPE*p+2*inc_err)/inc_lo
    exit_bound = p + (2+glass_err)*q
    air_err = (SLOPE*exit_bound + max(GAPS)*z_err)/(1-z_err)
    _require(glass_err<Q("8e-7") and air_err<Q("5e-6"), "positive travel")
    nominal = 6+sum(GAPS)
    _require(q*(nominal+3*(glass_err+air_err))<p, "position induction")
    error = 3*q*(glass_err+air_err) + nominal*momentum_err
    _require(error<Q("3e-9"), "uniform screen remainder")
    return error


def verify_constants():
    """Check the constants in both implications of the graph reduction."""
    error = optical_error_bound()
    weights = [sum(GAPS[j:])+2*(2-j) for j in range(3)]
    _require(weights==[114,107,100], "first-order lever arms")
    radius = (N-1)*SLOPE*sum(weights)
    _require(radius==Q(".008025"), "aligned response")
    # At vertex i, a speed times B^i has leading fraction q_i/4,
    # followed by a nonnegative tail of less than 1/B.
    _require(K==4**3 and 4*64==B and Q(3*64,B-1)<1<V, "radix and speeds")
    _require(2*Q(22,7)/B<Q(".025"), "cosine upper bound at edges")
    drop = (N-1)*SLOPE*min(weights)*(1-Q(".025"))
    _require(radius+error<YES, "all y bounds")
    _require(CENTER-YES<radius-error and radius+error<CENTER+YES, "anchor band")
    _require(EDGE-YES < -radius-error and radius-drop+error<EDGE+YES, "edge band")
    # A color collision yields symmetric phase offsets Δ with |Δ_j|<1/M.
    # Use a trajectory with rates Δ_j*V*M at times ±1/(V*M).
    required = CENTER-EDGE-2*NO
    curvature = Q(DERIVATIVE[2],2)/(V*M)**2
    _require(required==Q(".0002") and curvature<required, "symmetric exclusion")
    _require(M**3==2**54 and M**3<comb(K,K//2)-1, "color gap")
    return dict(screen_error=error,aligned_radius=radius,ideal_drop=drop,
                required_drop=required,maximum_collision_drop=curvature)


if __name__=="__main__":
    for name, value in verify_constants().items():
        print(name, value)
