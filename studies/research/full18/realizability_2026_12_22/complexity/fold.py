"""Arithmetic checks for the moving-maximum proof, including its rank input.

No example scans are fitted. The existence of the chart neighborhood and
the turning point is the analytic argument in fold.md. mesh_parameters()
is a rounding rule once rational chart constants have been chosen.
"""
from fractions import Fraction as Q

if __package__:
    from .rank import TIMES, verify as rank_certificate
else:
    from rank import TIMES, verify as rank_certificate


def _require(condition):
    if not condition:
        raise ArithmeticError("fold separation check failed")


def mesh_parameters(a, kappa, B, multiplicity, L):
    """Return (h0,b0,c,C) giving a gap c/N² and grid step 1/(C*N²).

    Supply positive rational chart half-width and curvature lower bound,
    chart Lipschitz bound B>=1, maximum repeated anchor count, and time
    Lipschitz bound L. The chart and separation assumptions of fold.md
    must hold. N is taken large enough for distinct slots to stay disjoint.
    """
    a,kappa,B,L = (Q(x) for x in (a,kappa,B,L))
    if (a<=0 or kappa<=0 or B<1 or L<0 or
            type(multiplicity) is not int or multiplicity<1):
        raise ValueError("invalid chart or mesh constants")
    h0 = kappa*(2*a)**2/8
    b0 = h0/(8*(1+B))
    # Adjacent anchor lifts move by at most multiplicity+1 ticks.
    # Rounding either measured coordinate costs at most one tick.
    drift = L*(multiplicity+1)+1
    C = (2*drift)//b0+1
    c = b0/4
    _require(drift/C < b0/2 and c+drift/C < b0)
    return h0,b0,c,C


def verify():
    _require(TIMES == tuple(Q(i,20) for i in range(9)))
    lo,hi,pivot = rank_certificate()
    _require((lo>0 or hi<0) and pivot>0)

    # In units h=kappa*Delta²/8 the nearest center costs at most
    # 8*(1/2)². Each other center costs at least (8/2)*1².
    near = 8*Q(1,2)**2
    other = Q(8,2)
    cutoff = Q(3)
    # Uniformly in B>=1, (3*B+1)*b/h = (3*B+1)/(8*(1+B)) <= 3/8,
    # by coefficientwise comparison. The eroded positive case needs
    # only b/h <= 1/8.
    drift = Q(3,8)
    _require(8*drift>=3 and 8*drift>=1)
    _require(near+drift < cutoff < other-Q(1,8))
    return cutoff-near-drift,other-cutoff-Q(1,8)


if __name__=="__main__":
    reject,accept = verify()
    print("Rank certified. Normalized separation margins:",reject,accept)
