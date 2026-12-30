"""Exact constants in turn_bound.md. No exhaustive grid is materialized."""
from fractions import Fraction as Q
from math import ceil
from research.full18.realizability_2026_12_22.engine.proof import rational


def reserve():
    u=Q(13,40)
    data=[("7.4",".05",".998",".5","0","0",5),
          ("11.9",".238",".971",".5","30","1.25",32),
          ("21",".445",".895","20","420","10",50)]
    slacks=[]
    for row in data:
        a,q,z,g,e,x,L=map(Q,row)
        r=1+3/g
        loss=max(u*(e+a)/3,u*e/g+u*r*x/z**3+u*(a/g+r*q/z))
        slacks.append(L-loss)
    if min(slacks)<=Q(1,20):
        raise ArithmeticError("insufficient travel slack")
    return tuple(slacks)


def constants(m,eta):
    eta=rational(eta)
    if eta<=0 or type(m) is not int or m<1:
        raise ValueError("need positive allowance and at least one piece")
    rho=min(Q(1,100),eta/80000)
    delta=rho/(14*m)
    M=ceil(2/delta)
    H=M**3
    L,A,K=1024*H,128*H,ceil(256*H/delta)
    B=2*max(L*K,L*A+1)**2
    W=1+24*m*B**4
    low=max(Q(44,7*L),Q(2,3*A))
    tail=2/(delta*K)
    if not (low+tail<Q(1,32*H) and Q(88,7)*m*delta<rho and
            20000*rho+eta/4<=eta/2 and Q(1,20)<min(reserve())):
        raise ArithmeticError("bound constants inconsistent")
    return dict(pieces=m,rho=str(rho),delta=str(delta),frequency_box=K,
                label_denominator=L,tail_threshold=A,turn_cap=W)


def bound(points,eta):
    eta=rational(eta)
    pts=[tuple(map(rational,p)) for p in points]
    if not pts or any(len(p)!=2 for p in pts) or eta<=0:
        raise ValueError("need an ordered path and positive allowance in mm")
    m=sum(max(1,ceil(4*(abs(a-c)+abs(b-d))/eta))
          for (a,b),(c,d) in zip(pts,pts[1:]))
    return constants(max(1,m),eta)
