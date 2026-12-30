"""One full-prior interval minor for the three independent phase angles.

At (pi, 0, pi/2), the last two Jacobian columns are independent for every
three-active December scanner, including tilted and displaced sources.
This concerns the analytic continuation, not a travel test for those angles.
"""
from fractions import Fraction as Q
from research.full18.realizability_2026_12_22.engine.bounds import arithmetic
from research.full18.window_inverse_2026_12_22.extent import radius
from .rank_two import add,dot,scale,slope_deriv


def columns(bits=96):
    """Return interval derivatives with respect to face angles in radians.

    Divide the column for angle j by its own transverse kick magnitude
    times screen distance. Cancellation happens before any interval step.
    """
    radius(3)  # Replay the rational uniform kick and angular estimates.
    ctx=arithmetic(bits)
    iv=ctx.iv
    one,zero=ctx.one,iv(0)
    tmax=Q(7,200)
    if ctx.beam["december"].h>=iv(tmax).l or ctx.rad.h>=iv(Q(".325")).l:
        raise ArithmeticError("prior enclosure failed")
    t=iv(-tmax,tmax)
    q=(t,t)
    p=(iv(-5,5)+6*t,)*2
    n=iv(1,Q("1.55"))
    r=iv(0,Q(".325"))
    d=iv(20,200)
    gap=iv(Q(".5"),15)
    directions=((-one,zero),(one,zero),(zero,one))
    cap=tuple(map(Q,("1.051","1.157","1.390")))
    previous=[]
    for i,e in enumerate(directions):
        G=gap if i<2 else d
        gd=G/d if i<2 else one
        h=(n.sq()-q[0].sq()-q[1].sq()).root()
        W=scale(h.inv(),q)
        b=r*iv(0,cap[i]*Q(".55"))
        out=add(q,scale(b,e))
        z=(one-out[0].sq()-out[1].sq()).root()
        S=z-r*dot(e,out)
        D=one-r*dot(e,W)
        if min(S.l,D.l,z.l,h.l)<=0:
            raise ArithmeticError("unresolved denominator")
        L=(3+r*dot(e,p))/D
        E=add(p,scale(L,W))
        B=add(W,scale(r,e))
        arm=gd+(3-L)/d
        updated=[]
        for P,Qin in previous:
            V=add(P,scale(L/d,slope_deriv(q,h,Qin)))
            V=add(V,scale(-b*dot(e,V)/(z*D),B))
            T=add(Qin,scale(b*dot(B,Qin)/S,e))
            updated.append((add(V,scale(arm,slope_deriv(out,z,T))),T))
        if i>0:
            t=(-e[1],e[0])
            T=add(t,scale(r*dot(t,q)/S,e))
            V=scale(-dot(t,E)/(z*D*d),B)
            updated.append((add(V,scale(arm,slope_deriv(out,z,T))),T))
        previous=updated
        p=add(E,scale((G+3-L)/z,out))
        q=out
    return tuple(P for P,T in previous)


def determinant(bits=96):
    a,b=columns(bits)
    v=a[0]*b[1]-a[1]*b[0]
    return Q(v.l,1<<v.b),Q(v.h,1<<v.b)


def check():
    if determinant()[0]<=Q(219,1000):
        raise ArithmeticError("three-face independent-phase rank unresolved")
    return True


if __name__=="__main__":
    check()
    print("determinant bounds",*map(float,determinant()))
