"""An interval proof for the independent-phase map with two active wedges.

The position update is differentiated analytically. Each angle derivative
is divided by its positive transverse kick magnitude and the final screen
distance. Passive plates remain glass. Angles of the two active faces are
zero and a quarter turn respectively in the analytic extension.
"""
from fractions import Fraction as Q
from itertools import combinations
from research.full18.realizability_2026_12_22.engine.bounds import arithmetic
from research.full18.window_inverse_2026_12_22.extent import radius


def add(v,w):
    return (v[0]+w[0],v[1]+w[1])


def scale(s,v):
    return (s*v[0],s*v[1])


def dot(v,w):
    return v[0]*w[0]+v[1]*w[1]


def slope_deriv(q,h,w):
    return scale(h.inv(),add(w,scale(dot(q,w)/h.sq(),q)))


def columns(active,lo=Q(20),hi=Q(200)):
    radius(2)  # Check the rational angular and kick bounds first.
    ctx=arithmetic(96)
    iv=ctx.iv
    zero=iv(0)
    one=ctx.one
    bound=Q(7,200)
    if ctx.beam["december"].h>=iv(bound).l or ctx.rad.h>=iv(Q(".325")).l:
        raise ArithmeticError("prior enclosure failed")
    t=iv(-bound,bound)
    q=(t,t)
    p=(iv(-5,5)+6*t,)*2
    u=iv(0,Q(".325"))
    n=iv(1,Q("1.55"))
    dn=iv(0,Q(".55"))
    d=iv(lo,hi)
    V=((one,zero),(zero,one))
    dp=[]
    dq=[]
    for i in range(3):
        h=(n.sq()-q[0].sq()-q[1].sq()).root()
        W=scale(h.inv(),q)
        G=iv(Q(".5"),15) if i<2 else d
        gd=G/d if i<2 else one
        if i not in active:
            z=(one-q[0].sq()-q[1].sq()).root()
            for j,g in enumerate(dq):
                dp[j]=add(dp[j],add(scale(3*d.inv(),slope_deriv(q,h,g)),
                                      scale(gd,slope_deriv(q,z,g))))
            p=add(p,add(scale(3,W),scale(G/z,q)))
            continue
        j=len(dp)
        e=V[j]
        perp=(-e[1],e[0])
        # Uniform kick bound, from the December angular calculation.
        k=iv(0,(Q("1.051"),Q("1.157"))[j])*dn
        b=u*k
        Qout=add(q,scale(b,e))
        z=(one-Qout[0].sq()-Qout[1].sq()).root()
        S=z-u*dot(e,Qout)
        den=one-u*dot(e,W)
        if min(S.l,den.l,z.l,h.l)<=0:
            raise ArithmeticError("unresolved denominator")
        L=(3+u*dot(e,p))/den
        E=add(p,scale(L,W))
        arm=gd+(3-L)/d
        B=add(W,scale(u,e))
        for l,g in enumerate(dq):
            g1=add(g,scale(b*dot(B,g)/S,e))
            w=add(dp[l],scale(L/d,slope_deriv(q,h,g)))
            w=add(w,scale(-b*dot(e,w)/(z*den),B))
            dp[l]=add(w,scale(arm,slope_deriv(Qout,z,g1)))
            dq[l]=g1
        g=add(perp,scale(u*dot(perp,q)/S,e))
        dq.append(g)
        dp.append(add(scale(-dot(perp,E)/(z*den*d),B),
                      scale(arm,slope_deriv(Qout,z,g))))
        p=add(E,scale((G+3-L)/z,Qout))
        q=Qout
    return dp


def determinant(active):
    a,b=columns(active)
    value=a[0]*b[1]-a[1]*b[0]
    return Q(value.l,1<<value.b),Q(value.h,1<<value.b)


def check():
    for active in combinations(range(3),2):
        if determinant(active)[0]<=0:
            raise ArithmeticError("determinant not certified")
    return True


if __name__=="__main__":
    for pair in combinations(range(3),2):
        print(pair,*map(float,determinant(pair)))
    check()
