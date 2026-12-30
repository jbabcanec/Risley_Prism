"""Compress arbitrary signed phase advances in dimensions one to three.

Only rational input and integer arithmetic are used. See theory.md for
the uniform Hausdorff guarantee in turns on the flat Euclidean torus.
"""
from fractions import Fraction as Q
from math import isqrt
from json import dumps


def dot(x,y):
    return sum((s*t for s,t in zip(x,y)),Q(0))


def add(x,y,c=1):
    return tuple(s+c*t for s,t in zip(x,y))


def mul(x,c):
    return tuple(s*c for s in x)


def identity(n):
    return [tuple(Q(i==j) for i in range(n)) for j in range(n)]


def gram(b,metric=dot):
    ortho, norms, mu = [], [], []
    for v in b:
        co = [metric(v,u)/z for u,z in zip(ortho,norms)]
        for a,u in zip(co,ortho):
            v = add(v,u,-a)
        z = metric(v,v)
        if z<=0:
            raise ArithmeticError("dependent basis")
        ortho.append(v)
        norms.append(z)
        mu.append(co)
    return ortho,norms,mu


def dual(b):
    """Euclidean dual basis as vectors in the span of b."""
    ortho,norms,mu = gram(b)
    result=[]
    for i in reversed(range(len(b))):
        x = mul(ortho[i],1/norms[i])
        for j,y in enumerate(result,i+1):
            x = add(x,y,-mu[j][i])
        result.insert(0,x)
    return result


def reduce_basis(b,metric=dot):
    """Ordinary exact LLL with Lovasz parameter 3/4 in dimension <=3."""
    b=list(b)
    i=1
    while i<len(b):
        _,z,mu=gram(b,metric)
        for j in reversed(range(i)):
            n=round(mu[i][j])
            if n:
                b[i]=add(b[i],b[j],-n)
                _,z,mu=gram(b,metric)
        if z[i] >= (Q(3,4)-mu[i][i-1]**2)*z[i-1]:
            i+=1
        else:
            b[i-1],b[i]=b[i],b[i-1]
            i=max(1,i-1)
    return b


def _floor_root(x):
    return isqrt(x.numerator//x.denominator)


def _ceil_root(x):
    return isqrt((x.numerator-1)//x.denominator)+1 if x else 0


def _filler(b,h2,K):
    """A bounded replacement sweeping every unresolved lattice direction."""
    b=reduce_basis(b)
    fast=(Q(0),)*len(b[0])
    coeff=_ceil_root(16*h2)
    for z in b:
        fast=add(fast,z,coeff)
        coeff*=1+_floor_root(K*K*dot(z,z))
    return fast


def _text(x):
    return list(map(str,x))


def bound(d,delta):
    delta=Q(delta)
    if d not in (1,2,3) or not 0<delta<=1:
        raise ValueError("expected 1 to 3 motors and 0 < delta <= 1")
    return 6*(12/delta)**(d-1)


def compress(turns,delta):
    """Return a deterministic rational phase-arc replacement and derivation.

    Compare unordered sets, starting at the same initial phase. Coordinate
    rates and the terminal point are allowed to change. No target is used.
    """
    u=tuple(map(Q,turns))
    d=len(u)
    delta=Q(delta)
    cap=bound(d,delta)
    K=4/delta
    b=identity(d)
    w=(Q(0),)*d
    cuts=[]
    while b:
        a=add(u,w,-1)
        h2=max(Q(1),4*dot(w,w)/delta**2)
        def metric(x,y):
            return dot(x,y)/(K*K)+dot(x,a)*dot(y,a)/(16*h2)
        basis=reduce_basis(dual(b),metric)
        l=basis[0]
        if metric(l,l)>1:
            # In the covering ellipsoid the dual squared lengths scale by 4.
            _,norms,_=gram(basis,metric)
            if sum(1/z for z in norms)>16:
                raise ArithmeticError("insufficient lattice coverage")
            break
        w=add(w,l,dot(l,a)/dot(l,l))
        cuts.append(_text(l))
        b=dual(basis)[1:]
        if any(x.denominator!=1 for row in b for x in row):
            raise ArithmeticError("lost primitive lattice")
    v=add(w,_filler(b,h2,K)) if b else w
    if dot(v,v)>cap**2 or (not b and v!=u):
        raise ArithmeticError("compression invariant failed")
    # Never inflate a smaller input merely to meet an upper bound.
    if dot(u,u)<=dot(v,v):
        v=u
    return dict(kind="phase_arc_v1",turns=_text(u),delta=str(delta),
                cap=str(cap),replacement=_text(v),slow_projection=_text(w),
                cuts=cuts,fast_dimension=len(b),changed=v!=u)


def verify(turns,delta,proof):
    """Rebuild every rational step, including all integer basis operations."""
    try:
        return dumps(compress(turns,delta),sort_keys=True)==dumps(proof,sort_keys=True)
    except (ValueError,TypeError,ArithmeticError):
        return False
