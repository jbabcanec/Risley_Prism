"""Exact scale-equivariant obstruction to one active wedge. See hull.md."""
from fractions import Fraction as Q
from hashlib import sha256
from math import lcm
from . import convexity,translation
from research.full18.realizability_2026_12_22.engine.problem import encode,number


def _area(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _vertices(p):
    def half(rows):
        stack=[]
        for z in rows:
            while len(stack)>1 and _area(stack[-2],stack[-1],z)<=0:
                stack.pop()
            stack.append(z)
        return stack[:-1]
    return half(p)+half(reversed(p))


def _data(points,eps):
    p=translation._cloud(points)
    eps=number(eps)
    if not p or eps<0:
        raise ValueError("expected a nonempty pattern and nonnegative tolerance")
    den=lcm(eps.denominator,*(x.denominator for xy in p for x in xy))
    z=[(int(x*den),int(y*den)) for x,y in p]
    h=_vertices(z)
    edges=[]
    for (a,b),(c,d) in zip(h,h[1:]+h[:1]):
        x,y=b-d,c-a
        edges.append((x,y,a*x+b*y,x*x+y*y))
    return z,den,int(2*eps*den),edges


def _depth(xy,edges,diam):
    # A rational candidate is inside the inset iff it satisfies every
    # oriented line constraint. The tie at positive e is impossible too.
    x,y=xy
    best=None
    for a,b,c,s in edges:
        w=a*x+b*y-c
        if w<=0 or w*w<diam*diam*s:
            return None
        if best is None or w*w*best[1]<best[0]*s:
            best=(w*w,s)
    return best


def _check(z,den,diam,edges,i):
    if type(i)!=int or i<0 or i>=len(z) or len(edges)<3:
        return None
    d=_depth(z[i],edges,diam)
    if not d:
        return None
    convexity.check()
    return dict(kind="single_wedge_strict_convexity_v1",
        input_sha256=sha256(encode([z,den,diam]).encode()).hexdigest(),
        point=i,hull_vertices=len(edges),strict_error_lower_squared=str(Q(d[0],4*d[1]*den**2)))


def exclude(points,eps):
    """Supply a checked point of depth >= 2 eps or None, with no winding cap."""
    z,den,diam,edges=_data(points,eps)
    if len(edges)<3:
        return None
    n=len(z)
    cx,cy=map(sum,zip(*z))
    first=min(range(n),key=lambda j:(z[j][0]*n-cx)**2+(z[j][1]*n-cy)**2)
    # Cyclically start at the last violated edge of the previous point
    # in the sorted list. Ordering affects cost only.
    cursor=0
    for j in range(n+1):
        i=first if j==0 else j-1
        if j and i==first:
            continue
        x,y=z[i]
        for _ in range(len(edges)):
            a,b,c,s=edges[cursor]
            w=a*x+b*y-c
            if w<=0 or w*w<diam*diam*s:
                break
            cursor=(cursor+1)%len(edges)
        else:
            return _check(z,den,diam,edges,i)
    return None


def verify(points,eps,receipt):
    """Recompute the hull, the optical inequalities and one depth witness."""
    try:
        expected=_check(*_data(points,eps),receipt["point"])
        return expected is not None and encode(expected)==encode(receipt)
    except (TypeError,ValueError,IndexError,ArithmeticError,KeyError,AttributeError):
        return False
