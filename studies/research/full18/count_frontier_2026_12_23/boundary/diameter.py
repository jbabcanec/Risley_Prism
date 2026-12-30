"""Exact geometric exclusion for any at-most-two-active December scanner.

Input is calibrated in mm. A None answer is inconclusive. The usual exclusion
is independent of motion laws. The separate exact_contact routine assumes
a single interval of constant signed speeds and a symbolic tolerance.
"""
from fractions import Fraction as Q
from math import lcm
if __package__:
    from . import width
else:
    import width

LIMIT=Q("189.212787322")

def point(p):
    a,b=p
    return Q(str(a)),Q(str(b))

def area(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def dist2(a,b):
    return (a[0]-b[0])**2+(a[1]-b[1])**2

def farthest(points):
    """Exact monotone chain hull followed by antipodal pairs."""
    p=sorted(set(map(point,points)))
    if not p:
        raise ValueError("empty input")
    if len(p)==1:
        return p[0],p[0]
    scale=lcm(*(x.denominator for z in p for x in z))
    z=[(int(a*scale),int(b*scale)) for a,b in p]
    def half(rows):
        a=[]
        for u in rows:
            while len(a)>1 and area(a[-2],a[-1],u)<=0:
                a.pop()
            a.append(u)
        return a[:-1]
    h=half(z)+half(reversed(z))
    n=len(h)
    best=(dist2(*h[:2]),tuple(sorted(h[:2])))
    j=1
    for i,a in enumerate(h):
        b=h[(i+1)%n]
        def height(k):
            return area(a,b,h[k%n])
        while height(j+1)>height(j):
            j+=1
        for u in (a,b):
            for k in (j,j+1):
                v=h[k%n]
                best=max(best,(dist2(u,v),tuple(sorted((u,v)))))
    return tuple((Q(x,scale),Q(y,scale)) for x,y in best[1])

def receipt(a,b,e):
    if e<0:
        raise ValueError("negative tolerance")
    if dist2(a,b)<=(LIMIT+2*e)**2:
        return None
    w=width.check()
    if w.h>=LIMIT*width.S:
        raise ArithmeticError("unexpected optical width bound")
    return dict(kind="diameter_two_active_v1",diameter_upper_mm=str(LIMIT),
                epsilon_mm=str(e),pair=[list(map(str,u)) for u in (a,b)],
                squared_separation_mm2=str(dist2(a,b)))

def exclude(points,eps):
    return receipt(*farthest(points),Q(str(eps)))

def verify(points,eps,certificate):
    """Only membership, a squared separation and the global bound are needed."""
    try:
        a,b=map(point,certificate["pair"])
        cloud=set(map(point,points))
        return (a in cloud and b in cloud and
                certificate==receipt(a,b,Q(str(eps))))
    except (KeyError,ValueError,TypeError,ZeroDivisionError):
        return False

def exact_contact(points):
    """Test the symbolic threshold e=(diam P - W)/2 for constant rates.

    W denotes the exact maximizing width in width.py. The result is never
    interpreted as an exclusion at an independently rounded-up tolerance.
    """
    cloud=tuple(map(point,points))
    a,b=farthest(cloud)
    d2=dist2(a,b)
    if d2<=LIMIT**2:
        return None
    w=width.check()
    e=(width.q(d2).sqrt()-w)/2
    hi=Q(e.h,width.S)
    c=tuple((x+y)/2 for x,y in zip(a,b))
    rr=[dist2(p,c) for p in cloud]
    diagonal=abs(b[0]-a[0])==abs(b[1]-a[1])
    if not diagonal:
        reason="nondiagonal"
    elif hi<80 and min(rr)>=(19+hi)**2 and min(rr)<=(80-hi)**2:
        reason="alignment_and_opposition"
    else:
        return None
    return dict(kind="constant_rate_diameter_contact_v1",reason=reason,
                symbolic_epsilon_mm="(sqrt(squared_separation_mm2)-W)/2",
                squared_separation_mm2=str(d2),pair=[list(map(str,u)) for u in (a,b)],
                min_squared_radius_mm2=str(min(rr)))
