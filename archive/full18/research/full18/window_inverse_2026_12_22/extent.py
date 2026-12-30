"""Per-count necessary containment and a constructive stationary member."""
from fractions import Fraction as Q
from functools import lru_cache
from . import translation


@lru_cache(maxsize=3)
def radius(k):
    """Universal translated image radius, based solely on axial flight lengths."""
    if type(k)!=int or k not in (1,2,3):
        raise ValueError("one to three active wedges required")
    U,N=Q(".325"),Q("1.55")
    m=tuple(map(Q,(".05",".238",".445",".6935")))
    z=tuple(map(Q,(".998",".971",".895",".720")))
    K=tuple(map(Q,("1.051","1.157","1.390")))
    t=Q(22,630)
    if not (5*(1-U*U)**2<4 and 2*(t/(1-t*t/2))**2<m[0]**2):
        raise ArithmeticError("angle comparison")
    for i,c in enumerate(K):
        for n in (1,N):
            f=(n+1+(1+U*U)*c*c*(n-1))/(2*c)+U*m[i]
            if not n*n-m[i]**2>f*f:
                raise ArithmeticError("kick comparison")
        if not (m[i]+U*c*(N-1)<m[i+1] and z[i]>c*(N-1)
                and m[i+1]**2+z[i+1]**2<1):
            raise ArithmeticError("momentum bound")
    # Use the same baseline transverse drift q0 per mm in glass and air.
    # Varying actual glass/air lengths sum to the nominal distance.
    def flight(j):
        i=min(k,j)
        def speed(r,index):
            return (m[r]-m[0])/z[r]+m[0]*max(1/z[r]-1,1-1/index)
        return max(speed(i,Q(1)),speed(min(k,j-1),N))
    return 18*flight(1)+18*flight(2)+203*flight(3)


def exclude(points,eps,k):
    r=radius(k)
    points=translation._cloud(points)
    eps=translation.number(eps)
    if eps<0:
        raise ValueError("negative tolerance")
    # A quick sufficient containment condition can skip the disk test.
    if all(max(u)-min(u)<=r+eps for u in zip(*points)):
        return None
    d=translation.decide([(0,0)],points,eps+r,max_pairs=4096)
    if d["status"]=="NO":
        return dict(kind="extent_v1",radius_mm=str(r),disk=d)
    return None


def check(points,eps,k,d):
    r=radius(k)
    eps=translation.number(eps)
    return (eps>=0 and d.get("kind")=="extent_v1" and d["radius_mm"]==str(r)
            and d["disk"]["status"]=="NO"
            and translation.verify([(0,0)],points,eps+r,d["disk"]))


# Last slot. For n=3/2, u=128/1029, the outgoing
# (q_x,z)=(64/1025,1023/1025) is physical. Screen distance 20 mm.
FIXED=[0,0,0,0,0,"128/1029",0,0,0,1,1,"3/2",20,1,0,0,0,0]
SPOT=(Q(1280,1023),Q(0))


def stationary(points,eps):
    d=translation.decide([SPOT],points,eps,max_pairs=4096)
    if d["status"]=="YES":
        return dict(kind="stationary_v1",count=1,settings=FIXED.copy(),
                    duration_s="1",translation=d["t"],disk=d)


def check_stationary(points,eps,w):
    return (w["disk"]["status"]=="YES" and w["count"]==1
            and w["settings"]==FIXED and w["duration_s"]=="1"
            and w["translation"]==w["disk"]["t"]
            and translation.verify([SPOT],points,eps,w["disk"]))
