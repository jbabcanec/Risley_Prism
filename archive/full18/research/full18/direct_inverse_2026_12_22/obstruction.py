"""A two-active obstruction for calibrated finite-window Snell traces.

All constants are outward rational bounds. See obstruction.md for proof.
Returning None means inconclusive. No candidate clocks or angular grid.
"""
from fractions import Fraction as Q
from math import isqrt,lcm
from hashlib import sha256

from research.full18.window_inverse_2026_12_22 import extent,hull,translation
from research.full18.realizability_2026_12_22.engine.problem import encode

Z,U,V=map(Q,(".895",".188",".207"))
A,B=239*U/Z,Q("224.1")*V/Z


def constants():
    """Rational checks for the coupled-vector optical bounds."""
    extent.radius(2)
    u,n,q,j,k,z,w,s,t=map(Q,(".325","1.55",".05",".238",".445",".998",".971",".893",".750"))
    a,b=Q("8.3"),Q("16.2")
    c,d=Q("8.6"),Q("18.5")
    dx=j*j/(2*w)
    y=(dx+2*u*j)/t
    h=Q(22,630)
    if not (2*(5+6*h/(1-h*h/2))**2<Q("7.37")**2
            and Q("7.37")+18*q/z<a and Q("7.37")+36*j/w<b
            and z-u*q>Q(".981") and w-u*j>s and Z-u*k>t
            and a+q*(3+u*a)/Q(".981")<c and b+j*(3+u*b)/s<d
            and u*c<3 and u*d<Q("6.1")
            and Q("18.1")*(1-1/n)+10<1/q and 239*(1/Z-1)-10<1/q
            and Q("12.1")*(1-1/n)<Q("4.4") and 3*(1-1/n)<Q("1.1")
            and 1-2*u*q/s>Q(".96") and 1-y+y*y/2-y**3/6>Q(".78")
            and 1-(dx+u*(2*q+Q(".04")*U))/t>Q(".91")):
        raise ArithmeticError("optical constant")


def _sqrt(t):
    """Upward sqrt rounded to millionths."""
    n=isqrt(t.numerator*10**12//t.denominator)
    return Q(n+(n*n*t.denominator<t.numerator*10**12),10**6)


def _center_bound(p,d,M):
    # C obeys |x-C|<=M for every x. Hull edges of x/(M²-|x|²)
    # bound the radius of the dual feasible region. Any subset is sound.
    s=(M*d)**2
    h=hull._vertices(p)
    if not h or max(x*x+y*y for x,y in h)>=s:
        return None
    def bound(t):
        den=s-(t*d)**2
        if any(x*x+y*y>=den for x,y in h):
            return None
        g=hull._vertices(sorted((x*d/(den-x*x-y*y),y*d/(den-x*x-y*y)) for x,y in h))
        if len(g)<3:
            return None
        L=0
        for (x,y),(a,b) in zip(g,g[1:]+g[:1]):
            det=x*b-y*a
            if det<=0:
                return None
            L=max(L,((x-a)**2+(y-b)**2)/(4*det**2))
        return _sqrt(L)
    cap=bound(Q(0))
    if cap is None:
        return None
    floor=0
    # Conditional on |C|>=t, use the sharper denominator M²-|x|²-t².
    # If bound(t)<=t the unconditional radius is at most t.
    for _ in range(10):
        t=(floor+cap)/2
        v=bound(t)
        if v is not None and v<=t:
            cap=t
        else:
            floor=t
    return cap


def _radii(H,L,e,r):
    a,b=H-B,H-A
    if min(a,b)<=0 or a+b>H:
        return None
    D=max(Q(20),Z*b/V-Q("6.1"))
    f=Z*Q(".96")*(D-Q("7.4"))/(D+3)
    g=Z*Q(".78")*(D-Q("7.2"))/(D+Q("6.1"))
    ga=g*Q(91,78)
    high=f*a+ga*b+min(f,ga)*(H-a-b)-1
    mu=2*((L+r+e+1)/(f*a+g*b))**2
    if mu>=2 or r+e+L>=high:
        return None
    diff=max(V-Q(".96")*Z*a/239,U-Q(".78")*Z*b/Q("224.1"))
    cap=Q(".05")+_sqrt(diff**2+2*U*V*mu)
    z=Q(".971") if cap**2+Q(".971")**2<1 else Z
    amax,bmax=A*Z/z,B*Z/z
    low=1+_sqrt(max(amax-g*b,bmax-f*a)**2+2*amax*bmax*mu)
    return max(low+L+e,r+2*e),high-L-e


def _peaks(p,d,e,r):
    """Squared peak distances in the closed outer disk components."""
    width=max(1,int(e*d))
    cutoff=(r*d)**2
    limit=(2*e*d)**2
    cells={}
    for x,y in p:
        if x*x+y*y>cutoff:
            cells.setdefault((x//width,y//width),[]).append((x,y))
    peaks=[]
    while cells:
        _,seed=cells.popitem()
        todo=[seed]
        far=0
        while todo:
            block=todo.pop()
            far=max(far,max(x*x+y*y for x,y in block))
            i,j=(v//width for v in block[0])
            for u in range(i-2,i+3):
                for v in range(j-2,j+3):
                    other=cells.get((u,v))
                    if other and any((x-a)**2+(y-b)**2<=limit
                                     for x,y in block for a,b in other):
                        todo.append(cells.pop((u,v)))
        peaks.append(Q(far,d*d))
    return sorted(peaks)


def exclude(points,eps):
    """Prove NO for up to two active December slots, or return None."""
    p=translation._cloud(points)
    e=translation.number(eps)
    if not p or e<0:
        raise ValueError("expected a nonempty pattern and nonnegative tolerance")
    axes=list(zip(*p))
    o=[(min(z)+max(z))/2 for z in axes]
    half=max((max(z)-min(z))/2 for z in axes)
    H=half-e-1
    if half<=extent.radius(1)+e or H<=max(A,B):
        return None
    d=lcm(e.denominator,*(z.denominator for z in o),*(z.denominator for pt in p for z in pt))
    q=[(int((x-o[0])*d),int((y-o[1])*d)) for x,y in p]
    L=_center_bound(q,d,A+B+1+e)
    if L is None:
        return None
    constants()
    # Fixed order over distinct core cuts. The proof checks the winning
    # cut on all original points. No points are dropped from the metric.
    for j in (5,2,1,8,12,16,20,25,30,35,40):
        r=j*half/100
        rr=_radii(H,L,e,r)
        if rr is None or rr[0]>=rr[1]:
            continue
        lo,hi=rr
        peaks=_peaks(q,d,e,r)
        trapped=[v for v in peaks if lo**2<v<hi**2]
        if len(trapped)>2:
            return dict(kind="two_active_excursions_v1",
                        input_sha256=sha256(encode([q,d,int(e*d),list(map(str,o))]).encode()).hexdigest(),
                        half_span=str(half),origin=list(map(str,o)),center_cap=str(L),
                        core=str(r),inner=str(lo),outer=str(hi),components=len(peaks),
                        trapped=len(trapped),peak_squared=list(map(str,trapped)))
    return None


def check(points,eps,proof):
    """Recompute all constants, geometric estimates and components."""
    try:
        truth=exclude(points,eps)
        return truth is not None and encode(proof)==encode(truth)
    except (ArithmeticError,TypeError,ValueError,IndexError,AttributeError):
        return False
