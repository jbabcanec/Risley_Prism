"""Rational lower bounds on whole-curve error for centered two-wedge scans.

The comparison uses the ordered polyline with no closure segment. Results
do not apply to a variable source, tilted launch or three active wedges.
All reported lower bounds are rounded down. See closed_curves.md.
"""
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path
import csv


def require(condition):
    if not condition:
        raise ArithmeticError("failed radial inequality")


def derivative_check():
    """Verify the scalar inequalities of the monotonicity argument."""
    p,u,h,i,z,b,k,s,e,d = map(Q,(".188",".325",".971",".909",".895",
                                ".207",".637",".750","7.5","17"))
    require(5*(1-u*u)**2 < 4)
    for q,C,out in ((0,Q("1.051"),p),(p,Q("1.157"),b)):
        # Concavity of the axial root minus the affine RHS in n.
        for n in (Q(1),Q("1.55")):
            rhs = (n+1+(1+u*u)*C*C*(n-1))/(2*C)+u*q
            require(rhs>0 and n*n-q*q>rhs*rhs)
        require(C*Q(".55")*u<out and C*Q(".55")<k)
    require(p*p+h*h<1 and h-u*p>i)
    require((p+b)**2+z*z<1 and z-u*(p+b)>s)
    require(36*p/i<e and 20-u*e>d)
    # Four absolute logarithmic / cross coefficient derivative bounds.
    a_over_a=max(p*b/(i*z),p*b/(z*s))
    a_over_b=max(p*e/(i*d),p*p/(s*z))
    b_over_a=max(b*u*h/(i*z),b*u/s*(1+k/z))
    b_over_b=max(u*e*h/(i*d),p*u/s+p*b/(z*s))
    loss=a_over_a+a_over_b+b_over_a+b_over_b
    require(loss<Q(".46"))
    return loss


def _r2(p):
    return sum(c*c for c in p)


def _coordinate(x):
    if hasattr(x,"item"):
        x=x.item()
    return Q(str(x)) if isinstance(x,float) else Q(x)


def _extrema(points):
    """Interleave vertices with the point of least radius on each edge."""
    if not points:
        raise ValueError("need an ordered polyline")
    prev = tuple(map(_coordinate,points[0]))
    if len(prev)!=2:
        raise ValueError("expected planar vertices")
    yield _r2(prev)
    for row in points[1:]:
        cur=tuple(map(_coordinate,row))
        diff=tuple(y-x for x,y in zip(prev,cur,strict=True))
        norm2=_r2(diff)
        q=-sum(x*y for x,y in zip(prev,diff))/norm2 if norm2 else Q(0)
        t=max(0,min(1,q))
        yield _r2(tuple(x+t*y for x,y in zip(prev,diff)))
        yield _r2(cur)
        prev=cur


def _floor_root(x):
    return isqrt(x.numerator//x.denominator)


def lower_bound(points):
    """Find a peak/trough obstruction with a rational lower bound.

    A returned position 2*i means vertex i (zero-based) and 2*i+1 the
    nearest point to the origin of segment i. The search uses squared
    rational radii. Radial gaps are rounded outward on a 10^-12 mm mesh.
    Equal radii and repeated vertices are permitted.
    """
    derivative_check()
    r2=list(_extrema(points))
    scale=10**12
    floor=[_floor_root(v*scale**2) for v in r2]
    best=0
    result={"kind":"none","lower_mm":"0"}
    for sign,tag in ((1,"peak"),(-1,"trough")):
        vals=[sign*v for v in r2]
        g=max(range(len(vals)),key=vals.__getitem__)
        for i in range(1,len(vals)-1):
            if max(vals[i-1],vals[i+1])>vals[i]:
                continue
            a=b=i
            while a and vals[a-1]<=vals[i]:
                a-=1
            while b+1<len(vals) and vals[b+1]<=vals[i]:
                b+=1
            l=min(range(a,i+1),key=vals.__getitem__)
            r=min(range(i,b+1),key=vals.__getitem__)
            width=min(sign*(floor[y]-floor[x])-1 for x,y in ((l,i),(r,i),(i,g)))
            if width>best:
                best=width
                result=dict(kind=tag,positions=[l,i,r,g],lower_mm=str(Q(best,2*scale)))
    return result


def archived():
    directory=Path(__file__).resolve().parents[1]/"guarantee_2026_11_30"/"real_scans"
    for label,n in (("limacon_1_2",144),("trifolium_1_m2",144),
                    ("rose_1_m10",720),("rose_1_10",719)):
        with (directory/("thorlabs_fig10_"+label+".csv")).open(encoding="utf-8-sig") as src:
            points=[(row["x_mm"],row["y_mm"]) for row in csv.DictReader(src)][16:n]
        require(len(points)==n-16)
        yield label,points


if __name__=="__main__":
    derivative_check()
    print("Coefficient loss < 0.46 verified")
    for label,points in archived():
        proof=lower_bound(points)
        floor=Q(proof["lower_mm"])*100000//1
        print(label,len(points),proof,"lower bound (micrometres)",
              f"{floor//100}.{floor%100:02d}")
