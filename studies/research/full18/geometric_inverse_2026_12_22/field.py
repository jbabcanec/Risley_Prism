"""Continuous two-way error against calibrated planar samples.

The optical trajectory uses an 18-coordinate December chart, with signed
total turns over the window in the first three slots. The common shift is
added to the projected spot. Every point of the path and each data point
are covered. See field.md for scope and proof.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import ceil, isqrt, inf, nextafter
from pathlib import Path
import json
from research.full18.realizability_2026_12_22.engine.bounds import (
    Impossible, Rays, Wide, arithmetic, in_prior,
)
from research.full18.realizability_2026_12_22.engine.problem import number,encode
from research.full18.realizability_2026_12_22.engine.proof import FIELDS
from research.full18.geometric_2026_12_22.pathproof import _global

ROOT=Path(__file__).resolve().parents[1]


def targets():
    """Yield T1_image, T1_cloud, ... with distinct calibrated mm positions.

    All markers included. No use of their order. Pitch for the cloud is
    the corresponding raster scale and is provided for reference only.
    """
    from research.full18.realistic_shape_2026_12_22 import profile
    for tag,p,m in profile.inputs():
        if m:
            pitch=Q(m["mm_per_pixel"])
        yield tag.replace("panel","T"),p,pitch


def shared(panel):
    """Previously published ordered-fit pair, reduced to one full period.

    For baseline evaluation only. Never enter these settings into discovery.
    """
    from research.full18.realistic_shape_2026_12_22.profile import SOURCES
    key=SOURCES[int(panel[1])-1]
    data=json.loads((ROOT/"geometric_2026_12_22"/"shared.json").read_text(encoding="utf-8"))[key]
    x=[Q(data["hardware"][k]) for k in FIELDS]
    period=1/abs(x[0])
    times=data["progress_ms"]
    assert Q(times[-1]-times[0],1000)>=period
    x[:3]=[v*period for v in x[:3]]
    assert all(v.denominator==1 for v in x[:3])
    return x


def _ceil_sqrt(n,d=1):
    return 1+isqrt((n-1)//d) if n else 0


def _polyline(x,tol,bits=88,max_edges=200000):
    """Dyadic path, guaranteed displacement from true rays, duration and scale."""
    T=Q(max(1,ceil(max(map(abs,x[:3]))*Q(2,7))))
    rates=tuple(v/T for v in x[:3])
    setting=rates+x[3:]
    ctx=arithmetic(bits)
    if not in_prior(setting,"december",ctx):
        raise ValueError("physical chart outside prior or too close to certify")
    ray=Rays([(v,v) for v in setting],"december",ctx)
    try:
        acc,uniform=_global(ray,rates)
    except (Impossible,Wide):
        acc,uniform=None,False
    # Budget slightly less than half the requested diameter for displacement.
    cap=int(tol*ctx.S)//2-8
    if cap<16:
        raise ValueError("requested tolerance too small for precision")
    n=max(1,_ceil_sqrt(acc*int(T)**2,8*(cap-4))) if acc is not None else 64
    if n>max_edges:
        raise ValueError("increase max_edges or use a larger tolerance")

    def endpoint(t):
        box=ray.trace(ray.orientations(t,t),strict=True)
        p=tuple((u.l+u.h)//2 for u in box)
        d=_ceil_sqrt(sum(max(u.h-v,v-u.l)**2 for v,u in zip(p,box)))
        return p,d

    base=endpoint(Q(0))
    path=[base[0]]
    worst=0

    def add(a,b,first,last,depth):
        nonlocal worst
        if len(path)>max_edges or depth>36:
            raise ValueError("insufficient path subdivision budget")
        valid=uniform
        if not uniform:
            try:
                box=ray.trace(ray.orientations(a,b),strict=True)
                valid=True
            except Wide:
                pass
        if valid:
            if acc is not None:
                h=b-a
                d=8*h.denominator**2
                w=max(first[1],last[1])+(acc*h.numerator**2+d-1)//d
            else:
                w=max(_ceil_sqrt(sum(max(u.h-v,v-u.l)**2 for v,u in zip(z,box)))
                      for z in (first[0],last[0]))
            if w<=cap:
                worst=max(worst,w)
                path.append(last[0])
                return
        c=(a+b)/2
        mid=endpoint(c)
        add(a,c,first,mid,depth+1)
        add(c,b,mid,last,depth+1)

    t=Q(0)
    for i in range(1,n+1):
        q=T*i/n
        end=endpoint(q)
        add(t,q,base,end,0)
        t,base=q,end
    return path,worst,T,ctx.S


def _tree(rects):
    """Integer rectangle hierarchy. Each record ends with its exact geometry."""
    xl=min(r[0] for r in rects)
    yl=min(r[1] for r in rects)
    xh=max(r[2] for r in rects)
    yh=max(r[3] for r in rects)
    if len(rects)<=10:
        return xl,yl,xh,yh,[r[4] for r in rects],None
    axis=int(yh-yl>xh-xl)
    rects.sort(key=lambda r:r[axis]+r[axis+2])
    m=len(rects)//2
    return xl,yl,xh,yh,_tree(rects[:m]),_tree(rects[m:])


def _box2(x,y,r):
    a=r[0]-x if x<r[0] else x-r[2] if x>r[2] else 0
    b=r[1]-y if y<r[1] else y-r[3] if y>r[3] else 0
    return a*a+b*b


def _ordered(x,y,r):
    a,b=r[4],r[5]
    d1,d2=_box2(x,y,a),_box2(x,y,b)
    if d2<d1:
        return ((b,d2),(a,d1))
    return ((a,d1),(b,d2))


def _point2(x,y,tree):
    n=None
    def visit(r):
        nonlocal n
        if r[5] is None:
            for a,b in r[4]:
                z=(x-a)**2+(y-b)**2
                if n is None or z<n:
                    n=z
        else:
            for child,low in _ordered(x,y,r):
                if n is None or low<n:
                    visit(child)
    visit(tree)
    return n


def _segment2(x,y,tree):
    """Exact rational minimum squared distance, in squared dyadic units."""
    num,den=None,1
    def visit(r):
        nonlocal num,den
        if r[5] is None:
            for px,py,dx,dy,a in r[4]:
                u=x-px
                v=y-py
                b=dx*u+dy*v
                if b<=0:
                    n,d=u*u+v*v,1
                elif b>=a:
                    n,d=(u-dx)**2+(v-dy)**2,1
                else:
                    n,d=(dx*v-dy*u)**2,a
                if num is None or n*den<num*d:
                    num,den=n,d
        else:
            for child,low in _ordered(x,y,r):
                if num is None or low*den<num:
                    visit(child)
    visit(tree)
    return num,den


def _chord_max(p,q,tree):
    """Round the largest distance to nearest center on one chord upward."""
    x,y=p
    u,v=q[0]-x,q[1]-y
    a=u*u+v*v
    # The rounded midpoint of the dyadic chord is an integer reference
    # location. One nearest center witnesses an upper bound over the chord.
    mx,my=x+u//2,y+v//2
    h=_ceil_sqrt(max((mx-t)**2+(my-w)**2 for t,w in (p,q)))
    m2=_point2(mx,my,tree)
    cutoff=(_ceil_sqrt(m2)+2*h)**2
    entries=[]
    stack=[tree]
    while stack:
        r=stack.pop()
        if _box2(mx,my,r)>cutoff:
            continue
        if r[5] is None:
            for t,w in r[4]:
                if (mx-t)**2+(my-w)**2<=cutoff:
                    entries.append(((t-x)*u+(w-y)*v,(t-x)**2+(w-y)**2))
        else:
            stack.extend(r[4:])
    hull=[]
    peak=max(min(c for b,c in entries),min(c-2*b+a for b,c in entries))
    for b,c in sorted(entries):
        if hull and b==hull[-1][0]:
            continue
        while hull:
            s,t,k,j=hull[-1]
            n,d=c-t,2*(b-s)
            if not j or n*j>k*d:
                break
            hull.pop()
        if not hull:
            n=d=0
        hull.append((b,c,n,d))
    for b,c,n,d in hull:
        if 0<n<d:
            h=d*d
            z=c*h-2*b*n*d+a*n*n
            peak=max(peak,(z+h-1)//h)
    return _ceil_sqrt(peak)


def _distances(path,xy):
    points=_tree([(a,b,a,b,(a,b)) for a,b in xy])
    forward=max(_chord_max(p,q,points) for p,q in zip(path,path[1:]))
    rectangles=[]
    for (x,y),(X,Y) in zip(path,path[1:]):
        u,v=X-x,Y-y
        rectangles.append((min(x,X),min(y,Y),max(x,X),max(y,Y),(x,y,u,v,u*u+v*v)))
    edges=_tree(rectangles)
    rev=[_ceil_sqrt(*_segment2(x,y,edges)) for x,y in xy]
    return forward,max(rev),_ceil_sqrt(sum(z*z for z in rev),len(rev))


def _interval(z,pad,S):
    lo=max(0,z-pad)
    hi=z+pad
    return [nextafter(lo/S,-inf) if lo else 0.,nextafter(hi/S,inf)]


def measure(points,x,shift=(0,0),tol=.001,*,bits=88,max_edges=200000):
    """Recompute a certified interval for each directed distance and point RMS.

    The requested tolerance controls interval width in mm, not fit acceptance.
    Fractional turns are allowed and the resulting path is never closed by
    fiat. Decimal floats are read as their shortest round-trip decimal. An
    invalid state or inadequate budget raises an exception, never a score.
    """
    cloud=tuple(sorted(set(tuple(map(number,p)) for p in points)))
    x=tuple(map(number,x))
    shift=tuple(map(number,shift))
    tol=number(tol)
    if not cloud or any(len(p)!=2 for p in cloud) or len(x)!=18 or len(shift)!=2 or tol<=0:
        raise ValueError("need planar points, 18 settings, common shift and a positive tolerance")
    path,worst,T,S=_polyline(x,tol,bits,max_edges)
    xy=[tuple(int((z-b)*S) for z,b in zip(p,shift)) for p in cloud]
    f,r,rms=_distances(path,xy)
    # Moving every observation by <2 units costs <2. Point, chord and
    # root rounding together cost <2 by the triangle inequality for RMS.
    pad=worst+4
    data=[[[str(x),str(y)] for x,y in cloud],list(map(str,x)),list(map(str,shift)),str(tol)]
    result=dict(kind="continuous_snell_metric_v1",
                input_sha256=sha256(encode(data).encode()).hexdigest(),
                tol_mm=str(tol),bits=bits,unique_points=len(cloud),duration_s=str(T),
                settings=list(map(str,tuple(v/T for v in x[:3])+x[3:])),
                translation_mm=list(map(str,shift)),segments=len(path)-1,
                curve_to_points_mm=_interval(f,pad,S),
                points_to_curve_mm=_interval(r,pad,S),
                hausdorff_mm=_interval(max(f,r),pad,S),
                rms_points_mm=_interval(rms,pad,S))
    for k in ("curve_to_points_mm","points_to_curve_mm","hausdorff_mm","rms_points_mm"):
        a,b=result[k]
        if Q(b)-Q(a)>tol:
            raise ValueError("increase precision or use a looser tolerance")
    return result


def verify(points,x,shift,result):
    """Recompute the metric receipt including its binding to the calibrated input."""
    try:
        return encode(measure(points,x,shift,result["tol_mm"],bits=result["bits"],
                              max_edges=result["segments"]))==encode(result)
    except (ValueError, ArithmeticError, TypeError, KeyError, Impossible, Wide):
        return False
