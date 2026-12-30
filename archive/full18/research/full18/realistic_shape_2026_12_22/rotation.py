"""Check whether the published winding family could fit the digitized foreground.

Used for attribution after blind prediction only. An exact rotation enclosure
checks one deliberately chosen mismatch. No fitted optics enter this bound.
"""
from . import profile as p
from .external import panels
from .profile import Q,HERE,np,json,Path
from scipy.spatial import cKDTree
from research.full18.realizability_2026_12_22.engine.bounds import arithmetic
from math import isqrt

RATIOS={"D1":4,"D2":-4,"D3":8,"D4":-8,"D4c":-8,
        "S1":4,"S2":10,"S3":-4,"S4":-10,
        "T1":2,"T2":10,"T3":-2,"T4":-10}


def targets():
    for k in RATIOS:
        if k[0]=="T":
            continue
        a,m=panels.source(k)
        yield k,a,Q(m["scale"])
    for key,a,m in p.inputs():
        if m:
            yield "T"+key[5],a,Q(m["mm_per_pixel"])


def worst(a,g):
    tree=cKDTree(a)
    z=a[:,0]+1j*a[:,1]
    best=(-1,None,None)
    for j in range(1,g):
        u=z*np.exp(2j*np.pi*j/g)
        dist=tree.query(np.column_stack((u.real,u.imag)))[0]
        i=int(dist.argmax())
        best=max(best,(float(dist[i]),j,i))
    return best[1:]


def strict_bound(coords,j,g,i):
    """Return a rational lower endpoint in pixels, rounded down to .001 px."""
    if not 1<=j<g or not 0<=i<len(coords):
        raise ValueError("invalid rotation witness")
    ctx=arithmetic(96)
    c,s=ctx.rotation(Q(j,g))
    x,y=coords[i]
    u,v=c*x-s*y,s*x+c*y
    def delta(t,d):
        return max(0,d*ctx.S-t.h,t.l-d*ctx.S)
    h=min(delta(u,px)**2+delta(v,py)**2 for px,py in coords)
    # Coordinates are integer milli-pixels. Subtract one before the
    # integer square root so the certified comparison is strict.
    return isqrt(h-1)//(2*ctx.S) if h else -1


def rows(saved=None):
    results={}
    for tag,pts,pitch in targets():
        g=abs(RATIOS[tag]-1)
        raw=[(x*1000/pitch,y*1000/pitch) for x,y in pts]
        # The beam-profiler panels use four decimals for the image origin.
        units=10 if any(a.denominator!=1 or b.denominator!=1 for a,b in raw) else 1
        coords=sorted((int(x*units),int(y*units)) for x,y in raw)
        if any((v*units).denominator!=1 for pt in raw for v in pt):
            raise ArithmeticError("unexpected origin")
        radius2=max(x*x+y*y for x,y in coords)
        if g==1:
            results[tag]=dict(order=1)
            continue
        if saved is None:
            j,i=worst(np.array(coords,float),g)
        else:
            j,i=saved[tag]["power"],saved[tag]["point"]
        lower=strict_bound(coords,j,g,i)//units
        results[tag]=dict(order=g,power=j,point=i,strict_lower_milli_px=lower,
                          rejects_three_px=lower>=3000,
                          rejects_five_percent=lower>0 and (20*units*lower)**2>=radius2)
    return results


if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    args=ap.parse_args()
    path=HERE/"rotation.json"
    if args.create:
        with path.open("x",encoding="utf-8") as h:
            json.dump(rows(),h,indent=1)
    d=json.loads(path.read_text())
    if rows(d)!=d:
        raise ValueError("rotation certificate mismatch")
    for tag,v in d.items():
        print(tag,v.get("strict_lower_milli_px","n/a"),v.get("rejects_five_percent"))
