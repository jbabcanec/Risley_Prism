"""Check source extraction, connected components and ordered search outcomes."""
import csv
from . import panels as p
from .panels import np,Image,Q,fitz,BytesIO,HERE,recover,json


def direct(tag):
    """Construct a sound minimum-two witness before running the mirror search.

    This changes only test order, not proof semantics. The slow full wrapper
    is evaluated separately.
    """
    pts,meta=p.source(tag)
    pts,e=recover._problem(pts,Q(3,10))
    c=recover.lower.exclude(pts,e,1)
    w=recover._proof(pts,e,2,10,14,4)
    if not c or not w:
        return
    d=dict(format=recover.FORMAT,model=recover.MODEL,epsilon_mm=str(e),status="MINIMUM",
           lower_count=2,upper_count=2,exclusion=dict(test="symmetry",receipt=c),witness=w)
    if not recover.verify(pts,e,d):
        raise ArithmeticError("failed proof")
    print(tag,w["path"]["turns"],float(Q(w["path"]["upper_mm"])/Q(meta["scale"])),flush=True)
    with (HERE/(tag+"_direct.json")).open("x",encoding="utf-8") as f:
        json.dump(dict(source=meta,cap=10,epsilon=str(e),result=d),f,indent=1)
        f.write("\n")


def components(coords):
    """Number of components for closed discs of radius 3 px, using integers."""
    remaining=set(coords)
    delta=[(x,y) for x in range(-6,7) for y in range(-6,7) if x*x+y*y<=36]
    counts=[]
    while remaining:
        n=len(remaining)
        stack=[remaining.pop()]
        while stack:
            x,y=stack.pop()
            for u,v in delta:
                q=x+u,y+v
                if q in remaining:
                    remaining.remove(q)
                    stack.append(q)
        counts.append(n-len(remaining))
    return sorted(counts,reverse=True)


def mask(tag):
    pts,meta=p.source(tag)
    s=Q(meta["scale"])
    u,v=meta["origin"]
    xy=[(int(x/s)+u,v-int(y/s)) for x,y in pts]
    with fitz.open(p.ROOT/"resources/References"/meta["file"]) as doc:
        im=Image.open(BytesIO(doc.extract_image(meta["xref"])["image"]))
        a=Image.new("L",im.size,255)
        for coord in xy:
            a.putpixel(coord,0)
        dest=HERE/(tag+".png")
        if dest.exists():
            assert a.tobytes()==Image.open(dest).tobytes()
        else:
            a.save(dest)
    return components(xy)


if __name__=="__main__":
    for tag in ("D1","D2","D3","D4","S1","S2","S3","S4","D4c"):
        print(tag,mask(tag),flush=True)
        for mode in ("native","wide","direct"):
            if (HERE/(tag+"_"+mode+".json")).exists():
                p.task((tag,mode,True))
