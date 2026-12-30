"""Audit four archived measured patterns with and without rasterization."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
from pathlib import Path
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt,lcm,ceil
import json,csv,argparse,time
import numpy as np
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial import Delaunay
from research.full18.blind_shape_2026_12_22 import recover,benchmark
HERE=Path(__file__).resolve().parent
CSV=HERE.parent/"guarantee_2026_11_30/real_scans"
PAPER=HERE.parents[2]/"resources/References/Thorlabs_Risley_Prism_Scanner_App_Note.pdf"
DEST=HERE/"profile_data"
SCALE=3
# Two columns and two rows in page order.
PANELS=[(90,300,180,380),(330,560,180,380),(90,300,420,620),(330,560,420,620)]
SOURCES=["limacon_1_2","rose_1_10","trifolium_1_m2","rose_1_m10"]


def freeze():
    hashes=benchmark._hashes()
    for group in ("predictions","stress_results"):
        if hashes!=json.loads((benchmark.HERE/group/"initial_sources.json").read_text()):
            raise RuntimeError("frozen search mismatch")
    return hashes


def extract():
    import fitz
    with fitz.open(PAPER) as doc:
        p=doc[17]
        ticks=[[],[]]
        for d in p.get_drawings():
            items=d["items"]
            if (d.get("type")!="s" or d.get("color")!=(0.,0.,0.)
                    or len(items)!=1 or items[0][0]!="l"):
                continue
            a,b=items[0][1:]
            if a.x==b.x and abs(a.y-b.y)<8:
                ticks[0].append((a.x,(a.y+b.y)/2))
            if a.y==b.y and abs(a.x-b.x)<8:
                ticks[1].append(((a.x+b.x)/2,a.y))
        pix=p.get_pixmap(matrix=fitz.Matrix(SCALE,SCALE),alpha=False)
        img=np.frombuffer(pix.samples,np.uint8).reshape(pix.height,pix.width,3).astype(int)
        for i,(a,b,c,d) in enumerate(PANELS):
            ox,oy=0,0
            scales=[]
            for axis,ts in enumerate(ticks):
                u=sorted(pt[axis] for pt in ts if a<pt[0]<b and c<pt[1]<d)
                if len(u)!=15:
                    raise RuntimeError("expected 15 tick marks")
                step,center=np.polyfit(np.arange(-7,8)*.5,u,1)
                if not axis:
                    ox=center
                else:
                    oy=center
                scales.append(step)
            z=img[c*SCALE:d*SCALE,a*SCALE:b*SCALE]
            red=z[:,:,0]-np.maximum(z[:,:,1],z[:,:,2])>=128
            out=Image.fromarray((~red).astype(np.uint8)*255)
            out.save(DEST/f"panel{i+1}.png")
            info=dict(origin=[format((ox-a)*SCALE-.5,".4f"),format((oy-c)*SCALE-.5,".4f")],
                      scale=format(1/(SCALE*np.mean(scales)),".9f"),
                      page_ppmm=scales,foreground=int(red.sum()))
            (DEST/f"panel{i+1}_calibration.json").write_text(json.dumps(info,indent=1)+"\n")


def inputs():
    for i,name in enumerate(SOURCES,1):
        meta=json.loads((DEST/f"panel{i}_calibration.json").read_text())
        img,props=recover.image_points(DEST/f"panel{i}.png",mm_per_pixel=meta["scale"],origin=meta["origin"])
        if len(img)!=meta["foreground"]:
            raise ArithmeticError("foreground changed")
        with (CSV/f"thorlabs_fig10_{name}.csv").open(encoding="utf-8-sig") as f:
            cloud=sorted(set((Q(row["x_mm"]),Q(row["y_mm"])) for row in csv.DictReader(f)))
        yield f"panel{i}_image",sorted(img),props
        yield f"panel{i}_cloud",cloud,None


def integer_points(pts):
    den=lcm(*(q.denominator for pair in pts for q in pair))
    return den,[(int(a*den),int(b*den)) for a,b in pts]


def _dist(a,b):
    return (a[0]-b[0])**2+(a[1]-b[1])**2


def _cut(xy,limit):
    """Can the graph with squared distances strictly below limit connect?

    Group internally connected square cells and test neighboring cell pairs
    using exact integers. Equality is deliberately omitted.
    """
    side=max(1,isqrt(max(0,limit-1)//2)+1)
    cells={}
    for p in xy:
        cells.setdefault((p[0]//side,p[1]//side),[]).append(p)
    roots={k:k for k in cells}
    def find(k):
        while k!=roots[k]:
            roots[k]=roots[roots[k]]
            k=roots[k]
        return k
    for a in cells:
        for i in range(3):
            for j in range(-2,3):
                b=(a[0]+i,a[1]+j)
                if b<=a or b not in cells or find(a)==find(b):
                    continue
                if any(_dist(p,q)<limit for p in cells[a] for q in cells[b]):
                    roots[find(b)]=find(a)
    return len(set(find(k) for k in cells))


def floor2(pts):
    """Exact squared length of a longest edge needed for connectivity."""
    den,xy=integer_points(pts)
    a=np.array(pts,float)
    v=Delaunay(a).simplices
    i,j=v.ravel(),np.roll(v,1,axis=1).ravel()
    pairs=np.unique(np.sort(np.column_stack((i,j)),axis=1),axis=0)
    i,j=pairs.T
    w=np.linalg.norm(a[i]-a[j],axis=1)
    tree=minimum_spanning_tree(coo_matrix((w,(i,j)),shape=(len(a),len(a)))).tocoo()
    if tree.nnz!=len(a)-1:
        raise ArithmeticError("candidate tree incomplete")
    longest=max(_dist(xy[i],xy[j]) for i,j in zip(tree.row,tree.col))
    # A spanning tree with this bottleneck exists. No smaller bottleneck
    # can connect the components witnessed by the exact strict cut.
    if _cut(xy,longest)<2:
        raise ArithmeticError("strict cut failed")
    return Q(longest,4*den*den)


def conditions(pts,meta):
    if meta:
        yield "default",3*Q(meta["mm_per_pixel"]),5
    yield "calibrated",Q(1,10),5
    r2=max(a*a+b*b for a,b in pts)
    yield "five_percent",Q(isqrt(int(r2*10**12)),20*10**6),10
    yield "sensitivity",Q(1,5),10


def early(pts,e,cap):
    """Try exactly the first two passes of the frozen optical solver."""
    p,epsilon=recover._problem(pts,e)
    for n in (1,2):
        no=recover.lower.exclude(p,epsilon,n)
        if no:
            if n==1:
                lower=dict(test="symmetry",receipt=no)
                continue
            return None
        w=recover._proof(p,epsilon,n,cap,14,4)
        if w:
            k=2 if "lower" in locals() else 1
            return dict(format=recover.FORMAT,model=recover.MODEL,epsilon_mm=str(e),
                        status="MINIMUM" if k==n else "FEASIBLE",lower_count=k,
                        upper_count=n,exclusion=locals().get("lower"),witness=w)
    return None


def run(create):
    frozen=freeze()
    if create:
        DEST.mkdir()
        extract()
    scores=[]
    for tag,pts,meta in inputs():
        d2=floor2(pts)
        print(tag,len(pts),"connectivity floor um",round(1000*float(d2)**.5,3),flush=True)
        for test,e,cap in conditions(pts,meta):
            row=dict(input=tag,points=len(pts),test=test,epsilon_mm=str(e),cap=cap,
                     floor_squared_mm=str(d2))
            path=DEST/f"{tag}_{test}.json"
            if d2>e*e:
                row.update(status="DISCONNECTED")
            else:
                if create:
                    d=recover.solve(pts,e,cap=cap) if cap==5 else early(pts,e,cap)
                    path.write_text(json.dumps(d,indent=1)+"\n")
                else:
                    d=json.loads(path.read_text())
                if d and (d["witness"] or d["exclusion"]) and not recover.verify(pts,e,d):
                    raise ArithmeticError("invalid replay")
                if d and d["witness"]:
                    w=d["witness"]
                    row.update(status=d["status"],turns=w["path"]["turns"],count=w["count"],
                               upper_mm=w["path"]["upper_mm"])
                else:
                    row.update(status="UNKNOWN")
            scores.append(row)
            print(" ",test,float(e),row["status"],row.get("turns"),float(Q(row.get("upper_mm",0))),flush=True)
    summary=dict(frozen=frozen,results=scores)
    saved=DEST/"scores.json"
    if create:
        saved.write_text(json.dumps(summary,indent=1)+"\n")
    elif summary!=json.loads(saved.read_text()):
        raise ArithmeticError("report mismatch")
    if frozen!=freeze():
        raise RuntimeError("search changed")
    return scores


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
