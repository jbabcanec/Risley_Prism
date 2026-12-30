"""Reproduce the printed-data audit and previous shared-pair baseline.

Reads the local PDF and archived extraction, never writes to either.
"""
import argparse
import csv
from hashlib import sha256
import fitz
import numpy as np
from scipy.spatial import cKDTree
from research.full18.realistic_shape_2026_12_22 import profile
from . import field


def audit():
    masks=dict((tag,pts) for tag,pts,pitch in field.targets())
    with fitz.open(profile.PAPER) as doc:
        page=doc[17]
        drawings=page.get_drawings()
        pix=page.get_pixmap(matrix=fitz.Matrix(3,3),alpha=False)
        image=np.array(np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3),int)
    print("PDF SHA256",sha256(profile.PAPER.read_bytes()).hexdigest())
    for i,(name,(a,b,c,d)) in enumerate(zip(profile.SOURCES,profile.PANELS),1):
        tag=f"T{i}"
        markers=[]
        xt=[]
        yt=[]
        strokes=[]
        for obj in drawings:
            r=obj["rect"]
            if not (a<.5*(r.x0+r.x1)<b and c<.5*(r.y0+r.y1)<d):
                continue
            items=obj["items"]
            if obj["type"]=="fs" and obj["fill"]==(1,0,0) and all(row[0]=="c" for row in items):
                markers.append([.5*(r.x0+r.x1),.5*(r.y0+r.y1)])
            elif obj["type"]=="s" and obj["color"]==(1,0,0):
                strokes.extend([tuple(pt) for pt in row[1:]] for row in items if row[0]=="l")
            elif obj["type"]=="s" and obj["color"]==(0,0,0) and len(items)==1 and items[0][0]=="l":
                p,q=items[0][1:]
                if p.x==q.x and abs(p.y-q.y)<8:
                    xt.append(p.x)
                if p.y==q.y and abs(p.x-q.x)<8:
                    yt.append(p.y)
        ticks=np.arange(-7,8)*.5
        sx,ox=np.polyfit(ticks,sorted(xt),1)
        sy,oy=np.polyfit(ticks[::-1],sorted(yt),1)
        centers=(np.asarray(markers)-[ox,oy])/[sx,sy]
        path=profile.CSV/f"thorlabs_fig10_{name}.csv"
        with path.open(encoding="utf-8-sig") as f:
            rows=[(row["x_mm"],row["y_mm"]) for row in csv.DictReader(f)]
        if rows!=[(f"{x:.4f}",f"{y:.4f}") for x,y in centers]:
            raise ArithmeticError("changed marker centers")
        duplicate=(len(rows)%2==0 and rows[:len(rows)//2]==rows[len(rows)//2:])
        z=image[3*c:3*d,3*a:3*b]
        foreground=z[:,:,0]-np.maximum(z[:,:,1],z[:,:,2])>=128
        archive=np.array(profile.Image.open(profile.DEST/f"panel{i}.png").convert("L"))==0
        if not np.array_equal(foreground,archive):
            raise ArithmeticError("raster differs")
        data=np.array(masks[tag+"_cloud"],float)
        ink=np.array(masks[tag+"_image"],float)
        ds,ids=cKDTree(data).query(ink)
        worst=ink[ds.argmax()]
        # Compare in marker-calibrated mm. Is the farthest red pixel on
        # a drawn stroke between markers rather than a marker disk?
        edges=(np.asarray(strokes)-[ox,oy])/[sx,sy]
        u=edges[:,0,:]
        v=edges[:,1,:]-u
        s=np.sum((worst-u)*v,axis=1)/np.maximum(1.e-24,np.sum(v*v,axis=1))
        foot=u+np.clip(s,0,1)[:,None]*v
        k=np.argmin(np.linalg.norm(foot-worst,axis=1))
        print(tag,"drawn centers",len(rows),"two equal halves",duplicate,
              "distinct",len(data),"pixels",len(ink))
        print("  farthest red pixel",worst,"nearest marker",data[ids[ds.argmax()]],
              "distance mm",round(ds.max(),6))
        print("  nearest red stroke",k,"of",len(edges),
              "mm",round(float(np.linalg.norm(foot[k]-worst)),6))
        if duplicate:
            print("  last and first printed centers",rows[len(rows)//2-1],rows[len(rows)//2])


def baseline(tol):
    print("Earlier shared two-active scanner, directed intervals in micrometres")
    for tag,p,pitch in field.targets():
        d=field.measure(p,field.shared(tag),tol=tol)
        cols=("points_to_curve_mm","curve_to_points_mm","hausdorff_mm","rms_points_mm")
        print(tag,*(tuple(round(z*1000,4) for z in d[k]) for k in cols),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--tol",default="0.0001")
    args=parser.parse_args()
    audit()
    if args.baseline:
        baseline(args.tol)
