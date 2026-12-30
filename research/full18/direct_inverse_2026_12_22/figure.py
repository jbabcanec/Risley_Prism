"""Recreate a simulated example, verified scanner and illustrated exclusion."""
from . import resolution as res
from .solver import inverse,verify
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory
from math import ceil
import json,shutil
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Wedge
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image
from research.full18.realizability_2026_12_22.engine.fit import forward
ROOT=Path(__file__).resolve().parent


def main():
    row=json.loads(res.OUT.read_text(encoding="utf8"))["rows"][0]
    with TemporaryDirectory() as d:
        info,(file,scale),_,_=next(res.images(d))
        p,e,m=inverse.input_data(file,None,scale)
        out=row["out"]
        if info!=row["meta"] or not verify(p,e,m,out):
            raise ValueError("replay failed")
        img=np.asarray(Image.open(file).convert("L"))
        shutil.copyfile(file,ROOT/"Example.png")
    (ROOT/"Example.json").write_text(json.dumps(out,indent=1),encoding="utf-8")
    z=out["result"]
    if z["status"]!="MINIMUM" or z["lower_count"]!=3:
        raise ValueError("no three-active result")
    w=z["witness"]
    def val(x):
        return float(Q(x))
    x=np.array(list(map(val,w["settings"])))
    shift=np.array(list(map(val,w["translation_mm"])))
    path=forward(x,np.linspace(0,val(w["duration_s"]),50000))+shift
    cert=z["exclusion"]["receipt"]
    pts=np.asarray(p,float)
    inner,outer,core=[val(cert[k]) for k in ("inner","outer","core")]
    # Graphics only, cross-checked with the replayed exact component counts.
    v=pts-np.array(list(map(val,cert["origin"])))
    keep=np.linalg.norm(v,axis=1)>core
    other=v[keep]
    u,t=cKDTree(np.rint(pts[keep]/float(res.PITCH))).query_pairs(6.000001,output_type="ndarray").T
    graph=coo_matrix((np.ones(len(u)),(u,t)),shape=(len(other),len(other)))
    n,t=connected_components(graph,directed=False)
    peaks=np.array([other[t==i][np.linalg.norm(other[t==i],axis=1).argmax()] for i in range(n)])
    ix=[i for i,a in enumerate(peaks) if inner<np.linalg.norm(a)<outer]
    if len(ix)!=cert["trapped"] or n!=cert["components"]:
        raise ValueError("label mismatch")
    selected=np.isin(t,ix)
    err=ceil(float(Q(w["upper_mm"])/res.PITCH)*100)/100
    print("observations",len(p),"maximum px",err,"components",len(ix),
          "thresholds",inner,outer,core,"max radius",np.linalg.norm(pts,axis=1).max())
    ink,teal,verm,mute="#142c3b","#00746f","#bb401c","#486272"
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Segoe UI","DejaVu Sans"]})
    fig=plt.figure(figsize=(14,6.6),dpi=162,facecolor="white")
    def label(x,y,t,size=11,c=ink,bold=False):
        fig.text(x,y,t,fontsize=size,color=c,weight="bold" if bold else "normal")
    label(.033,.934,"RISLEY SCANS    /    SIMULATED CAMERA     •     PARTIAL WINDOW",10,teal,True)
    label(.033,.848,"Why this drawing needs three wedges",25,ink,True)
    label(.033,.787,"The solver received the picture and pixel scale. It inferred the wedge count and a working design from the geometry.",12,mute)
    for i,name in enumerate(["Noisy input","Recovered Snell path","Geometry excluding two"]):
        left=.032+i*.32
        label(left,.71,name,15,ink,True)
        ax=fig.add_axes([left,.199,.282,.478])
        ax.set_aspect("equal")
        ax.set_xlim(-103,103)
        ax.set_ylim(-103,103)
        ax.axis("off")
        if i==0:
            # Preserve the very thin trace at thumbnail size. Neither this
            # display reduction nor the plot enters the original pixel test.
            thumb=img[:-1,:-1].reshape(512,4,512,4).max(axis=(1,3))
            ax.imshow(thumb,cmap="gray",extent=(-102.45,102.35,-102.35,102.45),vmin=0,vmax=255,
                      interpolation="lanczos",origin="upper")
        if i==1:
            ax.plot(*path.T,color=teal,lw=1.25)
        if i==2:
            ax.add_patch(Wedge((0,0),outer,0,360,width=outer-inner,fc="#fbe9dc",ec="none"))
            for r in [inner,outer]:
                ax.add_patch(Circle((0,0),r,fill=False,ec="#ebad91",ls=(0,(4,3)),lw=.75))
            ax.scatter(*other[~selected].T,c="#97acb6",s=.85,lw=0)
            ax.scatter(*other[selected].T,c=verm,s=1.7,lw=0)
            ax.add_patch(Circle((0,0),core,fc=ink,zorder=5))
            ax.scatter(*peaks[ix].T,ec="white",fc=verm,lw=1.,s=36,zorder=6)
        lines=[
            ["2,049 × 2,049 pixels at 0.10 mm per pixel",f"{len(p):,} foreground pixels checked"],
            [f"Maximum two-way error ≤ {err:.2f} pixels","Allowed error of 3 pixels"],
            [f"{len(ix)} separate lobes peak in the shaded band","Two wedges allow at most 2 here"]][i]
        label(left,.134,lines[0],11.4,teal if i==1 else verm if i==2 else ink,True)
        label(left,.079,lines[1],11.2,mute)
    fig.savefig(ROOT/"Three_Wedges.png",facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
