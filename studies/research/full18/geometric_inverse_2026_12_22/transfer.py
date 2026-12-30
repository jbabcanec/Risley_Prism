"""Retrospective leave-one-drawing-out experiment, no per-test alignment.

Each training fold uses only the single-drawing proposals for its members.
Only the pair of signed relative rates can change at test time. Exhaust all
primitive pairs of height <=12 up to simultaneous reversal, including 0.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import json,argparse
from math import gcd,isqrt,ceil
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from . import common,field,comparison,shape
from .landmarks import snell,zz

HERE=Path(__file__).resolve().parent
OUT=HERE/"transfer.json"
CAP=12
N=4096


def directions(cap=CAP):
    for i in range(cap+1):
        for j in range(-cap,cap+1):
            if (i or j>0) and gcd(i,j)==1:
                yield (i,j)


def search(p,scanner):
    """Test the entire fixed dictionary on a new unordered cloud."""
    u=np.asarray(p,float)
    tree=cKDTree(u)
    t=np.arange(N)/N
    proposals=[]
    for v in directions():
        y=list(v)+scanner["x"][2:]
        path=snell.forward(y,t)+scanner["shift"]
        if not np.isfinite(path).all():
            raise ArithmeticError("nonfinite trial")
        a=tree.query(path)[0]
        z=zz(path)
        d=shape._nearest(z,z,zz(u))[3]
        proposals.append((float(max(a.max(),abs(d).max())),v,int(a.argmax())))
    proposals.sort()
    return dict(x=list(proposals[0][1])+scanner["x"][2:],shift=scanner["shift"],
                samples=[j for _,v,j in sorted(proposals[1:],key=lambda t:t[1])])


def alternative_lower(p,candidate):
    """At one rational phase on each competing path, enclose the strict ray.

    Use a floor grid for observations and subtract one grid unit in each
    coordinate from the box distance. The result bounds the continuous
    Hausdorff error from below, including between chord knots.
    """
    X=tuple(map(field.number,candidate["x"]))
    offset=tuple(map(field.number,candidate["shift"]))
    ctx=field.arithmetic(88)
    S=ctx.S
    pts=[tuple(((z-b)*S)//1 for z,b in zip(q,offset)) for q in p]
    def lower(box):
        (a,b),(c,d)=[(u.l-1,u.h+1) for u in box]
        return min(max(a-x,0,x-b)**2+max(c-y,0,y-d)**2 for x,y in pts)
    alternatives=[]
    for v in directions():
        if v!=X[:2]:
            alternatives.append(v)
    if len(alternatives)+1!=len(list(directions())):
        raise ValueError("invalid winning direction")
    low=[]
    for v,j in zip(alternatives,candidate["samples"],strict=True):
        if type(j)!=int or not 0<=j<N:
            raise ValueError("invalid sample")
        T=max(1,ceil(max(map(abs,v))*Q(2,7)))
        x=(Q(v[0],T),Q(v[1],T))+X[2:]
        ray=field.Rays([(z,z) for z in x],"december",ctx)
        t=Q(T*j,N)
        low.append(lower(ray.trace(ray.orientations(t,t),strict=True)))
    return str(Q(isqrt(min(low)),S))


def run(create=False):
    digest=comparison.hashes()
    for path in (Path(__file__),HERE/"common.py",comparison.SCORES):
        digest[path.name]=sha256(path.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    labels={t:p for t,p,_ in field.targets() if t.endswith("cloud")}
    single=comparison.selected()
    if create:
        if OUT.exists():
            raise FileExistsError(OUT)
        rows={}
    else:
        saved=json.loads(OUT.read_text(encoding="utf-8"))
        if saved["hashes"]!=digest or set(saved["rows"])!=set(labels):
            raise ArithmeticError("changed inputs")
        rows=saved["rows"]
    for test,p in labels.items():
        train=[k for k in labels if k!=test]
        scanner=common.fit([labels[k] for k in train],[single[k][0]["2"] for k in train])[0]
        if create:
            a=search(p,scanner)
            a["training"]=train
            a["proof"]=field.measure(p,a["x"],a["shift"],tol=".0003")
            a["other_floor"]=alternative_lower(p,a)
            rows[test]=a
        else:
            a=rows[test]
            if a["training"]!=train or scanner["x"][2:]!=a["x"][2:] or scanner["shift"]!=a["shift"]:
                raise ArithmeticError("training model or registration changed")
            if not field.verify(p,a["x"],a["shift"],a["proof"]) or a["other_floor"]!=alternative_lower(p,a):
                raise ArithmeticError("invalid evaluation")
        d=a["proof"]
        print(test,len(a["samples"])+1,a["x"][:2],"RMS",d["rms_points_mm"],"H",d["hausdorff_mm"],
              "others >=",float(Q(a["other_floor"])),flush=True)
    if create:
        with OUT.open("x",encoding="utf-8") as f:
            json.dump(dict(hashes=digest,rows=rows),f,indent=1,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
