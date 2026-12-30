"""One fixed pipeline, no count, endpoint roles, timestamps or open/closed flag.

Run discovery or replay on the two existing shuffled point resolutions, the
archived camera protocol and a new held-out camera seed. Truth never enters
a worker performing inference. Saved scores are created exclusively.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
from . import recover
from research.full18.window_inverse_2026_12_22 import camera_battery as camera,propose_battery as cloud
from research.full18.geometric_inverse_2026_12_22 import free,shape,registration,landmarks
from research.full18.window_inverse_2026_12_22 import inverse,picture,propose
from fractions import Fraction as Q
from hashlib import sha256
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter
from statistics import median
import argparse,json

HERE=Path(__file__).resolve().parent
FRESH=723149021
GROUPS=("camera","fresh","fine","quantized")


def hashes():
    from . import seed,sensor
    modules=(camera,cloud,seed,sensor,recover,free,shape,registration,landmarks,
             inverse,picture,propose,free.snell,inverse.window,shape.old)
    paths=[Path(m.__file__) for m in modules]+[Path(__file__)]
    return {p.parent.name+"/"+p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}


def inputs(group,d):
    if group in ("camera","fresh"):
        old=camera.SEED
        try:
            if group=="fresh":
                camera.SEED=FRESH
            for image,pitch,x,off,meta in camera.generate():
                a=Path(d)/(group+str(meta["subject"])+".png")
                image.save(a)
                yield meta,(a,str(pitch)),x,off
        finally:
            camera.SEED=old
    else:
        for meta,p,x,off in cloud.generate():
            if meta["group"]==group:
                yield meta,(p,None),x,off


def solve(args):
    source,s=args
    start=perf_counter()
    if s:
        out=recover.run(source,scale=s)
    else:
        out=recover.recover(source,cloud.EPS)
    return out,perf_counter()-start


def replay(args):
    row,item=args
    meta,(source,s),x,b=item
    if meta!=row["meta"]:
        raise ArithmeticError("changed source")
    p,e,m=inverse.input_data(source,None,s) if s else (source,cloud.EPS,None)
    out=row["out"]
    r=out["result"]
    if r["witness"] or r["exclusion"]:
        if not recover.verify(p,e,m,out):
            raise ArithmeticError("incorrect design or bounds")
    elif r["status"]!="UNKNOWN" or m!=out["image"] or inverse._setup(p,e)[2]["input_sha256"]!=r["input_sha256"]:
        raise ArithmeticError("unsupported result")
    ref=propose._proof(p,e,x,b)
    if row.get("source",ref)!=ref:
        raise ArithmeticError("changed generator proof")
    return ref


def report(rows):
    counts=Counter()
    failures=0
    for row in rows:
        a=row["out"]
        failures+=len(a["proposal_errors"])
        r=a["result"]
        counts[(row["meta"]["original_count"],r["upper_count"],r["status"])]+=1
    n=sum(bool(u)*v for (_,u,_),v in counts.items())
    exact=sum((s=="MINIMUM")*v for (_,_,s),v in counts.items())
    match=sum((k==u)*v for (k,u,_),v in counts.items())
    print("verified",n,"of",len(rows),"source proofs",sum(bool(a["source"]) for a in rows),
          "minimum",exact,"count agreement",match,
          "proposal errors",failures,"median worker seconds",round(median(r["seconds"] for r in rows),2),flush=True)
    print(counts,flush=True)


def run(group,create=False,workers=4):
    if group not in GROUPS:
        raise ValueError("bad group")
    file=HERE/(group+".json")
    digest=hashes()
    with TemporaryDirectory() as tmp, ProcessPoolExecutor(max_workers=workers) as pool:
        items=list(inputs(group,tmp))
        if create:
            if file.exists():
                raise FileExistsError(file)
            rows=[None]*len(items)
            future={pool.submit(solve,v):i for i,(_,v,_,_) in enumerate(items)}
            for n,f in enumerate(as_completed(future),1):
                i=future[f]
                o,t=f.result()
                rows[i]=dict(meta=items[i][0],seconds=t,out=o)
                print(group,n,len(items),"finished",round(t,1),flush=True)
        else:
            data=json.loads(file.read_text(encoding="utf8"))
            if data["hashes"]!=digest or group!=data["group"]:
                raise ValueError("changed code or protocol")
            rows=data["rows"]
        for row,proof in zip(rows,pool.map(replay,zip(rows,items,strict=True)),strict=True):
            row["source"]=proof
        if hashes()!=digest:
            raise ArithmeticError("changed during run")
        if create:
            with file.open("x",encoding="utf8") as f:
                json.dump(dict(hashes=digest,group=group,rows=rows),f,allow_nan=False,indent=1)
        report(rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    ap.add_argument("groups",choices=GROUPS,nargs="+")
    a=ap.parse_args()
    for g in a.groups:
        run(g,a.create,a.workers)
