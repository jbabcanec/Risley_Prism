"""A paired high-resolution rendering of all four development point sets.

The renderer uses only measured positions. Every exposure gets exactly
the same Gaussian response. No successor or time parameter enters the
rendering. Each raster is scored at the usual three rendered pixels.
"""
from . import challenge as C,obstruction,solver
from .solver import inverse
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from tempfile import TemporaryDirectory
from PIL import Image
import argparse,json,numpy as np

PITCH=Q(1,10)
SIDE=2049
SEED=226711
OUT=Path(__file__).with_name("resolution.json")


def render(points,rng):
    from scipy.spatial import cKDTree
    tree=cKDTree(np.asarray(points,float)/float(PITCH))
    plane=np.empty((SIDE,SIDE),np.uint8)
    ox=SIDE//2
    for i in range(0,SIDE,64):
        r,c=np.mgrid[i:min(SIDE,i+64),0:SIDE]
        a=np.column_stack(((c-ox).ravel(),(ox-r).ravel()))
        d=tree.query(a,distance_upper_bound=5.)[0].reshape(c.shape)
        light=14.+215*np.exp(-.5*(d/.95)**2)
        data=rng.poisson(light*5)/5+rng.normal(0.,2.2,d.shape)
        plane[i:i+len(c)]=np.clip(np.rint(data),0,255).astype(np.uint8)
    return Image.fromarray(plane)


def images(tmp):
    rng=np.random.default_rng(SEED)
    for i,(info,(raw,e),x,b) in enumerate(C.problems(tmp)):
        if info["input"]!="cloud":
            break
        a=render(raw,rng)
        path=Path(tmp)/("scan"+str(i)+".png")
        a.save(path)
        yield dict(info,sha256=sha256(a.tobytes()).hexdigest()),(path,str(PITCH)),x,b


def run(create=False,workers=4):
    paths=[Path(__file__),Path(C.__file__),Path(solver.__file__),Path(C.crop.__file__),
           Path(obstruction.__file__),Path(C.examples.__file__)]
    hashes=C.battery.hashes()|{p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}
    with TemporaryDirectory() as d, ProcessPoolExecutor(max_workers=workers) as pool:
        if create:
            if OUT.exists():
                raise FileExistsError(OUT)
            jobs={}
            items=[]
            for i,row in enumerate(images(d)):
                items.append(row)
                jobs[pool.submit(C.evaluate,row[1])]=i
            rows=[None]*len(items)
            for f in as_completed(jobs):
                i=jobs[f]
                o=f.result()
                rows[i]=dict(meta=items[i][0],out=o)
                print(i,o["result"]["status"],o["result"]["lower_count"],o["result"]["upper_count"],flush=True)
        else:
            data=json.loads(OUT.read_text(encoding="utf8"))
            if data["hashes"]!=hashes:
                raise ValueError("changed protocol")
            rows=data["rows"]
            items=list(images(d))
        refs=pool.map(C.check,[(a,r["out"]) for a,r in zip(items,rows,strict=True)])
        for (label,_,_,_),r,ref in zip(items,rows,refs,strict=True):
            if label!=r["meta"] or r.get("generator",ref)!=ref:
                raise ValueError("changed input")
            r["generator"]=ref
            z=r["out"]["result"]
            print(label["m"],label["turn"],z["status"],z["lower_count"],z["upper_count"],
                  bool(ref),r["out"]["proposal_errors"],flush=True)
        if create:
            with OUT.open("x",encoding="utf8") as f:
                json.dump(dict(hashes=hashes,rows=rows),f,indent=1,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    run(a.create,a.workers)
