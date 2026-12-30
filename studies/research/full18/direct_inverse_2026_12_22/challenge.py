"""Geometric stress test. No count, rate, phase or profile supplied to discovery."""
from . import solver,obstruction_examples as examples,crop,battery
from .solver import inverse
from research.full18.window_inverse_2026_12_22 import camera_battery as cam,propose
from fractions import Fraction as Q
from tempfile import TemporaryDirectory
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from hashlib import sha256
import numpy as np
import json,argparse

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"challenge.json"
SEED=3820615


def problems(d):
    # Previously seen geometric development family. Label separately.
    for m,turn in [(6,'.97'),(8,'.97'),(10,'.97'),(8,'.8')]:
        p,e,x,T=examples.sample(m,turn)
        yield dict(input="cloud",m=m,turn=turn),(p,str(e)),np.array(list(x),float)*np.r_[np.full(3,float(T)),np.ones(15)],(0,0)
    # Fresh rotational and optical perturbations on the existing noisy sensor.
    rng=np.random.default_rng(SEED)
    for i in range(6):
        m=i+5
        turn=rng.uniform(.91,.99)
        beta=rng.uniform(-.5,.5)
        x=np.r_[turn*np.array([1-m,1+m,1]),np.array([.285,.305,.16])+rng.uniform(-.002,.002,3),
                beta+rng.uniform(-.001,.001,3),np.array([1.545,1.545,1.52])+rng.uniform(-.002,.002,3),
                rng.uniform(181,184),rng.uniform(8.7,9.3),rng.uniform(-.0006,.0006,2),rng.uniform(-.12,.12,2)]
        a,scale,shift,props=cam._camera(x,rng)
        file=Path(d)/("view"+str(i)+".png")
        a.save(file)
        yield dict(input="camera",m=m,turn=turn,angle=beta,png_pixels=sha256(a.tobytes()).hexdigest(),**props),(file,str(scale)),x,shift


def evaluate(data):
    raw,v=data
    if isinstance(raw,Path):
        return solver.run(raw,scale=v)
    return solver.recover(raw,v)


def check(pack):
    (label,(raw,v),x,shift),out=pack
    p,e,m=inverse.input_data(raw,None,v) if isinstance(raw,Path) else (raw,Q(v),None)
    r=out["result"]
    if r["witness"] or r["exclusion"]:
        if not solver.verify(p,e,m,out):
            raise ArithmeticError("replay failed")
    elif r["status"]!="UNKNOWN":
        raise ArithmeticError("unsupported claim")
    return propose._proof(p,e,x,shift)


def run(create=False,workers=4):
    paths=[Path(__file__),Path(examples.__file__),Path(crop.__file__),Path(solver.__file__),
           Path(solver.obstruction.__file__)]
    digest=battery.hashes()|{p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}
    with TemporaryDirectory() as d,ProcessPoolExecutor(max_workers=workers) as pool:
        items=list(problems(d))
        if create:
            if OUT.exists():
                raise FileExistsError(OUT)
            rows=[None]*len(items)
            pending={pool.submit(evaluate,item[1]):i for i,item in enumerate(items)}
            for f in as_completed(pending):
                i=pending[f]
                o=f.result()
                rows[i]=dict(meta=items[i][0],out=o)
                print(i,o["result"]["status"],o["result"]["lower_count"],o["result"]["upper_count"],flush=True)
        else:
            data=json.loads(OUT.read_text(encoding="utf8"))
            if data["hashes"]!=digest:
                raise ArithmeticError("changed protocol")
            rows=data["rows"]
        refs=pool.map(check,[(t,r["out"]) for t,r in zip(items,rows,strict=True)])
        for t,r,ref in zip(items,rows,refs,strict=True):
            if r["meta"]!=t[0] or r.get("generator",ref)!=ref:
                raise ValueError("changed test input or source")
            r["generator"]=ref
            z=r["out"]["result"]
            print(t[0]["input"],t[0]["m"],z["status"],z["lower_count"],z["upper_count"],
                  bool(ref),r["out"]["proposal_errors"],flush=True)
        if create:
            with OUT.open("x",encoding="utf8") as g:
                json.dump(dict(hashes=digest,rows=rows),g,indent=1,allow_nan=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--workers",type=int,default=4)
    a=ap.parse_args()
    run(a.create,a.workers)
