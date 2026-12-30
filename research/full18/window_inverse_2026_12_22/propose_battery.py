"""A single seeded protocol for the free-window constructor and its proof replay."""
import os
for _key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[_key]="1"

import argparse
from fractions import Fraction as Q
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from . import propose, verify
from research.full18.realizability_2026_12_22.engine.fit import forward

HERE=Path(__file__).resolve().parent
SCORES=HERE/"propose_scores.json"
SEED=93801161
EPS=Q(1,10)
SIZE=36


def generate():
    rng=np.random.default_rng(SEED)
    for i,count in enumerate(rng.permutation([1,2,3]*(SIZE//3))):
        count=int(count)
        active=rng.choice(3,size=count,replace=False)
        x=np.zeros(18)
        x[active]=rng.uniform(.35,4.5,count)*rng.choice([-1,1],count)
        x[3+active]=rng.uniform(.025,.095,count)
        x[6+active]=rng.uniform(-.5,.5,count)
        x[9:12]=rng.uniform(1.405,1.545,3)
        x[12:14]=rng.uniform(72,145),rng.uniform(8,13)
        x[14:16]=rng.uniform(-.025,.025,2)
        x[16:18]=rng.uniform(-2.,2.,2)
        b=rng.uniform(-15.,15.,2)
        grid=np.linspace(0,1,32769)
        q=forward(x,grid)
        if not np.isfinite(q).all():
            raise ArithmeticError("non-transmitted generator")
        dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
        # Vary the sampling density independently of the hardware, between
        # arclength and normalized progress with an additional smooth warp.
        lam=rng.uniform()
        gauge=lam*grid+(1-lam)*dist/dist[-1]
        u=np.linspace(0,1,200+int(25*dist[-1]))
        a=rng.uniform(-.25,.25)
        t=np.interp(u+a*np.sin(2*np.pi*u)/(2*np.pi),gauge,grid)
        cloud=forward(x,t)+b
        rng.shuffle(cloud)
        for mode,scale in (("fine",10**7),("quantized",40)):
            raw=np.rint(cloud*scale).astype(np.int64)
            points=[(Q(int(y),scale),Q(int(z),scale)) for y,z in raw]
            yield dict(subject=i,group=mode,original_count=count,
                       input_sha256=sha256(raw.astype("<i8").tobytes()).hexdigest(),
                       unique_points=len(set(points))),points,x,b


def hashes():
    def digest(name):
        return sha256((HERE/name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return {s:digest(s) for s in ("propose.py","propose_battery.py","verify.py")}


def summarize(records):
    for mode,rows in groupby(sorted(records,key=lambda r:r["group"]),key=lambda r:r["group"]):
        rows=list(rows)
        feasible=[r for r in rows if r["result"]["status"]=="FEASIBLE"]
        count=sum(r["original_count"]==r["result"]["count"] for r in feasible)
        print(mode,"verified",len(feasible),"/",len(rows),"count agreement",count,
              "generated proofs",sum(r["generator"] is not None for r in rows),
              "worst bound",max((float(Q(r["result"]["upper_mm"])) for r in feasible),default=None),
              "median wall seconds",median(r["seconds"] for r in rows))
        for k in (1,2,3):
            print("  true count",k,"verified",sum(r["original_count"]==k for r in feasible),
                  "same count",sum(r["original_count"]==k==r["result"]["count"] for r in feasible))


def run(create):
    h=hashes()
    if create:
        records=[]
    else:
        saved=json.loads(SCORES.read_text())
        if saved["hashes"]!=h or saved["seed"]!=SEED or saved["epsilon_mm"]!=str(EPS):
            raise ValueError("protocol changed")
        records=saved["records"]
        if len(records)!=2*SIZE:
            raise ValueError("truncated record set")
    for i,(meta,p,x,b) in enumerate(generate()):
        if create:
            start=perf_counter()
            result=propose.recover(p,EPS)
            elapsed=perf_counter()-start
            # Only after prediction check whether the generating scanner is
            # itself certified against this representation of the subject.
            generator=propose._proof(p,EPS,x,b)
            records.append(dict(**meta,result=result,generator=generator,seconds=elapsed))
            print(i,meta["group"],meta["original_count"],result.get("count"),
                  round(elapsed,3),"source",bool(generator),flush=True)
        else:
            row=records[i]
            if any(row[key]!=value for key,value in meta.items()):
                raise ValueError("target mismatch")
            result=row["result"]
            if result.get("status")!="UNKNOWN" and not propose.check(p,EPS,result):
                raise ValueError("bad prediction")
            if row["generator"]!=propose._proof(p,EPS,x,b):
                raise ValueError("source mismatch")
    if h!=hashes():
        raise RuntimeError("solver changed mid-run")
    if create:
        with SCORES.open("x",encoding="utf-8") as f:
            json.dump(dict(seed=SEED,hashes=h,epsilon_mm=str(EPS),records=records),f,indent=1)
    summarize(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--create",action="store_true")
    run(parser.parse_args().create)
