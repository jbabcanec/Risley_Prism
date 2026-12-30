"""Full-cycle direct geometric recovery. All counts tried on every shuffled input.

--create writes only a new score file. Default mode verifies saved evidence.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import argparse
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from statistics import median
import numpy as np
from . import shape
from research.full18.window_inverse_2026_12_22 import propose as check

ROOT=Path(__file__).resolve().parent
SCORES=ROOT/"shape_scores.json"
SEED=92270139
EPS=Q(3,25)
N=18


def source_hashes():
    paths=[Path(m.__file__) for m in (shape,shape.old,shape.snell,check,check.verify)]
    paths.append(Path(__file__))
    return {p.parent.name+"/"+p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in paths}


def subjects():
    rng=np.random.default_rng(SEED)
    for i,k in enumerate(rng.permutation([1,2,3]*(N//3))):
        k=int(k)
        ids=rng.choice(3,size=k,replace=False)
        x=np.zeros(18)
        while True:
            turns=rng.choice(np.arange(1,7),replace=False,size=k)*rng.choice([-1,1],k)
            if np.gcd.reduce(turns)==1:
                break
        x[ids]=turns
        x[3+ids]=rng.uniform(.035,.105,k)
        x[6+ids]=rng.uniform(-.5,.5,k)
        x[9:12]=rng.uniform(1.42,1.55,3)
        x[12:14]=rng.uniform(75,130),rng.uniform(7,14)
        x[14:16]=rng.uniform(-.012,.012,2)
        x[16:18]=rng.uniform(-1,1,2)
        offset=rng.uniform(-6,6,2)
        p=shape.snell.forward(x,np.arange(32768)/32768)+offset
        if not np.isfinite(p).all():
            raise ValueError("invalid generating flight")
        grid=np.unique(np.rint(25*p).astype("<i8"),axis=0)
        datahash=sha256(grid.tobytes()).hexdigest()
        rng.shuffle(grid)
        points=[(Q(int(a),25),Q(int(b),25)) for a,b in grid]
        meta=dict(subject=i,source_count=k,point_hash=datahash,size=len(points))
        yield meta,points,x,offset


def _witness(p,x,s):
    return check._proof(p,EPS,np.asarray(x),list(map(check.number,s)))


def _test(p,d):
    if d is not None and not check.check(p,EPS,d):
        raise ValueError("evidence does not replay")


def run(create=False,scores=SCORES):
    start=source_hashes()
    if create:
        if scores.exists():
            raise FileExistsError(scores)
        rows=[]
    else:
        data=json.loads(scores.read_text(encoding="utf-8"))
        if data["hashes"]!=start or data["seed"]!=SEED or data["epsilon_mm"]!=str(EPS):
            raise ValueError("changed search or protocol")
        rows=data["records"]
        if len(rows)!=N:
            raise ValueError("wrong subject count")
    for i,(meta,p,x,off) in enumerate(subjects()):
        if create:
            t=perf_counter()
            # Only unordered coordinates and the same fixed search settings.
            result=shape.recover(p,EPS,cap=6)
            elapsed=perf_counter()-t
            trials={}
            for k,d in result.items():
                trials[str(k)]=dict(model=d,witness=_witness(p,d["x"],d["shift"]))
            rec=dict(**meta,seconds=elapsed,trials=trials,source=_witness(p,x,off))
            rows.append(rec)
        else:
            rec=rows[i]
            if any(rec[key]!=v for key,v in meta.items()):
                raise ValueError("different generated input")
            if _witness(p,x,off)!=rec["source"]:
                raise ValueError("source proof mismatch")
        if set(rec["trials"])!={"1","2","3"}:
            raise ValueError("all three counts must be reported")
        _test(p,rec["source"])
        for key,q in rec["trials"].items():
            _test(p,q["witness"])
            if q["witness"]:
                if q["witness"]["count"]!=int(key):
                    raise ValueError("count mismatch")
                if _witness(p,q["model"]["x"],q["model"]["shift"])!=q["witness"]:
                    raise ValueError("changed design")
        hits=[k for k,d in rec["trials"].items() if d["witness"]]
        print(i,meta["source_count"],hits,round(rec["seconds"],3),flush=True)
    if create:
        if start!=source_hashes():
            raise ValueError("source changed during discovery")
        with scores.open("x",encoding="utf-8") as out:
            json.dump(dict(seed=SEED,epsilon_mm=str(EPS),hashes=start,records=rows),out,indent=1)
    for k in (1,2,3,0):
        group=[r for r in rows if r["source_count"]==k or k==0]
        hits=[min([int(c) for c,d in r["trials"].items() if d["witness"]],default=None)
              for r in group]
        print("count",k or "all","tested",len(group),"source proofs",sum(bool(r["source"]) for r in group),
              "hits",sum(bool(h) for h in hits),"same",sum(r["source_count"]==h for h,r in zip(hits,group)),
              "median proposal seconds",median(r["seconds"] for r in group))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    ap.add_argument("--scores",type=Path,default=SCORES)
    args=ap.parse_args()
    run(args.create,args.scores)
