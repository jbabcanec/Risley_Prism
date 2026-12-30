"""Recreate every archived trial and bound whole-drawing coverage independently."""
import os
for k in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMBA_NUM_THREADS"):
    os.environ[k]="1"
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import argparse
from research.full18.realistic_batch_2026_11_24 import fresh_batch as b

HERE=Path(__file__).resolve().parent


def components(points,e,axis=False):
    """Exact connected components in the closed e-ball intersection graph."""
    pts=sorted(set(tuple(map(Q,p)) for p in points))
    e=Q(e)
    if e<=0 or not pts:
        raise ValueError("need positive tolerance and nonempty cloud")
    bins={}
    parent=list(range(len(pts)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    d=2*e
    for i,(x,y) in enumerate(pts):
        a,c=x//d,y//d
        for u in range(a-1,a+2):
            for v in range(c-1,c+2):
                for j in bins.get((u,v),()):
                    dx,dy=x-pts[j][0],y-pts[j][1]
                    if (max(abs(dx),abs(dy))<=d if axis else dx**2+dy**2<=d**2):
                        parent[root(i)]=root(j)
        bins.setdefault((a,c),[]).append(i)
    return len({root(i) for i in range(len(pts))})


def regenerate():
    for seed in b.TIER1_SEEDS:
        for name,case in b.study.prospective_cases(seed).items():
            rec,err=b.study.workpiece(case,b.study.chart(case))
            yield "tier1",seed,name,rec,dict(rates_hz=case["rates"],spots=case["count"],
                                          noise_um=case["noise_um"],generating_scanner_error_mm=float(Q(err)))
    for seed in b.TIER2B_SEEDS:
        for name,profile,desc,rec in b.stock_scans(seed):
            yield "tier2b",seed,name,rec,desc


def run():
    archive=json.loads((b.HERE/"fresh_batch_results.json").read_text(encoding="utf-8"))
    lookup={(r["tier"],r["seed"],r["name"]):r for r in archive if r["tier"] in ("tier1","tier2b")}
    rows=[]
    for tier,seed,name,rec,desc in regenerate():
        row=lookup[tier,seed,name]
        if rec is None or not row["verified"] or row["status"]!="YES" or any(row[k]!=v for k,v in desc.items()):
            raise ValueError("record mismatch",tier,seed,name)
        pts=rec["observations"]
        e=Q(rec["epsilon"])
        eu=components(pts,e)
        ax=components(pts,e,True)
        if min(eu,ax)<=1:
            raise ValueError("connected target requires solver run",tier,seed,name)
        digest=sha256(json.dumps(sorted(pts),separators=(",",":")).encode("ascii")).hexdigest()
        rows.append(dict(tier=tier,seed=seed,case=name,spots=len(pts),e_mm=str(e),
                         euclidean_components=eu,axis_components=ax,point_set_sha256=digest))
        if len(rows)%10==0:
            print(len(rows),"processed",flush=True)
    if len(rows)!=len(lookup) or len(rows)!=120:
        raise ValueError("missing observations")
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    args=ap.parse_args()
    rows=run()
    path=HERE/"sparse_results.json"
    if args.create:
        with path.open("x",encoding="utf-8") as f:
            json.dump(rows,f,indent=1)
            f.write("\n")
    elif rows!=json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("saved evidence mismatch")
    print("total spots",sum(r["spots"] for r in rows),"minimum components",min(r["axis_components"] for r in rows))
    print(Counter((r["tier"],r["case"].split("_")[0]) for r in rows))
