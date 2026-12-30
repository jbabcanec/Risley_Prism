"""Run the unchanged blind solver against the stock image protocol."""
from .sparse import b,HERE,Q,sha256,argparse,json,Counter
from research.full18.blind_shape_2026_12_22 import recover, benchmark
from research.full18.realizability_2026_12_22.engine.fit import forward
import numpy as np
from PIL import Image,ImageDraw
from time import perf_counter

OUT=HERE/"runs"
TURNS={"pair_1":[5,-3,0],"pair_2":[1,2,0],"triple_1":[2,-3,5],"triple_2":[-1,3,4]}


def settings(case):
    c=b.study.chart(case)
    x=np.array([float(c[f"{a}{j}"]) for a in "vrpn" for j in (1,2,3)]+
               [float(c[k]) for k in ("d","g","tx","ty","bx","by")])
    x[:3]=20*np.arctan(x[:3])/np.pi
    x[6:9]=np.arctan(x[6:9])/np.pi
    rec,_=b.study.workpiece(case,c)
    times=np.array(list(map(Q,rec["timestamps"])),dtype=float)
    observed=np.asarray([[float(Q(v)) for v in xy] for xy in rec["observations"]])
    err=abs(forward(x,times)-observed).max()
    if err>(case["noise_um"]+.501)/1000:
        raise ValueError("chart conversion mismatch",err)
    return x,times


def targets():
    cases=b.study.prospective_cases(20261124)
    for name,turns in TURNS.items():
        x,times=settings(cases[name])
        for partial in (False,True):
            for shift in (False,True):
                v=x.copy()
                if partial:
                    start,end=times[0],times[-1]
                else:
                    start,end=0,(100 if name.startswith("pair") else 4)
                    v[:3]=np.asarray(turns)/end
                if not shift:
                    v[14:]=0.
                y=forward(v,np.linspace(start,end,32769))
                if not np.isfinite(y).all():
                    raise ValueError("invalid ray")
                z=np.rint(256+y*np.array([1.,-1.])/.085).astype(int)
                if z.min()<2 or z.max()>510:
                    raise ValueError("clipping")
                im=Image.new("L",(513,513),0)
                ImageDraw.Draw(im).line([tuple(r) for r in z.tolist()],fill=255,width=2)
                yield name,("recorded" if partial else "closed"),("original" if shift else "centered"),im


def freeze():
    return dict(protocol=sha256((HERE/"protocol.md").read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                sources=benchmark._hashes())


def generate():
    OUT.mkdir()
    start=freeze()
    (OUT/"freeze.json").write_text(json.dumps(start,indent=1)+"\n",encoding="utf-8")
    for i,(_,_,_,im) in enumerate(targets()):
        path=OUT/f"p{i:02d}.png"
        im.save(path)
        pts,meta=recover.image_points(path)
        allowance=3*Q(meta["mm_per_pixel"])
        t=perf_counter()
        d=recover.solve(pts,allowance)
        print("saved",i,round(perf_counter()-t,2),flush=True)
        d["image"]=meta
        with path.with_suffix(".json").open("x",encoding="utf-8") as f:
            json.dump(d,f,indent=1)
            f.write("\n")
    if start!=freeze():
        raise ValueError("solver source changed")


def score():
    if json.loads((OUT/"freeze.json").read_text(encoding="utf-8"))!=freeze():
        raise ValueError("source fingerprint changed")
    rows=[]
    for i,(name,mode,beam,im) in enumerate(targets()):
        path=OUT/f"p{i:02d}.png"
        with Image.open(path) as picture:
            if picture.size!=im.size or picture.tobytes()!=im.tobytes():
                raise ValueError("image mismatch")
        d=json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        pts,meta=recover.image_points(path)
        allowance=3*Q(meta["mm_per_pixel"])
        if d["image"]!=meta or ((d["witness"] or d["exclusion"]) and not recover.verify(pts,allowance,d)):
            raise ValueError("verification failed",name)
        u=d["witness"]
        row=dict(id=path.stem,source=name,motion=mode,beam=beam,generated=sum(t!=0 for t in TURNS[name]),
                  status=d["status"],lower=d["lower_count"],upper=d["upper_count"],
                  rate_set_match=(benchmark.key(u["path"]["turns"])==benchmark.key(TURNS[name])
                                  if mode=="closed" and u else None),
                  certified_px_upper=((1000*Q(u["path"]["upper_mm"])/Q(meta["mm_per_pixel"])).__ceil__()/1000 if u else None))
        rows.append(row)
        print(*(row.values()),flush=True)
    return rows


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    args=ap.parse_args()
    if args.create:
        generate()
    rows=score()
    path=HERE/"image_scores.json"
    if args.create:
        with path.open("x",encoding="utf-8") as f:
            json.dump(rows,f,indent=1)
            f.write("\n")
    elif rows!=json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("score mismatch")
