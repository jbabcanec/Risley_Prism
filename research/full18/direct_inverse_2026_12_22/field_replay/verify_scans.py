"""Offline full-curve checks. The compressed file contains extracted points only.

To refresh from the source PDFs use --export with no existing output.
Normal verification and --quick use no PDFs or floating optimizer.
"""
import argparse
from fractions import Fraction as Q
import gzip
import json
from pathlib import Path
import clock_bounds as cb
from replay import read, require
from ratio_replay import digest

HERE=Path(__file__).resolve().parent
INPUT=HERE/"coordinates.json.gz"


def export():
    import apparatus as ap
    data={}
    for key,pts,pitch,r2,x in ap.observations():
        x0,y0=pts[0]
        xy=[((x-x0)/pitch,(y-y0)/pitch) for x,y in pts]
        require(all(i.denominator==1 and j.denominator==1 for i,j in xy),"off-grid data")
        data[key]=dict(origin=[str(x0),str(y0)],pitch=str(pitch),
                       original_radius_squared=str(r2),grid=[[int(i),int(j)] for i,j in xy])
    with INPUT.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,separators=(",",":")).encode(),mtime=0))


def check(quick=False):
    import clock_study as study
    data=json.loads(gzip.decompress(INPUT.read_bytes()))
    orig=read(HERE/"clock_study.json")
    long=read(HERE/"clock_long.json")
    old=read(HERE/"ratio_replay.json")["panels"]
    revised=read(HERE/"changed_inputs.json")
    require(set(orig)==set(data) and len(orig)==14,"panel inventory")
    passes={}
    for tag in sorted(data):
        a=data[tag]
        pitch=Q(a["pitch"])
        p,q=map(Q,a["origin"])
        points=[(p+i*pitch,q+j*pitch) for i,j in a["grid"]]
        key=tag.split("_")[0]
        src=old[key] if key==tag else revised[key]
        require(digest(points,pitch)==orig[tag]["mask_sha256"]==src["input_sha256"],"input identity")
        r2=Q(a["original_radius_squared"])
        require(r2==Q(data[key]["original_radius_squared"]),"altered limit")
        if tag==key:
            require(max(i*i+j*j for i,j in points)==r2,"original radius")
        if quick and tag!="D3":
            continue
        for extended,records in [(False,orig),(True,long)]:
            if tag not in records:continue
            case=records[tag]
            require(case["mask_sha256"]==src["input_sha256"],"inconsistent calibration")
            scale=Q(case.get("scale_factor",1))
            require(pitch*scale==Q(case["pixel_pitch"]),"pitch")
            if not extended:
                require(scale==1,"scale changed")
            target=[(a*scale,b*scale) for a,b in points]
            sol=case["trials"][case["selected"]]
            spec=sol["proposal"]
            x=spec["x"]
            require(list(map(Q,x[:3]))==list(map(Q,src["verified"]["turns_then_static"][:3])),
                    "signed turn counts")
            require(cb.verify(target,x,spec["shift"],[spec["sin"]]*2,[spec["cos"]]*2,
                              sol["interval"]),"interval replay")
            time=study.schedule(x,sol["interval"])
            require(time==sol["schedule"] and time["ripple_upper"]<=(.45 if extended else .20),
                    "time reparametrization")
            lo,hi=map(Q,sol["interval"]["hausdorff_mm"])
            ok=400*hi*hi<=r2*scale**2
            require(ok==sol["pass_5pct"] and (ok or 400*lo*lo>r2*scale**2),"score")
            print(tag,"nominal 1 m" if extended else "December",round(float(hi/(pitch*scale)),5),
                  "pixels",ok,flush=True)
            if not extended:passes[tag]=ok
        if tag=="D3":
            case=orig[tag]
            s=case["trials"][case["selected"]]["proposal"]
            precise=read(HERE/"D3_precision.json")["receipt"]
            require(cb.verify(points,s["x"],s["shift"],[s["sin"]]*2,[s["cos"]]*2,precise),
                    "D3 precision replay")
            require(400*Q(precise["hausdorff_mm"][1])**2<=r2,"D3 margin")
    if not quick:
        raw=sum(passes[tag] for tag in old)
        fixed=sum(passes[tag+"_adjusted" if tag in revised else tag] for tag in old)
        print("Original",raw,"of",len(old),"Adjusted",fixed,"of",len(old))
    print("Stored coordinate and whole-cycle checks passed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",action="store_true")
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    if args.export:export()
    check(args.quick)
