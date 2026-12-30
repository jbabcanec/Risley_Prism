"""Full drawing solver with a topological exclusion through two active slots."""
import json,argparse
from fractions import Fraction as Q
from pathlib import Path
from . import recover as base,obstruction
from .recover import inverse


def _combine(p,e,h,ans,lower):
    if lower is None:
        return ans
    w=ans["result"]["witness"]
    if w and w["count"]!=3:
        raise ArithmeticError("contradictory count certificates")
    if ans["result"]["status"]=="NO":
        return ans
    no=dict(kind="excursions",excludes_through=2,receipt=lower)
    result=inverse._result(h,3,no,w)
    return dict(ans,result=result,design=base.design(result))


def recover(points,eps,*,meta=None,cycle_cap=12,extended=True):
    """Use the same physical prior, shape test and tolerances on all inputs."""
    p,e,h=inverse._setup(points,eps)
    start=inverse.recover(p,e,discover=False)
    if start["status"]!="UNKNOWN":
        return base.recover(p,e,meta=meta,cycle_cap=cycle_cap)
    lower=obstruction.exclude(p,e)
    lo=3 if lower else start["lower_count"]
    a=None
    if lo<3 or not extended:
        a=base.recover(p,e,meta=meta,cycle_cap=cycle_cap)
        if a["result"]["witness"] or not extended:
            return _combine(p,e,h,a,lower)
    from . import crop,sensor
    import numpy as np
    errors=[]
    extra={}
    if len(p)>=10:
        for k in range(lo,4):
            try:
                c=crop.recover(p,e,counts=(k,),cap=cycle_cap).get(k)
                if c is None:
                    continue
                candidates=[c]
                if c["score"]<=5*float(e) and c["score"]>.8*float(e):
                    pitch=meta if meta else dict(mm_per_pixel=str(e/3))
                    candidates.append(sensor.refine(p,pitch,{k:c})[k])
            except (np.linalg.LinAlgError,ArithmeticError,ValueError) as ex:
                errors.append([k,"crop",str(ex)])
                continue
            for c in sorted(candidates,key=lambda b:b["score"]):
                cand=dict(x=list(map(float,c["x"])),score=float(c["score"]),source="crop",
                          shift=list(map(float,c["shift"])))
                if not np.isfinite(cand["score"]):
                    continue
                if str(k) not in extra:
                    extra[str(k)]=cand
                r=base._proof(p,e,start["lower_count"],start["exclusion"],h,cand)
                if r:
                    if r["upper_count"]!=k:
                        raise ArithmeticError("wrong count")
                    out=dict(image=meta,result=r,design=base.design(r),proposals=dict(extra,**{str(k):cand}),
                             scale="normalized" if meta and not meta["calibrated"] else "millimetres",
                             proposal_errors=errors)
                    return _combine(p,e,h,out,lower)
    if a is None:
        a=base.recover(p,e,meta=meta,cycle_cap=cycle_cap)
    a["proposal_errors"].extend(errors)
    for k,b in extra.items():
        if k not in a["proposals"] or b["score"]<a["proposals"][k]["score"]:
            a["proposals"][k]=b
    return _combine(p,e,h,a,lower)


def verify(p,e,m,out):
    """Recompute only proof claims. Do not trust search scores or markers."""
    try:
        r=out["result"]
        if (r["exclusion"] or {}).get("kind")!="excursions":
            return base.verify(p,e,m,out)
        p,e,h=inverse._setup(p,e)
        no=r["exclusion"]
        if not obstruction.check(p,e,no["receipt"]):
            return False
        w=r["witness"]
        if w and not inverse._check_upper(p,e,w):
            return False
        if w is not None and (type(w)!=dict or not w):
            return False
        given=dict(kind="excursions",excludes_through=2,receipt=no["receipt"])
        return (inverse.encode(inverse._result(h,3,given,w))==inverse.encode(r)
            and inverse.encode(base.design(r))==inverse.encode(out["design"])
            and out["image"]==m and out["scale"]==("normalized" if m and not m["calibrated"] else "millimetres"))
    except (ValueError,KeyError,TypeError,ArithmeticError,AttributeError,IndexError):
        return False


def run(path,eps=None,scale=None,threshold=None,**options):
    p,e,m=inverse.input_data(Path(path),eps,scale,threshold)
    return recover(p,e,meta=m,**options)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--eps",help="two-way mm bound, default 3 pixels on a picture")
    ap.add_argument("--mm-per-pixel",help="physical pitch, otherwise normalized to radius 6 mm")
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--basic",action="store_true",help="skip the extra partial-cycle search")
    ap.add_argument("--cycle-cap",type=int,default=12)
    op=ap.add_mutually_exclusive_group()
    op.add_argument("--output",type=Path)
    op.add_argument("--verify",type=Path)
    a=ap.parse_args()
    p,e,m=inverse.input_data(a.path,a.eps,a.mm_per_pixel,a.threshold)
    if a.verify:
        z=json.loads(a.verify.read_text(encoding="utf8"))
        if not verify(p,e,m,z):
            raise SystemExit("No matching nonempty proof.")
        print("Verified bounds and design",z["result"]["status"])
        return
    z=recover(p,e,meta=m,cycle_cap=a.cycle_cap,extended=not a.basic)
    r=z["result"]
    if (r["witness"] or r["exclusion"]) and not verify(p,e,m,z):
        raise ArithmeticError("failed proof replay")
    if a.output:
        with a.output.open("x",encoding="utf8") as f:
            json.dump(z,f,indent=1,allow_nan=False)
        print(json.dumps(dict(status=r["status"],lower=r["lower_count"],upper=r["upper_count"],
                              scale=z["scale"],design=z["design"]),indent=1))
    else:
        print(json.dumps(z,indent=1,allow_nan=False))


if __name__=="__main__":
    main()
