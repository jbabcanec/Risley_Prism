"""See one drawing, estimate a compatible scanner, verify the full original image."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import argparse,json
from math import atan,degrees,ceil
from pathlib import Path
from fractions import Fraction as Q
from research.full18.window_inverse_2026_12_22 import inverse
from research.full18.realizability_2026_12_22.engine.proof import FIELDS


def design(result):
    """A representative physical realization. Never infer an absolute clock."""
    w=result["witness"]
    if not w:
        return None
    x=list(map(inverse.number,w["settings"]))
    time=Q(w["duration_s"])
    turns=[v*time for v in x[:3]]
    shift=w.get("translation_mm",w.get("translation"))
    minimum=max(map(abs,turns))*Q(2,7)
    return dict(count=w["count"],total_turns=list(map(str,turns)),
        shortest_allowed_duration_s=str(minimum) if minimum else None,
        example_duration_s=str(time),example_hardware=dict(zip(FIELDS,map(str,x),strict=True)),
        translation_mm=list(shift),slots=[dict(slot=i+1,
            active=bool(x[3+i]>0 and x[9+i]>1),turns=float(turns[i]),
            home_deg=float(x[6+i]*360),wedge_deg=degrees(atan(float(x[i+3]))),
            refractive_index=float(x[i+9])) for i in range(3)],
        launch_deg=[degrees(atan(float(a))) for a in x[14:16]],
        maximum_error_bound_mm=float(Q(w["upper_mm"])) if "upper_mm" in w else float(Q(result["epsilon_mm"])),
        absolute_speed_identified=False,original_hardware_identified=False)


def _proof(p,e,lower,exclusion,h,a):
    if float(a["score"])>float(e)*1.4+1.e-6:
        return None
    x=list(map(inverse.number,a["x"]))
    t=Q(max(1,ceil(max(map(abs,x[:3]))*Q(2,7))))
    x[:3]=[v/t for v in x[:3]]
    shift=tuple(map(inverse.number,a["shift"]))
    local=[(u-shift[0],v-shift[1]) for u,v in p]
    proof=inverse.window.certify(local,e,x,t)
    if proof is None:
        return None
    w=dict(kind="continuous_v1",count=inverse.solve._active(x),settings=list(map(str,x)),
           duration_s=str(t),translation_mm=list(map(str,shift)),proof=proof,
           upper_mm=proof["upper_mm"],status="FEASIBLE")
    return inverse._result(h,lower,exclusion,w)


def _sources(p,e,k,meta,mode,cycle_cap):
    from research.full18.geometric_inverse_2026_12_22 import free,shape,registration
    from . import seed,sensor
    if mode!="cycle" and len(p)>=10:
        if meta:
            from research.full18.window_inverse_2026_12_22.picture import _ridges
            guides=[("subpixel",sensor.guide(p,meta)),("ridge",_ridges(p,meta))]
            guides=[(label,v) for label,v in guides if len(v)>=10] or [("raw",None)]
        else:
            guides=[("raw",None)]
        for func,label in ((seed.recover,"length"),(free.recover,"anchors")):
            for guide,y in guides:
                yield label+"_"+guide,func,dict(counts=(k,),ridge=y)
    if mode!="open" and len(p)>=3:
        for func,label in ((shape.recover,"support"),(registration.recover,"registered")):
            yield label,func,dict(counts=(k,),cap=cycle_cap)


def recover(points,eps,*,meta=None,mode="both",cycle_cap=12):
    """Active count, exact witness if available and full settings in physical order.

    For a failed count, the retained numerical estimate is not a proof.
    Neither cap is used for an exclusion. Search stops after the first
    checked witness in increasing count order.
    """
    if mode not in ("both","cycle","open") or type(cycle_cap)!=int or cycle_cap<2:
        raise ValueError("invalid search mode or cycle bound")
    p,e,h=inverse._setup(points,eps)
    start=inverse.recover(p,e,discover=False)
    log={}
    errors=[]
    def answer(result):
        return dict(image=meta,result=result,design=design(result),proposals=log,
                    scale="normalized" if meta and not meta["calibrated"] else "millimetres",
                    proposal_errors=errors)
    if start["status"]!="UNKNOWN":
        return answer(start)
    import numpy as np
    from . import sensor
    lo=start["lower_count"]
    for k in range(lo,4):
        best=None
        def trial(a,label):
            nonlocal best
            if not a or not np.isfinite(a["score"]):
                return None
            cand=dict(source=label,score=float(a["score"]),x=list(map(float,a["x"])),
                      shift=list(map(float,a["shift"])))
            if best is None or cand["score"]<best["score"]:
                best=cand
                log[str(k)]=cand
            z=_proof(p,e,lo,start["exclusion"],h,cand)
            if z:
                if z["upper_count"]!=k:
                    raise ArithmeticError("wrong active count")
                log[str(k)]=cand
                return answer(z)
            return None
        for name,make,options in _sources(p,e,k,meta,mode,cycle_cap):
            try:
                a=make(p,e,**options).get(k)
            except (np.linalg.LinAlgError,ArithmeticError,ValueError) as exc:
                errors.append([k,name,str(exc)])
                continue
            out=trial(a,name)
            if out:
                return out
            if meta and a and a["score"]<=5*float(e) and len(p)>=10:
                try:
                    b=sensor.refine(p,meta,{k:a}).get(k)
                except (np.linalg.LinAlgError,ArithmeticError,ValueError) as exc:
                    errors.append([k,name+"_ink",str(exc)])
                    continue
                out=trial(b,name+"_ink")
                if out:
                    return out
    return answer(start)


def run(path,eps=None,scale=None,threshold=None,**options):
    p,e,m=inverse.input_data(Path(path),eps,scale,threshold)
    return recover(p,e,meta=m,**options)


def verify(p,e,m,out):
    try:
        return (m==out["image"] and inverse.verify(p,e,out["result"]) and
                inverse.encode(out["design"])==inverse.encode(design(out["result"])) and
                out["scale"]==("normalized" if m and not m["calibrated"] else "millimetres"))
    except (KeyError,ValueError,TypeError,ArithmeticError):
        return False


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("--eps",help="two-way error in mm, default 3 pixels on images")
    ap.add_argument("--mm-per-pixel",help="without calibration scale the radius to 6 mm")
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--mode",choices=("both","open","cycle"),default="both")
    ap.add_argument("--cycle-cap",type=int,default=12)
    op=ap.add_mutually_exclusive_group()
    op.add_argument("--output",type=Path)
    op.add_argument("--verify",type=Path)
    a=ap.parse_args()
    p,e,m=inverse.input_data(a.path,a.eps,a.mm_per_pixel,a.threshold)
    if a.verify:
        out=json.loads(a.verify.read_text(encoding="utf-8"))
        if not verify(p,e,m,out):
            raise SystemExit("No matching nonempty proof.")
        print("Verified bounds and design",out["result"]["status"])
        return
    out=recover(p,e,meta=m,mode=a.mode,cycle_cap=a.cycle_cap)
    r=out["result"]
    if (r["witness"] or r["exclusion"]) and not verify(p,e,m,out):
        raise ArithmeticError("failed replay")
    if a.output:
        with a.output.open("x",encoding="utf8") as f:
            json.dump(out,f,indent=1,allow_nan=False)
        print(json.dumps(dict(status=r["status"],lower=r["lower_count"],upper=r["upper_count"],
                          scale=out["scale"],design=out["design"]),indent=1))
    else:
        print(json.dumps(out,indent=1,allow_nan=False))


if __name__=="__main__":
    main()
