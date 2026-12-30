"""Whole-cycle reconstruction under bounded, common-angle speed variations.

Select the signed integer pair from the unlabeled wider Snell search.
Keep a passing constant fit. Otherwise try a common schedule of fixed Fourier
orders and speed budgets. The proof uses all target pixels and all times.
Only the auxiliary long-arm trial fixes both wedges at their nominal angle.
"""
import argparse
from fractions import Fraction as Q
import json
from math import ceil, inf, nextafter
from pathlib import Path
import apparatus as ap
import clock_bounds as cb
import relative_path as rp
from replay import require, fit, np, read, outward
from ratio_replay import digest

HERE=Path(__file__).resolve().parent
# These are prospective numerical settings for a retrospective data set.
# Each budget is applied at all grid times during numerical proposal search.
# Only the outward check below determines the actual continuous speed bound.
PLAN=((4,.195),(6,.145),(8,.125))
LONG_PLAN=PLAN+((10,.32),(12,.42))
OUT=HERE/"clock_study.json"


def schedule(x,metric):
    """Verify physical speed after reparametrizing the common rotation.

    At progress s let F be the common correction in turns, so angular
    velocities are k_i+F'. Use actual normalized time
    t=s+c*(F(s)-F(0)) where c is the mean reciprocal turn count.
    The normalized motor speeds (1+F'/k_i)/(1+c*F') are fractional linear
    in F', hence bounded by their endpoint values as the denominator is
    positive. The duration is a choice for this witness, not observed.
    """
    require(metric["sine_turns"][0] == metric["sine_turns"][1] and
            metric["cosine_turns"][0] == metric["cosine_turns"][1],
            "time change requires an identical correction on both motors")
    k=[Q(str(a)) for a in x[:2]]
    require(k[0] and k[1] and not x[2], "expected two nonzero mean speeds")
    c=(1/k[0]+1/k[1])/2
    bounds=metric["speed_turns_per_cycle"][:2]
    lo=max(Q(pair[0])-v for pair,v in zip(bounds,k))
    hi=min(Q(pair[1])-v for pair,v in zip(bounds,k))
    require(lo<=hi and min(1+c*lo,1+c*hi)>0,"time is not increasing")
    ratios=[]
    for v in k:
        r=[(1+d/v)/(1+c*d) for d in (lo,hi)]
        require(min(r)>0,"direction reversal")
        ratios.append((min(r),max(r)))
    error=max(abs(r-1) for pair in ratios for r in pair)
    top=max(abs(v)*pair[1] for v,pair in zip(k,ratios))
    T=max(1,ceil(top*Q(2,7)))
    return dict(time_coefficient=str(c),duration_seconds=T,
                correction_derivative=outward(lo,hi),
                relative_rates=[outward(*pair) for pair in ratios],
                ripple_upper=nextafter(float(error),inf) if any(map(any,metric["sine_turns"]+
                                                                 metric["cosine_turns"])) else 0.,
                absolute_turns_per_second_upper=nextafter(float(top/T),inf))


def candidates(y,pitch,x,extended):
    yield dict(x=x.tolist(),shift=[0,0],sin=[],cos=[],order=0,grid_budget=0.)
    t=np.arange(512)/512
    v=rp.z(fit.forward(x,t))/pitch
    # The grid start may use angles outside the final speed bounds.
    initial=rp.digraph(y,v,x[:2],max(abs(y))*.05,(-.96,1.5))
    for order,budget in (LONG_PLAN if extended else PLAN):
        result=rp.smooth_fit(y,x,pitch,initial,order,steps=13,ripple=budget,
                             stop=0.,fixed_glass=extended)
        if result is not None:
            _,g,b,sine,cosine=result
            yield dict(x=g.tolist(),shift=b.tolist(),sin=sine.tolist(),
                       cos=cosine.tolist(),order=order,grid_budget=budget)


def assess(pts,pitch,radius2,x,extended=False,saved=None):
    y=rp.z(np.asarray(pts,float))/float(pitch)
    old=None if saved is None else (r["proposal"] for r in saved["trials"])
    rows=[]
    for spec in (candidates(y,float(pitch),x,extended) if old is None else old):
        g=spec["x"]
        require(g[:3]==list(x[:3]) and g[9:]==list(x[9:]),"mean turns or layout changed")
        require(not extended or g[3:6]==list(x[3:6]),"nominal angle changed")
        require(len(spec["sin"])==len(spec["cos"])==spec["order"],"clock order")
        m=cb.measure(pts,g,spec["shift"],[spec["sin"]]*2,[spec["cos"]]*2,
                     tol=pitch/20,extended=extended)
        time=schedule(g,m)
        lo,hi=map(Q,m["hausdorff_mm"])
        ok=400*hi**2<=radius2
        require(ok or 400*lo**2>radius2,"refine the geometric interval")
        require(hi<=3*pitch or lo>3*pitch,"refine the three-pixel interval")
        bound=Q(9,20) if extended else Q(1,5)
        admissible=Q(time["ripple_upper"])<=bound
        row=dict(proposal=spec,interval=m,schedule=time,
                 h_px=outward(lo/pitch,hi/pitch),
                 rms_px=outward(*(Q(t)/pitch for t in m["rms_points_mm"])),
                 pass_5pct=ok,pass_3px=hi<=3*pitch,speed_ok=admissible)
        rows.append(row)
        if not spec["order"] and ok:
            break
    require(rows and not rows[0]["proposal"]["order"],"missing constant baseline")
    def rank(i):
        a=rows[i]
        return (not a["speed_ok"],not a["pass_5pct"],
                a["schedule"]["ripple_upper"] if a["pass_5pct"] else a["h_px"][1],
                a["proposal"]["order"])
    best=min(range(len(rows)),key=rank)
    return dict(selected=best,trials=rows,pixel_pitch=str(pitch),pixels=len(pts),
                limit_px=float(radius2)**.5/20/float(pitch))


def run(previous,extended):
    data={}
    for name,mask,pitch,r2,x in ap.observations():
        entry=dict(mask_sha256=digest(mask,pitch))
        if extended:
            if name[:2] not in ap.MEAN_MM:
                continue
            factor=Q(round(float(ap.MEAN_MM[name[:2]])/float(r2)**.5*1.e10),10**10)
            mask=[(u*factor,v*factor) for u,v in mask]
            pitch,r2=pitch*factor,r2*factor**2
            x=ap.model_start(x,(0,1),972.,25.,False,False,True)
            entry["scale_factor"]=str(factor)
        entry.update(assess(mask,pitch,r2,x,extended,
                           None if previous is None else previous[name]))
        data[name]=entry
        r=entry["trials"][entry["selected"]]
        print(name,r["proposal"]["order"],r["h_px"],r["schedule"]["ripple_upper"],
              r["pass_5pct"],flush=True)
    require(len(data)==(5 if extended else 14),"incomplete input set")
    return data


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long",action="store_true")
    parser.add_argument("--search",action="store_true")
    parser.add_argument("--save",action="store_true")
    args=parser.parse_args()
    output=OUT.with_name("clock_long.json") if args.long else OUT
    if args.save and (not args.search or output.exists()):
        parser.error("saving needs a new search and a new destination")
    data=run(None if args.search else read(output),args.long)
    if args.save:
        with output.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=1,allow_nan=False,sort_keys=True)
    else:
        require(data==read(output),"replay mismatch")
    print("All stored masks, continuous intervals and clock schedules checked.")
