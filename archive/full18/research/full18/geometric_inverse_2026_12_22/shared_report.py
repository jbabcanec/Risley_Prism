"""Certify rate separation in each fold and report pooled and per-panel errors.

First run common and transfer to verify the input receipts and training folds.
All comparisons below are at the same retrospective two-way tolerance.
"""
from . import transfer,common,field,scorecard
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt,ceil,atan,degrees
from io import StringIO
import csv,json,argparse

OUT=Path(__file__).with_name("Shared_Scanner.csv")
EPS=Q(201,1000)


def separate(p,test,eps):
    """Lower bound all alternatives, using both directions when needed."""
    x=tuple(map(field.number,test["x"]))
    b=tuple(map(field.number,test["shift"]))
    ctx=field.arithmetic(88)
    S=ctx.S
    targets=[tuple(((z-d)*S)//1 for z,d in zip(q,b)) for q in p]
    directions=set(transfer.directions())
    directions.remove(x[:2])
    floors=[]
    for v,j in zip(sorted(directions),test["samples"],strict=True):
        if not (type(j)==int and 0<=j<transfer.N):
            raise ValueError("bad phase")
        T=ceil(max(map(abs,v))*Q(2,7))
        y=(Q(v[0],T),Q(v[1],T))+x[2:]
        ray=field.Rays([(q,q) for q in y],"december",ctx)
        t=Q(j*T,transfer.N)
        u,w=ray.trace(ray.orientations(t,t),strict=True)
        # Distance to an interval, enclosing each target with a one-unit pad.
        def gap(i,g):
            return max(g.l-i-1,0,i-g.h-1)
        d2=min(gap(i,u)**2+gap(k,w)**2 for i,k in targets)
        d=Q(isqrt(d2),S)
        if d<=eps:
            # A scan can be close to the data and still miss entire lobes.
            # The fallback is a whole-path check, independent of the drawing.
            other=field.measure(p,v+x[2:],b,tol=".0003")
            d=max(d,Q(other["hausdorff_mm"][0]))
        floors.append(d)
    if min(floors)<=eps or Q(test["proof"]["hausdorff_mm"][1])>eps:
        raise ArithmeticError("rate choice unresolved")
    return min(floors),len(floors)


def pooled(items):
    n=sum(z["unique_points"] for z in items)
    s=[sum(z["unique_points"]*Q(z["rms_points_mm"][i])**2 for z in items)/n for i in (0,1)]
    return n,scorecard.floor_root_um(s[0]),(isqrt(int(s[1]*10**12))+1)/1000


def run(create=False):
    shared=json.loads(common.FILE.read_text())["rows"]
    held=json.loads(transfer.OUT.read_text())["rows"]
    targets={k:p for k,p,_ in field.targets() if k.endswith("cloud")}
    reports=[]
    for tag,p in targets.items():
        common_fit=shared[tag]
        interval=common_fit["minimum"]
        if not Q(interval["low_mm"])<=EPS<=Q(interval["high_mm"]):
            raise ArithmeticError("minimum unproved")
        floor2=scorecard.profile.floor2(p)
        lower,excluded=separate(p,held[tag],EPS)
        print(tag,excluded,"excluded, minimum competing error >=",float(lower),flush=True)
        for source,a in (("shared",common_fit),("held_out",held[tag])):
            proof=a["cloud"] if source=="shared" else a["proof"]
            x=a["x"]
            r=dict(panel=tag[:2],fit=source,n=proof["unique_points"],turns_1=x[0],turns_2=x[1],
                   rms_low_um=int(Q(proof["rms_points_mm"][0])*10**6)/1000,
                   rms_high_um=scorecard.ceil_um(proof["rms_points_mm"][1]),
                   worst_spot_high_um=scorecard.ceil_um(proof["points_to_curve_mm"][1]),
                   worst_path_gap_high_um=scorecard.ceil_um(proof["curve_to_points_mm"][1]),
                   symmetric_high_um=scorecard.ceil_um(proof["hausdorff_mm"][1]),
                   any_path_floor_um=scorecard.floor_root_um(floor2),
                   minimum_at_201um=2,
                   ink_symmetric_high_um=scorecard.ceil_um(a["image"]["hausdorff_mm"][1]) if source=="shared" else "",
                   alternatives_excluded=excluded if source=="held_out" else "",
                   other_rate_floor_um=int(lower*10**6)/1000 if source=="held_out" else "",
                   angle_1_deg=degrees(atan(x[3])),angle_2_deg=degrees(atan(x[4])),
                   slope_1=x[3],slope_2=x[4],home_1_turn=x[6],home_2_turn=x[7],
                   index_1=x[9],index_2=x[10],screen_mm=x[12],gap_mm=x[13],
                   beam_tangent_x=x[14],beam_tangent_y=x[15],beam_x_mm=x[16],beam_y_mm=x[17],
                   shift_x_mm=a["shift"][0],shift_y_mm=a["shift"][1])
            reports.append(r)
    for group,key in ((shared,"cloud"),(shared,"image"),(held,"proof")):
        print(key,pooled([a[key] for a in group.values()]))
    f=StringIO()
    w=csv.DictWriter(f,fieldnames=list(reports[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(reports)
    if create:
        with OUT.open("x",encoding="utf-8",newline="") as g:
            g.write(f.getvalue())
    if OUT.read_text(encoding="utf-8")!=f.getvalue():
        raise ValueError("CSV drift")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--create",action="store_true")
    run(ap.parse_args().create)
