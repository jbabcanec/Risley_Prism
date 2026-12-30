"""Fit a new unordered two-prism trace under the field study assumptions.

Input CSV columns x_px,y_px are Cartesian pixel centers relative to the
estimated optical origin (y increases up). No timestamps or speeds. Supply
--pitch-mm to keep a known calibration. Otherwise the 6 mm design radius
only fixes a scale for matching the shape. The search is incomplete.
"""
import argparse
import csv
import json
from math import sqrt
from pathlib import Path
from fractions import Fraction as Q
import apparatus
import clock_study
import ratio_replay
from replay import np, require


def recover(pixels, pitch_mm=None):
    px=sorted(set((Q(str(x)),Q(str(y))) for x,y in pixels))
    if len(px)<2:
        raise ValueError("need a nontrivial image")
    r2=max(x*x+y*y for x,y in px)
    pitch=Q(str(pitch_mm)) if pitch_mm is not None else Q(round(6.e8/sqrt(float(r2))),10**8)
    require(pitch>0,"invalid spatial scale")
    pts=[(x*pitch,y*pitch) for x,y in px]
    limit2=r2*pitch**2
    initial=ratio_replay.select(pts)[0]
    start=np.array(initial["turns_then_static"])
    static=apparatus.candidate(pts,pitch,limit2,start,False)
    clocks=clock_study.assess(pts,pitch,limit2,start)
    winner=clocks["trials"][clocks["selected"]]
    k=sorted(map(Q,start[:2]),key=abs)
    best="constant" if (static["pass_5pct"] or
                        (not winner["pass_5pct"] and static["h_px"][1]<winner["h_px"][1])) else "clock"
    return dict(points=len(px),model_mm_per_pixel=str(pitch),
                scale_source="provided" if pitch_mm is not None else "6 mm design radius",
                signed_mean_turn_ratio=str(k[1]/k[0]),constant=static,clocks=clocks,
                selected_family=best,pass_5pct=static["pass_5pct"] or winner["pass_5pct"],
                status="compatible" if static["pass_5pct"] or winner["pass_5pct"] else "unresolved")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv",type=Path)
    ap.add_argument("--pitch-mm")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():
        ap.error("choose an unused output path")
    with args.csv.open(encoding="utf-8-sig",newline="") as source:
        results=recover([(r["x_px"],r["y_px"]) for r in csv.DictReader(source)],args.pitch_mm)
    with args.output.open("x",encoding="utf-8") as out:
        json.dump(results,out,indent=1,sort_keys=True,allow_nan=False)
    print("Mean ratio",results["signed_mean_turn_ratio"],"5 percent",results["status"])
