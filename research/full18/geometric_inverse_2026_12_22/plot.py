"""Scientific chart of actual printed center positions and certified motions."""
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"

from math import ceil
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from fractions import Fraction as Q
from math import isqrt
from . import comparison,field
from .shape import snell

HERE=Path(__file__).resolve().parent
OUT=HERE/"Thorlabs.png"
RED="#cc4538"
TEAL="#006a80"
TEXT="#142e3d"
SUB="#465f6c"
RULE="#cbd9dc"
SHADE="#eef5f5"


def main(shared=False):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Segoe UI","DejaVu Sans"],
                         "axes.unicode_minus":True,"lines.solid_capstyle":"round"})
    fig=plt.figure(figsize=(12.7,14.0),dpi=172,facecolor="white")
    data=comparison.selected()
    card={row["panel"]:row for row in csv.DictReader((HERE/"Thorlabs.csv").read_text().splitlines())}
    stats=json.loads((HERE/"count_bands.json").read_text())["pooled"]["cloud"]
    if shared:
        one=json.loads((HERE/"common.json").read_text())["rows"]
        for i,col in enumerate(("rms_low_um","rms_high_um")):
            v=sum(z["cloud"]["unique_points"]*Q(z["cloud"]["rms_points_mm"][i])**2 for z in one.values())/stats["n"]
            stats[col]=(isqrt(int(v*10**12))+i)/1000
    def label(x,y,msg,size=11,col=TEXT,bold=False,ha="left"):
        fig.text(x,y,msg,va="center",ha=ha,fontsize=size,color=col,
                 fontweight="bold" if bold else "normal")
    def rule(y):
        fig.add_artist(Line2D((.04,.96),(y,y),color=RULE,lw=.75,transform=fig.transFigure))
    label(.04,.969,"RISLEY PRISMS     /     THORLABS FIGURE 10",10,TEAL,True)
    label(.04,.932,"One fixed scanner, four measured patterns" if shared else "Two wedges fitted separately to each drawing",24,TEXT,True)
    label(.04,.898,("Only the motor rates change   ·   Millimetres on both axes   ·   No timestamps or supplied speed ratios" if shared else
          "Same scale throughout   ·   Millimetres on both axes   ·   No timestamps, point order or supplied motor ratios"),11,SUB)
    for i,s in enumerate(("Printed spot centers","Two-wedge Snell fit","Overlay")):
        label(.146+.222*i,.855,s,12,[RED,TEAL,TEXT][i],True,"center")
    label(.741,.855,"Error in micrometres",12,TEXT,True)
    names=["Limaçon","Rose","Trifolium","Rose"]
    labels=["1 ∶ 2","1 ∶ 10","1 ∶ −2","1 ∶ −10"]
    for tag,p,_ in field.targets():
        if not tag.endswith("cloud"):
            continue
        i=int(tag[1])-1
        row=card[tag]
        cand=one[tag] if shared else data[tag][0]["2"]
        if shared:
            for col,name in (("rms_high_um","rms_points_mm"),("observed_to_path_high_um","points_to_curve_mm"),("path_to_observed_high_um","curve_to_points_mm")):
                row[col]=cand["cloud"][name][1]*1000
        points=np.asarray(p,float)
        model=snell.forward(cand["x"],np.linspace(0,1,32769))+np.array(cand["shift"])
        top=.834-.189*i
        rule(top)
        y=top-.094
        for j in range(3):
            xc=.146+.222*j
            ax=fig.add_axes([xc-.088,y-.0798,.176,.1596],aspect="equal")
            ax.set(xlim=(-3.5,3.5),ylim=(-3.5,3.5),xticks=[-3,0,3],yticks=[-3,0,3])
            ax.tick_params(labelsize=8,labelcolor=SUB,color=RULE,length=0,pad=2)
            for a in ax.spines.values():
                a.set_visible(False)
            ax.axvline(0,color=RULE,lw=.6)
            ax.axhline(0,color=RULE,lw=.6)
            if j in (1,2):
                ax.plot(*model.T,color=TEAL,lw=1.15 if j==1 else 1.20)
            if j in (0,2):
                area=8.6 if len(p)<200 else 3.1
                ax.scatter(*points.T,s=area*(.72 if j==2 else 1),color=RED,edgecolors="none",alpha=.95,zorder=3)
        label(.738,top-.027,f"{names[i]}    {labels[i]}",14,TEXT,True)
        label(.738,top-.049,f"{len(p):,} distinct spots",10,SUB)
        pairs=[("Spot RMS",row["rms_high_um"]),("Worst spot",row["observed_to_path_high_um"]),
               ("Worst path gap",row["path_to_observed_high_um"]),("Any path needs",row["any_continuous_path_floor_um"])]
        for j,(s,v) in enumerate(pairs):
            h=top-.08-.023*j
            val=(int(float(v)*10)/10 if j==3 else ceil(float(v)*10)/10)
            label(.738,h,s,10.5,SUB)
            label(.95,h,("≥ " if j==3 else "≤ ")+f"{val:.1f}",11,TEAL if not j else TEXT,j==0,"right")
    rule(.078)
    label(.04,.057,f"Across {stats['n']:,} distinct spot centers, pooled RMS distance to the curves is {stats['rms_low_um']:.2f}–{ceil(stats['rms_high_um']*100)/100:.2f} µm.",12,TEAL,True)
    label(.04,.034,"Worst spot measures from data to curve. Worst path gap measures from curve to the nearest recorded spot.",10,SUB)
    label(.04,.017,"Any path needs at least the stated two-way tolerance to connect the observations. All original spot centers are retained.",10,SUB)
    fig.savefig(HERE/"Shared_Scanner.png" if shared else OUT,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    main()
    main(True)
