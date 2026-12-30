"""Exact-pixel contact sheet of the 24 simulated camera tests and checked designs.

Run from the repository root with
python -B -m research.full18.window_inverse_2026_12_22.gallery

The path is resampled for display only. Every caption uses the continuous
certificate, never an estimate from the plotted polyline. No solver search.
"""
from fractions import Fraction as Q
from io import BytesIO
from math import ceil
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from scipy.spatial import cKDTree
from . import camera_battery as camera, inverse, propose
from research.full18.blind_shape_2026_12_22.recover import image_points
from research.full18.realizability_2026_12_22.engine.fit import forward

HERE=Path(__file__).resolve().parent
OUT=HERE/"Camera_Audit.png"
SIZE=513
COLS=6
ROWS=4
MARGIN=76
GAP=38
TOP=321
CAPTION=125
FOOT=186
WIDTH=2*MARGIN+COLS*SIZE+(COLS-1)*GAP
HEIGHT=TOP+ROWS*(SIZE+CAPTION)+FOOT
BG="#14191e"
INK="#f2f5f4"
GRAY="#bbc5cc"
MUTED="#98a7b3"
ORANGE="#ff872d"
TEAL="#79dfce"
SKY="#b8ceff"
LINE="#38434b"
STATUS={"MINIMUM":("Minimum",TEAL),"FEASIBLE":("Design only",SKY),"UNKNOWN":("Unresolved",GRAY)}


def _font(size,weight="regular"):
    face={"regular":"segoeui.ttf","strong":"seguisb.ttf","bold":"segoeuib.ttf"}[weight]
    for item in (Path("C:/Windows/Fonts")/face,
                 Path("/usr/share/fonts/truetype/dejavu")/("DejaVuSans.ttf" if weight=="regular" else "DejaVuSans-Bold.ttf")):
        if item.exists():
            return ImageFont.truetype(str(item),size)
    raise OSError("Requires Segoe UI or DejaVu Sans")


def _panel(raw,pitch,record):
    """Return original raster, optionally with an anti-aliased orange polyline."""
    buf=BytesIO()
    raw.save(buf,format="PNG")
    buf.seek(0)
    points,meta=image_points(buf,mm_per_pixel=str(pitch))
    prediction=record["prediction"]
    d=prediction["result"]
    if raw.size!=(SIZE,SIZE) or meta!=prediction["image"] or Q(d["epsilon_mm"])!=3*pitch:
        raise ValueError("different calibration or foreground")
    if d["witness"] is not None or d["exclusion"] is not None:
        if not inverse.verify(points,3*pitch,d):
            raise ValueError("failed replay of reported result")
    if record["generator"] is not None and not propose.check(points,3*pitch,record["generator"]):
        raise ValueError("failed replay of source design")
    view=raw.convert("RGB")
    w=d["witness"]
    if w is None:
        if d["status"]!="UNKNOWN":
            raise ValueError("invalid missing scanner")
        return view,None
    if w["kind"]!="continuous_v1":
        raise ValueError("a continuous optical design is required")
    # The source settings are deliberately never used to generate an overlay.
    x=np.array([float(Q(v)) for v in w["settings"]])
    shift=np.array([float(Q(v)) for v in w["translation_mm"]])
    end=float(Q(w["duration_s"]))
    origin=np.array([float(Q(v)) for v in meta["origin_px"]])
    # Camera x increases right. Camera y increases down. Sensor coordinates
    # are measured at pixel centers, so (0,0) mm maps to (256,256) px.
    path=forward(x,np.linspace(0.,end,32769))
    xy=(path+shift)*[1,-1]/float(pitch)+origin
    if not np.all(np.isfinite(xy)) or xy.min()<0 or xy.max()>SIZE-1:
        raise ValueError("invalid plotted path")
    # Verify the display transform directly on the raw thresholded raster,
    # independent of the conversion from screen mm to the plotted pixels.
    sensor=np.asarray(raw,dtype=int)
    background=np.median(np.r_[sensor[0],sensor[-1],sensor[:,0],sensor[:,-1]])
    rows,cols=np.where(abs(sensor-background)>=meta["contrast"])
    dots=np.column_stack([cols,rows])
    certificate=Q(w["upper_mm"])/pitch
    # Sampling check is diagnostic. The interval receipt gave the proof.
    gap=np.linalg.norm(np.diff(xy,axis=0),axis=1).max()
    if (cKDTree(dots).query(xy)[0].max()>float(certificate)+1.e-6 or
            cKDTree(xy).query(dots)[0].max()>float(certificate)+gap+1.e-6):
        raise ArithmeticError("overlay differs from calibrated optical reconstruction")
    ss=6
    coord=np.rint(ss*xy+(ss-1)/2).astype(int)
    coord=coord[np.r_[True,np.any(np.diff(coord,axis=0),axis=1)]]
    stroke=Image.new("L",(ss*SIZE,)*2,0)
    ImageDraw.Draw(stroke).line(list(map(tuple,coord.tolist())),fill=255,width=9,joint="curve")
    alpha=stroke.resize((SIZE,SIZE),Image.Resampling.LANCZOS)
    view.paste(ORANGE,(0,0,SIZE,SIZE),alpha)
    return view,ceil(certificate*100)/100


def generate():
    saved=json.loads(camera.SCORES.read_text(encoding="utf-8"))
    records=saved["records"]
    if saved["seed"]!=camera.SEED or len(records)!=COLS*ROWS or camera.SIZE!=len(records):
        raise ValueError("wrong camera battery")
    counts={k:sum(r["prediction"]["result"]["status"]==k for r in records) for k in STATUS}
    solved=counts["MINIMUM"]+counts["FEASIBLE"]
    canvas=Image.new("RGB",(WIDTH,HEIGHT),BG)
    draw=ImageDraw.Draw(canvas)
    fonts={}
    def write(x,y,value,size,color=INK,weight="regular",right=False):
        key=(size,weight)
        if key not in fonts:
            fonts[key]=_font(*key)
        draw.text((x,y),value,fill=color,font=fonts[key],anchor="rm" if right else "lm")
    def rule(y):
        draw.line((MARGIN,y,WIDTH-MARGIN,y),fill=LINE,width=2)
    def swatch(x,y,label,color):
        draw.line((x,y,x+61,y),fill=color,width=6)
        write(x+80,y,label,36,INK)
    write(MARGIN,55,"WEDGE    /    SIMULATED CAMERA TEST",31,TEAL,"strong")
    write(MARGIN-4,139,"Reconstructing finite scans",82,INK,"strong")
    totals=[(solved,"Verified designs",INK),(counts["MINIMUM"],"Proved minima",TEAL),
            (counts["FEASIBLE"],"Design only",SKY),(counts["UNKNOWN"],"Unresolved",GRAY)]
    for j,(n,label,color) in enumerate(totals):
        left=WIDTH-MARGIN-4*345+j*345
        draw.line((left,50,left,166),fill=LINE,width=2)
        write(left+34,79,f"{n} / {len(records)}" if not j else str(n),57,color,"strong")
        write(left+34,145,label,32,GRAY)
    rule(206)
    swatch(MARGIN,261,"Simulated sensor pixels","#d3d3d3")
    swatch(MARGIN+546,261,"Reconstructed path",ORANGE)
    write(WIDTH-MARGIN,261,"513 × 513 pixels per frame     ·     3 px tolerance in both directions     ·     No timestamps",35,GRAY,right=True)
    mismatches=[]
    shown=0
    for i,(im,pitch,_,_,meta) in enumerate(camera.generate()):
        row,col=divmod(i,COLS)
        rec=records[i]
        if rec["subject"]!=i or any(rec[key]!=val for key,val in meta.items()):
            raise ValueError("regenerated camera image differs from the score file")
        panel,bound=_panel(im,pitch,rec)
        x=MARGIN+col*(SIZE+GAP)
        y=TOP+row*(SIZE+CAPTION)
        # No stretching, resampling, brightness change or crop of source pixels.
        canvas.paste(panel,(x,y))
        shown+=1
        d=rec["prediction"]["result"]
        source=rec["original_count"]
        title,color=STATUS[d["status"]]
        if bound is not None:
            title+=f"  {d['upper_count']}"
            if d["upper_count"]!=source:
                mismatches.append((i,source,d["upper_count"]))
        baseline=y+SIZE+34
        write(x,baseline,f"{i:02d}",31,MUTED,"strong")
        write(x+65,baseline,f"Source  {source}",32,INK,"strong")
        write(x+SIZE,baseline,title,32,color,"strong",right=True)
        write(x,baseline+43,f"{1000*float(pitch):.2f} µm/px",26,MUTED)
        if bound is not None:
            write(x+SIZE,baseline+43,f"≤ {bound:.2f} px",26,GRAY,right=True)
    if shown!=len(records):
        raise ValueError("missing frames")
    y=HEIGHT-FOOT
    rule(y)
    write(MARGIN,y+52,"Source gives the simulated wedge count. A minimum rules out every smaller positive count. Design only leaves smaller counts open.",34,INK)
    note="Bounds cover the entire path and all foreground pixel centers. Unresolved means the search found no verified design."
    if len(mismatches)==1:
        i,n,m=mismatches[0]
        note+=f"   Frame {i:02d} used {n} wedges and can be reproduced with {m}."
    write(MARGIN,y+116,note,32,GRAY)
    canvas.save(OUT,dpi=(180,180))
    return OUT


if __name__=="__main__":
    print(generate())
