"""Open a drawing, recover a scanner and display a self-contained result."""
import argparse
import base64
from datetime import datetime
from fractions import Fraction as Q
from io import BytesIO
import json
from pathlib import Path
import os
import webbrowser
from . import recover
from .recover import FIELDS

HERE = Path(__file__).resolve().parent


def record(path,d,tag,explanation=""):
    from PIL import Image, ImageDraw, ImageFilter
    # Match the selected foreground centers exactly. Discard source metadata.
    meta = d["image"]
    pts,_ = recover.image_points(path,mm_per_pixel=meta["mm_per_pixel"],
                                 origin=meta["origin_px"],threshold=meta["contrast"])
    if (d["witness"] or d["exclusion"]) and not recover.verify(pts,d["epsilon_mm"],d):
        raise ValueError("stored proof does not match image")
    scale = Q(meta["mm_per_pixel"])
    cx,cy = map(Q,meta["origin_px"])
    with Image.open(path) as original:
        dots = Image.new("1",original.size,0)
    ImageDraw.Draw(dots).point([(int(cx+x/scale),int(cy-y/scale)) for x,y in pts],1)
    raw = BytesIO()
    ink = Image.new("RGBA",dots.size,"#0C5B63")
    ink.putalpha(dots.convert("L"))
    ink.save(raw,format="PNG",optimize=True)
    # Zoom to the foreground for display only. Recenter and crop neither
    # coordinates nor pixels given to the solver or verifier.
    x0,y0,x1,y1=dots.getbbox()
    side=max(12,x1-x0,y1-y0)*1.19
    box=[(x0+x1-side)/2,(y0+y1-side)/2,side]
    pad=round(side)
    a,b=map(round,box[:2])
    alpha=dots.crop((a,b,a+pad,b+pad)).convert("L").resize((220,220))
    thumb=Image.new("RGBA",(220,220),"#0C5B63")
    thumb.putalpha(alpha.filter(ImageFilter.MaxFilter(5)))
    tiny=BytesIO()
    thumb.save(tiny,format="PNG",optimize=True)
    w = d["witness"]
    return dict(tag=tag,proof=d,scale=float(scale),cx=float(cx),cy=float(cy),box=box,
                thumb="data:image/png;base64,"+base64.b64encode(tiny.getvalue()).decode("ascii"),
                hardware=[float(Q(w["hardware"][k])) for k in FIELDS] if w else None,
                img="data:image/png;base64,"+base64.b64encode(raw.getvalue()).decode("ascii"),
                note=explanation)


def render(entries,destination):
    template=(HERE/"view.html").read_text(encoding="utf-8")
    payload=json.dumps(entries,ensure_ascii=True,separators=(",",":"),allow_nan=False)
    payload=payload.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    destination.write_text(template.replace("/*__RUNS__*/[]",payload),encoding="utf-8")


def gallery():
    items=[]
    notes=[
        "The generating pair rotated together. One wedge can reproduce the resulting circle.",
        "All three generating wedges rotated together. Their trace needs only one wedge.",
        "This three-wedge shape has a mirror axis. Radial components still rule out two wedges.",
        "The third wedge was sufficiently weak for two wedges to reproduce the pattern within tolerance.",
    ]
    for i in list(range(1,13))+list(range(101,105)):
        tag=f"p{i:03d}"
        root=HERE/"predictions"
        receipt=json.loads((root/(tag+"_image.json")).read_text(encoding="utf-8"))
        note=notes[i-101] if i>100 else ""
        items.append(record(root/(tag+".png"),receipt,tag.upper(),note))
    render(items,HERE/"Pattern_Recovery.html")


def run(path,folder,mm_per_pixel=None,origin=None,epsilon=None,threshold=None,cap=5):
    pts,meta=recover.image_points(path,mm_per_pixel=mm_per_pixel,origin=origin,threshold=threshold)
    e = 3*Q(meta["mm_per_pixel"]) if epsilon is None else Q(epsilon)
    d = recover.solve(pts,e,cap=cap)
    d["image"]=meta
    item = record(path,d,path.name)
    folder.mkdir(parents=True,exist_ok=True)
    prefix = "scan_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    html=folder/(prefix+".html")
    with html.with_suffix(".json").open("x",encoding="utf-8") as f:
        json.dump(d,f,indent=1)
        f.write("\n")
    render([item],html)
    return html


def main():
    for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[name]="1"
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",nargs="?",type=Path)
    ap.add_argument("--gallery",action="store_true",help="rebuild verified example gallery")
    ap.add_argument("--output",type=Path,default=HERE/"runs")
    ap.add_argument("--no-open",action="store_true")
    ap.add_argument("--mm-per-pixel")
    ap.add_argument("--origin",nargs=2)
    ap.add_argument("--threshold",type=int)
    ap.add_argument("--epsilon")
    ap.add_argument("--cap",type=int,default=5)
    a=ap.parse_args()
    if a.gallery:
        gallery()
        return
    path=a.path
    if path is None:
        from tkinter import Tk,filedialog
        root=Tk()
        root.withdraw()
        path=filedialog.askopenfilename(title="Choose a centered pattern on a plain background",
                filetypes=[("Pattern image","*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp")])
        root.destroy()
        if not path:
            return
        path=Path(path)
    print("Reading foreground pixels and testing one, two and three wedges...",flush=True)
    try:
        dest=run(path,a.output,a.mm_per_pixel,a.origin,a.epsilon,a.threshold,a.cap)
    except (TypeError,ArithmeticError,ValueError,OSError) as exc:
        ap.error(str(exc))
    print(dest)
    if not a.no_open:
        webbrowser.open(dest.resolve().as_uri())


if __name__=="__main__":
    main()
