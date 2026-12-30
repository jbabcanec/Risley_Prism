"""Interactive comparisons for experimental plots and translated camera images."""
from . import register as reg
from . import profile as p
from . import rotation
from .external import panels
from . import redraw
from .profile import HERE,DEST,Q,Image,json,Path,recover
from research.full18.blind_shape_2026_12_22 import see
import argparse,webbrowser
from datetime import datetime

F=HERE/"direct"


def write(records,path):
    see.render(records,path)
    s=path.read_text(encoding="utf-8")
    s=s.replace('Wedge · Pattern recovery','Wedge · Field tests')
    s=s.replace('>Pattern recovery<','>Field tests<')
    s=s.replace('(runs.length>1?(i<12?"Drawing ":"Control "):"")+r.tag','r.tag')
    s=s.replace('(runs.length>1?"Synthetic drawing":"Imported drawing")','r.source')
    s=s.replace('layers(!j?"in":"both")', '''$("status").textContent=r.status;
 $("why").textContent=r.explanation;
 $("count").textContent=j?j.count+(j.count===1?" wedge":" wedges"):"Unresolved";
 $("save").hidden=!j;
 if(!d.image.calibrated)$("cal").textContent="Design scale "+(1000*r.scale).toFixed(2)+" µm/px";
 layers(!j?"in":"both")''')
    s=s.replace('Minimum count assumes a centered, normal beam, a known optical origin and a complete repeating scan. Different hardware can draw the same pattern. Positions alone do not determine speed or direction of travel.',
                'Minimum counts require a centered normal beam, fixed optical origin and complete motor cycle. Design-only results use an estimated origin. The reference drawing can contain printing marks and gaps. Source hardware and absolute speeds are not identified.')
    s=s.replace('grid-template-columns:repeat(16,1fr)','grid-template-columns:repeat(7,1fr)')
    s=s.replace('grid-template-columns:repeat(8,1fr)','grid-template-columns:repeat(7,1fr)')
    s=s.replace('font:11px Consolas','font:12px Consolas')
    if len(records)>14:
        s=s.replace('</style>','''
#casebar strong {grid-column:1/-1;font-size:14px;line-height:1.5;margin:14px 0 3px}
</style>''')
        s=s.replace(' const im=document.createElement("img");im.src=r.thumb;', '''
 const title={0:"Published experimental traces · 9 of 12 verified at 5% of radius",
              12:"Reprocessed traces · same subjects as D4 and T4",
              14:"Simulated camera · 12 of 12 verified within three pixels after isolated pixel removal"}[i];
 if(title){
   const h=document.createElement("strong");h.textContent=title;$("casebar").append(h)
 }
 const im=document.createElement("img");im.src=r.thumb;''')
    path.write_text(s,encoding="utf-8")


def panel(tag):
    source={"D":"Duma & Dimb · Fig. 12","S":"Schitea et al. · Fig. 9",
            "T":"Thorlabs · Fig. 10"}[tag[0]]
    extra=tag=="T4b"
    if tag.startswith("T"):
        idx=int(tag[1])
        pic=redraw.OUT/"T4.png" if extra else DEST/f"panel{idx}.png"
        info=json.loads((DEST/f"panel{idx}_calibration.json").read_text())
        a,m=recover.image_points(pic,mm_per_pixel=info["scale"],origin=info["origin"])
        e=next(e for mode,e,_ in p.conditions(a,m) if mode=="five_percent")
    else:
        pic=panels.HERE/(tag+".png")
        a,c=panels.source(tag)
        _,m=recover.image_points(pic,mm_per_pixel=c["scale"],origin=c["origin"])
        m["calibrated"]=False
        e=Q(3,10)
    path=redraw.OUT/"T4_five_percent.json" if extra else F/(tag+"_5pc_10.json")
    proof=json.loads(path.read_text())
    ratio=rotation.RATIOS[tag[:2]]
    hit=bool(proof)
    if hit:
        assert proof["status"]=="MINIMUM" and recover.verify(a,e,proof)
        v=proof["witness"]["path"]["turns"]
        t=sorted([q for q in v if q],key=abs)
        assert t[1]==ratio*t[0]
    else:
        proof=dict(upper_count=None,lower_count=1,witness=None,exclusion=None,status="UNKNOWN",
                   epsilon_mm=str(e))
    proof["image"]=m
    notes={
        "D3":"The reported 1 to 8 ratio would force sevenfold symmetry. This mask requires more than 13.656 px of error for that family.",
        "D4":"A row of dotted axis ink survived the first extraction. Compare the corrected mask in D4c.",
        "D4c":"Follow-up only. Correcting the printed axis by one pixel removed stray ink. This is the same subject as D4.",
        "T4":"An extra printed line crosses the top lobe. The measured marker sequence appears twice. Compare the separate redraw in T4b.",
        "T4b":"Follow-up only. A single pass through the measured centers was joined in source order. This is a new target, derived from T4.",
    }
    note=notes.get(tag,"The strict three-pixel test did not verify a reconstruction. This view uses the wider tolerance.")
    z=see.record(pic,proof,tag,note)
    result="The full path is verified and one wedge is excluded." if hit else "The two-wedge search did not verify a design."
    z.update(source=source,status="Follow-up · 5% of radius" if tag in ("D4c","T4b")
             else "5% of radius · up to 10 turns",
             explanation=f"Published ratio 1 to {ratio:+d}. {result}")
    return z


def gallery():
    from . import holdout
    from tempfile import TemporaryDirectory
    tags=["D1","D2","D3","D4","S1","S2","S3","S4","T1","T2","T3","T4","D4c","T4b"]
    records=[panel(t) for t in tags]
    with TemporaryDirectory() as temp:
        for tag,img,turns in holdout.cases():
            src=holdout.HERE/(tag+".png")
            if img.tobytes()!=Image.open(src).tobytes():
                raise ValueError("changed camera image")
            receipt=json.loads(src.with_suffix(".json").read_text())
            entry=registered(src,receipt,Path(temp)/(tag+".png"))
            estimated=[v for v in receipt["path"]["turns"] if v]
            if not any(sorted(estimated)==sorted(s*t for t in turns) for s in (-1,1)):
                raise ValueError("changed prediction")
            entry.update(tag=tag.upper(),source="Simulated camera",
                         status="Simulation · estimated center",
                         explanation=f"Generated with {len(turns)} active wedge{'s' if len(turns)>1 else ''}. The design matches the signed turn set up to reversal and ordering. Minimum over all centers remains untested.")
            records.append(entry)
    write(records,HERE/"Field_Tests.html")


def registered(path,receipt,png):
    if not reg.verify(path,receipt):
        raise ValueError("registration proof failed replay")
    pixels,selection=reg.observe(path,receipt["drop_single"])
    with Image.open(path) as img:
        mask=Image.new("L",img.size,255)
    for x,y in pixels:
        mask.putpixel((int(x),int(-y)),0)
    mask.save(png)
    pts,meta=recover.image_points(png,mm_per_pixel=receipt["scale"],origin=receipt["origin_xy_px"])
    meta["calibrated"]=False
    count=sum(bool(t) for t in receipt["path"]["turns"])
    design=dict(count=count,hardware=receipt["hardware"],period_s=receipt["period"],path=receipt["path"])
    d=dict(format=recover.FORMAT,model=recover.MODEL,lower_count=1,upper_count=count,
           status="FEASIBLE" if count>1 else "MINIMUM",exclusion=None,image=meta,
           witness=design,epsilon_mm=str(Q(receipt["eps_px"])*Q(receipt["scale"])))
    x,y=[float(Q(t)) for t in receipt["origin_xy_px"]]
    entry=see.record(png,d,path.name,
        f"Isolated pixels removed {len(selection['omitted_xy'])} · Pixels added by reapplying the threshold {selection['added']}. Bounds apply to the displayed mask.")
    entry.update(status="Verified design · estimated center",source="Imported drawing",
        explanation=f"Optical center estimated at ({x:.2f}, {y:.2f}) pixels from the upper left. The wedge count describes this working design. The original instrument may differ.")
    return entry


def scan(path,clean,folder,launch):
    stamp=datetime.now().strftime("aligned_%Y%m%d_%H%M%S_%f")
    folder.mkdir(exist_ok=True,parents=True)
    receipt=reg.solve(path,drop_single=clean)
    (folder/(stamp+".json")).write_text(json.dumps(receipt,indent=1),encoding="utf-8")
    if receipt["status"]!="DESIGN":
        print("No verified fit. This can happen with partial, very thick or disconnected strokes.")
        return 3
    entry=registered(path,receipt,folder/(stamp+"_foreground.png"))
    html=folder/(stamp+".html")
    write([entry],html)
    print(html)
    if launch:
        webbrowser.open(html.resolve().as_uri())
    return 0


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path,nargs="?")
    ap.add_argument("--output",type=Path,default=HERE/"my_scans")
    ap.add_argument("--drop-single",action="store_true")
    ap.add_argument("--no-open",action="store_true")
    ap.add_argument("--gallery",action="store_true")
    opts=ap.parse_args()
    if opts.gallery:
        gallery()
    else:
        if opts.path is None:
            from tkinter import Tk,filedialog,messagebox
            top=Tk()
            top.withdraw()
            fn=filedialog.askopenfilename(title="Select a complete scan on a plain background",
               filetypes=[("Pattern","*.png *.jpg *.jpeg *.bmp *.tif *.webp")])
            if not fn:
                raise SystemExit(0)
            opts.path=Path(fn)
            opts.drop_single=messagebox.askyesno("Isolated pixels",
               "Ignore isolated pixels with no foreground neighbors? The result will show the exact mask tested.",default="no")
            top.destroy()
        raise SystemExit(scan(opts.path,opts.drop_single,opts.output,not opts.no_open))
