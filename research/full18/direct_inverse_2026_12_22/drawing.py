"""Desktop and headless entry points for the coupled Snell drawing solver."""
import argparse
from fractions import Fraction as Q
import io,json,math,multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from PIL import Image,ImageDraw


def image_from(raw):
    """Match the solver's raster orientation and white alpha background."""
    with Image.open(io.BytesIO(raw)) as im:
        if im.format not in ("PNG","JPEG"):
            raise ValueError("Choose a PNG or JPEG scan.")
        bg=Image.new("RGBA",im.size,"white")
        bg.alpha_composite(im.convert("RGBA"))
        return bg.convert("RGB")


def parse(scale="",tolerance="",unit="px",contrast=""):
    def number(v,label):
        try:
            return Q(str(v).strip())
        except (ValueError,ZeroDivisionError):
            raise ValueError("Enter a decimal or fraction for "+label+".") from None
    s=number(scale,"calibration") if str(scale).strip() else None
    t=number(tolerance,"tolerance") if str(tolerance).strip() else None
    if s is not None and s<=0:
        raise ValueError("Calibration must be positive.")
    if t is not None and t<0:
        raise ValueError("Tolerance must be nonnegative.")
    if unit not in ("px","mm"):
        raise ValueError("Choose px or mm.")
    h=number(contrast,"contrast") if str(contrast).strip() else None
    if h is not None and (h.denominator!=1 or not 1<=h<=255):
        raise ValueError("Contrast must be an integer from 1 to 255.")
    return dict(scale=None if s is None else str(s),tol=t,unit=unit,
                threshold=int(h) if h is not None else None)


def _path(out):
    """A checked design always takes precedence over discovery scores."""
    r=out["result"]
    w=r["witness"]
    if w:
        x=list(map(Q,w["settings"]))
        duration=Q(w["duration_s"])
        x[:3]=[q*duration for q in x[:3]]
        shift=list(map(Q,w.get("translation_mm",w.get("translation"))))
        return x,shift,duration,w["count"],None
    if r["status"]=="UNKNOWN" and out["proposals"]:
        k,a=min(out["proposals"].items(),key=lambda kv:kv[1]["score"])
        x=list(map(float,a["x"]))
        return x,a["shift"],max(1,math.ceil(max(map(abs,x[:3]))/3.5)),int(k),a["score"]
    return None


def _display(out,points,verified):
    from research.full18.realizability_2026_12_22.engine.fit import forward
    import numpy as np
    m=out["image"]
    r=out["result"]
    w=r["witness"]
    pitch=Q(m["mm_per_pixel"])
    cx,cy=map(Q,m["origin_px"])
    use=_path(out)
    mask=[(int(cx+x/pitch),int(cy-y/pitch)) for x,y in points]
    curve=[]
    epsilon=Q(r["epsilon_mm"])
    calibrated=m["calibrated"]
    tip="Calibrated" if calibrated else "Normalized to 6 mm radius"
    notes=[f"{len(mask):,} foreground pixels   ·   Contrast {m['contrast']}",
           f"{tip}   ·   {float(pitch):.7g} mm/px",
           f"Tolerance {float(epsilon/pitch):.7g} px  ({float(epsilon):.7g} mm)"]
    if not calibrated:
        notes.append("Physical scale was not supplied. All lengths use an assumed scale.")
    status=r["status"]
    if status=="NO":
        title="Excluded through three wedges"
        notes.append("The replayed exclusion rules out 1, 2 and 3 active wedges at this tolerance.")
    elif status=="UNKNOWN":
        title="Unresolved"
        notes.append("No fit verified. Another design may work.")
        if verified and r["lower_count"]>1:
            notes.append(f"Proved lower bound of {r['lower_count']} active wedges.")
        if use:
            notes.append("Orange shows the best saved proposal only.")
    elif status=="MINIMUM":
        title=f"Proved minimum of {w['count']} wedge"+("s" if w["count"]!=1 else "")
        notes.append("Fit verified. No smaller active count works in the model.")
    else:
        title=f"Verified fit with {w['count']} wedges"
        notes.append(f"The minimum is between {r['lower_count']} and {r['upper_count']} active wedges.")
    if w:
        upper=Q(w.get("upper_mm",epsilon))
        notes.append(f"Two-way error ≤ {math.ceil(upper/pitch*1000)/1000:.3f} px over the complete path.")
    if use:
        x,shift,duration,k,score=use
        if score is not None:
            notes.append(f"Sampled error ≈ {score/float(pitch):.3f} px. This estimate is not a proof.")
        a=np.array(x,float)
        n=min(60001,max(1501,math.ceil(max(abs(a[:3]))*600)))
        y=forward(a,np.linspace(0.,1.,n))+np.array(shift,float)
        if np.isfinite(y).all():
            xy=y*[1/float(pitch),-1/float(pitch)]+[float(cx),float(cy)]
            curve=xy.tolist()
        else:
            notes.append("This proposal cannot be drawn because a ray failed.")
        notes.extend(["",("Verified design" if w else "Unverified proposal")+f"   ·   {k} active",
                 f"Example duration {float(duration):.6g} s"])
        for j in range(3):
            if a[3+j]==0 and a[9+j]==1:
                notes.append(f"Slot {j+1}   ·   Air")
                continue
            notes.extend([f"Slot {j+1}   ·   {math.degrees(math.atan(a[3+j])):.5f}°   ·   Index {a[9+j]:.6f}",
                f"Home {a[6+j]*360:+.3f}°   ·   {a[j]:+.5f} turns",
                f"Rate {a[j]/float(duration):+.6f} turns/s"])
        notes.extend(["",f"Screen {a[12]:.4f} mm   ·   Gap {a[13]:.4f} mm",
                 f"Beam slopes {a[14]:+.6f}, {a[15]:+.6f}",
                 f"Source ({a[16]:.5f}, {a[17]:.5f}) mm",
                 f"Shift ({float(shift[0]):.5f}, {float(shift[1]):.5f}) mm",
                 "","A drawing does not uniquely determine hardware or absolute speed."])
    if out.get("proposal_errors"):
        notes.append(f"{len(out['proposal_errors'])} numerical search attempts raised errors. See the exported record.")
    return dict(title=title,notes="\n".join(notes),out=out,mask=mask,curve=curve)


def solve_snapshot(raw,options,basic=False,workdir=None):
    """Fit exactly the image on view, even if the source path later changes."""
    from . import solver
    with TemporaryDirectory(dir=workdir) as tmp:
        suffix=".png" if raw.startswith(b"\x89PNG") else ".jpg"
        path=Path(tmp)/("scan"+suffix)
        path.write_bytes(raw)
        s,h=options["scale"],options["threshold"]
        p,default,m=solver.inverse.input_data(path,None,s,h)
        t=options["tol"]
        e=default if t is None else t*(Q(m["mm_per_pixel"]) if options["unit"]=="px" else 1)
        out=solver.run(path,eps=str(e),scale=s,threshold=h,extended=not basic)
        verified=solver.verify(p,e,m,out)
        r=out["result"]
        if (r["witness"] or r["exclusion"] or r["status"]!="UNKNOWN") and not verified:
            raise ArithmeticError("Evidence replay failed. The result cannot be used.")
        return _display(out,p,verified)


def save_new(path,view):
    body=json.dumps(view["out"],indent=1,allow_nan=False)
    with Path(path).open("x",encoding="utf8") as f:
        f.write(body+"\n")


def preview(image,size,view=None,mask=False,line=True,zoom=1.,pan=(.5,.5)):
    """Render at pixel centers. Zoom changes the viewport only."""
    w,h=image.size
    if view and mask:
        image=Image.new("RGB",image.size,"#10293b")
        ImageDraw.Draw(image).point(view["mask"],fill="#86e5e5")
    sx,sy=w/zoom,h/zoom
    left=max(0,min(w-sx,pan[0]*w-sx/2))
    top=max(0,min(h-sy,pan[1]*h-sy/2))
    scale=min(size[0]/w,size[1]/h)
    W,H=max(1,round(w*scale)),max(1,round(h*scale))
    interp=Image.Resampling.NEAREST if scale*zoom>2 else Image.Resampling.LANCZOS
    im=image.resize((W,H),interp,box=(left,top,min(w,left+sx),min(h,top+sy)))
    if view and line and view["curve"]:
        pts=[((x+.5-left)*W/sx,(y+.5-top)*H/sy) for x,y in view["curve"]]
        draw=ImageDraw.Draw(im)
        if max(x for x,_ in pts)-min(x for x,_ in pts)<.01 and max(y for _,y in pts)-min(y for _,y in pts)<.01:
            x,y=pts[0]
            draw.ellipse((x-3,y-3,x+3,y+3),fill="#ff942b")
        else:
            draw.line(pts,fill="#ff942b",width=2)
    return im


def _worker(pipe,*args):
    try:
        pipe.send((True,solve_snapshot(*args)))
    except Exception as exc:
        pipe.send((False,f"{type(exc).__name__} — {exc}"))
    finally:
        pipe.close()


def desktop(path=None,basic=False):
    import tkinter as tk
    from tkinter import ttk,filedialog,messagebox
    from PIL import ImageTk
    root=tk.Tk()
    root.title("Wedge   ·   Drawing recovery")
    root.geometry(f"{min(1120,root.winfo_screenwidth()-42)}x{min(740,root.winfo_screenheight()-90)}")
    root.minsize(820,550)
    state=dict(raw=None,image=None,view=None,worker=None,zoom=1.,pan=(.5,.5))
    title=tk.StringVar()
    status=tk.StringVar(value="Open a PNG or JPEG on a plain background.")
    line=tk.BooleanVar(value=True)
    mask=tk.BooleanVar(value=False)
    short=tk.BooleanVar(value=basic)
    scale=tk.StringVar()
    tol=tk.StringVar(value="3")
    units=tk.StringVar(value="px")
    level=tk.StringVar()
    style=ttk.Style(root)
    style.theme_use("clam")
    style.configure(".",font=("Segoe UI",10),background="#eef3f5",foreground="#16354a")
    style.configure("TButton",padding=(8,6))
    style.configure("Accent.TButton",background="#075f69",foreground="white",font=("Segoe UI",10,"bold"))
    style.map("Accent.TButton",background=[("disabled","#8dabae"),("active","#0b7481")])
    root.configure(bg="#eef3f5")
    header=ttk.Frame(root)
    header.pack(fill="x",padx=15,pady=12)
    ttk.Label(header,text="Drawing recovery",font=("Georgia",19)).pack(side="left",expand=True,anchor="w")
    ttk.Label(root,textvariable=status,width=60).pack(side="bottom",fill="x",padx=15,pady=10)
    side=ttk.Frame(root)
    side.pack(side="right",fill="y",padx=15)
    tools=ttk.Frame(root)
    tools.pack(side="bottom",fill="x",padx=15,pady=(6,0))
    stage=tk.Canvas(root,bg="#10293b",highlightthickness=0,cursor="fleur")
    stage.pack(fill="both",expand=True,padx=(15,0))
    side.columnconfigure(1,weight=1)
    side.rowconfigure(6,weight=1)
    controls=[]
    for i,(label,var) in enumerate([("Scale · mm/px",scale),("Tolerance",tol),("Contrast · 1 to 255",level)]):
        ttk.Label(side,text=label).grid(row=i,column=0,sticky="w",pady=6)
        box=ttk.Entry(side,textvariable=var,width=12)
        box.grid(row=i,column=1,sticky="ew",padx=6)
        controls.append(box)
    ttk.Label(side,text="Optional").grid(row=0,column=2,sticky="w")
    unitbox=ttk.Combobox(side,values=("px","mm"),textvariable=units,state="readonly",width=6)
    unitbox.grid(row=1,column=2,sticky="w")
    ttk.Label(side,text="Auto if blank").grid(row=2,column=2,sticky="w")
    quick=ttk.Checkbutton(side,text="Basic search only",variable=short)
    quick.grid(row=3,column=0,columnspan=3,pady=6,sticky="w")
    controls.append(quick)
    bar=ttk.Progressbar(side,mode="indeterminate")
    bar.grid(row=4,column=0,columnspan=3,sticky="ew")
    ttk.Label(side,textvariable=title,font=("Segoe UI",12,"bold")).grid(
        row=5,column=0,columnspan=3,pady=(12,6),sticky="w")
    notes=tk.Text(side,width=39,height=8,wrap="word",font=("Segoe UI",10),padx=11,pady=11,
                  relief="flat",background="white",foreground="#193c50",spacing3=4)
    scroll=ttk.Scrollbar(side,command=notes.yview)
    scroll.grid(row=6,column=3,sticky="ns")
    notes.configure(yscrollcommand=scroll.set)
    notes.grid(row=6,column=0,columnspan=3,sticky="nsew")

    def message(heading,text):
        title.set(heading)
        notes.configure(state="normal")
        notes.delete("1.0","end")
        notes.insert("1.0",text)
        notes.configure(state="disabled")
        notes.yview_moveto(0)

    def draw(*_):
        w,h=stage.winfo_width(),stage.winfo_height()
        if min(w,h)<2:
            return
        stage.delete("all")
        if state["image"] is None:
            stage.create_text(w/2,h/2,fill="#d8e8ec",font=("Segoe UI",13),text="Open a scan to begin")
            return
        pic=preview(state["image"],(w,h),state["view"],mask.get(),line.get(),state["zoom"],state["pan"])
        state["photo"]=ImageTk.PhotoImage(pic)
        stage.create_image(w/2,h/2,image=state["photo"])

    def zoom(factor):
        state["zoom"]=max(1.,min(16.,state["zoom"]*factor))
        if state["zoom"]==1:
            state["pan"]=(.5,.5)
        draw()

    def pan(e):
        if "photo" not in state or "drag" not in state:
            return
        x,y,c=state["drag"]
        t=state["zoom"]
        photo=state["photo"]
        state["pan"]=tuple(max(.5/t,min(1-.5/t,p-d/t)) for p,d in zip(
            c,((e.x-x)/photo.width(),(e.y-y)/photo.height())))
        draw()

    def clear(*_):
        state["view"]=None
        save.configure(state="disabled")
        message("Ready to recover" if state["image"] else "Choose a scan",
                "Use one trace on a plain background without axes or labels.\n\n"
                "Blank scale assumes a 6 mm outer radius. Blank tolerance uses three pixels.\n\n"
                "Full search tries partial and closed patterns with one to three active wedges. "
                "Basic skips the extra partial-cycle search.\n\n"
                "After recovery, compare the original with the foreground mask and orange path.")
        if state["image"]:
            status.set(state["path"].name+"   ·   Ready")
        draw()

    def select(filename=None):
        name=filename or filedialog.askopenfilename(
            title="Open scan",filetypes=[("PNG and JPEG","*.png *.jpg *.jpeg"),("All files","*")])
        if not name:
            return
        try:
            raw=Path(name).read_bytes()
            im=image_from(raw)
        except Exception as exc:
            messagebox.showerror("Cannot open scan",str(exc))
            return
        state.update(raw=raw,image=im,path=Path(name),zoom=1.,pan=(.5,.5))
        line.set(True)
        mask.set(False)
        recover.configure(state="normal")
        clear()

    def export():
        name=filedialog.asksaveasfilename(title="Save to a new file",defaultextension=".json",
            filetypes=[("JSON result","*.json")],initialfile=state["path"].stem+"-result.json",
            confirmoverwrite=False)
        if name:
            try:
                save_new(name,state["view"])
                status.set("Saved "+str(name))
            except FileExistsError:
                messagebox.showwarning("File exists","Choose a new filename. No file was overwritten.")
            except Exception as exc:
                messagebox.showerror("Cannot save result",str(exc))


    def lock(active):
        for w in controls+[opener,recover]:
            w.configure(state="disabled" if active else "normal")
        unitbox.configure(state="disabled" if active else "readonly")
        cancel.configure(state="normal" if active else "disabled")
        if active:
            bar.start(14)
        else:
            bar.stop()

    def release():
        state["pipe"].close()
        state["worker"].join(timeout=2)
        state["worker"]=None
        state["folder"].cleanup()
        lock(False)

    def stop():
        proc=state["worker"]
        if proc is not None:
            if proc.is_alive():
                proc.terminate()
            release()
            clear()
            status.set("Recovery stopped.")

    def poll(proc):
        if state["worker"] is not proc:
            return
        pipe=state["pipe"]
        if not pipe.poll() and proc.is_alive():
            status.set(f"{state['path'].name}   ·   Searching and checking evidence   ·   {int(time.monotonic()-state['start'])} s")
            root.after(150,poll,proc)
            return
        try:
            ok,value=pipe.recv()
        except (EOFError,OSError):
            ok,value=False,"The solver process stopped before returning a result."
        release()
        if ok:
            state["view"]=value
            message(value["title"],value["notes"])
            save.configure(state="normal")
            status.set(state["path"].name+"   ·   "+value["title"])
            draw()
        else:
            message("Recovery stopped",value)
            status.set("Check the image and settings, then try again.")

    def begin():
        try:
            options=parse(scale.get(),tol.get(),units.get(),level.get())
            ctx=mp.get_context("spawn")
            parent,child=ctx.Pipe(duplex=False)
            folder=TemporaryDirectory()
            proc=ctx.Process(target=_worker,args=(child,state["raw"],options,short.get(),folder.name),daemon=True)
            proc.start()
            child.close()
        except Exception as exc:
            messagebox.showerror("Cannot start recovery",str(exc))
            return
        clear()
        line.set(True)
        mask.set(False)
        state.update(worker=proc,pipe=parent,start=time.monotonic(),folder=folder)
        lock(True)
        message("Working","Searching from the geometry of the drawing and checking the resulting evidence.")
        poll(proc)

    def button(parent,text,cmd,**kw):
        widget=ttk.Button(parent,text=text,command=cmd,**kw)
        widget.pack(side="left",padx=(0,4))
        return widget

    opener=button(header,"Open image…",select)
    recover=button(header,"Recover",begin,style="Accent.TButton",state="disabled")
    cancel=button(header,"Stop",stop,state="disabled")
    save=button(header,"Save JSON…",export,state="disabled")
    button(tools,"−",lambda:zoom(.67),width=2)
    button(tools,"+",lambda:zoom(1.5),width=2)
    button(tools,"Reset",lambda:zoom(0),width=6)
    ttk.Checkbutton(tools,text="Mask",variable=mask,command=draw).pack(side="left",padx=5)
    ttk.Checkbutton(tools,text="Orange path",variable=line,command=draw).pack(side="left")
    stage.bind("<Configure>",draw)
    stage.bind("<MouseWheel>",lambda e:zoom(1.25 if e.delta>0 else .8))
    stage.bind("<Button-1>",lambda e:state.update(drag=(e.x,e.y,state["pan"])))
    stage.bind("<B1-Motion>",pan)
    stage.bind("<Double-Button-1>",lambda e:zoom(0))
    for var in (scale,tol,units,level,short):
        var.trace_add("write",clear)
    root.protocol("WM_DELETE_WINDOW",lambda:(stop(),root.destroy()))
    clear()
    if path:
        select(path)
    root.mainloop()


def main():
    mp.freeze_support()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path",nargs="?",type=Path)
    parser.add_argument("--basic",action="store_true",help="skip the additional partial-cycle search")
    args=parser.parse_args()
    desktop(args.path,args.basic)


if __name__=="__main__":
    main()


