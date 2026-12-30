"""Regenerate both offline camera displays from frozen results, without fitting.

Use --check to compare replayed data to the HTML and re-render the chart in
memory. The PNGs embedded in the HTML are the camera generator's originals.
"""
from . import battery as b
from research.full18.geometric_inverse_2026_12_22 import field
import argparse,base64,io,json,math
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parent
HTML=ROOT/"Camera.html"
CHART=ROOT/"Camera.png"
GROUPS=("camera","fresh")


def interval(a,pitch):
    return [math.floor(Q(a[0])*100/pitch)/100,math.ceil(Q(a[1])*100/pitch)/100]


def candidate(out):
    """Display the verified witness, or the best sampled proposal on a miss."""
    w=out["result"]["witness"]
    if w:
        x=list(map(Q,w["settings"]))
        t=Q(w["duration_s"])
        x[:3]=[q*t for q in x[:3]]
        shift=tuple(map(Q,w["translation_mm"]))
        return tuple(x),shift,int(w["count"]),float(t)
    if not out["proposals"]:
        raise ValueError("no proposed path")
    key,a=min(out["proposals"].items(),key=lambda item:item[1]["score"])
    x=tuple(map(field.number,a["x"]))
    return x,tuple(map(field.number,a["shift"])),int(key),max(1,math.ceil(max(map(abs,x[:3]))*Q(2,7)))


def frame(item,row):
    meta,(path,s),_,_=item
    if meta!=row["meta"]:
        raise ArithmeticError("regenerated frame changed")
    p,e,m=b.inverse.input_data(path,None,s)
    pitch=Q(s)
    out=row["out"]
    result=out["result"]
    if m!=out["image"] or e!=3*pitch or Q(result["epsilon_mm"])!=e:
        raise ArithmeticError("camera calibration changed")
    if (b.inverse._setup(p,e)[2]["input_sha256"]!=result["input_sha256"] or
            (result["witness"] or result["exclusion"]) and not b.recover.verify(p,e,m,out)):
        raise ArithmeticError("frozen result failed replay")
    x,shift,k,t=candidate(out)
    tol=pitch/40
    rec=field.measure(p,x,shift,tol=tol)
    poly,_,_,scale=field._polyline(x,tol,rec["bits"])
    ox,oy=map(Q,m["origin_px"])
    points=[int(ox+u/pitch)+int(oy-v/pitch)*b.camera.WIDTH for u,v in p]
    curve=np.array(poly,float)/float(scale)+np.array(shift,float)
    curve=curve*np.array([1.,-1.])/float(pitch)+np.array([float(ox),float(oy)])
    bands=[interval(rec[key],pitch) for key in
           ("hausdorff_mm","points_to_curve_mm","curve_to_points_mm","rms_points_mm")]
    if result["witness"]:
        if bands[0][0]>3:
            raise ArithmeticError("rounded error contradicts witness")
        for pair in bands:
            pair[1]=min(pair[1],3.)
    if not np.isfinite(curve).all():
        raise ArithmeticError("nonfinite drawing")
    return dict(id=meta["subject"],truth=meta["original_count"],k=k,pitch=float(pitch),
                eps=str(e),low=result["lower_count"],high=result["upper_count"],
                state=result["status"],bands=bands,microns=interval(rec["hausdorff_mm"],Q(1,1000)),
                x=list(map(float,x)),shift=list(map(float,shift)),
                duration=t,receipt=result,metric=rec,mask=points,curve=np.round(curve,3).tolist(),
                width=b.camera.WIDTH,png=base64.b64encode(path.read_bytes()).decode("ascii"))


def data():
    runs=[]
    digest=b.hashes()
    extra=json.loads((ROOT/"extended.json").read_text(encoding="utf-8"))["extensions"]
    for group in GROUPS:
        record=json.loads((ROOT/(group+".json")).read_text(encoding="utf-8"))
        if record["hashes"]!=digest or record["group"]!=group:
            raise ValueError("run source changed")
        with TemporaryDirectory() as tmp:
            rows=[]
            for pair in zip(b.inputs(group,tmp),record["rows"],strict=True):
                key=group+"_"+str(len(rows))
                if key in extra:
                    pair[1]["out"]=extra[key]
                rows.append(frame(*pair))
                if len(rows)%8==0:
                    print(group,len(rows),"replayed",flush=True)
            if len(rows)!=24:
                raise ValueError("incomplete group")
            runs.append(rows)
    if digest!=b.hashes():
        raise ArithmeticError("inputs changed")
    return runs


PAGE="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera scans · 48 simulated exposures</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f0f4f6;color:#162f42;font:15px/1.46 "Segoe UI",sans-serif}
main{max-width:1190px;margin:auto;padding:24px 3% 55px}h1{font:normal clamp(27px,3.4vw,43px)/1.1 Georgia,serif;margin:0 0 7px}
p,h2{margin:0}h2{font-size:18px}.muted,small{color:#506b7b}.head{display:flex;justify-content:space-between;gap:16px;align-items:center}
button,select{font:inherit;cursor:pointer;border:none;border-radius:6px;color:inherit;background:#e8eff3;padding:8px 11px;font-weight:600}
button:hover{background:#d6e4eb}button:focus-visible,select:focus-visible,canvas:focus-visible{outline:3px solid #c86a0f}
button[aria-pressed=true]{background:#15566a;color:white}
.group{display:flex;gap:4px;white-space:nowrap;background:#dbe6eb;border-radius:9px;padding:4px}
#summary{margin:17px 0 13px;display:flex;flex-wrap:wrap;gap:10px 24px;align-items:center}
#summary strong{font-size:21px;color:#14576a;margin-right:6px}
.layout{display:grid;grid-template-columns:1.17fr 1fr;background:white;overflow:hidden;border:1px solid #cfdae0;border-radius:14px}
.stage{display:flex;flex-direction:column;background:#102536;color:#d4e9f3;min-width:0}
.stage button{background:#1f3d51;font-size:14px;color:#e0eef6}.stage button:hover{background:#375769}.stage button[aria-pressed=true]{background:#d5edf3;color:#15384a}
.tabs,.bar{display:flex;gap:6px;align-items:center;flex-wrap:wrap;justify-content:center;padding:10px}
.bar{justify-content:space-between;font-size:13px}.bar b{color:#ffbe60}#zoom{display:inline-block;min-width:43px;text-align:center}
#canvas{display:block;flex:1;min-height:0;width:100%;aspect-ratio:1;touch-action:none;cursor:grab;outline-offset:-4px;background:#0c1013}
#canvas:active{cursor:grabbing}.side{padding:18px 20px;min-width:0}.row{display:flex;align-items:center;justify-content:space-between;gap:7px}
#nav{display:grid;grid-template-columns:repeat(8,1fr);gap:5px;margin:12px 0 7px}
#nav button{padding:6px 0;font-variant-numeric:tabular-nums;border-bottom:3px solid currentColor}
.minimum{background:#ddf1ea;color:#116855}.feasible{background:#e3edfb;color:#265da1}.unknown{background:#ffe6d9;color:#a33b16}
#nav button[aria-pressed=true]{background:#183a51;color:#fff;border-bottom-color:#f2a248}
.key{font-size:12px;display:flex;flex-wrap:wrap;gap:5px}.key span,#state{font-weight:650;padding:2px 6px;border-radius:4px}
#state{font-size:14px}#stateRow{margin:20px 0 9px}#detail{min-height:45px;font-size:14px}
.block{border-top:1px solid #dbe5e9;padding-top:12px;margin-top:14px}
#max{font-weight:650;letter-spacing:-.8px;font-size:30px}
.metric{margin-top:8px;font-size:14px}.metric strong,#max{font-variant-numeric:tabular-nums}
.track{height:5px;background:#e6eef0;margin-top:4px;border-radius:3px;overflow:hidden}.track div{height:100%;background:#268894}
#note{font-size:13px;line-height:1.4;color:#476475;margin-top:12px}
details{margin-top:13px;padding:14px 17px;background:white;border:1px solid #d0dce1;border-radius:10px}
summary{cursor:pointer;font-weight:600;font-size:16px}details p{margin:10px 0}table{border-collapse:collapse;width:100%;white-space:nowrap}th,td{text-align:right;border-bottom:1px solid #d7e2e6;padding:8px 12px}th:first-child,td:first-child{text-align:left}
#parameters{overflow:auto}#info{font-size:13px;margin-top:8px}
@media(max-width:920px){.head{display:block}.group{width:fit-content;margin-top:14px}.layout{grid-template-columns:1fr 1fr}.side{padding:12px}.tabs,.bar{padding:7px}.stage button{padding:8px;font-size:13px}.stage #canvas{aspect-ratio:auto;height:430px}}
@media(max-width:750px){main{padding:18px 3%}.layout{display:block}.stage #canvas{flex:none;height:auto;aspect-ratio:1}.head .muted{font-size:14px}#summary{font-size:13px;gap:4px 12px;margin:8px 0}#summary strong{font-size:17px}.tabs{gap:3px}.stage button{font-size:12px;padding:7px 6px}.bar{font-size:12px}.bar b{display:none}.group button{font-size:14px}.side{padding:13px}#max{font-size:26px}}
</style></head><body><main>
<div class="head"><div><h1>Can we reproduce the scan?</h1><p class="muted">48 simulated camera frames · No timestamps · Three-pixel tolerance</p></div>
<div class="group" id="groups"><button>Original 24</button><button>Held-out 24</button></div></div>
<div id="summary"></div><section class="layout">
<div class="stage"><div class="tabs" id="views"><button>Original</button><button>Mask</button><button>Model</button><button>Overlay</button></div>
<canvas id="canvas" tabindex="0" aria-label="Camera frame and reconstructed model"></canvas>
<div class="bar"><div><button id="minus" aria-label="Zoom out">−</button><span id="zoom"></span><button id="plus" aria-label="Zoom in">+</button> <button id="reset">Reset</button></div>
<b id="line">Orange · Snell path</b><span>Drag to pan</span></div></div>
<div class="side"><div class="row"><h2 id="title"></h2><div><button id="prev" aria-label="Previous frame">←</button> <button id="next" aria-label="Next frame">→</button></div></div>
<div id="nav" aria-label="Select a frame"></div><div class="key"><span class="minimum">Minimum proved</span><span class="feasible">Fit verified</span><span class="unknown">Unresolved</span></div>
<div id="stateRow" class="row"><b id="state"></b><span id="truth"></span></div>
<p id="detail"></p><div class="block"><div class="row"><strong>Two-way error</strong><span class="muted">Limit 3 px</span></div>
<div id="max" aria-live="polite"></div><div id="units" class="muted"></div><div id="metrics"></div></div>
<p id="note"></p></div></section>
<p id="info" class="muted"></p>
<details id="design"><summary>Scanner settings and evidence</summary>
<p id="type"></p><div id="parameters"></div><p id="lengths"></p><p id="launch"></p><p>Rates use one admissible duration. The drawing does not determine absolute speed or uniquely identify the generating scanner.</p>
<button id="save">Save settings and numerical evidence</button></details>
<details><summary>What the results establish</summary>
<p>Each simulated exposure uses one, two or three active rotating wedges. The simulation includes blur, a lighting gradient and noise. The solver sees only the thresholded foreground and pixel pitch. The generating count is shown for evaluation. Every frame is included.</p>
<p>Original shows the noisy image. Mask shows every selected pixel. Overlay draws the model over the original. Zoom and drag to inspect the alignment. The model line is a rendering of a continuous coupled Snell trajectory. Its visible width is chosen for readability.</p>
<p>The two-way Hausdorff error takes the larger of the worst foreground-to-path miss and the worst path-to-foreground miss. RMS averages squared distances from foreground centers to the path before taking the square root. Each interval covers numerical error across the full trajectory. Camera calibration and physical uncertainty are outside this bound.</p>
<p>A verified fit puts an upper bound on the number of active wedges needed. A proved minimum also rules out every smaller count at the same tolerance. An unresolved result means the search found no verified fit. It leaves open whether another scanner could work. For those frames the displayed proposal had the lowest sampled error among the saved attempts. Its measured error applies only to that proposal.</p>
<p>The separately recorded generating design is withheld from the blind search. Neither successful replication nor a proved minimum recovers a unique instrument. All values here refer to simulations.</p></details>
</main><script type="application/json" id="records">__DATA__</script><script>
"use strict";
const $=id=>document.getElementById(id),data=JSON.parse($("records").textContent);
const cv=$("canvas"),ctx=cv.getContext("2d"),img=new Image();
let cohort=0,id=0,view=3,zoom=1,pan=[0,0],drag=null,loaded=false;
const item=()=>data[cohort][id];
const fmt=(v,n=2)=>v.toFixed(n),band=q=>fmt(q[0])+"–"+fmt(q[1])+" px",tag=i=>String(i+1).padStart(2,"0");
const deg=q=>fmt(Math.atan(q)*180/Math.PI,4)+"°";
const marked=(el,n)=>Array.from(el.children).forEach((b,j)=>b.setAttribute("aria-pressed",String(j===n)));
const states={MINIMUM:"Minimum proved",FEASIBLE:"Fit verified",UNKNOWN:"Unresolved"};
function paint(){
 const w=cv.clientWidth,h=cv.clientHeight,r=item(),dpr=Math.min(devicePixelRatio||1,3);
 if(!w||!h)return;
 cv.width=Math.round(w*dpr);cv.height=Math.round(h*dpr);
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle="#0d151c";ctx.fillRect(0,0,w,h);
 const s=Math.min(w,h)/r.width*zoom;
 ctx.translate(w/2+pan[0]*s,h/2+pan[1]*s);ctx.scale(s,s);ctx.translate(-r.width/2,-r.width/2);
 ctx.beginPath();ctx.rect(0,0,r.width,r.width);ctx.clip();
 if((view===0||view===3)&&loaded){ctx.imageSmoothingEnabled=zoom<2;ctx.drawImage(img,0,0)}
 if(view===1){
   ctx.fillStyle="#8ae4e8";
   for(let p of r.mask)ctx.fillRect(p%r.width,Math.floor(p/r.width),1.02,1.02)
 }
 if(view>=2){
   ctx.beginPath();r.curve.forEach(([x,y],j)=>j?ctx.lineTo(x+.5,y+.5):ctx.moveTo(x+.5,y+.5));
   ctx.lineWidth=(view===2?2.25:1.5)/s;ctx.strokeStyle="#ffae38";ctx.lineJoin="round";ctx.stroke()
 }
 $("line").textContent=["Simulated exposure","Foreground centers","Orange · Snell path","Orange · Snell path"][view];
 $("zoom").textContent=fmt(zoom,zoom===1?0:1)+"×";marked($("views"),view)
}
function reset(){zoom=1;pan=[0,0];paint()}
function choose(){
 const g=data[cohort],r=item(),x=r.x;
 marked($("groups"),cohort);marked($("nav"),id);
 let total=g.filter(u=>u.high).length,minimum=g.filter(u=>u.state==="MINIMUM").length;
 $("summary").innerHTML=[[total+"/24","verified fits"],[minimum,"proved minima"],[24-total,"unresolved"],[g.filter(u=>u.high===u.truth).length,"fits match generating count"]].map(([v,k])=>"<span><strong>"+v+"</strong>"+k+"</span>").join("");
 for(let [i,z] of g.entries()){
   let b=$("nav").children[i];b.className=z.state.toLowerCase();
   b.title="Frame "+tag(i)+" · "+states[z.state];b.setAttribute("aria-label",b.title)
 }
 $("title").textContent=(cohort?"Held-out":"Original")+" · Frame "+tag(id);
 $("state").textContent=states[r.state];$("state").className=r.state.toLowerCase();
 $("truth").textContent="Generated with "+r.truth+" wedge"+(r.truth===1?"":"s");
 $("detail").textContent=r.state==="MINIMUM"?
  "The smallest verified design uses "+r.k+" active wedge"+(r.k===1?".":"s. Smaller counts are excluded.") :
  r.high?"A "+r.k+"-wedge scanner fits. The minimum lies between "+r.low+" and "+r.high+" active wedges.":
  "No fit was verified. This "+r.k+"-wedge proposal missed the target. At least "+r.low+" active wedges are needed.";
 $("max").textContent=band(r.bands[0]);
 $("units").textContent=fmt(r.microns[0])+"–"+fmt(r.microns[1])+" µm at the simulated scale";
 $("metrics").innerHTML=["Foreground to path","Path to foreground","Foreground RMS"].map((s,j)=>{
 let val=r.bands[j+1],w=100*val[1]/Math.max(3,r.bands[0][1]);
 return '<div class="metric"><div class="row"><span>'+s+'</span><strong>'+band(val)+'</strong></div><div class="track"><div style="width:'+w+'%"></div></div></div>'}).join("");
 $("note").textContent="Intervals cover the continuous model against all "+r.mask.length.toLocaleString("en-US")+" foreground centers. Bars share a scale up to "+fmt(Math.max(3,r.bands[0][1]))+" px.";
 $("info").textContent=r.width+" × "+r.width+" pixels   •   "+fmt(r.pitch*1000,3)+" µm per pixel   •   Three-pixel tolerance ≈ "+fmt(3*r.pitch*1000,3)+" µm   •   Overlay shows the orange model on the original image.";
 $("type").textContent=(r.high?"Verified design":"Unverified proposal")+" in physical slot order. Example duration "+fmt(r.duration,2)+" s.";
 $("parameters").innerHTML="<table><thead><tr><th>Slot</th><th>Signed turns</th><th>Wedge</th><th>Home</th><th>Index</th><th>Turns/s</th></tr></thead><tbody>"+[0,1,2].map(j=>"<tr>"+[j+1,fmt(x[j],5),deg(x[3+j]),fmt(360*x[6+j],3)+"°",fmt(x[9+j],6),fmt(x[j]/r.duration,5)].map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
 $("lengths").textContent="Screen "+fmt(x[12],4)+" mm   •   Gap "+fmt(x[13],4)+" mm   •   Launch angles "+deg(x[14])+" and "+deg(x[15]);
 $("launch").textContent="Source offsets ("+x.slice(16).map(v=>fmt(v,4)).join(", ")+") mm   •   Image shift ("+r.shift.map(v=>fmt(v,4)).join(", ")+") mm";
 cv.setAttribute("aria-label",$("title").textContent+". "+$("detail").textContent+" Two-way error "+band(r.bands[0]));
 loaded=false;img.onload=()=>{loaded=true;paint()};img.src="data:image/png;base64,"+r.png;reset()
}
for(let j=0;j<24;j++){let b=document.createElement("button");b.textContent=tag(j);b.onclick=()=>{id=j;choose()};$("nav").append(b)}
Array.from($("groups").children).forEach((b,j)=>b.onclick=()=>{cohort=j;choose()});
Array.from($("views").children).forEach((b,j)=>b.onclick=()=>{view=j;paint()});
$("prev").onclick=()=>{id=(id+23)%24;choose()};$("next").onclick=()=>{id=(id+1)%24;choose()};
function scale(f,x=cv.clientWidth/2,y=cv.clientHeight/2){
 let z=Math.max(1,Math.min(24,f*zoom));
 let step=item().width*(1/z-1/zoom)/Math.min(cv.clientWidth,cv.clientHeight);
 pan=[pan[0]+(x-cv.clientWidth/2)*step,pan[1]+(y-cv.clientHeight/2)*step];
 zoom=z;if(zoom===1)pan=[0,0];paint()
}
$("plus").onclick=()=>scale(1.5);$("minus").onclick=()=>scale(1/1.5);$("reset").onclick=reset;
cv.addEventListener("wheel",e=>{e.preventDefault();scale(e.deltaY<0?1.2:1/1.2,e.offsetX,e.offsetY)},{passive:false});
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,pan.slice()]};
cv.onpointermove=e=>{if(drag){let s=item().width/Math.min(cv.clientWidth,cv.clientHeight)/zoom;
 pan=[drag[2][0]+s*(e.clientX-drag[0]),drag[2][1]+s*(e.clientY-drag[1])];paint()}};
cv.onlostpointercapture=cv.onpointercancel=cv.onpointerup=()=>{drag=null};
cv.ondblclick=reset;
cv.onkeydown=e=>{let id={ArrowRight:"next",ArrowLeft:"prev","+":"plus","=":"plus","-":"minus",Home:"reset"}[e.key];if(id){$(id).click();e.preventDefault()}};
$("save").onclick=()=>{
 let r=item(),a=document.createElement("a");let chosen=cohort?"held_out":"original";
 a.download=chosen+"_"+tag(id)+".json";
 let payload={group:chosen,simulation_id:r.id,pitch_mm:r.pitch,epsilon_mm:r.eps,displayed_count:r.k,
   metric:r.metric,result:r.receipt,settings_order:"rates Hz, face slopes, phases in turns, refractive indices, screen mm, gap mm, beam slopes, beam offsets mm"};
 a.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
choose();new ResizeObserver(paint).observe(cv)
</script></body></html>"""


def chart(runs):
    """Both cohorts, all frames, grouped by the count used in simulation."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.lines import Line2D
    fig=Figure(figsize=(13.6,7.85),dpi=165,facecolor="white")
    FigureCanvasAgg(fig)
    navy="#173448"
    colors=dict(MINIMUM="#097765",FEASIBLE="#3268b1",UNKNOWN="#c24522")
    markers=dict(MINIMUM="o",FEASIBLE="s",UNKNOWN="X")
    rows=runs[0]+runs[1]
    n=sum(bool(q["high"]) for q in rows)
    proved=sum(q["state"]=="MINIMUM" for q in rows)
    fig.text(.072,.937,"Reconstructing 48 simulated camera scans",size=22,color=navy,weight="bold")
    fig.text(.073,.893,f"{n} verified fits at three pixels    /    {proved} proved minima    /    {48-n} unresolved",
             color="#385364",size=13)
    legend=[Line2D([],[],marker=markers[k],color=colors[k],markersize=7,linestyle="",label=lab)
            for k,lab in zip(colors,("Minimum proved","Fit verified","Unresolved"))]
    fig.legend(handles=legend,loc="upper right",bbox_to_anchor=(.978,.912),ncol=3,
               frameon=False,fontsize=10,handletextpad=.2,columnspacing=1.)
    ymin=min(.75,min(q["bands"][0][0] for q in rows)*.86)
    ymax=max(6.,max(q["bands"][0][1] for q in rows)*1.38)
    for j,group in enumerate(runs):
        a=fig.add_axes([.075,.535-j*.368,.894,.247])
        a.set_yscale("log")
        ticks=[v for v in (.5,1,2,3,5,10,20,50,100,200,400) if ymin<=v<=ymax]
        a.set_yticks(ticks,[str(v) for v in ticks])
        a.minorticks_off()
        a.set(xlim=(-.5,23.5),ylim=(ymin,ymax))
        a.axvspan(7.5,15.5,color="#f2f6f9",zorder=-3)
        a.axhspan(ymin,3,color="#e6f6f0",alpha=.68,zorder=-2)
        a.yaxis.grid(color="#d6e2e7",linewidth=.75)
        a.axhline(3,color="#355364",ls="--",lw=1.2,zorder=2)
        a.set_ylabel("Two-way error (px)",fontsize=10,color=navy,labelpad=10)
        for x in (7.5,15.5):
            a.axvline(x,color="#cfdee6",lw=1)
        ordered=sorted(group,key=lambda q:(q["truth"],q["id"]))
        for i,q in enumerate(ordered):
            lo,hi=q["bands"][0]
            state=q["state"]
            a.plot([i,i],[lo,hi],color=colors[state],lw=1.5)
            a.plot(i,hi,marker=markers[state],ms=8,mec="white",mew=.7,color=colors[state],zorder=4)
        a.set_xticks(range(24),[str(q["id"]+1).zfill(2) for q in ordered])
        a.tick_params(axis="both",length=0,pad=6,colors=navy,labelsize=9)
        for spine in a.spines.values():
            spine.set_visible(False)
        label=("Original" if not j else "Held-out")+" frames"
        hits=sum(bool(q["high"]) for q in group)
        count=sum(q["state"]=="MINIMUM" for q in group)
        fig.text(.074,.835-.368*j,label+"    ·    "+str(hits)+"/24 verified, "+str(count)+" minima",
                 color=navy,size=13,weight="bold")
        for i,head in enumerate(("One generating wedge","Two generating wedges","Three generating wedges")):
            a.text((i+.5)/3,1.048,head,transform=a.transAxes,ha="center",size=10,color="#425e70")
    fig.text(.073,.082,"Frame numbers match the viewer. Each point is the upper end of a continuous two-way error interval on a logarithmic scale.",
             color="#3b596a",size=10)
    fig.text(.073,.052,"For an unresolved frame the error applies to the displayed proposal only. A verified fit can use a different count from the generator.",
             color="#3b596a",size=10)
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=fig.dpi)
    return buf.getvalue()


def finish(runs,check):
    body=PAGE.replace("__DATA__",json.dumps(runs,separators=(",",":"),allow_nan=False))
    if check:
        if HTML.read_text(encoding="utf8")!=body or CHART.read_bytes()!=chart(runs):
            raise ArithmeticError("viewer or chart changed")
    else:
        HTML.write_text(body,encoding="utf8")
        CHART.write_bytes(chart(runs))
    print("Checked" if check else "Created",HTML.name,CHART.name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    finish(data(),parser.parse_args().check)


