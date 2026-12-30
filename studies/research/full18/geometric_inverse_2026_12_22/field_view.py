"""Rebuild the offline comparison from saved candidates with no new fitting.

All error labels use field.measure receipts. Display geometry uses the same
certified polygonal approximation with coordinates rounded to 10^-8 mm.
"""
from fractions import Fraction as Q
from hashlib import sha256
from math import ceil,floor,sqrt
from pathlib import Path
import argparse,json
import numpy as np
from scipy.spatial import cKDTree
from . import field as f, comparison as c

DEST=Path(__file__).with_name("Thorlabs.html")
LABELS=(("Limaçon","1 ∶ 2"),("Rose","1 ∶ 10"),("Trifolium","1 ∶ −2"),("Rose","1 ∶ −10"))


def distance(z):
    return [floor(Q(z[0])*10000)/10,ceil(Q(z[1])*10000)/10]


def vector(z):
    return np.round(np.asarray(z,dtype=float),8).tolist()


def score(rec,p,shape,S,*,verify,x,shift):
    """Find a display segment around a worst discrepancy, up to chord error."""
    if verify and not f.verify(p,x,shift,rec):
        raise ValueError("evidence failed to replay")
    pts=np.array(p,float)
    path=shape
    # Use the exact line segment envelope on the same directed dyadic path
    # to identify a maximising segment. Only the magnified location is rounded.
    xy=[tuple(int((z-b)*S) for z,b in zip(point,shift)) for point in p]
    u=np.array(path,float)/float(S)+np.array(shift,float)
    if rec["curve_to_points_mm"][1]>=rec["points_to_curve_mm"][1]:
        tree=f._tree([(a,b,a,b,(a,b)) for a,b in xy])
        j=max(range(len(path)-1),key=lambda j:f._chord_max(path[j],path[j+1],tree))
        test=np.linspace(u[j],u[j+1],2049)
        d,idx=cKDTree(pts).query(test)
        i=int(d.argmax())
        pt,curve=pts[idx[i]],test[i]
    else:
        nodes=[]
        for (a,b),(A,B) in zip(path,path[1:]):
            h,k=A-a,B-b
            nodes.append((min(a,A),min(b,B),max(a,A),max(b,B),(a,b,h,k,h*h+k*k)))
        tree=f._tree(nodes)
        idx=max(range(len(xy)),key=lambda j:f._ceil_sqrt(*f._segment2(*xy[j],tree)))
        pt=pts[idx]
        du=np.diff(u,axis=0)
        proj=((pt-u[:-1])*du).sum(axis=1)/np.maximum(1.e-32,(du*du).sum(axis=1))
        v=u[:-1]+proj.clip(0,1)[:,None]*du
        curve=v[np.argmin(np.linalg.norm(v-pt,axis=1))]
    if abs(float(np.linalg.norm(pt-curve))-sum(rec["hausdorff_mm"])*.5)>.0006:
        raise ArithmeticError("display gap inconsistent with certified interval")
    return dict(h=distance(rec["hausdorff_mm"]),r=distance(rec["rms_points_mm"]),
                a=distance(rec["points_to_curve_mm"]),b=distance(rec["curve_to_points_mm"]),
                gap=vector((pt,curve)))


def data(verify=False):
    if json.loads(c.SCORES.read_text(encoding="utf-8"))["hashes"]!=c.hashes():
        raise ValueError("changed comparison sources")
    targets={tag:(pts,pitch) for tag,pts,pitch in f.targets()}
    answers=c.selected()
    shared=json.loads(DEST.with_name("common.json").read_text(encoding="utf-8"))
    for name in ("common.py","comparison.json","measured.json"):
        if sha256(DEST.with_name(name).read_bytes().replace(b"\r\n",b"\n")).hexdigest()!=shared["hashes"][name]:
            raise ValueError("changed common fit sources")
    common=shared["rows"]
    base=common["T1_cloud"]
    panels=[]
    for j,(name,ratio) in enumerate(LABELS,1):
        panel=dict(name=name,ratio=ratio)
        for key,other in (("cloud","image"),("image","cloud")):
            tag=f"T{j}_{key}"
            pts,pitch=targets[tag]
            alt=targets[f"T{j}_{other}"][0]
            solutions,cross,meta=answers[tag]
            if key=="cloud":
                fixed=common[tag]
                if fixed["x"][2:]!=base["x"][2:] or fixed["shift"]!=base["shift"]:
                    raise ValueError("model varies across panels")
                solutions={**solutions,"shared":dict(fixed,proof=fixed["cloud"])}
            use={}
            for k,ans in solutions.items():
                proof=ans["proof"]
                x=tuple(map(f.number,ans["x"]))
                shift=tuple(map(f.number,ans["shift"]))
                path,pad,T,S=f._polyline(x,Q(proof["tol_mm"]),proof["bits"])
                if len(path)!=proof["segments"]+1 or proof["unique_points"]!=len(pts):
                    raise ValueError("changed path or target")
                row=dict(x=ans["x"],shift=ans["shift"],duration=float(T),
                         path=vector(np.array(path,float)/float(S)+np.array(shift,float)),
                         score=score(proof,pts,path,S,verify=verify,x=x,shift=shift),
                         receipt=proof)
                if k in ("2","shared"):
                    second=ans["image"] if k=="shared" else cross
                    row.update(cross=score(second,alt,path,S,verify=verify,x=x,shift=shift),
                               cross_receipt=second)
                if k=="shared":
                    panel["shared"]=row
                    continue
                use[k]=row
            if set(use)!={"1","2","3"}:
                raise ValueError("incomplete comparison")
            panel[key]=dict(rows=use,n=len(pts),pitch=float(pitch),
                            floor=sqrt(float(Q(meta["floor_squared_mm2"])))*1000,
                            allowance=float(Q(meta["eps"]))*1000)
            if key=="image":
                # All calibrated foreground centers form one integer grid.
                left=min(t[0] for t in pts)
                bottom=min(t[1] for t in pts)
                ij=[((a-left)/pitch,(b-bottom)/pitch) for a,b in pts]
                if any(u.denominator!=1 or v.denominator!=1 for u,v in ij):
                    raise ArithmeticError("off grid")
                panel[key].update(origin=[float(left),float(bottom)],
                                  ij=[int(t) for q in ij for t in q])
            else:
                panel[key]["points"]=vector(pts)
        print(j,name,"checked",flush=True)
        panels.append(panel)
    return panels


HTML="""<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Thorlabs scan comparison • Wedge</title>
<style>
:root{--ink:#142b3d;--muted:#536877;--panel:#102e46;--aqua:#68e1e8;--amber:#ffbf68;--inkpx:#bea9ff;--blue:#195571;--line:#cedcdf}
*{box-sizing:border-box}body{margin:0;background:#f2f6f6;color:var(--ink);font:15px/1.44 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1340px;margin:0 auto;padding:24px clamp(12px,3.5vw,50px) 50px}
header,.row,.graphbar,.bar,.title,.actions,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px}
.title{gap:16px;justify-content:flex-start}h1,h2,h3,p{margin:0}h1{font:500 clamp(27px,3vw,40px)/1.2 Cambria,Georgia,serif;letter-spacing:-.55px}
h2{font-size:20px;font-weight:620}h3{font-weight:600;font-size:15px}small,.small{font-size:13px;color:var(--muted)}button,a,summary{font:inherit;cursor:pointer;touch-action:manipulation}button{border:0;background:none;color:inherit;padding:0}button:focus-visible,summary:focus-visible,a:focus-visible,canvas:focus-visible{outline:3px solid #159ed0;outline-offset:3px}button:hover{filter:brightness(.94)}
.tagline{margin-top:4px;color:var(--muted)}header button{min-width:116px;color:#1c5e72;font-weight:600;text-decoration:underline;text-decoration-thickness:1px;text-underline-offset:4px}
nav{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));border:1px solid var(--line);background:white;margin:20px 0 16px;border-radius:12px;overflow:hidden}
nav button{display:flex;gap:14px;align-items:center;text-align:left;min-height:78px;padding:8px clamp(8px,1.8vw,28px);border-right:1px solid var(--line);position:relative}nav button:last-child{border:none}
nav button[aria-pressed=true]{color:#0e4762;background:#d9eef1;box-shadow:inset 0 -4px #1d7887}
nav button:hover{background:#e9f2f4}nav canvas{width:57px;height:57px;flex:none}
nav button strong{font-size:17px;font-weight:620}nav button small{display:block;margin-top:1px}nav button:focus-visible{outline-offset:-4px}
.layout{display:grid;grid-template-columns:minmax(0,1fr) minmax(345px,34%);background:#fff;border:1px solid var(--line);border-radius:14px;overflow:hidden}
.plot{background:var(--panel);color:#f2f7fc;display:flex;flex-direction:column;min-width:0}
.graphbar,.bar{padding:13px 20px;flex-wrap:wrap;gap:8px}.graphbar{border-bottom:1px solid #345269}.bar{border-top:1px solid #345269}
.legend{gap:15px;flex-wrap:wrap;justify-content:flex-start}.legend button{display:flex;align-items:center;gap:6px;font-size:14px;font-weight:500;color:#f9fbff;min-height:32px}
.legend button:before{content:"";width:10px;height:10px;border-radius:50%;background:var(--mark)}
.legend .px:before{border-radius:1px}.legend .ln:before{height:3px;width:17px;border-radius:2px}
.legend button[aria-pressed=false]{color:#adc1cf;text-decoration:line-through}.legend button[aria-pressed=false]:before{background:transparent;outline:1px solid var(--mark)}
.graphbar .grid{display:flex;gap:6px;align-items:center;font-size:13px;color:#c9dbe5}.grid input{accent-color:#77d5e5;width:15px;height:15px}
.stage{position:relative;min-height:400px;flex:1}#scene{display:block;width:100%;height:100%;touch-action:none;cursor:grab;position:absolute;inset:0}#scene:active{cursor:grabbing}
.actions{gap:6px;justify-content:flex-start}.actions button,.find{display:inline-flex;justify-content:center;align-items:center;line-height:1;background:#234861;border:1px solid #456880;padding:9px 11px;min-height:36px;min-width:36px;border-radius:7px;font-size:14px}
.actions .z{font-size:20px;padding:5px}.find{gap:7px;font-size:14px;border-color:#7f9cb0;color:white}.find[aria-pressed=true]{background:#f8e4be;color:#0e324b;border-color:#f8e4be}
#pos{font-size:13px;margin:auto;color:#b5c9d9}#zoom{min-width:52px;text-align:center;font-size:13px;color:white}
.side{padding:21px 23px;display:flex;flex-direction:column;gap:15px}
#scopeRow,#wedgesRow{grid-column:span 2}
#sharedNote{font-size:13px;color:#415d6a;margin-top:8px;line-height:1.35}
#sharedNote[hidden],#wedgesRow[hidden]{display:none}
#modeRow:has(+ [hidden]){grid-column:span 2}
label.lbl,.lbl{font-size:14px;color:var(--ink);font-weight:600;display:block;margin-bottom:7px}
.switch{display:flex;padding:3px;background:#edf2f4;border-radius:8px;gap:3px}
.switch button{border-radius:6px;flex:1;padding:8px 2px;font-weight:600;color:#415e70;font-size:14px;min-height:37px}
.switch button[aria-pressed=true]{color:#fff;background:#1b5871}.switch button:hover{background:#d9e5e9}
.switch button[aria-pressed=true]:hover{background:#1b5871}
.summary{padding-top:14px;border-top:1px solid var(--line)}
.number{display:flex;align-items:baseline;gap:6px;flex-wrap:wrap}
#range{font-size:clamp(26px,2.5vw,34px);font-weight:620;line-height:1.2;letter-spacing:-1px}
.unit{font-size:18px;color:var(--muted)}.meta{margin:5px 0 3px;font-size:13px;color:var(--muted)}
.bars{display:grid;gap:11px}.measure .row{font-size:14px;gap:8px;margin-bottom:5px}.measure strong{font-size:14px;font-weight:600}
.track{height:5px;overflow:hidden;background:#ebeff1;border-radius:5px}.track span{height:5px;display:block;border-radius:5px;background:#208691}
#ba{background:#177e89}#bb{background:#c7792c}#br{background:#658898}
#message{font-size:14px;color:#385568;line-height:1.38}
.compare{margin-top:auto;border-top:1px solid var(--line);padding-top:11px;font-size:13px;color:#415d6a}
#compare[hidden]{display:none}
.compare button{color:#115c76;font-weight:650;text-align:left;text-decoration:underline;text-underline-offset:3px;display:block;margin-top:6px}
.sources{font-size:13px;color:#486371;margin:12px 2px 20px}.facts{background:#fff;border:1px solid var(--line);border-radius:10px;margin-bottom:10px}
summary{padding:16px 21px;font-size:16px;font-weight:620}.content{padding:0 21px 20px}.content p{max-width:88ch;margin-bottom:10px}
.content a{color:var(--blue)}.tablebox{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin-bottom:15px;white-space:nowrap}td,th{padding:9px 14px 9px 5px;border-bottom:1px solid #dfebed;text-align:right}th{font-weight:600;color:#506574}
td:first-child,th:first-child{text-align:left}.content .numbers{display:grid;grid-template-columns:repeat(2,minmax(220px,1fr));gap:7px;margin-bottom:13px}
#save{color:var(--blue);font-weight:600;text-decoration:underline;text-underline-offset:3px}
@media(max-width:920px){.graphbar,.bar{padding:10px 12px}.side{padding:17px}.layout{grid-template-columns:minmax(0,1fr) 315px}.legend{gap:10px}#pos{display:none}nav button{gap:7px;padding:8px}nav canvas{width:44px;height:44px}nav button strong{font-size:15px}}
@media(max-width:740px){main{padding-top:15px}.layout{display:flex;flex-direction:column}.stage{min-height:0;height:clamp(280px,91vw,540px);flex:none}.side{display:grid;grid-template-columns:1fr 1fr;gap:13px}.summary,.bars,.compare,#message{grid-column:span 2}.switch button{font-size:13px}.legend button{font-size:13px}#range{font-size:29px}.tagline{font-size:13px}header button{display:none}nav{grid-template-columns:repeat(2,minmax(0,1fr));margin:13px 0}nav button{min-height:60px;padding:5px 13px;gap:12px}nav button:nth-child(2){border-right:none}nav button:nth-child(-n+2){border-bottom:1px solid var(--line)}.title svg{width:34px}.title{gap:10px}.bar{gap:4px}.actions button,.find{padding:8px}.content .numbers{grid-template-columns:1fr}.content{font-size:14px}.meta{font-size:14px}}
@media(max-width:440px){.grid span{display:none}nav button small{font-size:12px}nav canvas{width:36px;height:36px}nav button{gap:8px;padding:6px 9px}.side{padding:13px;column-gap:9px}.switch{gap:1px}.legend{gap:9px}#zoom{min-width:38px}.title svg{display:none}#pos{display:none}.actions{gap:4px}.find{gap:5px}.find svg{display:none}.switch button{font-size:12px}.side .lbl{font-size:13px}#range{font-size:27px}}
@media(max-width:365px){#zoom{display:none}.side{display:flex}.legend button{font-size:12px}.legend{gap:7px}.graphbar{padding:8px}.grid input{width:13px}.find{font-size:12px}main{padding-inline:7px}}
@media print{body{background:#fff}main{padding:0}.plot{print-color-adjust:exact;-webkit-print-color-adjust:exact}.actions,.find,.compare button,header button,#save{display:none}.layout{break-inside:avoid}}
</style></head>
<body><main>
<header><div class="title"><svg aria-hidden="true" width="50" height="52" viewBox="0 0 50 52"><g fill="none" stroke-linejoin="round" stroke-width="2.5"><path d="M2 39L21 8V43Z" stroke="#1d7688" fill="#dbedef"/><path d="M29 9L48 13L29 44Z" stroke="#153b58" fill="#e1eaef"/><path d="M1 26H12L28 21L40 24L49 21" stroke="#ca7423"/></g></svg><div><h1>Thorlabs scan comparison</h1><p class="tagline">Four measured patterns from Figure 10 of the Risley prism scanner application note</p></div></div>
<button id="about">How to read it</button></header>
<nav id="panels" aria-label="Measured pattern"></nav>
<section class="layout" aria-label="Measured and reconstructed pattern">
<div class="plot">
<div class="graphbar"><div class="legend" aria-label="Plot layers">
<button id="dots" style="--mark:var(--aqua)" aria-pressed="true">Spot centers</button>
<button id="pixels" class="px" style="--mark:var(--inkpx)" aria-pressed="false">Red ink</button>
<button id="line" class="ln" style="--mark:var(--amber)" aria-pressed="true">Snell path</button>
</div><label class="grid"><input id="grid" type="checkbox" aria-label="Grid" checked><span>Grid</span></label></div>
<div class="stage"><canvas id="scene" aria-label="Measured positions and reconstructed scan, calibrated in millimetres. Arrow keys pan, plus and minus zoom and Home resets." tabindex="0"></canvas></div>
<div class="bar">
<div class="actions"><button class="z" id="minus" aria-label="Zoom out">−</button><span id="zoom"></span><button class="z" id="plus" aria-label="Zoom in">+</button><button id="reset">Reset</button></div>
<span id="pos">Drag to pan</span>
<button class="find" id="focus" aria-pressed="false"><svg aria-hidden="true" width="15" height="15" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4"><circle cx="8" cy="8" r="5"/><path d="M8 0V5M8 11V16M0 8H5M11 8H16"/></svg><span id="focusLabel">Inspect largest gap</span></button>
</div></div>
<div class="side">
<div id="scopeRow"><div class="lbl">Scanner</div><div class="switch" id="scope" role="group" aria-label="Scanner"><button data-key="shared">Shared pair</button><button data-key="individual">Individual fit</button></div>
<p id="sharedNote">One two-wedge scanner fitted to all four sets of spots. Only the motor rates change.</p></div>
<div id="modeRow"><div class="lbl" id="modeLabel">Score on</div><div class="switch" id="mode" role="group" aria-labelledby="modeLabel"><button data-key="cloud">Spots</button><button data-key="image">Red ink</button></div></div>
<div id="wedgesRow"><div class="lbl">Active wedges</div><div class="switch" id="wedges" role="group" aria-label="Active wedges"><button data-key="1">1</button><button data-key="2">2</button><button data-key="3">3</button></div></div>
<div class="summary" aria-live="polite"><h3>Maximum two-way error</h3>
<div class="number"><span id="range"></span><span class="unit">µm</span></div>
<p class="meta" id="metricTarget"></p></div>
<div class="bars">
<div class="measure"><div class="row"><span id="aLabel">Spots to path</span><strong id="a"></strong></div><div class="track"><span id="ba"></span></div></div>
<div class="measure"><div class="row"><span id="bLabel">Path to spots</span><strong id="b"></strong></div><div class="track"><span id="bb"></span></div></div>
<div class="measure"><div class="row"><span id="rLabel">Spot RMS</span><strong id="r"></strong></div><div class="track"><span id="br"></span></div></div>
</div>
<p id="message"></p>
<div class="compare"><p id="cross"></p><button id="compare"></button></div>
</div></section>
<p class="sources" id="caption"></p>
<details class="facts" id="hardware"><summary>Reconstructed scanner settings</summary><div class="content">
<p id="choice"></p><div class="tablebox"><table><thead><tr><th>Slot</th><th>Signed turns</th><th>Wedge angle</th><th>Initial phase</th><th>Index</th><th>Rate (turns/s)</th></tr></thead><tbody id="config"></tbody></table></div>
<div class="numbers" id="geometry"></div>
<p class="small">Rates use one allowable duration. The same drawing survives a proportional change in duration and inverse change in all rates. Unused slots are shown as air.</p>
<button id="save">Save settings and error bounds as JSON</button></div></details>
<details class="facts" id="notes"><summary>How to read this comparison</summary>
<div class="content">
<p>Thorlabs used a 635 nm laser, two PS810-A prisms and a beam profiler. The four labels show the published relative motor speeds. These labels were withheld from the reconstruction. No timestamps or path order were supplied.</p>
<p><b>Spots</b> are distinct marker centers taken from the PDF drawing commands, including startup. <b>Red ink</b> is shown in violet and contains every red foreground pixel, including printed line segments. On the fourth panel a line near the repeat of the recording passes more than 330 µm from the nearest measured center. Both layers use the original printed scale and origin.</p>
<p><b>Shared pair</b> uses the same two wedges, slot order, starting phases, launch, geometry and image shift for all four patterns. The joint fit uses the four spot sets together. Switching to ink scores the same path against the printed drawing. The chosen durations provide one possible time scale.</p>
<p><b>Individual fit</b> selects a separately optimized design for each panel, representation and wedge count. The three overlay controls only change which layers you see. For two wedges you can also score the same fitted scanner on the other representation without moving or refitting it.</p>
<p><b>Maximum two-way error</b> is the larger of the worst data-to-path miss and the worst path-to-data miss. Gaps between discrete observations count, even along a perfectly smooth path. RMS is the root mean square distance from every distinct observation to the path. The bars show upper bounds on a common scale for the current fit.</p>
<p>Intervals bound the numerical error in computing each distance over the entire continuous Snell path. They do not cover sensor or plotting uncertainty. The display follows the computed polygonal approximation to within about 0.2 µm before display rounding. The gap marker locates a near-worst discrepancy on that approximation.</p>
<p>These are the candidates selected by a bounded search. A lower error for three wedges does not establish a minimum or change the known two-wedge origin. The model uses 3 mm optical slots with flat entrance faces. The reported apparatus has two flat faces pointing toward each other. The original hardware cannot be inferred from this comparison.</p>
<p class="small">Source • Thorlabs, <i>Risley Prism Scanner</i>, Revision 1, pages 15–18, Figure 10. This offline viewer contains all displayed points, calibrated foreground layers, reconstructed paths and numerical error bounds.</p>
</div></details>
</main>
<script id="records" type="application/json">__RECORDS__</script>
<script>
"use strict";
const $=id=>document.getElementById(id), all=JSON.parse($("records").textContent);
const cv=$("scene"),ctx=cv.getContext("2d");
let index=0,shared=true,kind="cloud",count="2",crossed=false,zoom=1,center=[0,0],showGap=false,drag=null;
let dpr,W,H,s,bx,by;
const names={cloud:"spots",image:"red ink"},other=key=>key==="image"?"cloud":"image";
const get=()=>all[index], design=()=>shared?get().shared:get()[kind].rows[count], target=()=>crossed?other(kind):kind;
const score=()=>crossed?design().cross:design().score;
const active=id=>$(id).getAttribute("aria-pressed")==="true";
const pressed=(elem,on)=>elem.setAttribute("aria-pressed",String(on));
const fmt=(n,d=1)=>n.toLocaleString("en-US",{minimumFractionDigits:d,maximumFractionDigits:d});
const range=z=>fmt(z[0])+"–"+fmt(z[1]);
const deg=q=>fmt(Math.atan(q)*180/Math.PI,4)+"°";
const signed=(n,d=0)=>(n>0?"+":"")+fmt(n,d);
const mm=x=>fmt(x,4)+" mm";
function mini(el,panel){
 const a=el.getContext("2d");
 a.clearRect(0,0,160,160);a.fillStyle="#15546b";
 for(const [x,y] of panel.cloud.points){a.beginPath();a.arc(80+21.5*x,80-21.5*y,panel.cloud.n>200?1.75:2.35,0,2*Math.PI);a.fill()}
}
all.forEach((p,j)=>{
 let b=document.createElement("button");
 b.innerHTML='<canvas width="160" height="160" aria-hidden="true"></canvas><span><strong>'+p.name+'</strong><small>Speed ratio '+p.ratio+'</small></span>';
 b.onclick=()=>{index=j;choose()};$("panels").append(b);mini(b.querySelector("canvas"),p);
});
for(let el of $("scope").children)el.onclick=()=>{
 const t=target();shared=el.dataset.key==="shared";kind=shared?"cloud":t;
 crossed=kind!==t;count="2";choose()
};
for(let el of $("mode").children)el.onclick=()=>{
 if(shared)crossed=el.dataset.key==="image";
 else{kind=el.dataset.key;crossed=false}
 choose()
};
for(let el of $("wedges").children)el.onclick=()=>{count=el.dataset.key;if(count!=="2")crossed=false;choose()};
for(let id of ["line","dots","pixels"])$(id).onclick=()=>{pressed($(id),!active(id));paint()};
$("grid").onchange=paint;
$("compare").onclick=()=>{if(count==="2"){crossed=!crossed;choose()}};
$("about").onclick=()=>{$("notes").open=true;$("notes").scrollIntoView({block:"start"})};
function choose(){
 const p=get(),a=design(),t=target(),r=score(),q=p[t];
 for(let [j,b] of [...$("panels").children].entries())pressed(b,j===index);
 for(let b of $("scope").children)pressed(b,b.dataset.key===(shared?"shared":"individual"));
 $("wedgesRow").hidden=shared;$("sharedNote").hidden=!shared;
 $("modeLabel").textContent=shared?"Score on":"Fit to";
 for(let b of $("mode").children)pressed(b,b.dataset.key===(shared?t:kind));
 for(let b of $("wedges").children)pressed(b,b.dataset.key===count);
 pressed($("dots"),t==="cloud");pressed($("pixels"),t==="image");pressed($("line"),true);
 $("range").textContent=range(r.h);
 $("metricTarget").textContent="Scored on "+fmt(q.n,0)+(t==="cloud"?" spot centers":" red pixels")+(crossed?" • unchanged fit":"");
 $("aLabel").textContent=t==="cloud"?"Spots to path":"Ink to path";
 $("bLabel").textContent=t==="cloud"?"Path to spots":"Path to ink";
 $("rLabel").textContent=t==="cloud"?"Spot RMS":"Pixel RMS";
 for(let k of ["a","b","r"]){$(k).textContent=range(r[k])+" µm";$("b"+k).style.width=(100*r[k][1]/r.h[1])+"%"}
 const bound=q.allowance;
 const verdict=r.h[0]>bound?"exceeds":r.h[1]<=bound?"meets":"straddles";
 $("message").textContent="This fit "+verdict+" the "+fmt(bound)+" µm "+(t==="cloud"?"target. ":"three-pixel target. ")+(q.floor>bound?
   "Gaps between spots force a two-way error of at least "+fmt(Math.floor(q.floor*10)/10)+" µm for any continuous path.":
   "The largest error is "+fmt(Math.ceil(r.h[1]/(100*q.pitch))/10)+" pixels or less.");
 $("cross").textContent=count==="2"?"With the same settings, the maximum on "+names[other(t)]+" is "+range((crossed?a.score:a.cross).h)+" µm.":"Select two wedges to compare the same scanner on both representations.";
 $("compare").hidden=count!=="2";
 $("compare").textContent=crossed?"Return to fitted "+names[kind]:"Score this fit on "+names[other(t)];
 const x=a.x;
 $("caption").textContent=p.name+"  •  Published speed ratio "+p.ratio+"  •  Model signed turns "+x.slice(0,Number(count)).map(n=>signed(n)).join(", ")+"  •  "+fmt(q.pitch*1000,3)+" µm per rendered pixel. "+(shared?"The two wedges are shared across all four panels.":"The path is fitted to "+names[kind]+".");
 $("choice").textContent=shared?"The same two wedges and starting phases serve all four patterns. Rates and duration describe this panel.":"Physical slot order for the "+(count==="1"?"one-wedge":count==="2"?"two-wedge":"three-wedge")+" fit to "+names[kind]+". These values describe one proposed scanner.";
 $("config").innerHTML=[0,1,2].map(j=>"<tr><td>"+(j+1)+"</td><td>"+signed(x[j])+"</td><td>"+deg(x[3+j])+"</td><td>"+signed(x[6+j]*360,3)+"°</td><td>"+fmt(x[9+j],6)+"</td><td>"+signed(x[j]/a.duration,5)+"</td></tr>").join("");
 $("geometry").innerHTML=["Screen "+mm(x[12]),"Common gap "+mm(x[13]),"Launch tilt "+deg(x[14])+", "+deg(x[15]),"Source shifts "+mm(x[16])+", "+mm(x[17]),"Image shifts "+a.shift.map(mm).join(", "),"Model window "+fmt(a.duration,2)+" s"].map(v=>"<div>"+v+"</div>").join("");
 cv.setAttribute("aria-label",p.name+" with reported ratio "+p.ratio+". "+count+" active wedge fit. Worst error "+range(r.h)+" micrometres. Use arrows to pan and plus or minus keys to zoom.");
 reset()
}
function transform(x,y){return [bx+x*s,by-y*s]}
function local(x,y){return [(x-bx)/s,(by-y)/s]}
function paint(){
 W=cv.clientWidth;H=cv.clientHeight;
 if(!W||!H)return;
 dpr=Math.min(window.devicePixelRatio||1,3);
 if(cv.width!==Math.round(W*dpr)||cv.height!==Math.round(H*dpr)){cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr)}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle="#102e46";ctx.fillRect(0,0,W,H);
 let left=42,right=W-14,top=15,bottom=H-32;
 s=Math.min(right-left,bottom-top)*zoom/7;
 bx=(left+right)/2-center[0]*s;by=(top+bottom)/2+center[1]*s;
 let tick=[.01,.02,.05,.1,.2,.5,1,2,5].find(z=>z*s>=(W<440?33:44))||5;
 let digits=tick>=1?0:tick>=.1?1:2;
 ctx.font='12px "Segoe UI",sans-serif';ctx.textBaseline="middle";
 if($("grid").checked){
  function mark(v,isx){
   let axis=transform(v,v),q=axis[isx?0:1];
   ctx.beginPath();ctx.strokeStyle=Math.abs(v)<1.e-8?"#61869a":"#284960";ctx.lineWidth=1;
   if(isx){ctx.moveTo(q,top);ctx.lineTo(q,bottom)}else{ctx.moveTo(left,q);ctx.lineTo(right,q)}
   ctx.stroke();ctx.fillStyle="#bad0de";ctx.textAlign=isx?"center":"right";
   ctx.fillText(fmt(Math.abs(v)<1.e-7?0:v,digits),isx?q:left-8,isx?bottom+15:q);
  }
  for(let j=Math.ceil((left-bx)/(tick*s));j<=(right-bx)/(tick*s);j++)mark(j*tick,true);
  for(let j=Math.ceil((by-bottom)/(tick*s));j<=(by-top)/(tick*s);j++)mark(j*tick,false);
 }
 ctx.fillStyle="#b6ccda";ctx.textAlign="left";ctx.fillText("mm",10,bottom+15);
 ctx.save();ctx.beginPath();ctx.rect(left,top,right-left,bottom-top);ctx.clip();
 const p=get();
 if(active("pixels")){
   let data=p.image,base=transform(...data.origin),pitch=s*data.pitch;
   ctx.fillStyle="#bea9ff";ctx.globalAlpha=.75;
   for(let j=0;j<data.ij.length;j+=2){
     let u=base[0]+pitch*data.ij[j],v=base[1]-pitch*data.ij[j+1];
     if(u<left-pitch||u>right+pitch||v<top-pitch||v>bottom+pitch)continue;
     let w=Math.max(.85,pitch);ctx.fillRect(u-w/2,v-w/2,w+.08,w+.08);
   }
   ctx.globalAlpha=1;
 }
 if(active("line")){
   ctx.strokeStyle="#ffbf68";ctx.lineWidth=W<500?1.7:2.15;
   ctx.lineJoin="round";ctx.lineCap="round";ctx.beginPath();
   design().path.forEach(([x,y],i)=>{if(i===0)ctx.moveTo(...transform(x,y));else ctx.lineTo(...transform(x,y))});
   ctx.stroke()
 }
 if(active("dots")){
   ctx.fillStyle="#68e1e8";ctx.strokeStyle="#102e46";ctx.lineWidth=.65;
   let radius=Math.min(4.5,(p.cloud.n>200?1.95:2.7)*Math.min(1.8,Math.sqrt(zoom))*(W<500?.84:1));
   ctx.beginPath();
   for(let [x,y] of p.cloud.points){
    let [u,v]=transform(x,y);if(u<left-5||u>right+5||v<top-5||v>bottom+5)continue;
    ctx.moveTo(u+radius,v);ctx.arc(u,v,radius,0,Math.PI*2);
   }
   ctx.fill();ctx.stroke()
 }
 if(showGap){
   const g=score().gap.map(z=>transform(...z));
   ctx.strokeStyle="white";ctx.lineWidth=1.8;ctx.setLineDash([4,3]);ctx.beginPath();ctx.moveTo(...g[0]);ctx.lineTo(...g[1]);ctx.stroke();ctx.setLineDash([]);
   for(let point of g){ctx.beginPath();ctx.arc(...point,6.5,0,Math.PI*2);ctx.stroke()}
 }
 ctx.restore();
 $("zoom").textContent=fmt(zoom,zoom%1===0?0:1)+"×";
 pressed($("focus"),showGap);
 $("focusLabel").textContent=showGap?"Full pattern":"Inspect largest gap";
}
function reset(){zoom=1;center=[0,0];showGap=false;paint()}
function magnify(mult,x,y){
 let pt=local(x,y),z=Math.min(48,Math.max(.7,zoom*mult));
 center=pt.map((a,i)=>a+(center[i]-a)*zoom/z);zoom=z;paint()
}
$("minus").onclick=()=>magnify(.67,...transform(...center));
$("plus").onclick=()=>magnify(1.5,...transform(...center));
$("reset").onclick=reset;
$("focus").onclick=()=>{
 if(showGap){reset();return}
 let [a,b]=score().gap;center=a.map((u,i)=>(u+b[i])*.5);
 zoom=Math.min(20,Math.max(1.5,2.3/Math.hypot(a[0]-b[0],a[1]-b[1])));showGap=true;
 pressed($("line"),true);pressed($(target()==="cloud"?"dots":"pixels"),true);paint()
};
cv.addEventListener("wheel",e=>{e.preventDefault();magnify(e.deltaY>0?.82:1/.82,e.offsetX,e.offsetY)},{passive:false});
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);drag=[e.pointerId,e.clientX,e.clientY,center.slice()]};
cv.onpointermove=e=>{
 if(drag&&drag[0]===e.pointerId){center=[drag[3][0]-(e.clientX-drag[1])/s,drag[3][1]+(e.clientY-drag[2])/s];paint()}
 let p=local(e.offsetX,e.offsetY);$("pos").textContent=p.map(v=>fmt(v,3)).join(", ")+" mm"
};
cv.onlostpointercapture=cv.onpointerup=cv.onpointercancel=()=>{drag=null};
cv.onpointerleave=()=>{$("pos").textContent="Drag to pan"};
cv.ondblclick=reset;
cv.onkeydown=e=>{
 if(e.key==="Home")reset();
 else if(e.key==="+"||e.key==="=")$("plus").click();
 else if(e.key==="-")$("minus").click();
 else if(/^Arrow/.test(e.key)){
  let d=45/s;center[0]+=e.key==="ArrowLeft"?-d:e.key==="ArrowRight"?d:0;
  center[1]+=e.key==="ArrowDown"?-d:e.key==="ArrowUp"?d:0;paint()
 }else return;
 e.preventDefault()
};
$("save").onclick=()=>{
 const a=design(),proof=crossed?a.cross_receipt:a.receipt;
 let d={panel:"T"+(index+1),source:"Thorlabs Risley Prism Scanner, Figure 10, page 18",fit:kind,scored_on:target(),active_count:+count,
   chart:"signed total turns [3], face tangents [3], home phases in turns [3], indices [3], screen mm, gap mm, beam slopes [2], source offsets mm [2]",
   shared_across_panels:shared,window_chart:a.x,shift_mm:a.shift,receipt:proof};
 let blob=URL.createObjectURL(new Blob([JSON.stringify(d,null,2)],{type:"application/json"}));
 let anchor=document.createElement("a");anchor.href=blob;anchor.download=d.panel+(shared?"_shared_":"_")+kind+"_"+count+"_on_"+target()+".json";anchor.click();setTimeout(()=>URL.revokeObjectURL(blob),3000)
};
choose();new ResizeObserver(paint).observe(cv);
</script></body></html>
"""


def render(verify=False):
    payload=json.dumps(data(verify),separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    return HTML.replace("__RECORDS__",payload)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true",help="also verify each metric and require identical output")
    args=ap.parse_args()
    text=render(args.check)
    if args.check:
        if text!=DEST.read_text(encoding="utf-8"):
            raise ValueError("viewer changed")
    else:
        DEST.write_text(text,encoding="utf-8")
    print(DEST)
