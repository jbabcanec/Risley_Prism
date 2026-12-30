"""Build the illustrated note from the checked data. Run from the repository root."""
from pathlib import Path
from fractions import Fraction as Q
from math import ceil
import json
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from . import closed_radial, study, shared
from research.full18.realizability_2026_12_22.engine.fit import forward

ROOT = Path(__file__).resolve().parent
INK, BODY, MUTED = "#102D3D", "#284757", "#476574"
TEAL, RUST, LINE, PALE = "#006E69", "#B64424", "#C9D8D9", "#EFF6F5"
GOLD = "#DB9059"
W,H = 612,792
LEFT,RIGHT = 46,566
RATIOS = ["1 : 2","1 : −2","1 : −10","1 : 10"]
NAMES = ["Limaçon","Trifolium","Rose (opposite)","Rose (same)"]


def text(x,y,s,size=11,font="body",color=BODY,right=False):
    w = fm.stringWidth(s,font,size)
    if (x if right else x+w) > W-32 or (x-w if right else x) < 29:
        raise ValueError("Text beyond page edge "+s)
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,H-y,s)


def para(x,y,w,s,size=11.6,lead=17,font="body",color=BODY):
    line = ""
    for word in s.split():
        part = (line+" "+word).strip()
        if line and fm.stringWidth(part,font,size)>w:
            text(x,y,line,size,font,color)
            line, y = "", y+lead
        else:
            line = part
    text(x,y,line,size,font,color)
    return y+lead


def rule(x,y,x1,y1=None,color=LINE,width=.7):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x,H-y,x1,H-(y if y1 is None else y1))


def box(x,y,w,h,color=PALE):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,stroke=0,fill=1)


def start(n,section,title):
    text(LEFT,38,"WEDGE    /    COUPLED VECTOR SNELL",9,"bold",TEAL)
    text(RIGHT,38,section.upper(),9,"bold",MUTED,True)
    rule(LEFT,51,RIGHT)
    text(LEFT,93,title,25,"display",INK)
    rule(LEFT,742,RIGHT)
    text(LEFT,761,"Research note    /    22 December 2026",9,"body",MUTED)
    text(RIGHT,761,f"UNTIMED CURVES       {n}   /   5",8.5,"bold",TEAL,True)


def heading(y,s):
    text(LEFT,y,s,15,"display",INK)


def linepath(p,color,width):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setLineJoin(1)
    c.setLineCap(1)
    u=c.beginPath()
    u.moveTo(*p[0])
    for a in p[1:]:
        u.lineTo(*a)
    c.drawPath(u,stroke=1,fill=0)


def trace(x,y,w,pts,model=None,dots=(),detour=False):
    def proj(a):
        return np.array([x+w/2,H-y-w/2])+np.asarray(a)*(w/6.85)
    rule(x,y+w/2,x+w,color="#E6ECEB",width=.6)
    rule(x+w/2,y,x+w/2,y+w,color="#E6ECEB",width=.6)
    linepath(proj(pts),"#9AAFB7" if model is not None else TEAL,1.35 if w>140 else .95)
    if model is not None:
        linepath(proj(model),RUST if detour else TEAL,.95 if detour else .88)
    for pt,col in dots:
        c.setFillColor(HexColor(col))
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(.85)
        c.circle(*proj(pt),3.3,fill=1,stroke=1)


def scanner(cert,old=False):
    x=cert["scanner" if old else "hardware"]
    t=cert["timestamps" if old else "progress_s"]
    return [float(Q(x[k])) for k in study.FIELDS], np.array([float(Q(a)) for a in t])


def values(row,metric="axis"):
    data=row[metric]
    lo = 1000*Q(data["lower"]["epsilon_mm"])
    hi = 1000*Q(data["upper"]["certificate"]["path"]["upper_mm"])
    return f"{float(lo):.3f}",f"{ceil(100*hi)/100:.2f}"


def cover(data):
    start(1,"01    /    Main finding","One scanner can trace all four paths")
    para(LEFT,126,520,"Two identical wedges, one fixed optical setup and no input timestamps. The largest verified coordinate error across the four continuous paths is below 95 µm.",12.4,18)
    for i,(p,r) in enumerate(data):
        x=46+132*i
        joint=r["joint"]
        v=[float(Q(joint["hardware"][k])) for k in study.FIELDS]
        t=np.array(joint["progress_ms"])/1000
        trace(x,172,120,p,forward(v,np.linspace(t[0],t[-1],2700)))
        text(x+60-fm.stringWidth(RATIOS[i],"bold",11)/2,309,RATIOS[i],11,"bold",TEAL)
    rule(47,335,65,color="#9AAFB7",width=2)
    text(72,338,"Ordered target",9.5,"body",MUTED)
    rule(188,335,206,color=TEAL,width=1.5)
    text(213,338,"Continuous optical fit",9.5,"body",MUTED)
    text(566,338,"All panels span 6.85 mm per side.",9.5,"body",MUTED,True)
    heading(388,"How close can a repeating scan get?")
    para(LEFT,414,520,"For scans spanning at least one full period, the geometry alone rules out 10 µm per coordinate in all four cases. The last column gives verified upper bounds for the same two wedges across all four runs.",11.3,16)
    box(LEFT,469,520,26,INK)
    cols=[56,253,342,451,555]
    for i,label in enumerate(["Measured path","Points","Rate ratio","Must exceed","Shared fit"]):
        text(cols[i],486,label,9.5,"bold","#FFFFFF",i!=0)
    for i,(p,r) in enumerate(data):
        y=514+27*i
        lo,_=values(r)
        hi=f'{ceil(100000*Q(r["joint"]["path"]["upper_mm"]))/100:.2f}'
        for j,s in enumerate([NAMES[i],str(len(p)),RATIOS[i],lo+" µm",hi+" µm"]):
            text(cols[j],y,s,10.6,"bold" if j==4 else "body",TEAL if j==4 else BODY,j!=0)
        rule(LEFT,y+8,RIGHT)
    para(LEFT,627,520,"The fitter inferred the signed speed ratios from ordered coordinates. All four agree with the ratios reported for the bench. The absolute speeds remain free.",11.3,16)
    para(LEFT,683,520,"Source    Thorlabs, Risley Prism Scanner, Fig. 10. First copy of each series, omitting the 16 startup rows as in the earlier study. Adjacent spots are joined by straight lines in stored order. No closing edge was added. The original motion between observations is unknown.",9.7,14,"body",MUTED)
    c.showPage()


def instrument(data):
    start(2,"02    /    Shared hardware","What changes from scan to scan?")
    para(LEFT,128,520,"Only the signed motor rates and the observation window. The common home angles refer to time zero. The first matched position occurs later, at a different time in each run.",12.2,18)
    heading(208,"One fixed design")
    for i,(label,value) in enumerate([
        ("Wedges","Two identical 3 mm elements, index 1.50"),
        ("Wedge angle","arctan(7/120), about 3.3385° each"),
        ("Motor home angles","2.7° and −93.5°"),
        ("Optical geometry","2.84 mm gap, 50.84 mm from second nominal exit to screen"),
        ("Source","Normal launch at (−17, +17) µm")]):
        y=242+i*26
        text(LEFT,y,label,10.7,"bold",TEAL)
        text(191,y,value,10.6,"body",INK)
        rule(LEFT,y+8,RIGHT)
    para(LEFT,378,520,"The third slot in the three-element equations has zero wedge angle and index one. Its entire length is air. The fitted design shows what is possible under the December model. The original bench used different elements.",10.7,15.5)
    heading(467,"Four constant-speed programs")
    box(LEFT,490,520,26,INK)
    cols=[56,241,325,461,555]
    for i,label in enumerate(["Path","Slow (°/s)","Fast (°/s)","Window (s)","Periods"]):
        text(cols[i],507,label,9.5,"bold","#FFFFFF",i!=0)
    for i,(p,r) in enumerate(data):
        y=535+27*i
        j=r["joint"]
        a,b=[360*float(Q(j["hardware"][k])) for k in study.FIELDS[:2]]
        s,t=j["progress_ms"][0]/1000,j["progress_ms"][-1]/1000
        for col,val in enumerate([NAMES[i],f"{a:+g}",f"{b:+g}",f"{s:.3f} – {t:.3f}",f"{(t-s)*abs(a)/360:.3f}"]):
            text(cols[col],y,val.replace("-","−"),10.6,"body",INK,col!=0)
        rule(LEFT,y+8,RIGHT)
    para(LEFT,652,520,"The fitter chose a common fast speed of 22.5°/s in magnitude. The times are one feasible schedule, rounded to milliseconds before verification. Matching applies only within the windows shown. Neither the approach to the first point nor the return to home is part of the target.",11.1,16)
    c.showPage()


def compare(data):
    p,row=data[-1]
    x,t=scanner(row["point_only"]["certificate"],True)
    m=float(Q(row["excursion"]["t"]))
    i=int(np.searchsorted(t,m))-1
    a,b=t[i:i+2]
    before=forward(x,np.linspace(a,b,1600))
    marker=forward(x,[m])[0]
    z,s=scanner(row["axis"]["upper"]["certificate"])
    after=forward(z,np.linspace(0,s[-1],3600))
    start(3,"03    /    Between observations","What a point check misses")
    para(LEFT,127,520,"For the same 703 spots, compare two independently fitted scanners. The first only has to hit the spots. The second has to follow every connecting segment.",12.3,18)
    text(LEFT,188,"One gap in a point-only fit",12,"bold",RUST)
    text(317,188,"The entire continuous fit",12,"bold",TEAL)
    trace(46,205,244,p,before,[(p[i],INK),(p[i+1],INK),(marker,RUST)],True)
    trace(317,205,244,p,after,[(p[i],INK),(p[i+1],INK)])
    para(46,470,242,f"The dark dots mark positions {i+1} and {i+2}. The orange path shows just the {b-a:.3f} seconds between them. The orange dot marks the midpoint in time.",10.4,15)
    para(317,470,246,"The teal curve follows all 702 segments. The same two positions are marked. Both diagrams use identical axes and show the 1 : 10 rose in gray.",10.4,15)
    box(LEFT,547,520,84)
    text(60,572,"At least 474 µm away",15,"display",RUST)
    para(60,595,488,"The point-only fit hits every observation within 8.89 µm per coordinate. At the marked instant the spot is at least 474 µm in Euclidean distance from every target segment.",11.1,16)
    para(LEFT,662,520,"The individually tuned scanner on the right stays below 88.42 µm per coordinate throughout. The shared design on page 2 stays below 93.38 µm on this path. Both checks include the entire motion between the two marked spots.",11.5,17)
    c.showPage()


def certificates(data):
    start(4,"04    /    Verification","How the bounds were checked")
    heading(136,"A fit must stay close along every edge")
    para(LEFT,162,520,"The search assigns a strictly increasing scan time to each vertex. It pairs each straight edge with the corresponding scanner interval by linear interpolation. Both paths are followed in order. The proof uses the coupled three-element optics and checks forward travel and transmission throughout.",11.4,16.5)
    box(LEFT,236,520,86)
    text(61,261,"error(s)  ≤  (1 − s) a  +  s b  +  ½ M h² s (1 − s)",13.6,"bold",TEAL)
    para(61,285,489,"Here s runs from 0 to 1, a and b bound the endpoint errors, h is the interval duration and M bounds the spot acceleration. Directed interval arithmetic checks each subinterval.",10.7,15)
    heading(361,"A repeat forces an overlap")
    para(LEFT,387,520,"Suppose the duration is mT + r, with m ≥ 1 complete periods and 0 ≤ r < T. The scanner traces the same path over the first and last r seconds. If it stays within e of the target, a prefix and a suffix must therefore match in order within 2e. For r = 0 the target endpoints must be within 2e.",11.4,16.5)
    para(LEFT,469,520,"The checker considers all cut positions, even inside edges, and allows either traversal to pause. It compares segments using exact inequalities. No prism equation or clock reading enters this exclusion. A single motor revolution need not repeat the spot.",11.4,16.5)
    heading(554,"How much drift would a nonrepeating fit need?")
    para(LEFT,580,520,"For a proposed scan of duration D, compare the spot at t and t + h over their full overlap, for any shift h from D/2 through D. If the maximum difference is d, the same argument gives an overlap within 2e + d. This test also constrains motion with no exact period.",11.4,16.5)
    box(LEFT,645,520,71)
    lo,_=values(data[-1][1])
    text(61,669,"1 : 10 rose    /    10 µm per coordinate",11.4,"bold",TEAL)
    para(61,691,490,f"Every such shift must produce a discrepancy above {2*(float(lo)-10):.3f} µm in some coordinate somewhere on the overlap. Any closer repeat would contradict the geometric bound.",10.7,15)
    c.showPage()


def scope(data):
    start(5,"05    /    Scope and next question","What remains without a period?")
    para(LEFT,128,520,"Short arcs and nonperiodic motion can avoid the repeat obstruction. The full three-wedge problem at 10 µm remains open for those scans. Two further results narrow the question.",12,18)
    heading(206,"1    A centered two-wedge scanner has equal radial peaks")
    para(LEFT,232,520,"With a centered beam launched normally, exact Snell refraction makes squared radius strictly increasing in the cosine of the relative wedge angle. All interior peaks have the same height, and all interior troughs have the same depth. Comparing unequal excursions in the data supplies lower bounds even for arbitrary real motor speeds.",11.2,16.5)
    box(LEFT,314,520,38,PALE)
    for i,(p,r) in enumerate(data):
        x=58+i*129
        text(x,329,RATIOS[i],9,"bold",MUTED)
        mm=Q(r["centered"]["lower_mm"])
        text(x,345,"≥ %.2f µm"%((mm*100000//1)/100),11.5,"bold",TEAL)
    para(LEFT,373,520,"These bounds use Euclidean distance. An error of 10 µm per coordinate would imply less than 14.15 µm in that metric. Source displacement, tilt or a third active wedge can break this argument. The shared design uses a small source displacement.",10.8,15.5)
    heading(452,"2    A little extra tolerance gives a finite turn bound")
    para(LEFT,478,520,"For the full model with free duration, the draft proof divides the target into short pieces. It uses finitely many Fourier averages to track which motor phases each piece visits. A linear program shortens the motions while keeping one common rate direction. A slight reduction in wedge slopes restores strict travel.",11.2,16.5)
    digits=len(str(data[-1][1]["turn_bound"]["turn_cap"]))
    para(LEFT,559,520,f"With extra allowance η > 0, a finite search can certify a fit at e + η or exclude one at e. For the positive-ratio rose, 10 µm of extra allowance gives a {digits}-digit upper bound on turns. The draft offers no practical runtime and leaves the exact boundary unresolved.",11.2,16.5)
    rule(LEFT,636,RIGHT)
    text(LEFT,661,"REPRODUCE THE RESULTS",9.2,"bold",TEAL)
    para(LEFT,683,520,"From the Wedge root, check the shared settings and the individual results with standard Python.",10.3,14)
    text(LEFT,705,"python -B -S -m research.full18.geometric_2026_12_22.shared",10,"mono",INK)
    text(LEFT,723,"python -B -S -m research.full18.geometric_2026_12_22.study",10,"mono",INK)
    c.showPage()


def main():
    global c
    for face,name in (("body","segoeui"),("bold","segoeuib"),("display","georgiab"),("mono","consola")):
        fm.registerFont(TTFont(face,"C:/Windows/Fonts/"+name+".ttf"))
    rows=json.loads((ROOT/"receipts.json").read_text(encoding="utf-8"))
    joint=json.loads((ROOT/"shared.json").read_text(encoding="utf-8"))
    if not shared.verify(dict(closed_radial.archived()),joint):
        raise ValueError("shared fit failed")
    data=[]
    for name,pts in closed_radial.archived():
        study.check(pts,rows[name])
        rows[name]["joint"]=joint[name]
        data.append((np.array(pts,float),rows[name]))
    assert [len(p) for p,r in data]==[128,128,704,703]
    c=Canvas(str(ROOT/"Untimed_Curves.pdf"),pagesize=(W,H),invariant=True,pageCompression=1)
    c.setTitle("One scanner can trace all four paths")
    c.setAuthor("Wedge research")
    for page in (cover,instrument,compare,certificates,scope):
        page(data)
    c.save()


if __name__=="__main__":
    main()
