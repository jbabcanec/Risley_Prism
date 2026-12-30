"""Retrospective constant-speed fit with uncertain apparatus and beam launch.

Use wider-search settings only. Hold each recovered pair of whole-turn counts
fixed up to relabeling the two active optical slots. Keep all original pixels.
For the separate Duma long-arm calculation, the reported radius fixes a scale
estimate. The paper does not give a calibrated per-pixel coordinate list.

Run "python -B apparatus.py" to verify saved settings and interval receipts.
"--search" also repeats numerical proposal fitting. "--search --save" creates
a new file only when it does not already exist.
"""
import argparse
import json
from hashlib import sha256
from math import ceil
from pathlib import Path
import compare_masks
import ratio_replay
import fixed
import replay as base
from replay import np, Q, fit, field, require
from scipy.optimize import minimize
from scipy.spatial import cKDTree

OUT = Path(__file__).with_suffix(".json")
# Duma & Dimb, Applied Sciences 11, 8451, pp. 24-25, Fig. 12 & Table 3.
# The four reported *mean* radii in mm, in figure order. No speed labels.
MEAN_MM = dict(D1="72.709", D2="72.827", D3="72.961", D4="73.794")
NOMINAL = np.tan(np.deg2rad(3+53/60))


def observations():
    ordinary = base.read(ratio_replay.RECEIPT)["panels"]
    revised = base.read(compare_masks.EXTRA)
    for tag, pts, adjusted, pitch in compare_masks.inputs():
        radius2 = max(a*a+b*b for a,b in pts)
        for name, mask, src in [(tag,pts,ordinary[tag])] + (
                [(tag+"_adjusted",adjusted,revised[tag])] if pts!=adjusted else []):
            require(ratio_replay.digest(mask,pitch) == src["input_sha256"], "input mismatch")
            start = np.array([float(Q(a)) for a in src["verified"]["turns_then_static"]])
            yield name, mask, pitch, radius2, start


def model_start(x, slots, d, gap, steep, reverse, long_arm):
    # Match the leading radial amplitudes after changing the lever arms.
    trial = np.zeros(18)
    trial[9:12] = 1.
    trial[12:14] = d, gap
    ix = np.asarray(slots)
    k = np.array([1,0] if reverse else [0,1])
    trial[ix] = x[k]
    trial[ix+6] = x[k+6]
    if long_arm:
        trial[ix+3] = NOMINAL
        trial[ix+9] = 1.517
    else:
        amp = x[3:5]*(x[9:11]-1)*(x[12]+x[13]*np.array([2,1])+[3/x[10]+3,3])
        trial[ix+9] = 1.5
        for _ in range(6):
            arms = d+gap*(2-ix)+[sum(3/trial[10+i:12]) for i in ix]
            if steep:
                trial[ix+3] = .29
                trial[ix+9] = 1+amp[k]/(.29*arms)
            else:
                trial[ix+3] = amp[k]/((trial[ix+9]-1)*arms)
    return trial


def refine(x, y, long_arm, steps, n=2048, frozen=False):
    """Minimize the sampled two-way worst error, retaining the best iterate."""
    tree = cKDTree(y)
    slots = np.flatnonzero(x[:3])
    ids = [*(3+slots), *(6+slots), 14,15,16,17]
    lo,hi = fit._limits("december")
    # No changes to recovered turns. Stay inside the real-number prior.
    lo[3:6] = .0001
    hi[3:6] = .3249
    lo[14:16],hi[14:16] = -.0349,.0349
    lo[9:12] = 1.001
    rad = np.linalg.norm(y,axis=1).max()
    trust = [.05*rad, .05*rad, .024,.024,.02,.02,.016,.016,2.,2.]
    if long_arm:
        # Nominally matched PS810 pair. Hold both glass indices, wedge
        # angles and published distances fixed. Fit phase and source only.
        ids = ids[2:]
        del trust[2:4]
    elif not frozen:
        ids.extend([*(9+slots),12,13])
        trust.extend([.033,.033,3.,1.5])
    lo,hi,trust = lo[ids],hi[ids],np.array(trust)
    require((lo<=x[ids]+1e-10).all() and (x[ids]<=hi+1e-10).all(), "bad start")
    t = np.arange(n)/n
    shift = 0j
    best = np.inf
    size = 1.
    for it in range(steps):
        try:
            val,A,d,mean = fixed.linearize(x,shift,t,y,tree,ids)
        except ArithmeticError:
            val = np.inf
        if val < best:
            best, bx, bs = val, x.copy(), shift
            size = min(1.,size*1.4)
        else:
            if not np.isfinite(best):
                return None
            size *= .46
            if size < .00025:
                break
            x,shift = bx.copy(),bs
            val,A,d,mean = fixed.linearize(x,shift,t,y,tree,ids)
        bounds = list(zip(np.maximum(np.r_[[-size]*2,(lo-x[ids])/trust[2:]],-size),
                          np.minimum(np.r_[[size]*2,(hi-x[ids])/trust[2:]],size)))+[(0,None)]
        B = np.column_stack((-A*trust/rad,np.ones(len(d))))
        reg = .00005
        con = dict(type="ineq",fun=lambda u:B@u-d/rad,jac=lambda u:B)
        opt = minimize(lambda u:u[-1]+reg*(u[:-1]@u[:-1]),
                       np.r_[np.zeros(len(trust)),val/rad],
                       jac=lambda u:np.r_[2*reg*u[:-1],1.],
                       method="SLSQP",bounds=bounds,constraints=con,
                       options=dict(maxiter=40,ftol=1.e-11))
        h = opt.x[:-1]*trust
        if np.max(abs(h))<1.e-7 or not np.isfinite(h).all():
            break
        x = x.copy()
        x[ids] = np.clip(x[ids]+h[2:],lo,hi)
        x[6:9] = (x[6:9]+.5)%1.-.5
        shift += complex(*h[:2])-mean@h[2:]
    return best, bx, np.array([bs.real, bs.imag])


def search(x, pts, pitch, long_arm):
    y = np.asarray(pts,float)
    starts = []
    if long_arm:
        for reverse in (False,True):
            starts.append(("long_"+str(int(reverse)),
                           model_start(x,[0,1],972,25,False,reverse,True),False))
    else:
        starts.append(("baseline",x,False))
        # Wedge order and mechanical spacing affect high-order distortions.
        # Extra starts for an unacceptably large initial error only.
        path = fit.forward(x,np.arange(4096)/4096)
        q = max(cKDTree(path).query(y)[0].max(),cKDTree(y).query(path)[0].max())
        if q > .045*np.linalg.norm(y,axis=1).max():
            for slots in [[0,1],[0,2],[1,2]]:
                for reverse in (False,True):
                    for arm in (5.,12.):
                        s = model_start(x,slots,20.,arm,True,reverse,False)
                        label = "steep_%d%d_%d_%d" % (*slots,int(reverse),arm)
                        starts.append((label,s,False))
            starts.append(("fixed_steep",fixed.steep(x,[0,0])[0],True))
    trials = []
    for name,seed,frozen in starts:
        out = refine(seed,y,long_arm,steps=19,n=2048,frozen=frozen)
        if out is None:
            continue
        _,a,b = out
        t = np.arange(8192)/8192.
        if not fit._rays(a,t,False)[1].all():
            continue
        dense = fixed.linearize(a,complex(*b),t,y,cKDTree(y),[])[0]
        trials.append((dense,name,a,b,frozen))
    require(trials,"no valid trial")
    trials.sort(key=lambda t:t[0])
    for val,name,a,b,frozen in trials[:2 if len(trials)>3 else 1]:
        # Restart about the selected constant registration.
        out = refine(a,y-b,long_arm,steps=15,n=4096,frozen=frozen)
        if out is not None:
            _,a,delta = out
            b = b+delta
            t = np.arange(8192)/8192.
            if fit._rays(a,t,False)[1].all():
                v = fixed.linearize(a,complex(*b),t,y,cKDTree(y),[])[0]
                trials.append((v,name+"_dense",a,b,frozen))
    trials.sort(key=lambda t:t[0])
    _,label,a,b,_ = trials[0]
    return dict(start=label, turns_then_static=[str(field.number(v)) for v in a],
                shift=[str(field.number(v)) for v in b],
                trials_px={k:round(v/float(pitch),5) for v,k,*_ in trials})

def long_metric(pts, x, b, pitch):
    """Interval coverage for the distinct long-arm model.

    Check the actual 25 mm and 972 mm flights separately. The launch and
    angular bounds match December. The position bound uses the actual arm
    lengths at each stage, with the proof in geometric_2026_12_22/pathproof.
    Upper second derivative M implies max deviation M/(8 n^2) from the
    polygonal interpolant with n uniform chords in a unit parameter interval.
    """
    turns = tuple(map(Q,x))
    shift = tuple(map(Q,b))
    ctx = base.arithmetic(88)
    require(turns[12:14] == (972,25) and turns[9:12]==(Q("1.517"),Q("1.517"),1),
            "long-arm dimensions changed")
    require(turns[3:6]==(Q(str(NOMINAL)),Q(str(NOMINAL)),0), "long-arm wedge changes")
    duration = max(1, ceil(max(map(abs,turns[:3]))*Q(2,7)))
    require(max(map(abs,turns[:3])) <= Q(7,2)*duration, "motor speed")
    require(max(map(abs,turns[14:16])) <= Q(".0349")
            and max(map(abs,turns[16:18])) <= 5, "launch envelope")
    ray = base.Rays([(v,v) for v in turns],"december",ctx)
    acc, physical = field._global(ray,turns[:3])
    require(physical, "global long-arm travel proof failed")
    err = int(pitch*ctx.S/40)
    n = max(1, field._ceil_sqrt(acc,8*err))
    require(n<100000,"long-arm subdivision limit")
    path, endpoint = [],0
    for j in range(n+1):
        t = Q(j,n)
        box = ray.trace(ray.orientations(t,t),strict=True)
        p = tuple((a.l+a.h)//2 for a in box)
        endpoint = max(endpoint,field._ceil_sqrt(sum(
            max(a.h-v,v-a.l)**2 for a,v in zip(box,p))))
        path.append(p)
    xy = [tuple(int((v-u)*ctx.S) for v,u in zip(p,shift)) for p in sorted(set(pts))]
    forward,reverse,rms = field._distances(path,xy)
    pad = endpoint+(acc+8*n*n-1)//(8*n*n)+4
    data = [[[str(a),str(c)] for a,c in sorted(set(pts))],
            list(map(str,turns)),list(map(str,shift)),str(pitch)]
    return dict(kind="long_arm_snell_v1",duration_s=str(duration),bits=88,segments=n,
                input_sha256=sha256(field.encode(data).encode()).hexdigest(),
                unique_points=len(xy),
                curve_to_points_mm=field._interval(forward,pad,ctx.S),
                points_to_curve_mm=field._interval(reverse,pad,ctx.S),
                hausdorff_mm=field._interval(max(forward,reverse),pad,ctx.S),
                rms_points_mm=field._interval(rms,pad,ctx.S))


def candidate(pts,pitch,radius2,x,long_arm,prior=None):
    if prior is None:
        row = search(x,pts,pitch,long_arm)
    else:
        row = {k:prior[k] for k in ["start","turns_then_static","shift","trials_px"]}
    values,offset = row["turns_then_static"],row["shift"]
    require(sorted(map(Q,values[:3]))==sorted(map(field.number,x[:3])),"changed turns")
    require(all((Q(values[i])!=0)==(Q(values[i+3])>0 and Q(values[i+9])>1)
                for i in range(3)), "active count")
    if long_arm:
        m = long_metric(pts,values,offset,pitch)
    else:
        m = field.measure(pts,values,offset,tol=str(pitch/20))
    lo,hi = map(Q,m["hausdorff_mm"])
    ok = 400*hi*hi<=radius2
    require(ok or 400*lo*lo>radius2,"refine ambiguous measurement")
    row.update(metric=m,pixel_pitch=str(pitch),h_px=base.outward(lo/pitch,hi/pitch),
               rms_px=base.outward(*(Q(v)/pitch for v in m["rms_points_mm"])),
               pass_5pct=ok,limit_px=float(radius2)**.5/float(pitch)/20)
    return row


def run(previous=None):
    D = next((base.ROOT / "resources/References").glob("Duma 2021*"))
    rows = {}
    for name,mask,pitch,radius2,x in observations():
        old = previous["panels"][name] if previous is not None else {}
        best = candidate(mask,pitch,radius2,x,False,old.get("best"))
        row = dict(best=best,mask_sha256=ratio_replay.digest(mask,pitch))
        print(name, best["start"], best["h_px"], best["pass_5pct"],flush=True)
        if name[:2] in MEAN_MM:
            # Estimate scale by equating the original outer raster extent to
            # the table's mean radius. Retain it for the revised mask as well.
            mm = Q(MEAN_MM[name[:2]])
            factor = Q(round(float(mm)/float(radius2)**.5*1.e10),10**10)
            cloud = [(u*factor,v*factor) for u,v in mask]
            sim = candidate(cloud,pitch*factor,radius2*factor*factor,x,True,old.get("long_arm"))
            row.update(long_arm=sim,scale_factor=str(factor),mean_radius_mm=str(mm))
            print(name,"long arm",sim["h_px"],sim["pass_5pct"],flush=True)
        rows[name] = row
    require(len(rows)==14,"mask inventory")
    return dict(duma_pdf_sha256=sha256(D.read_bytes()).hexdigest(),panels=rows)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search",action="store_true")
    ap.add_argument("--save",action="store_true")
    args=ap.parse_args()
    if args.save and (not args.search or OUT.exists()):
        ap.error("--save requires --search and a new output path")
    saved = None if args.save else base.read(OUT)
    new = run(None if args.search else saved)
    if args.save:
        with OUT.open("x",encoding="utf-8") as f:
            json.dump(new,f,indent=1,sort_keys=True,allow_nan=False)
            f.write("\n")
    else:
        require(saved==new,"apparatus receipt mismatch")
    print("Constant-speed apparatus verification passed.")

