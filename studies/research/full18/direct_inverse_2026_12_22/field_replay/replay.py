"""Replay figure data on the December Snell chart. No sources are overwritten.

python -B research/full18/direct_inverse_2026_12_22/field_replay/replay.py
    checks the saved proposals with the exact continuous scorer.
Add --search to repeat the floating two-wedge proposals and discrete solves.
Add --save to create new receipts in this folder. Existing files are protected.
"""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "1"
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import csv
import json
import math
from fractions import Fraction as Q
from hashlib import sha256

import fitz
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from research.full18.blind_shape_2026_12_22 import propose
from research.full18.geometric_inverse_2026_12_22 import field, field_audit, rank_two, shared_report
from research.full18.realistic_shape_2026_12_22 import profile, rotation
from research.full18.realistic_shape_2026_12_22.external import panels, recheck
from research.full18.realizability_2026_12_22.engine import fit
from research.full18.realizability_2026_12_22.engine.bounds import Rays, arithmetic, in_prior

GEOM = BASE / "geometric_inverse_2026_12_22"
OUTPUT = HERE / "receipts.json"
CSV = HERE / "scores.csv"
CTX = arithmetic(96)
RHO = Q(1, 64)


def require(test, why):
    if not test:
        raise ArithmeticError(why)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def outward(a, b):
    return [math.nextafter(float(a), -math.inf), math.nextafter(float(b), math.inf)]


def phase_patch(x):
    """Derivative enclosure for two active faces near independent quadrature.

    Differentiate the actual vector Snell recursions at fixed optics with
    respect to the two *radian* azimuths. Verify positive traversal separately
    using the repository strict ray tracer. Unit = model mm² / radian².
    """
    x = list(map(field.number, x))
    active = [i for i in range(3) if x[3+i] > 0 and x[9+i] > 1]
    require(active == [0, 1] and x[5] == 0, "unexpected active slots")
    # Static control experiment. Each motor can be re-positioned separately.
    x[:3] = [Q(0)] * 3
    x[6:9] = [Q(0), Q(1,4), Q(0)]
    require(in_prior(x, "december", CTX), "outside prior")
    ray = Rays([(v,v) for v in x], "december", CTX)
    rot = [CTX.rotation(t, RHO if i < 2 else 0) for i,t in enumerate(x[6:9])]
    ray.trace(iter(rot), strict=True)
    zero = CTX.iv(0)
    a, b, q, w = ray.initial
    partials = [(zero,zero,zero,zero)] * 2
    for i,(r,n2,contrast,crit,gap,_) in enumerate(ray.stages):
        c,s = rot[i]
        u,v = r*c, r*s
        h = (n2-q.sq()-w.sq()).root()
        p = h-u*q-v*w
        root = (p.sq()-crit).root()
        k = contrast/(p+root)
        z = h-k
        Qx,Qy = q+k*u, w+k*v
        glass = (3+u*a+v*b)/p
        ex,ey = a+glass*q, b+glass*w
        flight = (gap-u*ex-v*ey)/z
        for j,(da,db,dq,dw) in enumerate(partials):
            du,dv = (-v,u) if i == j else (zero,zero)
            dh = -(q*dq+w*dw)/h
            dp = dh-du*q-u*dq-dv*w-v*dw
            dk = -k*dp/root
            dz = dh-dk
            dQx,dQy = dq+dk*u+k*du, dw+dk*v+k*dv
            dg = (du*a+u*da+dv*b+v*db-glass*dp)/p
            dex,dey = da+dg*q+glass*dq, db+dg*w+glass*dw
            df = -(du*ex+u*dex+dv*ey+v*dey+flight*dz)/z
            partials[j] = (dex+df*Qx+flight*dQx, dey+df*Qy+flight*dQy, dQx, dQy)
        a,b,q,w = ex+flight*Qx, ey+flight*Qy, Qx, Qy
    d = partials[0][0]*partials[1][1]-partials[1][0]*partials[0][1]
    require(d.l > 0, "independent phase patch inconclusive")
    # Independent point check against the existing floating analytic Jacobian.
    _, ok, jac, *_ = fit._rays(np.array(x,float), np.array([0.]), True)
    j0 = float(np.linalg.det(jac[0,:,6:8]))/(2*math.pi)**2
    require(ok[0] and d.l/CTX.S < j0 < d.h/CTX.S, "point cross-check failed")
    return outward(Q(d.l,CTX.S), Q(d.h,CTX.S))


def rig(x, shift):
    return dict(turns_then_static=[str(field.number(v)) for v in x],
                shift=[str(field.number(v)) for v in shift],
                active=[1,2], det_mm2_per_rad2=phase_patch(x))


def check_mask(tag, pts, pitch, x, shift=(0,0)):
    receipt = field.measure(pts, x, shift, tol=".0006")
    h = receipt["hausdorff_mm"]
    require(h[0] > 3*pitch or h[1] <= 3*pitch, "refine 3px decision")
    radius = max(a*a+b*b for a,b in pts)
    require(Q(h[0])**2*400 > radius or Q(h[1])**2*400 <= radius,
            "refine 5 percent decision")
    speeds = sorted([field.number(i) for i in x[:2]], key=abs)
    ratio = speeds[1]/speeds[0]
    # Uniform translation of the origin puts each mask back on its pixel grid.
    x0,y0 = pts[0]
    xy = [((a-x0)/pitch,(b-y0)/pitch) for a,b in pts]
    require(all(a.denominator == b.denominator == 1 for a,b in xy), "off grid")
    groups = recheck.components([(int(a),int(b)) for a,b in xy])
    return dict(**rig(x,shift), metric=receipt, model_mm_per_pixel=str(pitch),
                expected_ratio=rotation.RATIOS[tag], fitted_ratio=str(ratio),
                matches_ratio=(ratio == rotation.RATIOS[tag]),
                pass_three_px=h[1] <= 3*pitch,
                pass_five_percent=Q(h[1])**2*400 <= radius, components_3px=groups,
                h_px=outward(Q(h[0])/pitch, Q(h[1])/pitch),
                rms_px=outward(*(Q(v)/pitch for v in receipt["rms_points_mm"])))


def source_masks():
    for tag,pts,pitch in rotation.targets():
        if tag[0] in "DS":
            archive = read(panels.HERE/(tag+"_wide.json"))["source"]
            again,meta = panels.source(tag)
            require(pts == again and meta == archive, "source extraction mismatch")
            with Image.open(panels.HERE/(tag+".png")) as image:
                y,x = np.nonzero(np.asarray(image.convert("L")) == 0)
            u,v = meta["origin"]
            require(pts == [((int(i)-u)*pitch,(v-int(j))*pitch) for i,j in zip(x,y)],
                    "PNG mismatch")
        yield tag,pts,pitch


def proposals(saved):
    rows = {}
    for tag,pts,pitch in source_masks():
        if saved is None:
            # Order and duplicates carry no information. A cap of ten and a 5%
            # proposal scale are common to every mask. No ratio labels are used.
            y = sorted(set(pts))
            eps = math.sqrt(float(max(a*a+b*b for a,b in y)))/20
            x = next(propose.candidates(y, 2, eps, cap=10))
            x[:3] *= propose.PERIOD
        else:
            x = saved["masks"][tag]["turns_then_static"]
        row = check_mask(tag, pts, pitch, x)
        rows[tag] = row
        print(tag, "ratio",row["fitted_ratio"], "H px", row["h_px"],
              "RMS px", row["rms_px"], "3px components",len(row["components_3px"]),flush=True)
    require(len(rows) == 13, "missing masks")
    return rows


def calibrated():
    common = read(GEOM/"common.json")["rows"]
    loo = read(GEOM/"transfer.json")["rows"]
    require(len({tuple(r["x"][3:]+r["shift"]) for r in common.values()}) == 1,
            "shared hardware or shift changed")
    rows = {}
    for tag, pts, pitch in field.targets():
        key,kind = tag.split("_")
        item = common[key+"_cloud"]
        metric = field.measure(pts,item["x"],item["shift"],tol=".0003")
        require(metric == item[kind], "common receipt mismatch")
        if kind == "image":
            rows[key] = dict(**rig(item["x"],item["shift"]), image=metric,
                             mm_per_pixel=str(pitch))
        else:
            rows[key]["cloud"] = metric
            test = loo[tag]
            held = field.measure(pts,test["x"],test["shift"],tol=".0003")
            require(test["proof"] == held, "transfer mismatch")
            floor, count = shared_report.separate(pts, test, Q(201,1000))
            require(set(test["training"]) == set(common)-{tag}, "wrong training split")
            require(count == 183 and held["hausdorff_mm"][1] <= Q(201,1000)
                    < Q(floor), "held-out threshold failed")
            rows[key]["held_out"] = dict(**rig(test["x"],test["shift"]), metric=held,
                                          alternative_lower_mm=str(floor), training=test["training"])
            print(key, "common H mm",metric["hausdorff_mm"],"held-out H mm",held["hausdorff_mm"],flush=True)
    require(sum(row["cloud"]["unique_points"] for row in rows.values()) == 1721, "wrong count")
    return rows


def programmed_targets():
    """Read the separate discrete charts, avoiding all continuous-scan assumptions."""
    with fitz.open(profile.PAPER) as doc:
        drawings = doc[18].get_drawings()
    for side, label in enumerate(("raster", "heart")):
        spots, xt, yt = [], [], []
        for item in drawings:
            r = item["rect"]
            x,y = (r.x0+r.x1)*.5,(r.y0+r.y1)*.5
            if (x > 310) != side:
                continue
            if item["type"] == "fs" and item["fill"] == (1,0,0) and all(
                    a[0] == "c" for a in item["items"]):
                spots.append((x,y))
            if item["type"] == "s" and item["color"] == (0,0,0) and len(item["items"]) == 1:
                if r.width == 0 and r.height < 8:
                    xt.append(x)
                if r.height == 0 and r.width < 8:
                    yt.append(y)
        require(len(xt) == len(yt) == 15 and len(spots) == (16,137)[side], "discrete extraction")
        grid = np.arange(-7,8)/2
        sx,ox = np.polyfit(grid,sorted(xt),1)
        sy,oy = np.polyfit(grid[::-1],sorted(yt),1)
        coords = (np.array(spots)-[ox,oy])/[sx,sy]
        yield label, [[f"{u:.6f}", f"{v:.6f}"] for u,v in coords]


def point_controls(src, offset, targets):
    # Initialize from the first Fourier coefficients of the known scanner.
    t = np.arange(256)/256
    z = (fit.forward(src,t)+offset) @ np.array([1,1j])
    c = (np.exp(-2j*np.pi*np.outer(src[:2],t)) @ z) / len(t)
    a,b = abs(c)
    x = np.array(src,float)
    x[:3] = 0
    controls = []
    for coords in targets:
        target = np.array(coords,float)
        p = complex(*target) - z.mean()
        rho = max(1.e-10,abs(p))
        alpha = math.acos(np.clip((rho*rho+a*a-b*b)/(2*rho*a),-.99999,.99999))
        beta = math.acos(np.clip((rho*rho+b*b-a*a)/(2*rho*b),-.99999,.99999))
        def error(ph):
            x[6:8] = ph
            return fit.forward(x,[0])[0]+offset-target
        def derivative(ph):
            x[6:8] = ph
            return fit._rays(x,np.array([0.]),True)[2][0,:,6:8]
        candidates = []
        for sign in (1,-1):
            init = (np.angle(p)+sign*np.array([alpha,-beta]))/(2*math.pi)
            init += src[6:8]-np.angle(c)/(2*math.pi)
            sol = least_squares(error,init,jac=derivative,max_nfev=24,
                                ftol=1.e-13, xtol=1.e-13, gtol=1.e-13)
            candidates.append((sol.cost,sol.x))
        best = min(candidates,key=lambda v:v[0])[1]
        controls.append([f"{v:.12f}" for v in (best+.5)%1-.5])
    return controls


def discrete(saved):
    src = read(GEOM/"common.json")["rows"]["T1_cloud"]
    rows = {}
    for label,targets in programmed_targets():
        if saved is None:
            controls = point_controls(np.array(src["x"]),np.array(src["shift"]),targets)
        else:
            controls = saved["discrete"][label]["phase_pairs_turns"]
        x = [field.number(v) for v in src["x"]]
        x[:3] = [Q(0)]*3
        shift = [field.number(v) for v in src["shift"]]
        bounds = []
        for obs, pair in zip(targets,controls,strict=True):
            x[6:8] = list(map(Q,pair))
            require(in_prior(x,"december",CTX),"discrete settings outside prior")
            rays = Rays([(v,v) for v in x],"december",CTX)
            pos = rays.trace(rays.orientations(Q(0),Q(0)),strict=True)
            u,v = [a+CTX.iv(b-Q(y)) for a,b,y in zip(pos,shift,obs)]
            norm = (u.sq()+v.sq()).root()
            bounds.append(math.nextafter(norm.h/CTX.S, math.inf))
        rows[label] = dict(centers_mm=targets, phase_pairs_turns=controls,
                           max_upper_mm=max(bounds), upper_mm=bounds,
                           within_1um=sum(b < .001 for b in bounds))
        print(label, len(targets),"individual pointings. Worst upper mm",max(bounds),flush=True)
    return rows


def run(saved):
    field_audit.audit()
    common_sources = (profile.PAPER, next(profile.PAPER.parent.glob("Duma 2021*")),
                      next(profile.PAPER.parent.glob("Schitea 2013*")))
    sources = {p.name:sha256(p.read_bytes()).hexdigest() for p in common_sources}
    require(rank_two.determinant((0,1))[0]>0, "general rank test failed")
    return dict(source_sha256=sources, patch_halfwidth_turns=str(RHO),
                masks=proposals(saved), calibrated=calibrated(), discrete=discrete(saved))


def table(results):
    import io
    s = io.StringIO(newline="")
    w = csv.writer(s,lineterminator="\n")
    w.writerow(["panel","comparison","count","unit","RMS_lo","RMS_hi","H_lo","H_hi",
                "data_to_curve_hi","curve_to_data_hi","ratio","reported_ratio",
                "passes_3px","passes_5pct","components_3px","det_lo_model_mm2_per_rad2"])
    def report(tag,desc,r,metric,scale,unit,mask=False):
        def val(name):
            return outward(*(Q(v)*scale for v in metric[name+"_mm"]))
        x = sorted(map(Q,r["turns_then_static"][:2]),key=abs)
        w.writerow([tag,desc,metric["unique_points"],unit,*val("rms_points"),*val("hausdorff"),
                    val("points_to_curve")[1],val("curve_to_points")[1],
                    str(x[1]/x[0]),rotation.RATIOS[tag],r["pass_three_px"] if mask else "",
                    r["pass_five_percent"] if mask else "",
                    len(r["components_3px"]) if mask else "",r["det_mm2_per_rad2"][0]])
    for tag,r in results["masks"].items():
        report(tag,"independent mask",r,r["metric"],1/Q(r["model_mm_per_pixel"]),"px",True)
    for tag,r in results["calibrated"].items():
        report(tag,"common optics centers",r,r["cloud"],1000,"um")
        report(tag,"common optics ink",r,r["image"],1000,"um")
        h = r["held_out"]
        report(tag,"held-out centers",h,h["metric"],1000,"um")
    return s.getvalue()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search",action="store_true")
    ap.add_argument("--save",action="store_true")
    args = ap.parse_args()
    if args.save and (OUTPUT.exists() or CSV.exists() or not args.search):
        ap.error("use --search --save only in a fresh output directory")
    old = None if args.save else read(OUTPUT)
    results = run(None if args.search else old)
    report = table(results)
    if args.save:
        with OUTPUT.open("x",encoding="utf-8") as f:
            json.dump(results,f,indent=2,allow_nan=False)
            f.write("\n")
        with CSV.open("x",encoding="utf-8",newline="") as f:
            f.write(report)
    else:
        require(old == results and CSV.read_text(encoding="utf-8") == report, "receipt changed")
    print("All inputs and interval metrics checked.")
