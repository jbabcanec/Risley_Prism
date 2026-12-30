"""Infer a physically verified scanner from an unordered point set or image."""
import argparse
import csv
from fractions import Fraction as Q
from pathlib import Path
import json
import os

from . import lower, verify_curve
from research.full18.realizability_2026_12_22.engine.problem import Problem, number, read_json
from research.full18.realizability_2026_12_22.engine.proof import FIELDS

MODEL = "december_centered_normal_full_motor_cycle"
FORMAT = "wedge_blind_shape_1"


def _problem(points,eps):
    p = Problem(points,eps,ordered=False)
    if not p.points:
        raise ValueError("empty pattern")
    return tuple(sorted(set(p.points))),p.epsilon


def _proof(points,e,count,cap,detail,width):
    import numpy as np
    from . import propose as search
    y = np.asarray(points,float)
    tree = search.cKDTree(y)
    for x in search.candidates(y,count,e,cap=cap,detail=detail,width=width):
        if not np.isfinite(x).all():
            continue
        # This cheap rejection cannot raise the lower bound.
        merit = search._score(x,y,tree,8192)
        if merit>1.35*float(e)+.002:
            continue
        x = list(map(number,x))
        cert = verify_curve.certify(points,e,x,search.PERIOD)
        if cert:
            return dict(count=count,period_s=search.PERIOD,
                        hardware=dict(zip(FIELDS,map(str,x))),path=cert)
    return None


def solve(points,eps,*,cap=5,detail=14,width=4,deep=True):
    """Return a feasible design and bounds on the minimum count, if available.

    The search explores primitive integer turn sets with distinct nonzero
    entries. Exclusions never assume this restriction or the search cap.
    """
    if not (type(cap) is int and 1<=cap<=28 and type(detail) is int and detail>=4
            and type(width) is int and width>=1):
        raise ValueError("expected integer turn cap 1..28, grid >=4 and width >=1")
    pts,e = _problem(points,eps)
    bound = 1
    proof = None
    witness = None
    def result():
        return dict(format=FORMAT,model=MODEL,epsilon_mm=str(e),
                    status=("UNKNOWN" if witness is None else
                            "MINIMUM" if witness["count"]==bound else "FEASIBLE"),
                    lower_count=bound,upper_count=None if not witness else witness["count"],
                    exclusion=proof,witness=witness)
    for n in range(1,4):
        if n<3:
            reject = lower.exclude(pts,e,n)
            if reject:
                bound,proof = n+1,dict(test="symmetry",receipt=reject)
                continue
        witness = _proof(pts,e,n,cap,detail,width)
        if witness:
            return result()
        if n==2:
            from . import radial
            reject = radial.exclude(pts,e)
            if reject:
                bound,proof = 3,dict(test="radial",receipt=reject)
        if n==3 and deep and cap>1:
            witness = _proof(pts,e,n,cap,detail+7,width+3)
    return result()


def verify(points,eps,receipt):
    """Recheck the design and any lower bound. UNKNOWN alone is not a proof."""
    try:
        pts,e = _problem(points,eps)
        d = receipt
        if (d["format"]!=FORMAT or d["model"]!=MODEL or d["epsilon_mm"]!=str(e)
                or type(d["lower_count"]) is not int or d["lower_count"] not in (1,2,3)):
            return False
        n = d["lower_count"]
        l = d["exclusion"]
        if n==1:
            if l is not None:
                return False
        elif l["test"]=="symmetry":
            if not lower.verify(pts,e,n-1,l["receipt"]):
                return False
        elif n==3 and l["test"]=="radial":
            from . import radial
            if not radial.verify(pts,e,l["receipt"]):
                return False
        else:
            return False
        w = d["witness"]
        if w is None:
            return n>1 and d["upper_count"] is None and d["status"]=="UNKNOWN"
        x = [number(w["hardware"][key]) for key in FIELDS]
        count = sum(x[i+3]>0 and x[i+9]>1 for i in range(3))
        if (any(x[14:]) or not n<=count<=3 or type(w["count"]) is not int
                or type(d["upper_count"]) is not int or count!=w["count"]
                or count!=d["upper_count"]):
            return False
        if d["status"]!=("MINIMUM" if n==count else "FEASIBLE"):
            return False
        return verify_curve.verify(pts,e,x,w["period_s"],w["path"])
    except (KeyError,TypeError,ValueError,AttributeError,IndexError,ArithmeticError):
        return False


def image_points(path,*,mm_per_pixel=None,origin=None,threshold=None):
    """Use all foreground pixel centers. Assume a plain monochrome background.

    Transparent backgrounds are composited on white. Axes are right and up.
    Without a calibration choose 6 mm for the outer radius.
    """
    from PIL import Image
    import numpy as np
    with Image.open(path) as image:
        im = image.convert("RGBA")
        bg = Image.new("RGBA",im.size,"white")
        bg.alpha_composite(im)
        arr = np.asarray(bg.convert("L"),int)
    h,w = arr.shape
    cx,cy = map(number,origin) if origin is not None else (Q(w-1,2),Q(h-1,2))
    border = np.median(np.r_[arr[0],arr[-1],arr[:,0],arr[:,-1]])
    contrast = abs(arr-border)
    level = (max(1,round(contrast.max()*.5)) if threshold is None else int(threshold))
    if not 1<=level<=255:
        raise ValueError("contrast threshold must be in 1..255")
    i,j = np.nonzero(contrast>=level)
    if not len(i):
        raise ValueError("no foreground pixels")
    r = np.hypot(j-float(cx),i-float(cy)).max()
    if r<=0:
        raise ValueError("pattern has zero extent")
    scale = number(mm_per_pixel) if mm_per_pixel is not None else Q(round(6.e8/r),10**8)
    if scale<=0:
        raise ValueError("expected positive pixel size")
    pts = [((int(x)-cx)*scale,(cy-int(y))*scale) for x,y in zip(j,i)]
    meta = dict(origin_px=[str(cx),str(cy)],mm_per_pixel=str(scale),contrast=level,
                calibrated=mm_per_pixel is not None,foreground=len(pts))
    return pts,meta


def _input(a):
    path = a.input
    if path.suffix.lower()==".json":
        data = read_json(path,decimal=True)
        if isinstance(data,dict):
            return data["observations"],number(a.epsilon if a.epsilon is not None else data["epsilon"]),None
        if a.epsilon is None:
            raise ValueError("supply --epsilon in mm")
        return data,number(a.epsilon),None
    if path.suffix.lower()==".csv":
        if a.epsilon is None:
            raise ValueError("supply --epsilon in mm")
        with path.open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        if rows and rows[0] in (["x","y"],["x_mm","y_mm"]):
            rows = rows[1:]
        return rows,number(a.epsilon),None
    pts,meta = image_points(path,mm_per_pixel=a.mm_per_pixel,origin=a.origin,threshold=a.threshold)
    e = number(a.epsilon) if a.epsilon is not None else 3*number(meta["mm_per_pixel"])
    return pts,e,meta


def summary(d):
    p = d["witness"]
    return dict(status=d["status"],minimum_at_least=d["lower_count"],
                working_count=d["upper_count"],
                turns=p["path"]["turns"] if p else None,
                verified_upper_mm=float(Q(p["path"]["upper_mm"])) if p else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path,help="clean bitmap, JSON point list, or two-column CSV")
    ap.add_argument("--epsilon",help="Euclidean Hausdorff allowance in mm, default 3 pixels for images")
    ap.add_argument("--mm-per-pixel",help="image calibration, default outer radius 6 mm")
    ap.add_argument("--origin",nargs=2,metavar=("X","Y"),help="optical axis in pixels from top left")
    ap.add_argument("--threshold",type=int,help="minimum grayscale contrast against median border")
    ap.add_argument("--cap",type=int,default=5,help="largest absolute number of signed turns explored")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("-o","--output",type=Path)
    out.add_argument("--verify",type=Path)
    a = ap.parse_args()
    try:
        for v in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ[v]="1"
        pts,e,meta = _input(a)
        if a.verify:
            d = read_json(a.verify)
            ok = d.get("image")==meta and verify(pts,e,d)
            print(json.dumps(dict(verified=ok,**(summary(d) if ok else {}))))
            return 0 if ok else 1
        d = solve(pts,e,cap=a.cap)
        if meta is not None:
            d["image"] = meta
        if (d["witness"] or d["exclusion"]) and not verify(pts,e,d):
            raise ArithmeticError("generated proof failed replay")
        body = json.dumps(d,indent=2,allow_nan=False)
        if a.output:
            with a.output.open("x",encoding="utf-8") as f:
                f.write(body+"\n")
            print(json.dumps(summary(d)))
        else:
            print(body)
        return 3 if d["status"]=="UNKNOWN" else 0
    except (OSError,TypeError,ValueError,ArithmeticError,KeyError) as exc:
        ap.error(str(exc))


if __name__=="__main__":
    raise SystemExit(main())
