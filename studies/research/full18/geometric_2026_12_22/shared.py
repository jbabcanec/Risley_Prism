"""Find and certify one two-wedge instrument for a group of ordered scans.

Only the signed motor rates and the part of each motion being observed
vary. Replay needs only Python. Fitting uses NumPy and SciPy.
"""
import argparse
from fractions import Fraction as Q
import json
from pathlib import Path
from . import closed_radial, pathproof, scan
from research.full18.realizability_2026_12_22.engine.problem import number, read_json
from research.full18.realizability_2026_12_22.engine.proof import FIELDS

HERE = Path(__file__).resolve().parent


def _home(seeds):
    import numpy as np
    # theta2 - k*theta1 is invariant under a change of time origin.
    k = np.array([x[1]/x[0] for x,t in seeds])
    u = np.array([x[7] - x[1]*x[6]/x[0] for x,t in seeds])
    grid = np.arange(-4096,4096)/8192
    phase = u[:,None]+k[:,None]*grid
    vec = np.mean(np.exp(2j*np.pi*phase),axis=0)
    i = np.argmax(abs(vec)-abs(grid)*1e-7)
    return grid[i], np.angle(vec[i])/(2*np.pi)


def _polish(x,t,y):
    """Handle a nearly stationary component at an active coordinate constraint."""
    import numpy as np
    from .fit_curve import optics
    for _ in range(3):
        err = abs(optics.forward(x,t)-y).max(axis=1)
        ids = np.where(err>0.09)[0]
        if not len(ids):
            break
        a = np.r_[t[0]-.1,t[:-1]+.0001][ids]
        b = np.r_[t[1:]-.0001,t[-1]+.1][ids]
        if np.any(a>=b):
            break
        for j in range(16):
            q,w = (2*a+b)/3,(2*b+a)/3
            test = (abs(optics.forward(x,q)-y[ids]).max(axis=1) <
                    abs(optics.forward(x,w)-y[ids]).max(axis=1))
            b,a = np.where(test,w,b),np.where(test,a,q)
        u = t.copy()
        u[ids] = (a+b)/2
        if (np.diff(u)>0).all():
            t = u
    return t


def propose(records):
    """Jointly fit a family of roughly 3 mm traces with integer ratios.

    The record names are never inspected. The 45 mm, n=1.50 initialization,
    trust regions and rounding are design choices for this search. A miss
    makes no claim about solvability for this or any other hardware.
    """
    import numpy as np
    from . import fit_curve as f
    ys = [np.asarray(points,float) for points in records]
    seeds = [f.fit_axes(y) for y in ys]
    X = np.array([x.copy() for x,t in seeds])
    ts = [t.copy() for x,t in seeds]
    home = _home(seeds)
    X[:,16:18] = X[:,16:18].mean(axis=0)
    X[:,3:5] = .058
    X[:,11:14] = [1,45,3]
    for i,x in enumerate(X):
        ts[i] += (x[6]-home[0])/x[0]
        x[6:8] = home
    for it in range(8):
        mat,vec = [],[]
        for j,(x,y,t) in enumerate(zip(X,ys,ts)):
            t = ts[j] = _polish(x,f._nearest_axes(x,t,y),y)
            q,_,perp,r,B = f._normal(x,t,y,[16,17,3,4,13,6,7])
            scale = np.maximum(np.sum(abs(perp),axis=1),1e-15)
            # Identical slopes have one shared derivative, the column sum.
            A = np.column_stack([B[:,:2],B[:,2]+B[:,3],B[:,4:]])
            mat.append(A/scale[:,None])
            vec.append(r/scale)
        lp = f._step(np.vstack(mat),np.hstack(vec),[.05,.05,.004,1.,.03,.03])
        if not lp.success or np.linalg.norm(lp.x[:-1])<1e-7:
            break
        X[:,16:18] += lp.x[:2]
        X[:,3:5] += lp.x[2]
        X[:,13] += lp.x[3]
        X[:,6:8] += lp.x[4:6]
    # Short rational settings and 1 ms progress knots. The same settings
    # are used for every run. Nothing is rounded in proof replay.
    z = [Q(str(float(v))) for v in X[0]]
    z[3] = z[4] = z[3].limit_denominator(200)
    for i,den in ((6,3600),(7,3600),(13,100),(16,1000),(17,1000)):
        z[i] = Q(round(z[i]*den),den)
    for x,y,t in zip(X,ys,ts):
        x[3:] = z[3:]
        t = _polish(x,f._nearest_axes(x,t,y),y)
        # Select the first nonnegative start in this orbit.
        t = t - np.floor(t[0]*abs(x[0]))/abs(x[0])
        factor = 16*abs(x[1])
        v = [Q(str(float(r))) for r in x[:3]]
        v = [r/(16*abs(v[1])) for r in v]
        yield v+z[3:],[Q(int(ms),1000) for ms in np.rint(1000*factor*t)]


def build(records,epsilon=".095"):
    data = {}
    for (name,pts),(x,t) in zip(records.items(),propose(records.values()),strict=True):
        cert = pathproof.certify(x,t,pts,epsilon,metric="axis")
        if not cert:
            raise ValueError("inconclusive joint fit for "+name)
        data[name] = dict(hardware=dict(zip(FIELDS,map(str,x))),
                          progress_ms=[int(1000*v) for v in t],path=cert)
    return data


def verify(records,data,epsilon=".095"):
    """Replay all times, the static equality, full cycles and common fast speed."""
    try:
        if not records or data.keys()!=records.keys():
            return False
        base = None
        for name,pts in records.items():
            d = data[name]
            x = tuple(number(d["hardware"][k]) for k in FIELDS)
            if base is not None and x[3:]!=base:
                return False
            base = x[3:]
            if not (x[3]==x[4]>0 and x[9]==x[10]>1 and x[11]==1
                    and x[2]==x[5]==x[8]==x[14]==x[15]==0
                    and abs(x[1])==Q(1,16) and 0<abs(x[0])<abs(x[1])):
                return False
            ms = d["progress_ms"]
            if not ms or any(type(v) is not int for v in ms) or ms[0]<0:
                return False
            t = [Q(v,1000) for v in ms]
            if scan.periods(x,t)<1 or not d["path"]["global_travel"]:
                return False
            if not pathproof.verify(x,t,pts,epsilon,d["path"],metric="axis"):
                return False
        return True
    except (KeyError,TypeError,IndexError,ValueError,ArithmeticError,AttributeError):
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output",type=Path,help="fit again and create a new proof file")
    args = ap.parse_args()
    records = dict(closed_radial.archived())
    if args.output:
        import os
        for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
            os.environ[name] = "1"
        data = build(records)
    else:
        data = read_json(HERE/"shared.json")
    if not verify(records,data):
        raise ValueError("joint proof failed")
    for name,d in data.items():
        print(name, [d["hardware"][k] for k in FIELDS[:2]],"Hz",
              d["progress_ms"][0],d["progress_ms"][-1],"ms",
              float(1000*Q(d["path"]["upper_mm"])),"um")
    if args.output:
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=1,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    main()
