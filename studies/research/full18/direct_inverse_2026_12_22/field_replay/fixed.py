"""Fixed-ratio follow-up on unchanged masks. Distinct from the blind replay."""
import replay as r
from replay import np, Q, fit, field, require
import json
from scipy.optimize import minimize
from scipy.spatial import cKDTree

OUT = r.HERE / "fixed_ratios.json"
TAGS = ["D3","D4","T4"]


def points(tag):
    if tag == "T4":
        return next((p,pitch) for k,p,pitch in field.targets() if k == "T4_image")
    pts, info = r.panels.source(tag)
    return pts,Q(info["scale"])


def getstart(tag, label):
    old = r.read(r.OUTPUT)
    key = "D4c" if tag == "D4" else tag
    seed = old["masks"][key] if label == "mask" else old["calibrated"][tag]
    x = np.array([float(Q(v)) for v in seed["turns_then_static"]])
    b = np.array([float(Q(v)) for v in seed["shift"]])
    return x,b


def z(u):
    return u[...,0]+1j*u[...,1]


def xy(a):
    return np.column_stack((a.real,a.imag))


def linearize(x, offset, t, y, tree, ids):
    out, valid, J, *_ = fit._rays(x,t,True)
    require(valid.all(), "invalid trial")
    path = z(out)+offset
    a = J[:,0,ids]+1j*J[:,1,ids]
    mean = a.mean(axis=0)
    A = np.column_stack((np.ones(len(t)),np.full(len(t),1j),a-mean))
    # Locally normal distances to the curve and to all the ink. For reverse
    # distances project onto both adjacent chords of the closest vertex.
    pts = xy(path)
    f = path-z(y[tree.query(pts)[1]])
    ii = cKDTree(pts).query(y)[1]
    a = np.stack(((ii-1)%len(t),ii))
    b = (a+1)%len(t)
    v = path[b]-path[a]
    u = np.clip(((z(y)-path[a])*v.conj()).real/np.maximum(abs(v)**2,1.e-24),0,1)
    d = path[a]+u*v-z(y)
    sel = abs(d).argmin(axis=0), np.arange(len(y))
    i,j,s,rev = a[sel],b[sel],u[sel],d[sel]
    value = max(abs(rev).max(),abs(f).max())
    # The largest residual in each arc bin in both directions determines
    # a small linear minimax problem. Keep the next-worst opposing sign too.
    stacks = []
    for residual, start, end, frac in ((f,np.arange(len(t)),np.arange(len(t)),np.zeros(len(t))),
                                        (rev,i,j,s)):
        n = residual/np.maximum(abs(residual),1.e-15)
        vt = path[(start+1)%len(t)]-path[(start-1)%len(t)]
        group = (start*192//len(t))*2+((vt.conj()*n).imag>0)
        high = np.full(384,-1.)
        np.maximum.at(high,group,abs(residual))
        pick = np.where(abs(residual)>=high[group])[0]
        p = pick[np.argsort(-abs(residual[pick]))[:130]]
        D = A[start[p]]+frac[p,None]*(A[end[p]]-A[start[p]])
        stacks.append(np.column_stack(((D*n[p,None].conj()).real,abs(residual[p]))))
    mat = np.vstack(stacks)
    return value, mat[:,:-1], mat[:,-1], mean


def improve(x,b,pts,steps=20,frozen=False):
    y = np.asarray(pts,float)
    tree = cKDTree(y)
    ids = [3,4,6,7,14,15,16,17]
    lower = np.array([1.e-5,1.e-5,-np.inf,-np.inf,-.0348,-.0348,-5,-5])
    upper = np.array([.324,.324,np.inf,np.inf,.0348,.0348,5,5])
    trust = np.array([.25,.25,.025,.025,.025,.025,.020,.020,2.,2.])
    if frozen:
        ids = []
        lower,upper,trust = lower[:0],upper[:0],trust[:2]
    shift = complex(*b)
    t = np.arange(4096)/4096.
    best = np.inf
    radius = 1.
    for it in range(steps):
        val, A, d, mean = linearize(x,shift,t,y,tree,ids)
        if val < best:
            best, bx, bs = val,x.copy(),shift
            radius = min(1.,radius*1.3)
        else:
            radius *= .50
            if radius < .001:
                break
            x,shift = bx.copy(),bs
            val,A,d,mean = linearize(x,shift,t,y,tree,ids)
        # Trust region in the dimensionless variables, scaled separately
        # for adjustments to the beam, wedge angles and translation.
        lo = np.r_[[-radius]*2,(lower-x[ids])/trust[2:]]
        hi = np.r_[[radius]*2,(upper-x[ids])/trust[2:]]
        bounds = list(zip(np.maximum(lo,-radius),np.minimum(hi,radius)))+[(0,None)]
        B = np.column_stack((-A*trust,np.ones(len(d))))
        fun = lambda u: u[-1]+.00001*(u[:-1]@u[:-1])
        jac = lambda u: np.r_[.00002*u[:-1],1.]
        con = dict(type="ineq",fun=lambda u:B@u-d,jac=lambda u:B)
        opt = minimize(fun,np.r_[np.zeros(len(trust)),val],jac=jac,method="SLSQP",
                       bounds=bounds,constraints=con,options=dict(maxiter=40,ftol=1.e-10))
        h = opt.x[:-1]*trust
        if np.max(abs(h))<1.e-7:
            break
        x = x.copy()
        x[ids] += h[2:]
        if not frozen:
            x[6:8] = (x[6:8]+.5)%1.-.5
        shift += complex(*h[:2])-mean@h[2:]
    return best,bx,[bs.real,bs.imag]

def steep(x,b):
    def arms(x):
        return x[12]+x[13]*np.array([2,1])+[3/x[10]+3,3]
    amp = x[3:5]*(x[9:11]-1)*arms(x)
    y = x.copy()
    y[3:5] = .29
    y[12:14] = 20,5
    for _ in range(5):
        y[9:11] = 1+amp/(y[3:5]*arms(y))
    return y,b


def rotational(tag,pts,pitch):
    """Exclude ALL translated axial full cycles at prescribed ratios, if possible.

    For each p of the ink and rotation R about the unknown center c through a
    multiple of a symmetry angle, distance(R(p),ink) <= 2*eps is necessary.
    The KD tree merely chooses a violation candidate for each center box.
    """
    order = abs(r.rotation.RATIOS[tag]-1)
    pix = [(a/pitch,b/pitch) for a,b in pts]
    require(all(a.denominator == b.denominator == 1 for a,b in pix), "pixel coordinates")
    y = np.array(pix,dtype=np.int64)
    high = int((y*y).sum(axis=1).max())
    # The orbit of any point of a rotationally invariant curve averages to
    # its center. Every curve point has radius <=1.05 times the ink radius.
    require(high*21**2 < 180**2*20**2, "bad initial box")
    tree = cKDTree(y)
    rotations = [r.CTX.rotation(Q(i,order)) for i in range(1,order)]
    w = np.exp(2j*np.pi*np.arange(1,order)/order)
    data = z(y)
    d = tree.query(xy((data*w[:,None]).ravel()))[0].reshape((order-1,len(y)))
    probes = np.unique(np.r_[np.argsort(-d,axis=1)[:,:30].ravel(),
                             np.arange(0,len(y),77)])
    scale = 10000
    X,Y = (y*scale).T
    stack = [(Q(0),Q(0),Q(180),0)]
    leaves,depth = 0,0
    def gap(coord,iv):
        low = (iv.l*scale)//r.CTX.S
        hi = -((-iv.h*scale)//r.CTX.S)
        # Past this bound, int64 squares could become unsafe.
        require(max(abs(low),abs(hi)) < 2000*scale, "overflow guard")
        return np.maximum(np.maximum(low-coord,coord-hi),0)
    while stack:
        a,b,h,k = stack.pop()
        center = complex(float(a),float(b))
        guess = (data[probes]-center)*w[:,None]+center
        d = tree.query(xy(guess.ravel()))[0]
        j,i = np.unravel_index(d.argmax(),guess.shape)
        x,y0 = map(int,y[probes[i]])
        c,s = rotations[j]
        u = r.CTX.iv(a-h,a+h)
        v = r.CTX.iv(b-h,b+h)
        rx = c*x-s*y0+(1-c)*u+s*v
        ry = s*x+c*y0-s*u+(1-c)*v
        dist2 = int((gap(X,rx)**2+gap(Y,ry)**2).min())
        # 2*eps = maximum ink radius / 10.
        if dist2*100 > high*scale**2:
            leaves += 1
            depth = max(depth,k)
            continue
        if k >= 13 or leaves>1000:
            return dict(excluded=False,leaves=leaves,point=[float(a),float(b)])
        for da in (-h/2,h/2):
            for db in (-h/2,h/2):
                stack.append((a+da,b+db,h/2,k+1))
    return dict(excluded=True,leaves=leaves,depth=depth,order=order)


def alternate(x,b):
    # Reverse the order of *both* motor settings and nominal amplitudes.
    # This changes the physical model, so retrace it in that order.
    a = x.copy()
    a[:2] = x[:2][::-1]
    a[6:8] = x[6:8][::-1]
    arm = x[12]+x[13]*np.array([2,1])+[3/x[10]+3,3]
    a[3:5] = (x[3:5]*arm)[::-1]/arm
    return a,b


def search(tag,p):
    x,b = getstart(tag,"mask")
    if tag == "T4":
        common,shift = getstart(tag,"common")
        value, kept, moved = improve(common,shift,p,steps=10,frozen=True)
        require(np.array_equal(kept,common),"shared optics changed")
        yield "shared_translation_only",kept,moved
        yield "shared_refined",*improve(common,shift,p)[1:]
    yield "mask_refined",*improve(x,b,p)[1:]
    trials = []
    for swapped in (False,True):
        start = alternate(x,b) if swapped else (x,b)
        val, a, c = improve(*steep(*start),p)
        trials.append((val,swapped,a,c))
    _,swapped,a,c = min(trials,key=lambda t:t[0])
    yield "steep_swapped" if swapped else "steep", a, c


def run(old=None):
    results = {}
    baseline = r.read(r.OUTPUT)
    for tag in TAGS:
        p,pitch = points(tag)
        # The original input digest binds the mask plus its blind candidate and
        # verification tolerance. Recompute it to catch any changed pixel.
        ref = baseline["masks"][tag]
        data = [[[str(x),str(y)] for x,y in sorted(set(p))],ref["turns_then_static"],
                ref["shift"],ref["metric"]["tol_mm"]]
        digest = r.sha256(field.encode(data).encode()).hexdigest()
        require(digest == ref["metric"]["input_sha256"], "original mask changed")
        row = dict(unchanged_mask_sha256=digest,
                   model_mm_per_pixel=str(pitch), candidates={})
        require(len(p)==baseline["masks"][tag]["metric"]["unique_points"],"wrong image")
        if tag != "T4":
            row["axial_obstruction"] = rotational(tag,p,pitch)
        if old is None:
            seq = search(tag,p)
        else:
            seq = ((label,a["turns_then_static"],a["shift"])
                   for label,a in old[tag]["candidates"].items())
        for label,x,b in seq:
            if label == "shared_translation_only":
                require(list(map(field.number,x)) == list(map(field.number,getstart(tag,"common")[0])),
                        "shared scanner changed")
            data = r.check_mask(tag,p,pitch,x,b)
            require(data["matches_ratio"], "changed ratio")
            row["candidates"][label] = data
            print(tag,label,"H px",data["h_px"],"RMS px",data["rms_px"],
                  "passes 5%",data["pass_five_percent"],flush=True)
        results[tag] = row
    return results


if __name__=="__main__":
    ap = r.argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--search",action="store_true")
    ap.add_argument("--save",action="store_true")
    a = ap.parse_args()
    if a.save and (not a.search or OUT.exists()):
        ap.error("--search --save requires a fresh destination")
    old = None if a.save else r.read(OUT)
    new = run(None if a.search else old)
    if a.save:
        with OUT.open("x",encoding="utf-8") as f:
            json.dump(new,f,indent=2,allow_nan=False)
            f.write("\n")
    else:
        require(new==old,"fixed-ratio receipt changed")
    print("Fixed-ratio replay passed.")
