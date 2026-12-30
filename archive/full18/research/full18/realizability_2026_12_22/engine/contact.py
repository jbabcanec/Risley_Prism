"""Exact existence at contact by a verified Newton map on a hardware slice.

The witness is a box, not a claim that a finite decimal point hits a zero
band. All proof arithmetic uses integers. Floating calculations only choose
centers and independent columns during discovery.
"""
from fractions import Fraction as Q
from time import perf_counter

from .bounds import arithmetic, Rays, in_prior, Impossible, Wide
from .problem import number, encode
from .proof import rational

if "." in __package__:
    from ..complexity.rank import Dual
else:
    from complexity.rank import Dual


GEOMETRY = (16,17,13,12)
WEIGHT = (4,4,4,1,1,1,1,1,1,1,1,1,256,32,1,1,8,8)
BITS = 192
RADIUS_BITS = 74


def _groups(p):
    """Exact intersections at each timestamp, without trusting float ties."""
    if (p.prior != "december" or not p.ordered or p.mode not in ("timed","grid")
            or not p.legal_times(p.slots)):
        raise ValueError("expected legal assigned December clock")
    bands = {}
    for t,point in zip(p.slots,p.points,strict=True):
        for k,y in enumerate(point):
            a,b = y-p.epsilon,y+p.epsilon
            if (t,k) in bands:
                lo,hi = bands[t,k]
                a,b = max(lo,a),min(hi,b)
            if a>b:
                raise ValueError("empty tied band")
            bands[t,k] = a,b
    return bands


def _targets(p):
    bands = _groups(p)
    # Pin narrow or collapsed bands only. All remaining bands must pass
    # directly on the entire box, including at repeated observations.
    selected = {k:(a+b)/2 for k,(a,b) in bands.items() if b-a <= Q(1,10**8)}
    return bands,selected


def _jac(ctx,box,cols,targets):
    """Interval AD for the positive branch on the entire rectangular box."""
    e = [tuple(ctx.iv(int(i==j)) for j in cols) for i in range(18)]
    p = [Dual(ctx.iv(a,b),e[i]) for i,(a,b) in enumerate(box)]
    tx,ty,bx,by = p[14:]
    norm = (1+tx*tx+ty*ty).root()
    out = {}
    for t in dict.fromkeys(t for t,k in targets):
        q,w = tx/norm,ty/norm
        x,y = bx+6*tx,by+6*ty
        for j in range(3):
            vl,vh = box[j]
            al,ah = box[j+6]
            c,s = ctx.rotation((al+ah+t*(vl+vh))/2,
                               (ah-al+abs(t)*(vh-vl))/2)
            grad = [2*ctx.pi*(a*ctx.iv(t)+b) for a,b in zip(e[j],e[6+j],strict=True)]
            r,n = p[3+j],p[9+j]
            u = r*Dual(c,(-s*d for d in grad))
            v = r*Dual(s,(c*d for d in grad))
            h = (n*n-q*q-w*w).root()
            inc = h-u*q-v*w
            contrast = n*n-1
            radical = (inc*inc-(1+r*r)*contrast).root()
            if inc.v.l<=0:
                raise Wide
            kick = contrast/(inc+radical)
            height = 3+u*x+v*y
            glass = height/inc
            x,y = x+glass*q,y+glass*w
            air = p[12 if j==2 else 13]-u*x-v*y
            if min(height.v.l,air.v.l)<=0:
                raise Wide
            q,w = q+kick*u,w+kick*v
            flight = air/(h-kick)
            x,y = x+flight*q,y+flight*w
        out[t,0],out[t,1] = x,y
    return [out[key].d for key in targets]


def _residual(ctx,z,targets):
    ray = Rays([(a,a) for a in z],"december",ctx)
    cache = {t:ray.trace(ray.orientations(t,t),strict=True)
             for t in dict.fromkeys(t for t,k in targets)}
    return [cache[t][k]-ctx.iv(value) for (t,k),value in targets.items()]


def _inverse(a):
    """Fraction-free elimination of geometry columns first, then directions.

    Return B,d with B A = d I, d>0. Row pivots do not permute variables.
    """
    n = len(a)
    m = [row+[int(i==j) for j in range(n)] for i,row in enumerate(a)]
    prev = 1
    for j in range(n):
        k = max(range(j,n),key=lambda k:abs(m[k][j]))
        m[k],m[j] = m[j],m[k]
        pivot = m[j][j]
        if not pivot:
            raise Wide
        for i in range(j+1,n):
            v = m[i][j]
            for k in range(j+1,2*n):
                m[i][k] = (pivot*m[i][k]-v*m[j][k])//prev
        prev = pivot
    d = abs(prev)
    b = [None]*n
    for i in reversed(range(n)):
        b[i] = [(d*m[i][n+j]-sum(m[i][k]*b[k][j] for k in range(i+1,n)))//m[i][i]
                for j in range(n)]
    if any(sum(b[i][k]*a[k][j] for k in range(n)) != (d if i==j else 0)
           for i in range(n) for j in range(n)):
        raise ArithmeticError("inverse mismatch")
    return b,d


def _box(z,cols):
    return tuple((v-Q(WEIGHT[i],1<<RADIUS_BITS),v+Q(WEIGHT[i],1<<RADIUS_BITS))
                 if i in cols else (v,v) for i,v in enumerate(z))


def _test(ctx,z,cols,bands,targets):
    """Return the receipt or a dyadic Newton update. Every bound is outward."""
    box = _box(z,cols)
    if any(not in_prior(tuple(row[i] for row in box),"december",ctx) for i in (0,1)):
        raise Wide
    jac = _jac(ctx,box,cols,targets)
    res = _residual(ctx,z,targets)
    a = [[(v.l+v.h)//2 for v in row] for row in jac]
    b,d = _inverse(a)
    weights = [WEIGHT[j] for j in cols]
    R = 1<<RADIUS_BITS
    loss = [max(abs(f.l),abs(f.h))*R + sum(max(v.h-u,u-v.l)*w
              for v,u,w in zip(row,ar,weights,strict=True))
            for f,row,ar in zip(res,jac,a,strict=True)]
    if all(sum(abs(v)*w for v,w in zip(row,loss,strict=True))<d*width
           for row,width in zip(b,weights,strict=True)):
        ray = Rays(box,"december",ctx)
        cache = {}
        for (t,k),(lo,hi) in bands.items():
            if (t,k) in targets:
                continue
            if t not in cache:
                cache[t] = ray.trace(ray.orientations(t,t),strict=True)
            v = cache[t][k]
            if v.l < lo*ctx.S or v.h > hi*ctx.S:
                raise Wide
        return dict(kind="contact_box",bits=ctx.bits,center=list(map(str,z)),
                    columns=list(cols),radius_bits=RADIUS_BITS),None
    new = list(z)
    for j,row in zip(cols,b,strict=True):
        correction = Q(sum(v*(f.l+f.h) for v,f in zip(row,res,strict=True)),2*d)
        new[j] = Q(round((z[j]-correction)*ctx.S),ctx.S)
    return None,tuple(new)


def certify(p,x,stop=float("inf")):
    """Convert an approximate scanner into an existence certificate if possible."""
    import numpy as np
    from scipy.linalg import qr
    from .fit import jacobian

    try:
        bands,targets = _targets(p)
        n = len(targets)
        if not 1<=n<=18 or perf_counter()>=stop:
            return None
        ctx = arithmetic(BITS)
        z = tuple(rational(v) for v in x)
        if not in_prior(z,"december",ctx):
            return None
        if n<18:
            times = [t for t,k in targets]
            m = jacobian(x,times)[np.arange(n),[k for t,k in targets]]
            # The chosen square submatrix is validated from scratch below.
            scaled = m*np.array(WEIGHT)
            for j,(lo,hi) in enumerate(_box(z,tuple(range(18)))):
                if not all(in_prior(z[:j]+(v,)+z[j+1:],"december",ctx) for v in (lo,hi)):
                    scaled[:,j] = 0
            piv = qr(scaled,pivoting=True,mode="economic")[2]
            ids = list(map(int,piv[:n]))
        else:
            ids = list(range(18))
        cols = tuple(i for i in GEOMETRY if i in ids)+tuple(j for j in ids if j not in GEOMETRY)
        for _ in range(6):
            if perf_counter()>=stop:
                return None
            cert,z = _test(ctx,z,cols,bands,targets)
            if cert:
                return cert
    except (ValueError,ArithmeticError,Impossible,Wide,np.linalg.LinAlgError):
        return None
    return None


def verify(p,cert):
    """Standard-library replay of the final inclusion, with no discovery steps."""
    try:
        bands,targets = _targets(p)
        z = tuple(map(number,cert["center"]))
        cols = tuple(cert["columns"])
        if (len(z)!=18 or not 1<=len(cols)==len(targets)<=18
                or any(type(j) is not int or not 0<=j<18 for j in cols)
                or len(set(cols))!=len(cols)):
            return False
        got,_ = _test(arithmetic(BITS),z,cols,bands,targets)
        return bool(got and encode(got)==encode(cert))
    except (TypeError,ValueError,KeyError,IndexError,ArithmeticError,Impossible,Wide):
        return False
