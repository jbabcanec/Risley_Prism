"""Verified outer search for assigned December times in fourteen dimensions.

Eliminate both source offsets, common gap and final distance with a
four-column integer dual simplex. See fiber_cover.md for the enclosures.
A surviving box or exhausted budget never makes a positive claim.
"""
from collections import deque
from fractions import Fraction as Q
from math import inf, isqrt
from time import perf_counter

from .bounds import I, arithmetic, domain, Rays, Impossible, Wide
from .cover import _bands, _clock, _extremes, _reach, Expired
from .problem import encode


def affine(rays,t):
    """Return ((X,Y),guards) in basis (1,bx,by,g,d), guards strictly positive.

    Direction intervals come from Rays. The four geometry inputs in
    rays are ignored. Every physical ray in the box is enclosed.
    """
    if not rays.dec:
        raise ValueError("expected December rays")
    ctx = rays.ctx
    o,e = ctx.iv(0),ctx.one
    qx,qy = rays.initial[2:]
    iz = (1-qx.sq()-qy.sq()).root().inv()
    x,y = (6*qx*iz,e,o,o,o),(6*qy*iz,o,e,o,o)
    guards = []
    for j,((r,n2,k,critical,_,kcap),(c,s)) in enumerate(
            zip(rays.stages,rays.orientations(t,t))):
        u,v = r*c,r*s
        h = (n2-qx.sq()-qy.sq()).root()
        inc = h-u*qx-v*qy
        disc = inc.sq()-critical
        if min(h.h,inc.h,disc.h)<=0:
            raise Impossible
        kick = (k/(inc+disc.root())).clip(0,kcap.h)
        iz = (h-kick).clip(ctx.zmin[j],ctx.S).inv()
        ii = inc.inv()
        a,b = qx*ii,qy*ii
        m = ctx.qmax[j]
        qx,qy = (qx+u*kick).clip(-m,m),(qy+v*kick).clip(-m,m)
        w,z = qx*iz,qy*iz
        height = tuple(u*xx+v*yy+(3 if i==0 else 0)
                       for i,(xx,yy) in enumerate(zip(x,y)))
        ex = tuple(xx+a*l for xx,l in zip(x,height))
        ey = tuple(yy+b*l for yy,l in zip(y,height))
        gap = 4 if j==2 else 3
        air = tuple((e if i==gap else o)-u*xx-v*yy
                    for i,(xx,yy) in enumerate(zip(ex,ey)))
        guards.extend((height,air))
        x = tuple(xx+w*l for xx,l in zip(ex,air))
        y = tuple(yy+z*l for yy,l in zip(ey,air))
    return (x,y),tuple(guards)


def _row(f, lower=0, sign=1):
    """Outer necessary linear inequality for sign*(f-lower)>=0, scaled.

    Variables (2*bx+10,2*by+10,2*g-1,2*d-40) are nonnegative.
    Use midpoint coefficients for signed offsets with absolute error
    compensation, one-sided endpoints for nonnegative distances.
    """
    c,x,y,g,d = f
    a,b = -sign*(x.l+x.h),-sign*(y.l+y.h)
    h,k = (-2*g.h,-2*d.h) if sign==1 else (2*g.l,2*d.l)
    rhs = 2*((c.h-lower) if sign==1 else (lower-c.l))+5*(x.h-x.l+y.h-y.l)
    return a,b,h,k,2*rhs+10*(a+b)-h-40*k


_WIDTH = (20,20,29,360)
_BOUNDS = tuple(tuple(int(i==j) for i in range(4))+(w,)
                for j,w in enumerate(_WIDTH))


def _possible(rows):
    """Four-variable nonnegative feasibility by exact integer pivots.

    A negative slack with no entering variable proves contradiction.
    All tableau entries have a common positive denominator. Bland order
    is deterministic. A pivot budget can only weaken the exclusion.
    """
    def exact(n,d):
        q,r = divmod(n,d)
        if r:
            raise ArithmeticError("nonintegral dual tableau update")
        return q

    table = list(_BOUNDS)
    for row in rows:
        a,b,c,d,f = row
        if min(a,0)*20+min(b,0)*20+min(c,0)*29+min(d,0)*360 > f:
            return False
        if max(a,0)*20+max(b,0)*20+max(c,0)*29+max(d,0)*360 > f:
            table.append(row)
    cols = list(range(4))
    basis = list(range(4,4+len(table)))
    D = 1
    for _ in range(96):
        i = min((i for i,r in enumerate(table) if r[4]<0),
                key=basis.__getitem__,default=None)
        if i is None:
            return True
        pivot = table[i]
        j = min((j for j in range(4) if pivot[j]<0),
                key=cols.__getitem__,default=None)
        if j is None:
            return False
        P = -pivot[j]
        new = list(pivot)
        new[j] = D
        for l,r in enumerate(table):
            if i==l:
                continue
            h = r[j]
            # Fraction-free dictionary pivot. The new variable is the
            # leaving slack. Its column is h in the common scale P.
            table[l] = tuple(h if k==j else exact(P*r[k]+h*pivot[k],D)
                             for k in range(5))
        table[i] = tuple(-s for s in new)
        D = P
        cols[j],basis[i] = basis[i],cols[j]
    return True


# For every stage j, any physical displacement divided by 3+G is
# within R[j] of C[j] times the shared input transverse momentum.
_C = tuple(map(Q,("1.0571","1.29345","2.25165")))
_R = tuple(map(Q,(".1922",".43225",".85001")))
_Q = tuple(map(Q,(".05",".238",".445",".6935")))
_Z = tuple(map(Q,(".998",".971",".895",".720")))
_LENGTH = (18,18,203)
_RADIUS = sum(r*l for r,l in zip(_R,_LENGTH))
_AXIS = Q(".035")
_CENTER = 5+6*_AXIS+sum(c*l for c,l in zip(_C,_LENGTH))*_AXIS


def check_disks():
    """Rational checks of endpoint slope inequalities in fiber_cover.md."""
    for j,(c,r) in enumerate(zip(_C,_R)):
        q = _Q[j+1]-_Q[0]
        assert _Q[j]/_Z[j]+c*_Q[0] < r
        for t in (-_Q[0],0,_Q[0]):
            u,v = q+t,r+c*t
            assert u>0 and v>0 and u*u < v*v*(1-u*u)
    assert _RADIUS < 184
    angle = Q(22,7*90)
    assert angle/(1-angle**2/2)<_AXIS
    assert _CENTER + _RADIUS < 207
    return True


def _center_possible(bands,ctx):
    """Joint half-planes on center x, center y, gap and screen distance."""
    # C/8 lies within [-5,5]^2. Use it in the two offset columns.
    rows = []
    cg,cd = ctx.iv(_AXIS*(_C[0]+_C[1])),ctx.iv(_AXIS*_C[2])
    cap = ctx.iv(5+6*_AXIS)+3*(cg+cd)
    for i,j in ((8,0),(-8,0),(0,8),(0,-8)):
        rows.append(_row((cap,ctx.iv(i),ctx.iv(j),cg,cd)))
    for a,b in ((1,0),(0,1),(1,1),(1,-1),(2,1),(2,-1),(1,2),(1,-2)):
        norm = ctx.iv(a*a+b*b).root()
        rg,rd = norm*ctx.iv(_R[0]+_R[1]),norm*ctx.iv(_R[2])
        for i,j in ((a,b),(-a,-b)):
            need = max(i*x[int(i<0)]+j*y[int(j<0)] for x,y in bands)
            rows.append(_row((3*(rg+rd),ctx.iv(8*i),ctx.iv(8*j),rg,rd),need))
    return _possible(rows)


def _distance_sq(a,b):
    return sum(max(0,x[0]-y[1],y[0]-x[1])**2 for x,y in zip(a,b))


def _turn_bound(dt,ctx):
    # The vector chord for two radii in [0,M] is at most M times
    # max(1,2*sin(pi*3.5*dt)) for separations below half a turn.
    if dt>=Q(1,7):
        return None
    chord = max(ctx.S,2*ctx.rotation(Q(7,4)*dt)[1].h)
    return sum(((_Q[j]-_Q[0])*Q(chord,ctx.S)
                +_Q[0]*(1-_Z[j]/Q(31,20)))*l/_Z[j]
               for j,l in enumerate(_LENGTH,1))


def _pair_cut(bands,times,ctx):
    cache = {}
    for i in range(1,len(times)):
        dt = times[i]-times[i-1]
        if dt>=Q(1,7):
            continue
        if dt not in cache:
            cache[dt] = ctx.iv(_turn_bound(dt,ctx)).h**2
        if _distance_sq(bands[i],bands[i-1])>cache[dt]:
            return True
    return False


def _fiber(rays,slots,bands,stop):
    """Enclose the four unknowns over all observations of this box."""
    rows = []
    # Use the same phase rectangle once if no phase has yet narrowed.
    if all(ph-pl>=Q(1,2) for _,_,pl,ph in rays.motors):
        slots,bands = (0,),(_extremes(bands),)
        # _extremes gives (smallest upper, largest lower). Reverse
        # to impose both necessary inequalities with one enclosure.
        bands = (tuple((h,l) for l,h in bands[0]),)
    for t,band in zip(slots,bands):
        _clock(stop)
        try:
            xy,guards = affine(rays,t)
        except Impossible:
            return False
        except Wide:
            continue
        rows.extend(_row(f) for f in guards)
        for f,(lo,hi) in zip(xy,band):
            rows.extend((_row(f,lo),_row(f,hi,-1)))
    return _possible(rows)


_AXES = tuple(range(12))+(14,15)


def _split(box,scales):
    j = max(_AXES,key=lambda i:(box[i][1]-box[i][0])*scales[i])
    a,b = box[j]
    h = (a+b)/2
    for pair in ((a,h),(h,b)):
        yield box[:j]+(pair,)+box[j+1:]


def search(p,boxes,stop):
    """Try a full-prior rejection. stop is an absolute monotonic deadline."""
    if p.prior!="december" or p.mode not in ("timed","grid") or not p.ordered:
        raise ValueError("fiber cover needs an ordered assigned December clock")
    if not p.points or boxes<=0 or perf_counter()>=stop:
        return "UNKNOWN",None,dict(visited=0,cuts=0,pending=1,depth=-1)
    times = p.slots
    order = sorted(range(len(times)),key=times.__getitem__)
    # December phases are unrestricted. Shift the phase origin to the
    # center of this assigned record without changing allowed hardware.
    origin = (max(times)+min(times))/2
    slots = tuple(times[i]-origin for i in order)
    ctx = arithmetic(72)
    start = domain("december",ctx)
    weights = [1]*18
    weights[:3] = [min(4,7*slots[-1])]*3
    scales = tuple(w/(b-a) for w,(a,b) in zip(weights,start))
    queue = deque([(start,0)])
    visited = 0
    depth = -1
    counts = dict(disk=0,turn=0,reach=0,fiber=0,prior=0)
    try:
        while queue and visited<boxes:
            _clock(stop)
            raw,d = queue[0]
            if d!=depth:
                depth = d
                ctx = arithmetic(72+2*d)
                prior = domain(p.prior,ctx)
                bands = _bands(p,ctx,False)
                bands = tuple(bands[i] for i in order)
                limits = _extremes(bands)
            box = tuple((max(l,a),min(h,b)) for (l,h),(a,b) in zip(raw,prior))
            if any(l>h for l,h in box):
                counts["prior"] += 1
            elif not d and not _center_possible(bands,ctx):
                counts["disk"] += 1
            elif not d and _pair_cut(bands,slots,ctx):
                counts["turn"] += 1
            else:
                rays = Rays(box,p.prior,ctx)
                if not _reach(rays,limits):
                    counts["reach"] += 1
                elif not _fiber(rays,slots,bands,stop):
                    counts["fiber"] += 1
                else:
                    queue.extend((child,d+1) for child in _split(box,scales))
            visited += 1
            queue.popleft()
    except Expired:
        pass
    stats = dict(visited=visited,cuts=sum(counts.values()),depth=depth,
                 pending=len(queue),methods=counts)
    if not queue:
        return "NO",dict(kind="fiber_cover",problem_sha256=p.stamp,**stats),stats
    return "UNKNOWN",None,stats


def verify(p,cert):
    """Replay the same root and bisections without relying on telemetry."""
    try:
        n = cert["visited"]
        if (cert["kind"]!="fiber_cover" or cert["problem_sha256"]!=p.stamp
                or type(n) is not int or n<1):
            return False
        status,check,_ = search(p,n,inf)
        return status=="NO" and encode(check)==encode(cert)
    except (KeyError,TypeError,ValueError,ArithmeticError):
        return False
