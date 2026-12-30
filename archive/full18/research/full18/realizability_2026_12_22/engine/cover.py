"""Whole-prior search. Only exhausting the *outer* queue proves NO.

A node never contains a vector of exposure times. Time slabs (or phase
cells for unlimited waiting) are shared by all observations.
"""
from collections import deque
from fractions import Fraction as Q
from itertools import product
from time import perf_counter

if "." in __package__:
    from ..word import Atom, Allocation, solve as assign
else:  # unittest discovery from the enclosing research note
    from word import Atom, Allocation, solve as assign
from .bounds import I, arithmetic, domain, Rays, Impossible, Wide
from .proof import witness


class Expired(Exception):
    pass


def _clock(stop):
    if perf_counter() >= stop:
        raise Expired


def _positions(rays, lo, hi, inner=False, angles=None):
    try:
        return rays.trace(rays.orientations(lo,hi) if angles is None else iter(angles),
                          strict=inner)
    except Impossible:
        return False
    except Wide:
        return False if inner else None  # an indeterminate outer ray permits all


def _accept(pos, band, inner=False):
    if pos is None or pos is False:
        return pos is None
    if inner:
        return all(lo <= v.l and v.h <= hi for v,(lo,hi) in zip(pos,band))
    return all(lo <= v.h and v.l <= hi for v,(lo,hi) in zip(pos,band))


def _bands(p, ctx, inner):
    def band(a):
        l,h = ctx.iv(a-p.epsilon), ctx.iv(a+p.epsilon)
        return (l.h,h.l) if inner else (l.l,h.h)
    return tuple((band(x),band(y)) for x,y in p.points)


def _extremes(bands):
    return tuple((min(row[j][1] for row in bands),max(row[j][0] for row in bands))
                 for j in (0,1))


def _reach(rays, limits):
    """Project each travel block onto both axes before splitting on clocks."""
    if not rays.dec:
        return True
    ctx = rays.ctx
    pos = list(rays.initial[:2])
    q = list(rays.initial[2:])
    # The two displacements divide a fixed axial length 3+gap in
    # nonnegative proportions. Bound their convex combination directly.
    for j,(r,_,_,_,gap,kcap) in enumerate(rays.stages):
        div = ctx.iv(Q(ctx.zmin[j],ctx.S),Q(31,20)).inv()
        kick = (r*kcap).h
        cap = ctx.qmax[j]
        for k in range(2):
            move = I(max(-cap,q[k].l-kick),min(cap,q[k].h+kick),ctx.bits)
            q[k] = move
            pos[k] = pos[k]+(3+gap)*(move*div)
    return all(v.l<=low and v.h>=high for v,(low,high) in zip(pos,limits))


def _stream_match(positions, slots, bands, stop, inner):
    """Augment one row at a time, generating neighbors on demand in O(m) memory."""
    owner = {}
    assigned = {}
    for root in range(len(bands)):
        _clock(stop)
        q = deque([root])
        reached = {root}
        parent = {}
        end = None
        while q and end is None:
            row = q.popleft()
            _clock(stop)
            for j,pos in enumerate(positions):
                if j in parent or not _accept(pos,bands[row],inner):
                    continue
                parent[j] = row
                if j not in owner:
                    end = j
                    break
                other = owner[j]
                if other not in reached:
                    q.append(other)
                    reached.add(other)
        if end is None:
            return None
        while end is not None:
            row = parent[end]
            owner[end] = row
            assigned[row],end = end,assigned.get(row)
    return tuple(slots[assigned[i]] for i in range(len(bands)))


def _fixed(rays, slots, bands, shuffled, stop, inner):
    if not inner and all(h-l>=Q(1,2) for _,_,l,h in rays.motors):
        # Every slot gets the same outer phase cube, independent of time.
        pos = _positions(rays,0,0)
        return slots if all(_accept(pos,row) for row in bands) else None
    if not shuffled:
        for t, row in zip(slots,bands):
            _clock(stop)
            if not _accept(_positions(rays,t,t,inner),row,inner):
                return None
        return slots
    positions = []
    for t in slots:
        _clock(stop)
        pos = _positions(rays,t,t,inner)
        if pos is False:
            return None
        positions.append(pos)
    if len(slots)>320:
        return _stream_match(positions,slots,bands,stop,inner)
    word = []
    for pos in positions:
        _clock(stop)
        ids = frozenset(i for i,row in enumerate(bands) if _accept(pos,row,inner))
        if not ids:
            return None
        word.append(Atom("point",ids))
    match = assign(word,len(bands),ordered=False)
    if isinstance(match,Allocation):
        return tuple(slots[j] for j in match.by_row)
    return None


def _bounded(rays, p, bands, count, stop, inner):
    step = p.deadline/count
    # Inner grid has unit-capacity singletons, outer slabs include both
    # endpoints with unbounded capacity. Endpoints may be double covered.
    result = [None]*len(bands)
    missing = set(range(len(bands)))
    k = 0
    for j in range(count+int(inner)):
        _clock(stop)
        lo = step*j
        pos = _positions(rays,lo,lo if inner else lo+step,inner)
        if p.ordered:
            while k<len(bands) and _accept(pos,bands[k],inner):
                result[k] = lo
                k += 1
                if inner:
                    break
            if k == len(bands):
                return tuple(result)
        else:
            # In inner mode use only one distinct grid time per row.
            # A greedy choice can miss a witness, never exclude a box.
            hits = (i for i in missing if _accept(pos,bands[i],inner))
            if inner:
                chosen = next(hits,None)
                selected = [] if chosen is None else [chosen]
            else:
                selected = list(hits)
            for i in selected:
                result[i] = lo
                missing.remove(i)
            if not missing:
                return tuple(result)
    return None


def _unbounded(rays, p, bands, count, stop, inner):
    # Independent phases relax the unknown common trajectory. For a
    # strict fit, the mixed-radix motor construction approximates them.
    if not inner and count<=2:
        count = 1
    grid = []
    for j in range(count):
        a = Q(2*j+1,2*count)
        grid.append((a,rays.ctx.rotation(a,0 if inner else Q(1,2*count))))
    missing = set(range(len(bands)))
    result = [None]*len(bands)
    for triple in product(grid,repeat=3):
        _clock(stop)
        pos = _positions(rays,0,0,inner,[v[1] for v in triple])
        for i in tuple(missing):
            if _accept(pos,bands[i],inner):
                missing.remove(i)
                result[i] = tuple(v[0] for v in triple)
        if not missing:
            return result
    return None


def _program(x, phases, base):
    v = Q(7,2)
    x[:3] = [v,v/base,v/base**2]
    x[6:9] = [Q(0)]*3
    times = []
    for i,(a,b,c) in enumerate(phases):
        j = round(base*b-a)%base
        k = round(base*c-(a+j)/base)%base
        times.append((a+j+base*k+i*base**2)/v)
    return times


def _test(p, slots, ctx, box, bands, count, stop, inner, limits=None):
    rays = Rays(box,p.prior,ctx)
    if limits and not _reach(rays,limits):
        return None
    if slots is not None:
        return _fixed(rays,slots,bands,not p.ordered,stop,inner)
    if p.deadline is not None:
        return _bounded(rays,p,bands,count,stop,inner)
    return _unbounded(rays,p,bands,count,stop,inner)


def _bisect(box, scales):
    j = max(range(18), key=lambda i:(box[i][1]-box[i][0])*scales[i])
    a,b = box[j]
    m = (a+b)/2
    for part in ((a,m),(m,b)):
        yield box[:j]+(part,)+box[j+1:]


def _fraction(index,base):
    """Radical inverse. At depths 1,2,... the three coprime bases are dense."""
    numerator,denominator = 0,1
    while index:
        index,digit = divmod(index,base)
        numerator = base*numerator+digit
        denominator *= base
    return Q(numerator,denominator)


def search(p, limit, stop, *, probe=True, target=None):
    """Breadth first. Replay repeats the outer tests, never the center probes."""
    target = target or p
    slots = p.slots
    unbounded = slots is None and p.deadline is None
    start = domain(p.prior,arithmetic(72))
    weights = [1]*18
    if unbounded:
        for j in (0,1,2,6,7,8):
            weights[j] = 0
    else:
        span = max(map(abs,slots)) if slots is not None else p.deadline
        weights[:3] = [min(16,7*span)]*3
    scales = [w/(b-a) for w,(a,b) in zip(weights,start)]
    queue = deque([(start,0)])
    visited = cuts = 0
    depth = -1
    try:
        while queue and visited < limit:
            _clock(stop)
            raw,d = queue[0]
            if d != depth:
                depth = d
                ctx = arithmetic(72+2*d)
                prior = domain(p.prior,ctx)
                outer = _bands(p,ctx,False)
                limits = _extremes(outer)
                if probe:
                    inner = _bands(target,ctx,True)
                # Mesh tends to zero. It is independent of the number of
                # readings in outer tests, including the unbounded product.
                count = 1 << (d//(12 if unbounded else 18))
            box = tuple((max(l,a),min(h,b)) for (l,h),(a,b) in zip(raw,prior))
            possible = (all(l<=h for l,h in box)
                        and _test(p,slots,ctx,box,outer,count,stop,False,limits) is not None)
            if possible and probe:
                mid = [(a+b)/2 for a,b in box]
                probes = [mid]
                if d and target.epsilon>p.epsilon:
                    # A weak limiting ray may require contracting all three
                    # slopes to regain strict travel. Never prune with these
                    # auxiliary points, which can lie outside this node.
                    alt = mid.copy()
                    alt[3:6] = [v*_fraction(d,k) for v,k in zip(mid[3:6],(2,3,5))]
                    probes.append(alt)
                for x in probes:
                    t = _test(p,slots,ctx,tuple((v,v) for v in x),inner,
                              count if unbounded else max(count,len(p.points)),stop,True)
                    if t is not None:
                        if unbounded:
                            t = _program(x,t,1 << (18+d))
                        cert = witness(target,x,t,ctx.bits)
                        if cert:
                            return "YES",cert,dict(visited=visited+1,cuts=cuts,depth=d)
            if possible:
                queue.extend((child,d+1) for child in _bisect(box,scales))
            else:
                cuts += 1
            queue.popleft()
            visited += 1
    except Expired:
        pass
    stats = dict(visited=visited,cuts=cuts,depth=depth,pending=len(queue))
    if not queue:
        return "NO",dict(kind="cover",**stats),stats
    return "UNKNOWN",None,stats
