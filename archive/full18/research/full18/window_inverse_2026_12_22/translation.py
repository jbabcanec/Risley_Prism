"""Exact planar registration of finite clouds, no order or time labels.

decide(a,b,eps,*,max_pairs=None) asks if H(A+t,B) <= eps in Euclidean
distance. Decimal strings denote rationals. Sets ignore order and repeats.
Both empty gives YES and just one empty gives NO. A YES has a JSON field
t = {base:[x,y], coefficient:[u,v], radicand:h}, all strings, meaning
(x,y)+(u,v)*sqrt(h). verify(a,b,eps,receipt) checks a YES directly and
recomputes a NO. A pair cap may yield UNKNOWN, which is never a proof.

Each endpoint in A or B needs a neighbor. Its constraint is a union of
closed disks of radius eps centered at differences b-a. Intersect these
unions. Any feasible point picks one containing disk per constraint. If
the chosen disks coincide their center works. Otherwise start in their
intersection and move to a boundary, then along that circle to a second
boundary. A distinct equal-radius disk cannot contain the whole circle.
This proves sufficiency of centers and pair vertices, including tangencies.

We first discard disks missing the translation rectangle forced by the
two coordinate extrema. This preserves all global solutions. Only expand
a row of remaining centers when a proposed translation violates that row.
At exhaustion the expanded rows alone are inconsistent in this reduced
system: all their centers and pair vertices violated at least one expanded
row. This avoids testing irrelevant pairs without assuming genericity.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
from hashlib import sha256
from math import isqrt, lcm

from research.full18.realizability_2026_12_22.engine.problem import encode, number


def _cloud(points):
    rows = set()
    for p in points:
        if isinstance(p, (str, bytes, dict)) or len(p)!=2:
            raise ValueError("expected planar coordinates")
        rows.add(tuple(map(number,p)))
    return sorted(rows)


def _data(a,b,eps):
    a,b,e = _cloud(a),_cloud(b),number(eps)
    if e<0:
        raise ValueError("negative tolerance")
    scale = lcm(e.denominator,*(v.denominator for row in (a,b) for p in row for v in p))
    def ints(C):
        return [(int(x*scale),int(y*scale)) for x,y in C]
    a,b,e = ints(a),ints(b),int(e*scale)
    digest = sha256(encode([scale,a,b,e]).encode()).hexdigest()
    return a,b,e,scale,dict(format="wedge-translation-1",input_sha256=digest)


def _box(a,b,e):
    for axis in (0,1):
        A,B = [p[axis] for p in a],[p[axis] for p in b]
        u,v = min(B)-min(A),max(B)-max(A)
        yield max(u,v)-e,min(u,v)+e


def _rows(a,b,e,box):
    (l,r),(d,u) = box
    xs = [x for x,y in b]
    rows = [set() for _ in range(len(a)+len(b))]
    for i,(x,y) in enumerate(a):
        for j in range(bisect_left(xs,x+l-e),bisect_right(xs,x+r+e)):
            hx,hy = b[j][0]-x,b[j][1]-y
            if max(l-hx,0,hx-r)**2+max(d-hy,0,hy-u)**2 <= e*e:
                rows[i].add((hx,hy))
                rows[len(a)+j].add((hx,hy))
        if not rows[i]:
            return [()]
    return sorted({tuple(sorted(row)) for row in rows},key=lambda row:(len(row),row))


def _le_zero(a,b,h):
    """Sign of a+b*sqrt(h) with h nonnegative, equality included."""
    if b>=0:
        return a<=0 and b*b*h<=a*a
    return a<=0 or a*a<=b*b*h


def _inside(t,dx,dy,e):
    x,y,u,v,h,q = t
    X,Y = x-dx*q,y-dy*q
    return _le_zero(X*X+Y*Y+(u*u+v*v)*h-(q*e)**2,2*(X*u+Y*v),h)


def _pack(t,scale):
    x,y,u,v,h,q = t
    s = isqrt(h)
    if s*s==h:
        x,y,u,v,h = x+s*u,y+s*v,0,0,0
    def pair(i,j):
        return [str(Q(i,q*scale)),str(Q(j,q*scale))]
    return dict(base=pair(x,y),coefficient=pair(u,v),radicand=str(h))


def decide(a,b,eps,*,max_pairs=None):
    """Exact without a cap. max_pairs bounds distinct center pairs visited."""
    if max_pairs is not None and (type(max_pairs) is not int or max_pairs<0):
        raise ValueError("max_pairs must be a nonnegative integer or None")
    a,b,e,scale,header = _data(a,b,eps)
    no = dict(header,status="NO")
    def yes(t):
        return dict(header,status="YES",t=_pack(t,scale))
    if not a or not b:
        return no if a or b else yes((0,0,0,0,0,1))
    if not e:
        x,y = b[0][0]-a[0][0],b[0][1]-a[0][1]
        return yes((x,y,0,0,0,1)) if [(i+x,j+y) for i,j in a]==b else no

    box = tuple(_box(a,b,e))
    if any(l>r for l,r in box):
        return no
    rows = _rows(a,b,e,box)
    if not rows[0]:
        return no
    centers,seen = [],set()
    def accept(t):
        for row in rows:
            if not any(_inside(t,x,y,e) for x,y in row):
                for c in row:
                    if c not in seen:
                        centers.append(c)
                        seen.add(c)
                return False
        return True

    t = (sum(box[0]),sum(box[1]),0,0,0,2)
    if accept(t):
        return yes(t)
    i = tested = 0
    while i<len(centers):
        x,y = centers[i]
        t = (x,y,0,0,0,1)
        if accept(t):
            return yes(t)
        for j in range(i):
            if tested==max_pairs:
                return dict(header,status="UNKNOWN",tested_pairs=tested)
            tested += 1
            a0,b0 = centers[j]
            dx,dy = a0-x,b0-y
            s = dx*dx+dy*dy
            h = s*(4*e*e-s)
            if h<0:
                continue
            for sign in ((1,-1) if h else (1,)):
                t = ((x+a0)*s,(y+b0)*s,-sign*dy,sign*dx,h,2*s)
                if accept(t):
                    return yes(t)
        i += 1
    return no


def _direct(a,b,e,scale,w):
    # Recheck both coverage directions on the original point sets.
    x,y = (number(z)*scale for z in w["base"])
    u,v = (number(z)*scale for z in w["coefficient"])
    h = int(w["radicand"])
    q = lcm(x.denominator,y.denominator,u.denominator,v.denominator)
    t = (int(x*q),int(y*q),int(u*q),int(v*q),h,q)
    if h<0 or encode(w)!=encode(_pack(t,scale)):
        return False
    s = isqrt(t[2]**2*h)
    if t[2]<0:
        s = -s-int(s*s<t[2]**2*h)
    floor_x = (t[0]+s)//q
    xs = [p[0] for p in b]
    matched = set()
    for x,y in a:
        found = False
        lo,hi = x+floor_x-e,x+floor_x+e
        for j in range(bisect_left(xs,lo),bisect_right(xs,hi)):
            if _inside(t,b[j][0]-x,b[j][1]-y,e):
                matched.add(j)
                found = True
        if not found:
            return False
    return len(matched)==len(b)


def verify(a,b,eps,receipt):
    """Check a YES in quadratic arithmetic, or replay the exact NO search."""
    try:
        A,B,e,scale,header = _data(a,b,eps)
        if receipt["status"]=="NO":
            return (encode(receipt)==encode(dict(header,status="NO")) and
                    decide([(Q(x,scale),Q(y,scale)) for x,y in A],
                           [(Q(x,scale),Q(y,scale)) for x,y in B],Q(e,scale))["status"]=="NO")
        w = receipt["t"]
        return (encode(receipt)==encode(dict(header,status="YES",t=w)) and
                _direct(A,B,e,scale,w))
    except (KeyError,IndexError,ValueError,TypeError,ArithmeticError,AttributeError):
        return False
