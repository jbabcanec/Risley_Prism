"""Annular component and forced rotation certificates for <=2 active wedges.

Input assumptions match lower.py. Search uses ordinary angles only to
propose missing directions. The verifier uses exact integer calculations
and directed interval rotations. See radial.md for the argument.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction as Q
from math import atan2, cos, isqrt, pi, sin

from .lower import _data
from research.full18.realizability_2026_12_22.engine.bounds import arithmetic
from research.full18.realizability_2026_12_22.engine.problem import encode


def _window(radii, R, i, j):
    """Expand the closed radial interval [radius(i),radius(j)] by R."""
    a, b, rr = radii[i], radii[j], R*R
    lo = a+rr-isqrt(4*a*rr) if a>rr else 0
    hi = b+rr+isqrt(4*b*rr)
    return bisect_left(radii, lo), bisect_right(radii, hi)


def _edges(pts, R, budget=700000):
    """Neighbor graph for the union of closed epsilon-disks."""
    edges = [[] for p in pts]
    step = max(R, 1)
    grid = {}
    for i, (_, x, y) in enumerate(pts):
        j, k = x//step, y//step
        for a in range(j-1,j+2):
            for b in range(k-1,k+2):
                for h in grid.get((a,b), ()):
                    _, u, v = pts[h]
                    if (x-u)**2+(y-v)**2 <= R*R:
                        edges[h].append(i)
                        edges[i].append(h)
                        budget -= 1
                        if budget<0:
                            return None
        grid.setdefault((j,k), []).append(i)
    return edges


def _components(edges, radii, R, i, j):
    """Number of enlarged components meeting at least one core vertex."""
    lo, hi = _window(radii, R, i, j)
    seen = bytearray(len(edges))
    count = 0
    for p in range(i,j+1):
        if seen[p]:
            continue
        count += 1
        todo = [p]
        seen[p] = 1
        while todo:
            for q in edges[todo.pop()]:
                if lo<=q<hi and not seen[q]:
                    seen[q] = 1
                    todo.append(q)
    return count


def _tails(edges, radii, R, rising):
    """Sweep from the inner or outer edge, maintaining marked components."""
    n = len(radii)
    root, weight = list(range(n)), [1]*n
    active, marked = bytearray(n), bytearray(n)
    count = 0

    def representative(p):
        while root[p] != p:
            root[p] = root[root[p]]
            p = root[p]
        return p

    start, delta = (0,1) if rising else (n-1,-1)
    front = start
    for i in range(start, n if rising else -1, delta):
        lo, hi = _window(radii, R, i, i)
        while front<hi if rising else front>=lo:
            active[front] = 1
            a = front
            for k in edges[front]:
                if active[k]:
                    b = representative(k)
                    if a==b:
                        continue
                    if weight[b]>weight[a]:
                        a,b = b,a
                    root[b] = a
                    weight[a] += weight[b]
                    if marked[a] and marked[b]:
                        count -= 1
                    marked[a] |= marked[b]
            front += delta
        a = representative(i)
        if not marked[a]:
            marked[a] = 1
            count += 1
        yield count, min(i,start), max(i,start), count


def _middle(edges, radii, R):
    """Optional narrow annuli when the two tails give insufficient order."""
    n = len(edges)
    for h in range(1,49):
        k = n*h//49
        i,b = _window(radii, R, k, k)
        j = b-1
        if i==0 or j==n-1:
            continue
        count = _components(edges,radii,R,i,j)
        yield (count+1)//2, i, j, count


def _directions(pts, radii, R):
    """Search hints for points on circles with large missing angular sectors."""
    n = len(pts)
    for i in range(n-1,-1,-max(1,n//32)):
        r, x, y = pts[i]
        if r<=R*R:
            break
        a,b = _window(radii,R,i,i)
        angles = sorted(atan2(v,u) for _,u,v in pts[a:b])
        angles.append(angles[0]+2*pi)
        gap,k = max((v-u,k) for k,(u,v) in enumerate(zip(angles,angles[1:])))
        theta = angles[k]+gap/2-atan2(y,x)
        c,s = cos(theta),sin(theta)
        sign = 1 if c>=0 else -1
        den = 1<<24
        m = round(sign*s/(1+abs(c))*den)
        yield i,theta,(sign*(den*den-m*m),sign*2*den*m,den*den+m*m)


def _large(pts, radii, R, g, i, rot):
    """Disprove every order >=g with one empty angular sector."""
    c,s,d = rot
    if d<=0 or c*c+s*s!=d*d:
        return False
    r, x, y = pts[i]
    a,b = _window(radii,R,i,i)
    u,v = c*x-s*y, s*x+c*y
    h = min((u-d*px)**2+(v-d*py)**2 for _,px,py in pts[a:b])
    # Require sqrt(h)/d > R + (22/7)*sqrt(r)/g.
    z = (7*g)**2*h - d*d*((7*g*R)**2+22**2*r)
    return z>0 and z*z > (2*7*g*R*22*d*d)**2*r


def _specific(pts, radii, R, g, i, k):
    """Disprove order g with power k of its primitive rotation."""
    ctx = arithmetic(96)
    c,s = ctx.rotation(Q(k,g))
    _, x, y = pts[i]
    u,v = c*x-s*y, s*x+c*y
    a,b = _window(radii,R,i,i)
    rr = (R*ctx.S)**2
    for _, px, py in pts[a:b]:
        dx = max(0, u.l-px*ctx.S, px*ctx.S-u.h)
        dy = max(0, v.l-py*ctx.S, py*ctx.S-v.h)
        if dx*dx+dy*dy <= rr:
            return False
    return True


def _orders(pts, radii, R, floor, directions):
    stop = max(32, floor)
    best = None
    for i,theta,rot in directions:
        if not _large(pts,radii,R,stop,i,rot):
            continue
        a,b = floor-1,stop
        while b>a+1:
            mid = (a+b)//2
            if _large(pts,radii,R,mid,i,rot):
                b = mid
            else:
                a = mid
        best = [b,i,list(rot)]
        if b==floor:
            break
        stop = b-1
    if best is None:
        return None
    small = []
    for g in range(floor,best[0]):
        for i,theta,rot in directions:
            k = round(g*theta/(2*pi))%g
            if k and _specific(pts,radii,R,g,i,k):
                small.append([g,i,k])
                break
        else:
            return None
    return dict(large=best,small=small)


def exclude(points, eps):
    """Prove infeasibility for <=2 centered active wedges, or return None."""
    pts, R, header = _data(points,eps,2)
    header["format"] = "wedge-radial-1"
    radii = [p[0] for p in pts]
    edges = _edges(pts,R)
    if edges is None:
        return None
    band = max(max(_tails(edges,radii,R,k)) for k in (True, False))
    directions = None
    for phase in (0,1):
        if phase:
            interior = max(_middle(edges,radii,R),default=(0,))
            if interior[0]<=band[0]:
                return None
            band = interior
        floor,i,j,count = band
        if floor<2:
            continue
        if directions is None:
            try:
                directions = list(_directions(pts,radii,R))
            except OverflowError:
                return None
        orders = _orders(pts,radii,R,floor,directions)
        if orders is not None:
            return dict(header,band=[i,j],components=count,order_floor=floor,**orders)
    return None


def verify(points, eps, proof):
    """Rebuild the named band and check every rotation claim."""
    try:
        pts, R, header = _data(points,eps,2)
        header["format"] = "wedge-radial-1"
        n = len(pts)
        i,j = proof["band"]
        if type(i) is not int or type(j) is not int or not 0<=i<=j<n:
            return False
        radii = [p[0] for p in pts]
        edges = _edges(pts,R)
        if edges is None:
            return False
        count = _components(edges,radii,R,i,j)
        floor = count if i==0 or j==n-1 else (count+1)//2
        large,small = proof["large"],proof["small"]
        if floor<2 or encode(proof)!=encode(dict(header,band=[i,j],components=count,
                order_floor=floor,large=large,small=small)):
            return False
        stop,v,rot = large
        if (type(stop) is not int or not floor<=stop<=max(32,floor)
                or type(v) is not int or not 0<=v<n
                or type(rot) is not list or any(type(z) is not int for z in rot)
                or not _large(pts,radii,R,stop,v,rot)):
            return False
        if type(small) is not list or len(small)!=stop-floor:
            return False
        for g,row in enumerate(small,floor):
            h,k,m = row
            if (any(type(z) is not int for z in row) or h!=g or not 0<=k<n
                    or not 1<=m<g or not _specific(pts,radii,R,g,k,m)):
                return False
        return True
    except (TypeError, ValueError, IndexError, KeyError, ArithmeticError):
        return False
