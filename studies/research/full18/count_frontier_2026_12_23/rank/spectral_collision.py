"""Three calibrated rational clouds. Identical coordinate SVD, different minimum counts.

Run from any location with Python 3.11, standard library only. The interval
certificates use the existing December Snell verifier and count obstructions.
"""
from fractions import Fraction as Q
from math import sqrt
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from research.full18.window_inverse_2026_12_22 import extent, hull, verify

M = 1120
K = 256
T = Q(2)
E = Q(3, 2)
S = 10**6


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def design(k):
    turns = ((0, 0, 1), (0, 1, 5), (1, 5, -3))[k-1]
    slope = Q(('0.3', '0.2082', '0.3')[k-1])
    return [a/T for a in turns] + [slope if a else Q(0) for a in turns] + [
        Q(0)]*3 + [Q('1.54') if a else Q(1) for a in turns] + list(map(Q, [190, 6, 0, 0, 0, 0]))


def quarter(k):
    ctx = verify.arithmetic(96)
    ray = verify.Rays([(v,v) for v in design(k)], 'december', ctx)
    if k <= 2:
        times = [Q(i,4*M) for i in range(M)]
    else:
        times = [Q(i,4*K) for i in range(K)] + [
            Q(1,12)+Q(2*i-(M-K-1), 1000*(M-K-1)) for i in range(M-K)]
    for t in times:
        box = ray.trace(ray.orientations(T*t, T*t), strict=True)
        yield tuple(round(Q(s.l+s.h,2*ctx.S)*S) for s in box)


def reflect(u, v):
    """Apply the Householder reflection with normal u-v to the vector u."""
    pairs = [(x,y) for a,b in zip(u,v) for x,y in zip(a,b)]
    alpha = Q(2*sum(x*(x-y) for x,y in pairs), sum((x-y)**2 for x,y in pairs))
    return [tuple(x-alpha*(x-y) for x,y in zip(a,b)) for a,b in zip(u,v)]


def orbit(base):
    """Tiny common rational rotation avoids equal row and column coordinates."""
    d = 100000
    c,s = Q(d*d-1, S*(d*d+1)),Q(2*d, S*(d*d+1))
    for u,v in base:
        x,y = c*u-s*v, s*u+c*v
        yield from ((x,y),(-y,x),(-x,-y),(y,-x))


def clouds():
    u = list(quarter(3))
    return [list(orbit(reflect(u, list(quarter(k))) if k < 3 else u)) for k in (1,2,3)]


def gram(p):
    require(len(p)==4*M and len(set(p))==4*M, 'cardinality')
    x,y = zip(*p)
    require(sum(x)==sum(y)==0, 'centroid')
    require(len(set(x))==len(set(y))==4*M, 'repeated row or column')
    xx,xy,yy = sum(a*a for a in x),sum(a*b for a,b in p),sum(b*b for b in y)
    require(xx==yy and xy==0, 'anisotropic')
    return xx,xy,yy


def check():
    data = clouds()
    g = list(map(gram,data))
    require(g[0]==g[1]==g[2], 'different Gram matrices')
    print('Exact X^T X =',g[0][0],'* I')
    print('Both singular values, display only:',sqrt(g[0][0]))
    for k,p in enumerate(data,1):
        x = design(k)
        require(sum(a>0 and b>1 for a,b in zip(x[3:6],x[9:12])) == k, 'count')
        radius2 = max(a*a+b*b for a,b in p)
        require(400*E**2 <= radius2, '5 percent less than absolute tolerance')
        fit = verify.certify(p,E,x,T)
        require(fit is not None and verify.verify(p,E,x,T,fit), 'continuous optical bound failed')
        if k == 2:
            threshold = Q(5,2)
            lower = hull.exclude(p,threshold)
            require(lower and hull.verify(p,threshold,lower), 'single wedge exclusion')
        if k == 3:
            threshold = Q(7)
            lower = extent.exclude(p,threshold,2)
            require(lower and extent.check(p,threshold,2,lower), 'two wedge exclusion')
        if k > 1:
            require(radius2 <= 400*threshold**2, '5 percent exceeds lower test tolerance')
        print(f'proven minimum {k}, radius {sqrt(radius2):.8f} mm, '
              f'certified error <= {float(Q(fit["upper_mm"])):.8f} mm (rounded display)')
    print('PASS at 1.5 mm and 5 percent of each outer radius.')


if __name__ == '__main__':
    check()
