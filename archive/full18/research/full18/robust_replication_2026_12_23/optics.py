"""Centred three-wedge Snell chart. All fixed optical constants are rational."""
from fractions import Fraction as F

BASE = (F(1745741, 1000000), F(-155987, 100000))
R = F(8, 25)
INDEX = F(31, 20)
SCREEN = 200
GAP = 4
B = ((F(-6613, 10**6), F(-4816, 10**6)),
     (F(7631, 10**6), F(-4782, 10**6)))

def direction(t):
    return (1-t*t)/(1+t*t), 2*t/(1+t*t)

def spot(a, b, sqrt, const, guard):
    """Relative chart parameters a,b are tangents of half angle deviations."""
    r, n = const(R), const(INDEX)
    u = v = q = w = const(0)
    for i, (t, s, d) in enumerate(zip((*BASE, F(0)), (a, b, -a-b), (GAP, GAP, SCREEN))):
        c, h = map(const, direction(t))
        x, y = direction(s)
        m, l = r*(c*x-h*y), r*(h*x+c*y)
        H = sqrt(n*n-q*q-w*w)
        I = H-m*q-l*w
        D = I*I-(1+r*r)*(n*n-1)
        k = (n*n-1)/(I+sqrt(D))
        Q, W, Z = q+k*m, w+k*l, H-k
        L = H*(3+m*u+l*v)/I
        A = 3+d-L
        guard(i, H, I, D, Z, L, A)
        u, v = u+L*q/H+A*Q/Z, v+L*w/H+A*W/Z
        q, w = Q, W
    return u, v
