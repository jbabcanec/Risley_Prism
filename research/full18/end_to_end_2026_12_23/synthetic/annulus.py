"""An exact one-active annulus exclusion for the December optical prior."""
from fractions import Fraction as Q
from functools import lru_cache
from math import isqrt
from research.full18.window_inverse_2026_12_22 import convexity


@lru_cache(None)
def check():
    """Rational constants for Annulus.md."""
    convexity.check()
    r, q, p, z, S, k, I, u, b = map(Q, (
        '.325', '.05', '9.4', '.971', '.89', '1.051', '1.57', '.179', '.188'))
    h = Q('.998')
    kp = r*k/S
    kpp = r*r*k*(1+I/S)/S**2
    bp, bpp = u*kp, u*kpp
    m = b+(q+b)*bp
    gp = m/z**3
    gpp = (2*bp+bp**2+(q+b)*bpp)/z**3+3*m*m/z**5
    f, fp, fpp = k/z, kp/z+k*gp, kpp/z+2*kp*gp+k*gpp
    if not (r*Q('.55') < u and r*Q('.55')*k < b and Q('1.55')+r*q < I
            and f < Q('1.084') and fp < Q('.65') and fpp < Q('1.1')
            and Q('.97')/Q('1.55') > Q('.625') and u*236*f < 46):
        raise ArithmeticError('angular or optical bound')
    err = u*(236*fpp*q*q/2+r*p*q*(fp+f*r/h)/(1-r*q/h))
    drift = q*(236*gp*q+r*p/(1-r*q/h)/z)
    shift = max(u*(fp*q*d+r*p*f)**2/(2*Q('.625')*d) for d in (20, 236))
    if not err+drift+shift < Q(1, 2):
        raise ArithmeticError('annulus bound')
    return Q(1, 2)


def exclude(z, pitch, e):
    """Cover every possible center by rejected squares or return None."""
    slack = (e+check())/pitch
    radius = 46/pitch+slack
    factor = radius.denominator*slack.denominator*(1 << 10)
    initial, pad = int(radius*factor), int(slack*factor)
    if initial.bit_length() > 4096:
        return None
    # A subset suffices to exclude. No subset is ever used for acceptance.
    sample = z if len(z) <= 128 else [z[i*(len(z)-1)//127] for i in range(128)]
    x0, y0 = sample[0]
    pts = [((x-x0)*factor, (y-y0)*factor) for x, y in sample]
    stack = [(0, 0, initial, 0)]
    nodes = 0
    while stack:
        x, y, h, depth = stack.pop()
        nodes += 1
        if nodes > 4096:
            return None
        ds = [(x-u)**2+(y-v)**2 for u, v in pts]
        largest, smallest = isqrt(max(ds)), isqrt(min(ds))+1
        if largest > initial+(3*h+1)//2 or largest-smallest > 2*pad+3*h:
            continue
        if depth >= 10 or h % 2:
            return None
        w = h//2
        stack.extend((x+i, y+j, w, depth+1) for i in (-w, w) for j in (-w, w))
    return dict(kind='annulus', nodes=nodes, points=len(pts), slack_mm='1/2')
