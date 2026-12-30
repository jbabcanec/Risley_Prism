"""Rational replay for the constant-speed turn bounds in README.md.

Run from the repository root with
python -m research.full18.next_2026_12_23.exact.turns
Add --cloud to also regenerate and compare the 15,458-point fixture.
"""
from __future__ import annotations

from fractions import Fraction as F
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from math import isqrt
from pathlib import Path

from research.full18.count_frontier_2026_12_23.boundary import integer_example
from research.full18.count_frontier_2026_12_23.boundary import width as w


def near_terms(y):
    """Spot coefficients including the actual gap and screen, layout 12."""
    q = w.q
    z = w.box()
    z.update(r=q('.3248', '.325'), s=q('.3248', '.325'),
             n=q('1.549', '1.55'), N=q('1.549', '1.55'), g=q(1, '1.001'),
             G=q('14.999', 15), D=q('199.999', 200), y=y)
    Q, r, s, n, N, g, G, D, u, v, l, m, y = (
        w.D(z[k], q(0)) for k in 'Q r s n N g G D u v l m y'.split())
    T = w.D(q(6), q(0)) / (1-Q).sqrt()
    b, H, I, Q1, z1 = w.step(Q, u, r, n, 1, False)
    U = (3+r*(l+T*u))/I
    V = (3+G-H*U)/z1
    p = v+b*y
    B, J, C, Q2, z2 = w.step(Q1, p, s, N, 2, False)
    Y = (3+s*(m+(T+U)*v+V*p))/C
    Z = (3+G+D-J*Y)/z2 + w.D(q(3), q(0))/(g*g-Q2).sqrt()
    return (T+U+V+Y+Z).v, ((V+Y+Z)*b).v, (Z*B).v


def enclosed(a, lo, hi):
    assert w.S*F(lo) < a.l <= a.h < w.S*F(hi), (a, lo, hi)


@lru_cache(None)
def replay():
    if not __debug__:
        raise RuntimeError('Run without -O so every inequality is checked')
    q, S = w.q, w.S
    W = w.check()
    e = 69*q(2).sqrt()-W/2
    enclosed(e, '2.97', '2.98')
    delta = F(1, 10**6)
    assert W.l > S*(F('189.21')+2*delta)
    # Width superlevel and layout 12 parameter margins.
    C2 = F('.325')/(1-F('.325')*F('.246'))*F('.637')/F('.895')*F('.571')
    assert F('.037')+F('.284')-F('.246')*C2 > F('.2')
    z = w.optimal(12)
    z['g'] = q(1, '1.55')
    assert w.support(12, 'g', **z).d.h*10 < -S
    assert delta/F('.1') < F('.001')
    assert w.r.l > S*(F('.3248')+delta/8)
    # Coarse angular penalty of 1 mm. Refinement on the diagonal to 35 mm.
    rows = [tuple(map(F, t)) for t in [('37.7', '62.31', '.101'),
                                        ('35.6', '54.29', '.165')]]
    kb = sum(b*b/(d-1) for d, b, c in rows)
    kc = sum(c*c/(d-1) for d, b, c in rows)
    assert 4*kb*F('.05') < 43 and 4*kc*F('7.08') < F('.031')
    assert (1+F('.05')**2)**3 < F('1.02')**2
    assert 2*sum(b for d, b, c in rows)*F('.002')*F('1.02') < 43
    assert 2*sum(c for d, b, c in rows)*F('.002') < F('.031')
    assert 4*delta/35 < F('.00034')**2
    # Uniform spot bounds near both selected contacts, any phase in the
    # indicated cone, and any opposed phase, including nonpositive travels.
    for y in (q('.5', 1), q('.98', 1), q(-1)):
        T, L, U = near_terms(y)
        enclosed(T, 230, 279)
        if y.l == -S:
            enclosed(L-U, -11, 11)
        else:
            enclosed(L+U, '83.5', 102)
            enclosed(L, 0, 51)
            enclosed(U, 0, 51)
            if y.l*100 >= 97*S:
                enclosed(L, 43, 51)
                enclosed(U, 43, 51)
                enclosed(L+U, 86, 102)
    assert 1-2*F('.00034')**2 > F('.98')
    assert 2*3*delta < F('.003')**2
    assert F('.003')+49*F('.05')+8+102*F('.00034') < 11
    assert F('83.5')**2*F('.75') > (11+58+3)**2
    assert 11+11+3 < 57
    path = Path(w.__file__).with_name('IntegerContact.csv')
    rows = [tuple(map(int, r.split(','))) for r in path.read_text().splitlines()[1:]]
    assert len(rows) == 15458 and (69, 69) in rows and (-69, -69) in rows
    assert 57**2 < min(a*a+b*b for a, b in rows) == 3305 < 58**2
    # arcsin(chord/2)/pi < .16 chord for 0 < chord < .00034.
    assert (2*F('3.14')*F('.16'))**2*(1-(F('.00034')/2)**2) > 1
    assert F('.64')**2*delta/35 < F('.001')**2
    assert (F('.499')*(F(1, 6)-F('.001')))**2*35 > (F('.64')*F('.75'))**2
    # Contact construction. Differentiate the signed support on its scalar box.
    d = w.bounds(12)
    for a, b, c in [('c', 'u', 'l'), ('d', 'v', 'm')]:
        assert d[a].h+F('.05')*d[b].h+F('7.08')*max(-d[c].l, d[c].h) < 55*S
    assert d['y'].h < 11*S
    assert F(22, 7*4*3500) < F('.001')
    assert 1-F('.001')**2/6 > F('.99')
    assert 51/(43*F('.99')) < F(5, 4)
    assert (55*F(41, 81)+11)*F(22, 7)**2/32 < F(49, 4)
    assert F('.708')+86*F(22, 7*3500) < F('2.97')
    return e


def turns_at_delta(delta):
    """Lower bound (strict), integer N and upper bound for a rational excess."""
    d = F(delta)
    if not 0 < d <= F(1, 10**6):
        raise ValueError('excess in mm must be in (0, 10^-6]')
    low2, n2 = F(9, 16)/d, F(49, 4)/d
    lower = isqrt(low2.numerator//low2.denominator)
    n = 1+isqrt((n2.numerator-1)//n2.denominator)
    return lower, n, n+F(1, 2)


def real_power_45(x, y):
    """Real part of (x + i y)^45 using only integers."""
    a, b = 1, 0
    for bit in '101101':
        a, b = a*a-b*b, 2*a*b
        if bit == '1':
            a, b = a*x-b*y, a*y+b*x
    return a


@lru_cache(maxsize=16)
def threshold(bits):
    """Outward dyadic bounds on e* using an isolated copy of width arithmetic."""
    if type(bits) is not int or bits < 64:
        raise ValueError('at least 64 bits')
    if not __debug__:
        raise RuntimeError('Run without -O')
    spec = spec_from_file_location('_turns_width', w.__file__)
    a = module_from_spec(spec)
    spec.loader.exec_module(a)
    a.S = S = 1 << bits
    lo, hi = 34*S//1000, 35*S//1000
    assert real_power_45(S, lo) > 0 > real_power_45(S, hi)
    while hi-lo > 1:
        mid = (lo+hi)//2
        if real_power_45(S, mid) > 0:
            lo = mid
        else:
            hi = mid
    root2 = a.q(2).sqrt()
    tilt = root2*a.I(lo, hi)
    a.r = (1-a.q(2)/a.q(5).sqrt()).sqrt()
    a.B = tilt/(1+a.sq(tilt)).sqrt()
    a.A = 5*root2
    W = a.aligned(12, a.B, a.sq(a.B), -a.A)
    e = 69*root2-W/2
    return F(e.l, S), F(e.h, S)


def rational_case(m):
    """A rational tolerance, strict necessary turns per motor and sufficient N."""
    if type(m) is not int or m < 11:
        raise ValueError('m must be an integer at least 11')
    scale = 1 << (2*m)
    bits = 2*m+64
    while True:
        lo, hi = threshold(bits)
        if hi-lo <= F(1, 4*scale):
            break
        bits *= 2
    eps = F(1-((-hi*scale)//1), scale)
    assert F(1, scale) <= eps-hi <= eps-lo <= F(9, 4*scale) <= F(1, 10**6)
    lower = 1 << (m-1)
    n = 7*lower
    assert turns_at_delta(eps-lo)[0] >= lower
    assert turns_at_delta(eps-hi)[1] <= n
    return eps, lower, n


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cloud', action='store_true')
    parser.add_argument('m', type=int, nargs='*', default=[11, 20, 40, 80])
    args = parser.parse_args()
    replay()
    if args.cloud:
        integer_example.report()
    print('All rational checks passed')
    for m in args.m:
        e, lower, n = rational_case(m)
        print(f'm={m}  tolerance={e} mm  turns each > {lower}  witness ({n}, {n}.5)')
