"""Certified two-shaft inverse with shaft 1 as the director.

Park shaft 1 at angle zero.  G(a, b) is the spot for shaft angles (0, a, b).  On a convex
region D of the screen plane (frame of shaft 1) every preimage cell is proved regular, so
G restricted to the preimage of a neighbourhood of D is a covering and each sheet is a
smooth inverse P : D -> (a, b).  The sheet used is the one with the sign of det DG found
on the outer family.  For that sheet each leaf cell stores outward bounds for

    gz   = |grad P_j|                         (rad/mm)
    Qg   = 1 + y2 dP_j/dy1 - y1 dP_j/dy2      (shaft rate per unit director rate)
    Hn   = Frobenius norm of Hess P_j         (bounds the operator norm)
    Qzg  = | -Hess P_j (J y) + J grad P_j |
    Qgg  = (J y)' Hess P_j (J y) - grad P_j . y

for the pair shafts j = 2, 3, where Q_j(z, g) = g + P_j(Rot(-g) z), y = Rot(-g) z and
J is the quarter turn.  These are exactly the partial derivatives of Q_j that enter the
shaft rate and acceleration of the director law.
"""
from fractions import Fraction as Q

import outer_cert as oc
from outer_cert import CTX, ONE, ZERO, Jet, iv, magnitude, opt, game

CARDINALS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def _turn(pair, card):
    c, s = pair
    cx, cy = CARDINALS[card]
    return c * cx - s * cy, s * cx + c * cy


def _jets(cell, half_scale=1):
    (c2, m2, w2), (c3, m3, w3) = cell
    p2 = _turn(opt.control_angle(Q(0), m2, w2 * half_scale, 0), c2)
    p3 = _turn(opt.control_angle(Q(0), m3, w3 * half_scale, 1), c3)
    (x, y), _ = opt.trace(((Jet(ONE), Jet(ZERO)), p2, p3), (0, 1, 2))
    return x, y


def _meet(a, b):
    lo, hi = max(a.lower, b.lower), min(a.upper, b.upper)
    if lo > hi:
        raise ArithmeticError("inconsistent enclosures")
    return iv(lo, hi)


def cell_box(cell):
    """Mean-value enclosure of the spot and of DG over the cell, plus Hessian enclosures."""
    (c2, m2, w2), (c3, m3, w3) = cell
    x, y = _jets(cell)
    xm, ym = _jets(cell, 0)
    d2, d3 = CTX.interval(-w2, w2), CTX.interval(-w3, w3)
    X = _meet(xm.v + x.d[0] * d2 + x.d[1] * d3, x.v)
    Y = _meet(ym.v + y.d[0] * d2 + y.d[1] * d3, y.v)
    xa = _meet(xm.d[0] + x.h[0] * d2 + x.h[1] * d3, x.d[0])
    xb = _meet(xm.d[1] + x.h[1] * d2 + x.h[2] * d3, x.d[1])
    ya = _meet(ym.d[0] + y.h[0] * d2 + y.h[1] * d3, y.d[0])
    yb = _meet(ym.d[1] + y.h[1] * d2 + y.h[2] * d3, y.d[1])
    return X, Y, (xa, xb, ya, yb), (x.h, y.h)


def _dist2_lower(X, Y, px, py):
    dx = max(Q(0), X.lower - px, px - X.upper)
    dy = max(Q(0), Y.lower - py, py - Y.upper)
    return dx * dx + dy * dy


class Region:
    """Convex set  B(0, r1)  intersected with  B((cx, 0), r2)  and the half plane  y1 <= xmax."""

    def __init__(self, r1, cx, r2, xmax):
        self.r1, self.cx, self.r2, self.xmax = Q(r1), Q(cx), Q(r2), Q(xmax)

    def misses(self, X, Y):
        return (X.lower > self.xmax or
                _dist2_lower(X, Y, Q(0), Q(0)) > self.r1 ** 2 or
                _dist2_lower(X, Y, self.cx, Q(0)) > self.r2 ** 2)


def _sqrt_up(v):
    return game.sqrt_bounds(v)[1]


def leaf_record(X, Y, DG, H, sign):
    xa, xb, ya, yb = DG
    det = xa * yb - xb * ya
    if det.lower <= 0 <= det.upper:
        return "singular"
    if (det.lower > 0) != (sign > 0):
        return None
    inv = det.reciprocal()
    # rows of DP: shaft 2 (a) then shaft 3 (b), columns (d/dy1, d/dy2)
    DP = ((yb * inv, -(xb * inv)), (-(ya * inv), xa * inv))
    hx, hy = H
    HG = (((hx[0], hx[1]), (hx[1], hx[2])), ((hy[0], hy[1]), (hy[1], hy[2])))
    M = []
    for k in range(2):
        # DP^T HG_k DP, entries indexed by output directions (p, q)
        rows = [[sum((HG[k][i][j] * DP[i][p] * DP[j][q] for i in range(2) for j in range(2)), ZERO)
                 for q in range(2)] for p in range(2)]
        M.append(rows)
    rec = []
    Jy = (-Y, X)
    for j in range(2):
        HP = [[-(DP[j][0] * M[0][p][q] + DP[j][1] * M[1][p][q]) for q in range(2)] for p in range(2)]
        g1, g2 = DP[j]
        gz = _sqrt_up(magnitude(g1) ** 2 + magnitude(g2) ** 2)
        Qg = magnitude(Y * g1 - X * g2 + 1)
        Hn = _sqrt_up(sum(magnitude(HP[p][q]) ** 2 for p in range(2) for q in range(2)))
        v1 = -(HP[0][0] * Jy[0] + HP[0][1] * Jy[1]) - g2
        v2 = -(HP[1][0] * Jy[0] + HP[1][1] * Jy[1]) + g1
        Qzg = _sqrt_up(magnitude(v1) ** 2 + magnitude(v2) ** 2)
        Qgg = magnitude(Jy[0] * (HP[0][0] * Jy[0] + HP[0][1] * Jy[1]) + Jy[1] * (HP[1][0] * Jy[0] + HP[1][1] * Jy[1])
                        - (g1 * X + g2 * Y))
        rec.append((gz, Qg, Hn, Qzg, Qgg))
    return rec


def family_sign(tau=Q(8, 5)):
    """Sign of det DG on the outer family (shaft 1 frame: a = -2 tau, b = -(1+NU) tau)."""
    a, b = -2 * tau, -(1 + oc.NU) * tau
    def pose(angle, axis):
        c, s = oc.cos_sin(angle / 2, 0)
        c, s = c * c - s * s, 2 * c * s           # double angle keeps the argument within one radian
        d, h = [ZERO, ZERO], [ZERO, ZERO, ZERO]
        dc, ds = list(d), list(d)
        hc, hs = list(h), list(h)
        dc[axis], ds[axis], hc[2 * axis], hs[2 * axis] = -s, c, -c, -s
        return Jet(c, tuple(dc), tuple(hc)), Jet(s, tuple(ds), tuple(hs))
    (x, y), _ = opt.trace(((Jet(ONE), Jet(ZERO)), pose(a, 0), pose(b, 1)), (0, 1, 2))
    det = x.d[0] * y.d[1] - x.d[1] * y.d[0]
    if det.lower <= 0 <= det.upper:
        raise ArithmeticError("outer family meets the fold of the two-shaft map")
    return 1 if det.lower > 0 else -1


def cover(region, leaf=Q(1, 80), start=4, max_extra=6, progress=None):
    """Leaf records (box, bounds) of the director sheet over `region`; proves regularity on it."""
    sign = family_sign()
    half = Q(4, 5) / start
    mids = [-Q(4, 5) + (2 * i + 1) * half for i in range(start)]
    stack = [(((c2, a, half), (c3, b, half)), 0)
             for c2 in range(4) for a in mids for c3 in range(4) for b in mids]
    leaves, cells, visited, other_sheet = [], [], 0, 0
    while stack:
        cell, extra = stack.pop()
        visited += 1
        if progress and visited % 5000 == 0:
            progress(visited, len(leaves))
        X, Y, DG, H = cell_box(cell)
        if region.misses(X, Y):
            continue
        (c2, m2, w2), (c3, m3, w3) = cell
        rec = None
        if w2 <= leaf:
            rec = leaf_record(X, Y, DG, H, sign)
            if rec is None:
                other_sheet += 1
                continue
            if rec != "singular":
                leaves.append(((X.lower, X.upper, Y.lower, Y.upper), rec))
                cells.append(cell)
                continue
            if extra >= max_extra:
                raise ArithmeticError("a cell meeting the region is not certified regular")
            extra += 1
        for a in (-1, 1):
            for b in (-1, 1):
                stack.append((((c2, m2 + a * w2 / 2, w2 / 2), (c3, m3 + b * w3 / 2, w3 / 2)), extra))
    return dict(leaves=leaves, cells=cells, visited=visited, other_sheet=other_sheet, sign=sign)
