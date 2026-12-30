"""Airtight mode of the joint first stage and of the box stage behind it.

The decision is the one of joint.decide without the pair boxes (PROOFS.md, sections 10 and 12).
The difference is how the inequalities are evaluated. Every quantity that a NO rests on is here
bounded in the safe direction under the machine assumptions of section 14: additions,
subtractions, multiplications, divisions and square roots of doubles are correctly rounded, and
numpy sums and matrix products are built from such operations. No library cosine, sine or
exponential enters a proof.

How (section 16):
    exact columns     exp(i w tau_j) at the exact sample positions comes from rigor.cis as a
                      middle and a radius; every other column is built from those middles in real
                      arithmetic with a stated radius
    inner products    a floating point matrix product of middles, with the error bound of Lemma R
                      and the column radius added
    trial vectors     r of Lemma 14, g of Lemma 15 and the rows l of Lemma 16 are doubles from
                      floating point least squares. The lemmas hold for every such vector, so
                      they are not trusted; only the inequality evaluated for them is
    boxes             formed with outward rounding and decided by the bracketed linear programs
                      of airtight.py

A YES is found in floating point and reported only after airtight.replay confirms it.
"""
import itertools
import time

import numpy as np

import airtight
import certified
import chart
import joint
import rigor
from airtight import PI, ROOT2, TINY
from chart import DOWN
from rigor import Iv, U, down, mod_hi, mod_lo, up

GROW = 1 + 1e-11             # |tau_j| <= 1 + 1e-12 (centre and half length of the record are doubles)
CMUL = 1e-15                 # more than the rounding of one complex product of numbers of modulus <= 1 + 1e-6
WIDE = 1 + 1e-5              # room for the second-order terms when radii are combined


def _dot(a, b):
    """Interval enclosure of numpy.matmul(a, b) for arrays of doubles (Lemma R)."""
    n = a.shape[-1] + 1
    g = n * U / (1 - n * U) * (1 + 8 * n * U)
    mid = a @ b
    err = up(g * up(abs(a) @ abs(b))) + TINY
    return Iv(down(mid - err), up(mid + err))


def _hyp(a, b):
    """Upper bound of sqrt(a^2 + b^2) for doubles a, b >= 0."""
    return up(np.sqrt(up(up(a * a) + up(b * b))))


def phase_table(tau, w):
    """Middles c, s (arrays of shape (len(w), n)) and one radius rho with
    |exp(i w_k tau_j) - (c_kj + i s_kj)| <= rho for the exact sample positions tau_j."""
    cos, sin = rigor.cis(Iv(np.asarray(w, dtype=float))[:, None] * tau[None])
    (cm, cr), (sm, sr) = cos.split(), sin.split()
    return cm, sm, float(_hyp(cr.max(), sr.max()))


def _cmul(ar, ai, ra, br, bi, rb):
    """Product of two complex arrays given as middles and radii (moduli <= 1 + 1e-6), in real arithmetic."""
    return ar * br - ai * bi, ar * bi + ai * br, float(up(up(up(ra + rb) * WIDE) + CMUL))


def mode_constants(cls, con):
    """joint.mode_constants with every bound rounded up. con = airtight.class_constants(cls)."""
    ex = certified.expansion(cls)
    r_hi = float(cls["r_hi"])
    size = Iv(down(ex.coef), up(ex.coef))
    for j in range(3):
        size = size * rigor._take(rigor._powers(Iv(np.float64(r_hi)), int(ex.m[:, j].max())), ex.m[:, j])
    for base, e in ((con["qmax"], ex.pq), (con["cmax"], ex.pc), (float(cls["g_hi"]), ex.pg), (float(cls["d_hi"]), ex.pd)):
        size = size * rigor._take(rigor._powers(Iv(np.float64(base)), int(e.max())), e)
    size = np.maximum(size.hi, 0.0)
    tail = float(up(ex.tail * (1 + 1e-12)))
    modes = [tuple(int(v) for v in k) for k in ex.k]
    per_terms = {}
    for index in np.flatnonzero(ex.tone):
        per_terms.setdefault(modes[index], []).append(index)
    per = {k: float(Iv(size[idx]).sum().hi) for k, idx in per_terms.items()}
    listed = sorted(k for k, v in per.items() if v > 1e-4)
    chosen = set(listed)
    orbit = {}
    for k in listed:
        images = set(itertools.permutations(k))
        if not images <= chosen:
            raise ArithmeticError("the list of modes must be closed under permutations")
        orbit[k] = max(per[p] for p in images)
    others = np.array([i for k, idx in per_terms.items() if k not in chosen for i in idx], dtype=int)
    rest = float(up(float(Iv(size[others]).sum().hi) + tail)) if len(others) else tail
    if cls.get("wedges", 3) == 2:
        two = sorted({k[:i] + k[i + 1:] for k in listed for i in range(3) if k[i] == 0})
        rho = [max(orbit[k] for k in listed for i in range(3) if k[i] == 0 and k[:i] + k[i + 1:] == v) for v in two]
        return dict(modes=np.array(two, dtype=int), rho=np.array(rho), rest=rest)
    return dict(modes=np.array(listed, dtype=int), rho=np.array([orbit[k] for k in listed]), rest=rest)


class Columns:
    """Exact columns of Lemma 13 for a list of cells: middles BR + i BI of shape (M, K, n), radii
    rho (K,), bounds X (K,) on the coefficients, and the bound noise on every entry of v."""

    def __init__(self, br, bi, rho, x, noise):
        self.br, self.bi, self.rho, self.x, self.noise = br, bi, np.asarray(rho), np.asarray(x), float(noise)

    def scaled(self):
        """Floating point columns with coefficient bounds 1 (for proposals only)."""
        return self.x[None, :, None] * (self.br + 1j * self.bi)

    def take(self, mask):
        return Columns(self.br[mask], self.bi[mask], self.rho, self.x, self.noise)


class AirJoint:
    def __init__(self, clock, tau, z, eps, cls):
        self.clock, self.cls, self.tau = clock, cls, tau
        self.wedges = int(cls.get("wedges", 3))
        self.free = tuple(range(self.wedges + 1))
        self.n = tau.lo.size
        self.z = np.asarray(z, dtype=complex)
        self.zr, self.zi = np.ascontiguousarray(self.z.real), np.ascontiguousarray(self.z.imag)
        self.tm, tr = tau.split()
        self.tau_rad = float(tr.max())
        if not float(tau.mag().max()) <= 1 + 1e-12:
            raise ArithmeticError("sample positions leave [-1, 1]")
        self.tau_abs = up(abs(self.tm) + self.tau_rad)                       # upper bounds of |tau_j|
        self.con = airtight.class_constants(cls)
        self.mc = mode_constants(cls, self.con)
        self.A = float(self.con["A_hi"])
        self.A_lo = float(self.con["A_lo"])
        self.cmax = float(up(self.con["cmax"] + self.con["const"]))
        self.w_cap = float((PI * 2.0 * float(cls["f_cap"]) * float(clock.half)).hi)
        root = float((ROOT2 * float(eps)).hi)
        self.base_crude = float(up(self.con["rho"] + root))
        self.base_sharp = float(up(self.mc["rest"] + root))
        weight = abs(self.mc["modes"]).sum(axis=1).astype(float)
        self.slope_sharp = float((Iv(self.mc["rho"]) * Iv(weight)).sum().hi)
        self.rho_d = None
        self.count = dict(nodes=0, leaves=0, tests=0)

    # -----------------------------------------------------------------------------------------
    def table(self, w):
        return phase_table(self.tau, w)

    def tone_columns(self, er, ei, rho_e, h):
        """Columns e_w, i tau e_w, - tau^2 e_w / 2 for middles er + i ei of shape (..., n)."""
        tm = self.tm
        t2 = 0.5 * (tm * tm)
        rho_d = float(up(up(up(rho_e + up(3 * self.tau_rad)) * WIDE) + 2 * CMUL))
        a = self.A
        ah = float(up(a * h))
        ahh = float(up(ah * h))
        return ([er, -tm * ei, -t2 * er], [ei, tm * er, -t2 * ei], [rho_e, rho_d, rho_d], [a, ah, ahh])

    def remainder(self, count, h):
        """count * A h^3 / 6 with |tau| <= 1 + 1e-12, rounded up."""
        return float(up(up(up(up(count * self.A) * up(up(h * h) * h)) / 6.0) * GROW))

    def columns(self, part, h, sharp, table):
        """Columns for the cells with integer keys part (M, wedges); table = (keys, c, s, rho) of this level."""
        uniq, cm, sm, rho_e = table
        idx = np.searchsorted(uniq, part)
        if not np.array_equal(uniq[idx], part):
            raise ArithmeticError("phase table does not contain the cell centres")
        er, ei = cm[idx], sm[idx]                                            # (M, wedges, n)
        m, w, n = er.shape
        tr, ti, rho, x = self.tone_columns(er, ei, rho_e, h)
        br = [np.ones((m, 1, n))] + tr
        bi = [np.zeros((m, 1, n))] + ti
        rhos = [0.0] + [v for v in rho for _ in range(w)]
        xs = [self.cmax] + [v for v in x for _ in range(w)]
        noise = self.remainder(w, h)
        if sharp:
            sq = [_cmul(er[:, i], ei[:, i], rho_e, er[:, i], ei[:, i], rho_e) for i in range(w)]
            pr, pi = [], []
            for mode, bound in zip(self.mc["modes"], self.mc["rho"]):
                cur = None
                for i, k in enumerate(mode):
                    if k == 0:
                        continue
                    fac = sq[i] if k == 2 else (er[:, i], ei[:, i] if k == 1 else -ei[:, i], rho_e)
                    if k not in (-1, 1, 2):
                        raise ArithmeticError("mode entry not provided for")
                    cur = fac if cur is None else _cmul(*cur, *fac)
                pr.append(cur[0])
                pi.append(cur[1])
                rhos.append(cur[2])
                xs.append(float(bound))
            br.append(np.stack(pr, axis=1))
            bi.append(np.stack(pi, axis=1))
            noise = float(up(up(noise + self.base_sharp) + up(up(h * self.slope_sharp) * GROW)))
        else:
            noise = float(up(noise + self.base_crude))
        return Columns(np.concatenate(br, axis=1), np.concatenate(bi, axis=1), rhos, xs, noise)

    # -----------------------------------------------------------------------------------------
    def conj_inner(self, rr, ri, col):
        """Upper bounds T (M, K) of |sum_j conj(r_j) b_kj| for the exact columns, and S (M,) of sum_j |r_j|."""
        a, b = rr[:, :, None], ri[:, :, None]
        pr = _dot(col.br, a) + _dot(col.bi, b)
        pi = _dot(col.bi, a) - _dot(col.br, b)
        s1 = Iv(mod_hi(Iv(rr), Iv(ri))).sum(axis=1).hi
        t = mod_hi(Iv(pr.lo[..., 0], pr.hi[..., 0]), Iv(pi.lo[..., 0], pi.hi[..., 0]))
        return up(t + up(col.rho[None, :] * s1[:, None])), s1

    def data_inner(self, rr, ri):
        """Lower bound (M,) of |sum_j conj(r_j) y_j|."""
        yr = _dot(rr, self.zr) + _dot(ri, self.zi)
        yi = _dot(rr, self.zi) - _dot(ri, self.zr)
        return mod_lo(yr, yi)

    def dropped(self, r, col):
        """True where inequality (*) of Lemma 14 fails for the vector r of the cell, in exact arithmetic."""
        rr, ri = np.ascontiguousarray(r.real), np.ascontiguousarray(r.imag)
        t, s1 = self.conj_inner(rr, ri, col)
        rhs = up((Iv(col.x)[None, :] * Iv(t)).sum(axis=1).hi + up(col.noise * s1))
        return self.data_inner(rr, ri) > rhs

    def trial(self, col):
        """Floating point proposal: for each cell the residual with the largest value of (*)."""
        z, n = self.z, self.n
        cols = col.scaled()
        conj = cols.conj()
        gram = conj @ cols.transpose(0, 2, 1) / n
        rhs = conj @ z / n
        ncol = cols.shape[1]
        best = np.full(len(cols), -np.inf)
        keep = np.zeros((len(cols), n), dtype=complex)
        for ridge in joint.RIDGES:
            lam = np.full(ncol, ridge * col.noise * col.noise)
            lam[list(self.free)] = 1e-11
            try:
                x = np.linalg.solve(gram + np.diag(lam)[None], rhs[..., None])
            except np.linalg.LinAlgError:
                continue
            r = z[None, :] - (x.transpose(0, 2, 1) @ cols)[:, 0, :]
            value = (abs(r.conj() @ z) / n - abs(conj @ r[:, :, None])[:, :, 0].sum(axis=1) / n
                     - col.noise * abs(r).mean(axis=1))
            value = np.where(np.isfinite(value), value, -np.inf)
            better = value > best
            keep[better], best[better] = r[better], value[better]
        self.count["tests"] += len(cols)
        return best, keep

    def disks(self, col, free, detail=False):
        """Lemma 16 in scaled form: for each free column m the number x_m / X_m lies in the disk
        (centre, radius). The rows l are floating point least squares rows; any rows are valid."""
        z, n = self.z, self.n
        cols = col.scaled()
        f = cols[:, list(free), :]
        gram = f.conj() @ f.transpose(0, 2, 1) / n
        rows = np.linalg.solve(gram + 1e-11 * np.eye(len(free))[None], f.conj() / n)          # (M, F, n)
        rows = np.where(np.isfinite(rows), rows, 0.0)
        lr, li = np.ascontiguousarray(rows.real), np.ascontiguousarray(rows.imag)
        cr = _dot(lr, self.zr) - _dot(li, self.zi)                                             # l y
        ci = _dot(lr, self.zi) + _dot(li, self.zr)
        brt, bit = col.br.transpose(0, 2, 1), col.bi.transpose(0, 2, 1)                        # (M, n, K)
        qr = _dot(lr, brt) - _dot(li, bit)                                                     # l b_k, (M, F, K)
        qi = _dot(lr, bit) + _dot(li, brt)
        l1 = Iv(mod_hi(Iv(lr), Iv(li))).sum(axis=2).hi                                         # sum_j |l_j|, (M, F)
        delta = np.zeros((len(free), cols.shape[1]))
        for pos, k in enumerate(free):
            delta[pos, k] = 1.0
        x = Iv(col.x)[None, None, :]
        mag = mod_hi(qr * x - delta[None], qi * x)
        mag = up(mag + up(up(col.x * col.rho)[None, None, :] * l1[:, :, None]))
        radius = up(Iv(mag).sum(axis=2).hi + up(col.noise * l1))
        (mr, rr_), (mi, ri_) = cr.split(), ci.split()
        radius = up(radius + _hyp(rr_, ri_))
        keep = self.wedges + 1
        if detail:
            return (mr + 1j * mi)[:, :keep], radius[:, :keep], rows
        return (mr + 1j * mi)[:, :keep], radius[:, :keep]

    def admissible(self, col):
        """Tone and constant disks from two choices of rows, and whether the class allows them.
        Returns (ok, centres in mm, radii in mm)."""
        w = self.wedges
        c1, r1 = self.disks(col, self.free)
        c2, r2 = self.disks(col, self.free + tuple(range(w + 1, 2 * w + 1)))
        better = r2 < r1
        centre, radius = np.where(better, c2, c1), np.where(better, r2, r1)
        cre, cim = Iv(centre.real), Iv(centre.imag)
        size_lo, size_hi = mod_lo(cre, cim), mod_hi(cre, cim)
        top = up(size_hi + radius)
        bad = np.any(down(size_lo[:, 1:] - radius[:, 1:]) > 1.0, axis=1)
        bad |= np.any(up(top[:, 1:] * self.A) < self.A_lo, axis=1)
        bad |= down(size_lo[:, 0] - radius[:, 0]) > 1.0
        scale = np.r_[self.cmax, np.full(w, self.A)]
        cen = centre * scale
        rad = up(up(up(radius * scale) + up(4 * U * up(size_hi * scale))) + TINY)
        return ~bad, cen, rad

    def examine(self, keys, h):
        """Test cells with centres keys * h. Returns the surviving keys with tone and constant disks (mm)."""
        w = self.wedges
        empty = (np.zeros((0, w), dtype=int), np.zeros((0, w + 1), complex), np.zeros((0, w + 1)))
        if len(keys) == 0:
            return empty
        uniq = np.unique(keys)
        table = (uniq,) + self.table(uniq * h)
        keep, cen, rad = [], [], []
        for start in range(0, len(keys), joint.CHUNK):
            certified.check_time()
            part = keys[start:start + joint.CHUNK]
            centre = radius = None
            for sharp in (False, True):
                if len(part) == 0:
                    break
                col = self.columns(part, h, sharp, table)
                value, r = self.trial(col)
                alive = np.ones(len(part), dtype=bool)
                hot = value > 0
                if hot.any():
                    alive[hot] = ~self.dropped(r[hot], col.take(hot))
                part, col = part[alive], col.take(alive)
                if len(part) == 0:
                    break
                ok, centre, radius = self.admissible(col)
                part, centre, radius = part[ok], centre[ok], radius[ok]
            if len(part):
                keep.append(part)
                cen.append(centre)
                rad.append(radius)
        if not keep:
            return empty
        return np.concatenate(keep), np.concatenate(cen), np.concatenate(rad)

    # -----------------------------------------------------------------------------------------
    def explain(self, placed, ctx, h):
        """Lemma 15. Coarse cells that must contain one of the rotors not yet placed; an empty
        array when the placement is impossible; None when nothing forces the remaining rotors."""
        certified.check_time()
        keys, gc, gs, grho, tapers, reach = ctx
        tm, n = self.tm, self.n
        index = {int(k): 5 * i + 2 for i, k in enumerate(keys)}
        br, bi = [np.ones((1, n))], [np.zeros((1, n))]
        rho, xs = [0.0], [self.cmax]
        for m in placed:
            er, ei = gc[index[m]][None], gs[index[m]][None]
            tr, ti, rr_, xx = self.tone_columns(er, ei, grho, h)
            br += tr
            bi += ti
            rho += rr_
            xs += xx
        noise = float(up(self.base_crude + self.remainder(len(placed), h)))
        col = Columns(np.concatenate(br)[None], np.concatenate(bi)[None], rho, xs, noise)
        b = col.scaled()[0].T                                                # (n, K) floating point proposal columns
        z = self.z
        gram = b.conj().T @ b / n
        free = np.zeros(b.shape[1], dtype=bool)
        free[0], free[1::3] = True, True
        solvers = [np.linalg.solve(gram + np.diag(np.where(free, 1e-11, ridge * noise * noise)), b.conj().T / n)
                   for ridge in (1e-9, 1.0, 1e9)]
        resid = z - b @ (solvers[-1] @ z)
        left = self.wedges - len(placed)
        self.count["nodes"] += 1
        mid_c, mid_s = gc[2::5], gs[2::5]
        sets, blocked = [], np.zeros(len(keys), dtype=bool)
        for _ in range(left + 1):
            best = None
            for taper in tapers:
                tres = taper * resid
                spec = np.hypot(mid_c @ tres.real + mid_s @ tres.imag, mid_c @ tres.imag - mid_s @ tres.real)
                spec[blocked] = -1.0
                top = int(np.argmax(spec))
                g = taper * (mid_c[top] + 1j * mid_s[top])
                room, y = -np.inf, None
                for solver in solvers:
                    trial = g - b @ (solver @ g)
                    size = max(float(abs(trial).mean()), 1e-300)
                    value = ((abs(np.vdot(trial, z)) - abs(b.conj().T @ trial).sum()) / n - noise * abs(trial).mean()) / size
                    if np.isfinite(value) and value > room:
                        room, y = value, trial / size
                if y is None or room <= 0:
                    continue
                # the inequality of Lemma 15 for the doubles y, in exact arithmetic (all sums times n)
                yr, yi = np.ascontiguousarray(y.real)[None], np.ascontiguousarray(y.imag)[None]
                t, s1 = self.conj_inner(yr, yi, col)
                need = up((Iv(col.x)[None, :] * Iv(t)).sum(axis=1).hi + up(col.noise * s1))
                gain = float(down(self.data_inner(yr, yi)[0] - need[0]))
                if not gain > 0:
                    continue
                level = float(down(gain / float(up(left * self.A))))
                kr = _dot(gc, yr[0]) + _dot(gs, yi[0])                       # sum_j conj(y_j) exp(i w tau_j)
                ki = _dot(gs, yr[0]) - _dot(gc, yi[0])
                kern = up(mod_hi(kr, ki) + up(grho * s1[0]))
                lip = float((Iv(mod_hi(Iv(yr[0]), Iv(yi[0]))) * Iv(self.tau_abs)).sum().hi)
                sup = up(kern.reshape(len(keys), -1).max(axis=1) + up(reach * lip))
                cand = ~(sup < level)
                if best is None or cand.sum() < best.sum():
                    best = cand
                if best.sum() <= 14:
                    break
            if best is None:
                break
            if not best.any():
                return keys[:0]          # a rotor is forced, and no cell of the motor range can hold it
            sets.append(best)
            hit = np.flatnonzero(best)
            span = len(hit) // 2 + 1
            blocked[max(hit.min() - span, 0):hit.max() + span + 1] = True
            if blocked.all():
                break
        if not sets:
            return keys if left == 1 else None
        apart = []
        for s in sets:
            if not any((s & other).any() for other in apart):
                apart.append(s)
        if len(apart) > left:
            return keys[:0]
        if left == 1:
            return keys[np.logical_and.reduce(sets)]
        return keys[min(sets, key=lambda s: s.sum())]

    def coarse(self):
        """Coarse cells (sorted key tuples) that may contain the speeds of a class fit, or None."""
        h = joint.H0
        kmax = int(np.ceil(self.w_cap / (2 * h))) + 1
        keys = 2 * np.arange(-kmax, kmax + 1)
        sub = np.array([-0.8, -0.4, 0.0, 0.4, 0.8]) * h
        grid = (keys[:, None] * h + sub[None, :]).ravel()
        gc, gs, grho = self.table(grid)
        base = np.cos(0.5 * np.pi * self.clock.tau)
        reach = float(up(0.2 * h * (1 + 1e-9)) + 1e-12)                      # every W of a cell is this close to a grid point
        ctx = (keys, gc, gs, grho, [base, base ** 2, base ** 4], reach)
        queue, seen, leaves = [()], {()}, set()
        while queue:
            placed = queue.pop()
            cand = self.explain(placed, ctx, h)
            if cand is None:
                return None, "two rotors cannot be located: the data show fewer than two separate tones"
            for k in cand:
                child = tuple(sorted(placed + (int(k),)))
                if len(child) == self.wedges:
                    leaves.add(child)
                elif child not in seen:
                    seen.add(child)
                    queue.append(child)
            if self.count["nodes"] > joint.MAX_NODES or len(leaves) > joint.MAX_LEAVES:
                return None, "too many coarse cells"
        self.count["leaves"] = len(leaves)
        return np.array(sorted(leaves), dtype=int).reshape(-1, self.wedges), None

    def locate(self):
        """Run the stage. Returns (status, final cells or None, info)."""
        info = dict(levels=[])
        keys, reason = self.coarse()
        if keys is None:
            return "OUT", None, dict(info, reason=reason, **self.count)
        h = joint.H0
        keys, cen, rad = self.examine(keys, h)
        info["levels"].append((h, len(keys)))
        for level in range(joint.LEVELS):
            if len(keys) == 0:
                break
            signs = np.array(list(itertools.product((-1, 1), repeat=self.wedges)))
            kids = (2 * keys[:, None, :] + signs[None, :, :]).reshape(-1, self.wedges)
            kids = np.unique(np.sort(kids, axis=1), axis=0)
            kids = kids[np.all(abs(kids) * (h / 2) - h / 2 <= self.w_cap, axis=1)]
            new = self.examine(kids, h / 2)
            if len(new[0]) > joint.MAX_SURVIVORS:
                info["stopped"] = "too many cells at half width %.4f" % (h / 2)
                break
            h = h / 2
            keys, cen, rad = new
            info["levels"].append((h, len(keys)))
        info.update(self.count)
        if len(keys) == 0:
            return "NO", None, dict(info, reason="no cell of rotor speeds can hold a class fit")
        return "OK", dict(keys=keys, h=h, centre=cen, radius=rad), info

    # -----------------------------------------------------------------------------------------
    def regions(self, cells, size=None):
        """Chart boxes that together contain every class fit (step 4 of section 10), rounded outward."""
        keys, h, cen, rad = cells["keys"], cells["h"], cells["centre"], cells["radius"]
        con, cls = self.con, self.cls
        block = np.floor_divide(keys - 1, 2 * (size or joint.BLOCK))
        labels, inverse = np.unique(block, axis=0, return_inverse=True)
        inverse = np.asarray(inverse).ravel()
        lever = (airtight.KAPPA * (airtight._f(cls["d_hi"]) + Iv(DOWN) * (airtight._f(cls["g_hi"]) + 3.0 / airtight.INDEX))).hi
        a_par_hi = up(float(cls["r_hi"]) * lever)
        cre, cim = Iv(cen.real), Iv(cen.imag)
        size_lo, size_hi = mod_lo(cre, cim), mod_hi(cre, cim)
        found = []
        for gid in range(len(labels)):
            member = inverse == gid
            for perm in itertools.permutations(range(3), self.wedges):       # a slot left out is the flat element
                slots = np.array(perm)
                low, high = down(size_lo[member][:, 1:] - rad[member][:, 1:]), up(size_hi[member][:, 1:] + rad[member][:, 1:])
                fits = np.all((low <= con["a_hi"][slots]) & (high >= con["a_lo"][slots]), axis=1)
                if not fits.any():
                    continue
                k, c, r = keys[member][fits], cen[member][fits], rad[member][fits]
                lo, hi = np.zeros(15), np.zeros(15)
                feasible = True
                for i, slot in enumerate(perm):
                    lo[slot] = max(float(k[:, i].min() * h - h), -self.w_cap)
                    hi[slot] = min(float(k[:, i].max() * h + h), self.w_cap)
                    feasible &= lo[slot] <= hi[slot]
                    pad = up(r[:, 1 + i] + con["gamma"][slot])
                    top = float(a_par_hi[slot])
                    lo[3 + slot] = max(float(down(c[:, 1 + i].real - pad).min()), -top)
                    hi[3 + slot] = min(float(up(c[:, 1 + i].real + pad).max()), top)
                    lo[6 + slot] = max(float(down(c[:, 1 + i].imag - pad).min()), -top)
                    hi[6 + slot] = min(float(up(c[:, 1 + i].imag + pad).max()), top)
                    feasible &= lo[3 + slot] <= hi[3 + slot] and lo[6 + slot] <= hi[6 + slot]
                pad = up(r[:, 0] + con["const"])
                lo[9], hi[9] = max(float(down(c[:, 0].real - pad).min()), -con["cmax"]), min(float(up(c[:, 0].real + pad).max()), con["cmax"])
                lo[10], hi[10] = max(float(down(c[:, 0].imag - pad).min()), -con["cmax"]), min(float(up(c[:, 0].imag + pad).max()), con["cmax"])
                feasible &= lo[9] <= hi[9] and lo[10] <= hi[10]
                if not feasible:
                    continue
                lo[11:13], hi[11:13] = -cls["t_max"], cls["t_max"]
                lo[13], hi[13], lo[14], hi[14] = cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"]
                found.append(certified.Region(lo, hi))
        return found, len(labels)


# ---------------------------------------------------------------------------------------------
def box_stage(regions, clock, tau, data, eps, cls, report, max_cells=200, rounds=12, early=False, budget=None, pad=0.0):
    """The box stage of certified.box_stage with every bound from airtight.py.

    Exclusions are proved for the tolerance eps + pad; a fit is looked for at eps."""
    ftau = clock.tau
    fit_eps, eps = float(eps), float(up(eps + pad))
    ex = certified.expansion(cls)

    def accept(box):
        try:
            rigor.remainder(ex, *rigor.box_of(box.lo, box.hi))
        except ArithmeticError:
            return False
        return True

    def bound(region):
        sysm = airtight.system(region, tau, data, cls)
        low, cand = airtight.lower_bound(sysm)
        return low, cand, sysm.s

    def size(r):                                           # order of examination and choice of the cut only
        try:
            return ex.bounds(r.box())["remainder"]
        except ArithmeticError:
            return np.inf

    report["assignments"] = len(regions)
    survivors, history, unbounded, cuts = [], [], 0, 0
    regions = list(regions)
    lows, prom = {}, {}

    def promise(r):
        try:
            low, _, s = bound(r)
        except ArithmeticError:
            return np.inf
        lows[id(r)] = low
        return low + s
    if early:
        keyed = sorted((promise(r), i) for i, r in enumerate(regions))
        report["lps"] += len(regions)
        prom = {id(regions[i]): p for p, i in keyed}
        regions = [regions[i] for _, i in keyed]
    index, resorted = -1, False
    while index + 1 < len(regions):
        certified.check_time()
        index += 1
        region = regions[index]
        if budget is not None and report["lps"] > budget:
            unbounded += len(regions) - index
            report["budget_reached"] = True
            break
        for rnd in range(rounds):
            before = region.half.copy()
            try:
                region, s = airtight.tighten(region, tau, data, eps, cls)
            except ArithmeticError:
                if not cls.get("cuts"):
                    unbounded += 1
                    region = None
                    break
                if early and not resorted:
                    resorted = True
                    pool = []
                    for r in [region] + regions[index + 1:]:
                        p = np.inf if r is region else prom.get(id(r), np.inf)
                        if np.isfinite(p):
                            pool.append((p, len(pool), r))
                            continue
                        parts, complete = (certified.subdivide(r, cls, accept=accept, cut=airtight.propagate)
                                           if cuts < certified.MAX_CUTS else ([], False))
                        cuts += 1
                        report["domain_cuts"] = report.get("domain_cuts", 0) + 1
                        if not complete:
                            unbounded += 1
                        for part in parts:
                            p = promise(part)
                            report["lps"] += 1
                            if lows.get(id(part), -np.inf) > eps:
                                continue                    # Lemma 11: no fit in this part
                            pool.append((p, len(pool), part))
                    regions[index:] = [r for _, _, r in sorted(pool, key=lambda item: item[:2])]
                    index -= 1
                    region = None
                    break
                parts, complete = (certified.subdivide(region, cls, accept=accept, cut=airtight.propagate)
                                   if cuts < certified.MAX_CUTS else ([], False))
                cuts += 1
                if not complete:
                    unbounded += 1
                regions[index + 1:index + 1] = parts          # examined next, in place of the box
                report["domain_cuts"] = report.get("domain_cuts", 0) + 1
                region = None
                break
            report["lps"] += 30
            if region is None:
                break
            history.append((rnd, float(s), region.half.copy()))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.nanmin(np.where(before > 0, region.half / before, 1.0))
            if ratio > 0.97 or s < 0.02 * eps:
                break
        if region is not None:
            survivors.append(region)
            if early:
                try:
                    _, cand, _ = bound(region)
                except ArithmeticError:
                    cand = None
                report["lps"] += 1
                if cand is not None:
                    try:
                        cand, err = certified.polish(cand, region, ftau, data, fit_eps, cls, clock)
                    except ArithmeticError:
                        cand, err = None, np.inf
                    report["lps"] += 4
                    if cand is not None and err <= fit_eps * (1 - 1e-7):
                        report.update(status="YES", chart=cand, native=chart.to_native(cand, clock.half, clock.tc),
                                      tc=clock.tc, error_upper=float(err), error_lower=None, history=history,
                                      unbounded_assignments=unbounded,
                                      regions=[r.copy() for r in survivors + list(regions[index + 1:])])
                        return report
    report["history"] = history
    report["unbounded_assignments"] = unbounded
    if not survivors:
        if unbounded:
            report["status"] = "OUT"
            report["reason"] = ("the limit on linear programs was reached; nothing is claimed" if report.get("budget_reached")
                                else "a box left the domain of the model bounds; nothing is claimed")
        else:
            report["status"] = "NO"
            report["reason"] = "every assignment of tones to slots is excluded by the linear programs"
        return report
    report["regions"] = [r.copy() for r in survivors]
    cells = sorted(survivors, key=lambda r: -size(r))
    best_point, best_err = None, np.inf
    lower_all = np.inf
    open_leaves = []
    low = s = None
    while cells and report["cells"] < max_cells:
        certified.check_time()
        cell = cells.pop()
        report["cells"] += 1
        report["lps"] += 1
        try:
            low, cand, s = bound(cell)
        except ArithmeticError:
            parts, complete = (certified.subdivide(cell, cls, accept=accept, cut=airtight.propagate)
                               if (cls.get("cuts") and cuts < certified.MAX_CUTS) else ([], False))
            cuts += 1
            if not complete:
                unbounded += 1
            cells += parts
            continue
        if low > eps:
            lower_all = min(lower_all, low)
            continue
        if cand is not None:
            try:
                cand, err = certified.polish(cand, cell, ftau, data, fit_eps, cls, clock)
            except ArithmeticError:
                cand, err = None, np.inf
            report["lps"] += 4
            if cand is not None and err < best_err:
                best_point, best_err = cand, err
            if best_err <= fit_eps * (1 - 1e-7):
                break
        base = size(cell)
        gain, pick = 0.0, None
        for k in (0, 1, 2, 11, 12):
            if cell.half[k] <= 0:
                continue
            trial = cell.copy()
            trial.hi[k] = cell.centre[k]
            red = base - size(trial)
            if red > gain:
                gain, pick = red, k
        if pick is None or s < 2e-9:
            open_leaves.append((low, s))
            continue
        left, right = cell.copy(), cell.copy()
        left.hi[pick] = right.lo[pick] = cell.centre[pick]
        cells += [left, right]
    solved = best_point is not None and best_err <= fit_eps * (1 - 1e-7)
    if solved:
        open_leaves.append((low, s))
    for cell in cells:
        try:
            low, _, s = bound(cell)
        except ArithmeticError:
            unbounded += 1
            continue
        open_leaves.append((low, s))
    report["unbounded_assignments"] = unbounded
    if open_leaves:
        lower_all = min(lower_all, min(l for l, _ in open_leaves))
    report["error_lower"] = float(lower_all) if np.isfinite(lower_all) else None
    report["error_upper"] = float(best_err) if best_point is not None else None
    if solved:
        report.update(status="YES", chart=best_point, native=chart.to_native(best_point, clock.half, clock.tc), tc=clock.tc)
    elif unbounded:
        report["status"] = "OUT"
        report["reason"] = "a box left the domain of the model bounds; nothing is claimed"
    elif not open_leaves:
        report["status"] = "NO"
        report["reason"] = "all cells excluded"
    else:
        report["status"] = "UNDECIDED"
    return report


def decide(times, data, eps, cls=certified.BENCH, max_cells=200, rounds=16, retry=True, effort=1, pad=1e-12, seconds=None):
    """solve with a time limit: after that many seconds the answer is OUT (no claim)."""
    certified.DEADLINE = None if seconds is None else time.perf_counter() + float(seconds)
    try:
        return solve(times, data, eps, cls, max_cells, rounds, retry, effort, pad)
    except TimeoutError:
        return dict(status="OUT", stage="joint", lps=0, cells=0, separation_turns=float("nan"), airtight=True,
                    reason="the time limit was reached; nothing is claimed")
    finally:
        certified.DEADLINE = None


def solve(times, data, eps, cls=certified.BENCH, max_cells=200, rounds=16, retry=True, effort=1, pad=1e-12):
    """Certified decision in airtight mode for any speeds, three wedges or two.

    For three wedges airtight.decide (clearly different speeds) is tried first. Then the joint
    stage of this module and the bracketed box stage. Pair boxes (section 11) are not part of
    airtight mode: where joint.decide would need them, the answer here is OUT.

    A NO means: no setting of the class reproduces the doubles in data within eps + pad per
    coordinate at the doubles in times. A YES has passed airtight.replay at eps."""
    data = np.asarray(data, dtype=float)
    eps = float(eps)
    if cls.get("wedges", 3) == 3 and not cls.get("joint_first"):
        report = airtight.decide(times, data, eps, cls, pad=pad)
        report["stage"] = "separate"
        if report["status"] != "OUT":
            return _checked(report, times, data, eps, cls)
        first = report
    else:
        first = dict(separation_turns=float("nan"))
    clock = certified.Clock(times)
    no_eps = float(up(eps + pad))
    tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
    z = data[:, 0] + 1j * data[:, 1]
    stage = AirJoint(clock, tau, z, no_eps, cls)
    status, cells, info = stage.locate()
    report = dict(status=status, stage="joint", separation_turns=first["separation_turns"], lps=0, cells=0, joint=info, airtight=True)
    if status != "OK":
        report["reason"] = info.get("reason")
        return report
    info["final_cells"], info["half_width"] = len(cells["keys"]), cells["h"]

    def attempt(size, limit, budget):
        regions, groups = stage.regions(cells, size)
        result = dict(report, block=size, groups=groups)
        if not regions:
            result.update(status="NO", reason="no assignment of the tones to the rotor slots is compatible with the class")
            return result
        if len(regions) > limit:
            result.update(status="OUT", reason="too many separate boxes after the joint stage")
            return result
        return box_stage(regions, clock, tau, data, eps, cls, result, max_cells, rounds, early=True, budget=budget, pad=pad)

    result = attempt(joint.BLOCK, joint.MAX_REGIONS, None)
    tried = [(joint.BLOCK, result["status"])]
    if retry and result["status"] == "OUT":
        many = result.get("reason", "").startswith("too many")
        sizes = (2 * joint.BLOCK, 4 * joint.BLOCK, 8 * joint.BLOCK) if many else (joint.BLOCK // 2, joint.BLOCK // 4)
        for size in sizes:
            again = attempt(size, (joint.MAX_REGIONS if many else joint.RETRY_REGIONS) * effort, joint.RETRY_BUDGET * effort)
            again["lps"] += result["lps"]
            tried.append((size, again["status"]))
            result = again
            if result["status"] != "OUT" or result.get("reason", "").startswith("too many") != many:
                break
    result["attempts"] = tried
    return _checked(result, times, data, eps, cls)


def _checked(report, times, data, eps, cls):
    """A YES is kept only if the proposed setting passes the check in interval arithmetic."""
    if report.get("status") == "YES":
        clock = certified.Clock(times)
        check = airtight.replay(times, data, eps, report["chart"], cls)
        if not check["ok"]:
            point = airtight.interior(report["chart"], cls, clock)     # off the edge of the class by a relative 1e-9
            check = airtight.replay(times, data, eps, point, cls)
            if check["ok"]:
                report.update(chart=point, native=chart.to_native(point, clock.half, clock.tc))
        report["replay"] = check
        if not check["ok"]:
            report.update(status="OUT", reason="a proposed setting did not pass the check in interval arithmetic")
    return report
