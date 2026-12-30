"""Airtight mode of the certified decision for three wedges with clearly different speeds.

The decision is the one of certified.decide (PROOFS.md, sections 2 to 6). The difference is how
the inequalities are evaluated. Here every number that a NO rests on is computed with outward
rounding (rigor.py), so that a NO is a consequence of the lemmas and of one assumption about the
machine: additions, subtractions, multiplications, divisions and square roots of doubles are
rounded to the nearest double. No library cosine, sine, exponential, power or hypot enters a proof.
(Library functions and the linear programming solver still supply proposals: peak positions,
weights, multipliers, candidate fits. A wrong proposal can cost an answer, never make one wrong.)

    class_constants      the constants of the class, rounded in the safe direction
    Window, spectral_stage   first stage (Lemmas 4 to 6) on exact weights, exact times, enclosed phases
    system               the linear model of a box as doubles, with every error moved into s
    class_rows, propagate    class conditions with coefficients rounded in the safe direction
    dual_lower, dual_upper   weak duality evaluated in interval arithmetic for the solver's multipliers
    decide               the whole decision

A YES is found as before (floating point) and must be replayed exactly by the caller.
PROOFS.md, section 14.
"""
from fractions import Fraction
import itertools
from types import SimpleNamespace

import numpy as np

import bounds
import certified
import chart
import rigor
from chart import DOWN
from rigor import Iv, U, down, mod_hi, mod_lo, up

INDEX = Iv.fraction(rigor.INDEX)          # the glass index 151509/100000
N2 = INDEX * INDEX
KAPPA = INDEX - 1.0
PI = rigor.PIO2 * 2.0
ROOT2 = Iv(np.float64(2.0)).sqrt()
TINY = 1e-300                             # more than any loss by underflow in the products below
STEP = 0.02


def _f(x):
    return Iv(np.float64(x))


def _size(re, im):
    """Enclosure of sqrt(re^2 + im^2) for two doubles."""
    total = _f(re).sq() + _f(im).sq()
    return Iv(np.maximum(total.lo, 0.0), total.hi).sqrt()


# ---------------------------------------------------------------------------------------------
def class_constants(cls):
    """The class constants of section 2: upper bounds for qmax, cmax, rho, gamma, const, a_hi, A_hi
    and lower bounds for a_lo, A_lo."""
    ex = certified.expansion(cls)
    tr = ex.radii
    r_hi, r_lo = float(cls["r_hi"]), float(cls["r_lo"])
    g_hi, d_hi = float(cls["g_hi"]), float(cls["d_hi"])
    qmax = float((ROOT2 * float(cls["t_max"])).hi)
    qq = _f(qmax) * qmax
    reach = float(((_f(6.0) + _f(g_hi) * 2.0 + d_hi) / (1.0 - qq).sqrt() + 9.0 / (N2 - qq).sqrt()).hi)
    cmax = float((ROOT2 * float(cls["b_max"]) + _f(qmax) * reach).hi)
    if not (Fraction(r_hi) <= tr["ru"] and Fraction(qmax) <= tr["rq"] and Fraction(cmax) <= tr["cmax"]
            and Fraction(g_hi) <= tr["gmax"] and Fraction(d_hi) <= tr["dmax"]):
        raise ArithmeticError("the class leaves the domain of the tail bound")
    sup = rigor.native_sup(ex, [r_hi] * 3, qmax, cmax, g_hi, d_hi)
    if cls.get("wedges", 3) == 2:
        flat = [rigor.native_sup(ex, [0.0 if j == k else r_hi for j in range(3)], qmax, cmax, g_hi, d_hi) for k in range(3)]
        sup = dict(tone=max(f["tone"] for f in flat), const=max(f["const"] for f in flat),
                   line=[max(f["line"][j] for f in flat) for j in range(3)])
    gamma = np.array(sup["line"])
    lev_hi = (KAPPA * (_f(d_hi) + Iv(DOWN) * (_f(g_hi) + 3.0 / INDEX))).hi
    lev_lo = (KAPPA * (_f(cls["d_lo"]) + Iv(DOWN) * (_f(cls["g_lo"]) + 3.0 / INDEX))).lo
    a_hi = up(up(r_hi * lev_hi) + gamma)
    a_lo = down(down(r_lo * lev_lo) - gamma)
    return dict(qmax=qmax, cmax=cmax, rho=sup["tone"], gamma=gamma, const=sup["const"],
                a_hi=a_hi, a_lo=a_lo, A_hi=float(a_hi.max()), A_lo=float(a_lo.min()))


# ---------------------------------------------------------------------------------------------
def weights(clock, power):
    """The window weights of certified.Window as doubles. Any non-negative doubles would do: the
    proofs use the exact weights  w_j / sum(w), which sum to one."""
    tau = clock.tau
    w = np.cos(0.5 * np.pi * np.clip(tau, -1, 1)) ** power * np.gradient(tau)
    w = w / w.sum()
    if not (np.all(w >= 0) and np.all(np.isfinite(w)) and w.sum() > 0):
        raise ArithmeticError("window weights must be non-negative")
    return w


def phases(tau, x):
    """Enclosures of cos(x_k tau_j) and sin(x_k tau_j), shape (len(x), len(tau))."""
    return rigor.cis(Iv(np.asarray(x, dtype=float))[:, None] * tau[None])


class Window:
    """Exact weights hat w_j = w_j / sum(w) and guaranteed bounds on the kernels

        K_p(x) = sum_j hat w_j tau_j^p exp(i x tau_j),   p = 0, 1, 2,

    with the exact sample positions tau_j = (t_j - tc) / half."""

    def __init__(self, tau, base, grid):
        self.tau, self.grid = tau, grid
        w = Iv(base) / Iv(base).sum()
        self.w = Iv(np.maximum(w.lo, 0.0), w.hi)
        mag = tau.mag()
        self.pw = [np.ones(len(mag)), mag, up(mag * mag), up(up(mag * mag) * mag)]     # upper bounds of |tau|^p
        self.m = [1.0] + [float((self.w * Iv(self.pw[p])).sum().hi) for p in (1, 2, 3)]
        self.mu1 = (self.w * tau).sum()
        self.kcoef = [self.w, self.w * tau, self.w * tau * tau]
        self.upper = [np.full(len(grid), np.inf) for _ in range(3)]
        self.x_max = float(grid[-1])

    def fill(self, start, cos, sin):
        """|K_p| at the grid points start, start + 1, ... from enclosed phases."""
        for p in range(3):
            re, im = self.kernel(p, cos, sin)
            self.upper[p][start:start + len(re.lo)] = mod_hi(re, im)

    def finish(self):
        """upper[p][k] bounds |K_p| on [grid[k], grid[k + 1]] (|dK_p/dx| <= m[p + 1]); suffix[p][k]
        bounds it on [grid[k], x_max]."""
        width = up(np.r_[np.diff(self.grid), 0.0])
        self.suffix = []
        for p in range(3):
            self.upper[p] = up(self.upper[p] + up(self.m[p + 1] * width))
            self.suffix.append(np.maximum.accumulate(self.upper[p][::-1])[::-1])
        if not all(np.all(np.isfinite(u)) for u in self.upper):
            raise ArithmeticError("kernel table not finite")

    def sup(self, p, lo):
        """Bound on |K_p(x)| for all lo <= |x| <= x_max."""
        lo = np.asarray(lo, dtype=float)
        if np.any(np.isnan(lo)):
            raise ArithmeticError("not a number in a kernel argument")
        index = np.searchsorted(self.grid, np.clip(lo, 0.0, self.x_max), side="right") - 1      # grid[index] <= lo
        return self.suffix[p][index]

    def extent(self, level, limit):
        """A number x* <= limit such that |K_0(x)| < level for all x* < |x| <= limit."""
        if not limit <= self.x_max:
            raise ArithmeticError("limit beyond the kernel table")
        last = int(np.searchsorted(self.grid, limit, side="left"))            # cells 0 .. last - 1 cover [0, limit]
        hit = np.flatnonzero(~(self.upper[0][:last] < level))
        return min(float(limit), float(self.grid[hit.max() + 1])) if len(hit) else 0.0

    def kernel(self, p, cos, sin):
        k = self.kcoef[p]
        return (k[None] * cos).sum(axis=1), (k[None] * sin).sum(axis=1)

    def load(self, zr, zi):
        """The data minus its weighted mean, and what the sums S_p need."""
        self.mean = (self.w * zr).sum(), (self.w * zi).sum()
        cr, ci = Iv(zr) - self.mean[0], Iv(zi) - self.mean[1]
        size = Iv(mod_hi(cr, ci))
        self.lip = [float((self.w * size * Iv(self.pw[p + 1])).sum().hi) for p in (0, 1)]
        self.scoef = [(self.w * cr, self.w * ci), (self.w * self.tau * cr, self.w * self.tau * ci)]

    def spectrum(self, p, cos, sin):
        """Enclosure (real part, imaginary part) of S_p(nu) = sum_j hat w_j tau_j^p zc_j exp(-i nu tau_j)."""
        cr, ci = self.scoef[p]
        return (cr[None] * cos + ci[None] * sin).sum(axis=1), (ci[None] * cos - cr[None] * sin).sum(axis=1)


def build_windows(clock, tau, x_top, chunk=256):
    grid = np.arange(0.0, x_top + STEP, STEP)
    wins = [Window(tau, weights(clock, power), grid) for power in (1, 2)]
    for start in range(0, len(grid), chunk):
        cos, sin = phases(tau, grid[start:start + chunk])
        for win in wins:
            win.fill(start, cos, sin)
    for win in wins:
        win.finish()
    return wins


def cover(cand, lo, hi):
    """A number h such that every point of [lo, hi] is within h of an entry of cand."""
    widest = float(np.max(np.diff(cand))) if len(cand) > 1 else 0.0
    return float(up(max(float(up(0.5 * up(widest))), float(up(cand[0] - lo)), float(up(hi - cand[-1])), 0.0)))


def spectral_stage(clock, tau, z, eps, cls):
    """Lemmas 4 to 6 with every quantity enclosed. Same output as certified.spectral_stage.

    The peak positions are taken from the floating point stage; they are proposals (any three
    numbers would be sound)."""
    ref = certified.spectral_stage(clock, z, eps, cls)
    con = class_constants(cls)
    eta = float(up(con["rho"] + (ROOT2 * float(eps)).hi))
    w_cap = float((PI * 2.0 * float(cls["f_cap"]) * float(clock.half)).hi)
    peaks = np.array(ref["peaks"], dtype=float)
    out = dict(status="OUT", peaks=peaks, separation_turns=ref["separation_turns"], constants=con, reference=ref["status"])
    lines = np.r_[0.0, peaks]
    sep = float(down(down(min(abs(lines[i] - lines[k]) for i in range(4) for k in range(i)))))
    if not (sep > 0 and np.all(abs(peaks) <= w_cap + 3)):
        return out
    wins = build_windows(clock, tau, 2 * w_cap + 30)
    if not wins[0].x_max >= 2 * w_cap + 4:
        raise ArithmeticError("kernel table too short")
    for win in wins:
        win.load(z.real, z.imag)
    cosp, sinp = phases(tau, peaks)
    th_lo = [mod_lo(*win.spectrum(0, cosp, sinp)) for win in wins]
    kap0 = [mod_hi(*win.kernel(0, cosp, sinp)) for win in wins]
    half_sep = 0.5 * sep
    # Pigeonhole: every class fit has exactly one rotor within sep/2 of each peak.
    a3 = float(up(3 * con["A_hi"]))
    if not any(np.all(up(up(a3 * up(win.sup(0, half_sep) + k0)) + up(up(1 + k0) * eta)) < th)
               for win, th, k0 in zip(wins, th_lo, kap0)):
        return out
    lo, hi = np.maximum(down(peaks - half_sep), -w_cap), np.minimum(up(peaks + half_sep), w_cap)
    if np.any(lo > hi):
        out.update(status="NO", reason="a strong tone lies outside the motor range")
        return out
    a_ub = np.full(3, con["A_hi"])

    def errors(win, i, cand, pad):
        """Upper bounds E_0, E_1 on everything in S_p(cand) except the tone of the rotor in window i."""
        zero = min(max(float(lo[m]), float(-hi[m]), 0.0) for m in range(3))
        asum = float(up(up(a_ub[0] + a_ub[1]) + a_ub[2]))
        mean_leak = float(up(asum * float(win.sup(0, zero))))
        found = []
        for p in (0, 1):
            leak = np.zeros(len(cand))
            for m in range(3):
                if m != i:
                    dist = down(np.maximum(np.maximum(down(lo[m] - cand), down(cand - hi[m])), 0.0) - pad)
                    leak = up(leak + up(a_ub[m] * win.sup(p, dist)))
            dc = win.sup(p, down(abs(cand) - pad))
            found.append(up(up(leak + up(mean_leak * dc)) + up(up(win.m[p] + dc) * eta)))
        return found

    # Window shrink from the peak value; tone-size bound from the largest value in the window.
    for sweep in range(40):
        before = (hi - lo).copy(), a_ub.copy()
        for i in range(3):
            for k, win in enumerate(wins):
                e0 = float(errors(win, i, peaks[i:i + 1], 0.0)[0][0])
                level = float(down(down(th_lo[k][i] - e0) / a_ub[i]))
                limit = float(up(max(hi[i] - peaks[i], peaks[i] - lo[i])))
                if level > 0 and limit > 0:
                    reach = win.extent(level, limit)
                    lo[i], hi[i] = max(lo[i], float(down(peaks[i] - reach))), min(hi[i], float(up(peaks[i] + reach)))
                    if lo[i] > hi[i]:
                        out.update(status="NO", reason="no admissible speed near peak %d" % i)
                        return out
                step = max((hi[i] - lo[i]) / 200, 1e-3)
                cand = np.arange(lo[i], hi[i] + step, step)
                hw = cover(cand, lo[i], hi[i])
                cosc, sinc = phases(tau, cand)
                bound = up(up(mod_hi(*win.spectrum(0, cosc, sinc)) + errors(win, i, cand, hw)[0]) + up(win.lip[0] * hw))
                top = float(bound.max())
                if top < a_ub[i]:
                    a_ub[i] = top
        if np.max((hi - lo) / np.maximum(before[0], TINY)) > 0.98 and np.max(a_ub / before[1]) > 0.98:
            break
    if any(lo[m] <= lo[i] <= hi[m] for i in range(3) for m in range(3) if m != i):
        return out
    # Scan: a rotor speed W in window i must pass the two-moment test.
    for sweep in range(12):
        new_lo, new_hi = lo.copy(), hi.copy()
        for i in range(3):
            step = max((hi[i] - lo[i]) / 600, 2e-4)
            cand = np.arange(lo[i] - step / 2, hi[i] + step, step)
            hw = cover(cand, lo[i], hi[i])
            cosc, sinc = phases(tau, cand)
            drop = np.zeros(len(cand), bool)
            for win in wins:
                s0r, s0i = win.spectrum(0, cosc, sinc)
                s1r, s1i = win.spectrum(1, cosc, sinc)
                e0, e1 = errors(win, i, cand, hw)
                mu = float(win.mu1.mag())
                slack0 = float(up(win.lip[0] * hw))
                slack1 = float(up(up(win.lip[1] + up(mu * win.lip[0])) * hw))
                drop |= mod_hi(s0r, s0i) < down(down(con["A_lo"] - e0) - slack0)
                drop |= mod_lo(s0r, s0i) > up(up(a_ub[i] + e0) + slack0)
                drop |= mod_lo(s1r - win.mu1 * s0r, s1i - win.mu1 * s0i) > up(up(e1 + up(mu * e0)) + slack1)
            keep = ~drop
            if not keep.any():
                out.update(status="NO", reason="no admissible speed near peak %d" % i)
                return out
            new_lo[i] = max(lo[i], float(down(cand[keep].min() - hw)))
            new_hi[i] = min(hi[i], float(up(cand[keep].max() + hw)))
        shrink = np.max((new_hi - new_lo) / np.maximum(hi - lo, TINY))
        lo, hi = new_lo, new_hi
        if shrink > 0.97:
            break
    amp_c, amp_r = np.zeros(3, complex), np.full(3, np.inf)
    for i in range(3):
        mid = 0.5 * (lo[i] + hi[i])
        hw = float(up(max(float(up(hi[i] - mid)), float(up(mid - lo[i])), 0.0)))
        cosm, sinm = phases(tau, np.array([mid]))
        for win in wins:
            # S_0(mid) = alpha K_0(W - mid) + e, and |K_0(x) - 1| <= |mu1| |x| + m2 x^2 / 2
            e0 = float(errors(win, i, np.array([mid]), 0.0)[0][0])
            dev = float(up(up(float(win.mu1.mag()) * hw) + up(0.5 * up(win.m[2] * up(hw * hw)))))
            if not dev < 1:
                continue
            re, im = win.spectrum(0, cosm, sinm)
            (cr, rr), (ci, ri) = re.split(), im.split()
            rad = up(up(e0 + up(float(mod_hi(re, im)[0]) * dev)) / down(1 - dev))
            rad = float(up(rad + up(rr[0] + ri[0])))           # the centre below is the middle of the enclosure
            if rad < amp_r[i]:
                amp_c[i], amp_r[i] = complex(cr[0], ci[0]), rad
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(np.isfinite(amp_r)) and np.all(np.isfinite(a_ub))):
        return out
    out.update(status="OK", lo=lo, hi=hi, amp_c=amp_c, amp_r=amp_r, a_ub=a_ub, windows=wins, eta=eta, w_cap=w_cap)
    return out


def initial_regions(spec, cls):
    """One chart box per admissible assignment of the three tones to the three slots; together the
    boxes contain every class fit."""
    con = spec["constants"]
    win = spec["windows"][1]
    sizes = [_size(a.real, a.imag) for a in spec["amp_c"]]
    leak = 0.0
    for i in range(3):
        zero = max(float(spec["lo"][i]), float(-spec["hi"][i]), 0.0)
        leak = float(up(leak + up(float(up(sizes[i].hi + spec["amp_r"][i])) * float(win.sup(0, zero)))))
    rad_c = float(up(up(leak + spec["eta"]) + con["const"]))
    regions = []
    for perm in itertools.permutations(range(3)):
        lo, hi = np.zeros(15), np.zeros(15)
        feasible = True
        for i, slot in enumerate(perm):
            if up(sizes[i].hi + spec["amp_r"][i]) < con["a_lo"][slot] or down(sizes[i].lo - spec["amp_r"][i]) > con["a_hi"][slot]:
                feasible = False
            lo[slot], hi[slot] = spec["lo"][i], spec["hi"][i]            # already cut to the motor range
            rad = up(spec["amp_r"][i] + con["gamma"][slot])
            lo[3 + slot], hi[3 + slot] = down(spec["amp_c"][i].real - rad), up(spec["amp_c"][i].real + rad)
            lo[6 + slot], hi[6 + slot] = down(spec["amp_c"][i].imag - rad), up(spec["amp_c"][i].imag + rad)
        if not feasible:
            continue
        lo[9], hi[9] = down(win.mean[0].lo - rad_c), up(win.mean[0].hi + rad_c)
        lo[10], hi[10] = down(win.mean[1].lo - rad_c), up(win.mean[1].hi + rad_c)
        lo[11:13], hi[11:13] = -cls["t_max"], cls["t_max"]
        lo[13], hi[13], lo[14], hi[14] = cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"]
        regions.append(certified.Region(lo, hi))
    return regions


# ---------------------------------------------------------------------------------------------
def class_rows(region, xc, half, cls):
    """Rows (G, h) of doubles with  sum_k G_k x_k <= h  in exact arithmetic for every class setting
    x of the region. xc, half = rigor.box_of(region)."""
    rows, rhs = [], []
    r_hi, r_lo = _f(cls["r_hi"]), _f(cls["r_lo"])
    for s in range(3):
        ax, ay = float(xc[3 + s]), float(xc[6 + s])
        if ax == 0 and ay == 0:
            continue                                        # a flat element, or nothing to say
        size = _size(ax, ay)
        if not size.lo > 0:
            continue
        ux, uy = ax / float(size.hi) * (1 - 1e-12), ay / float(size.hi) * (1 - 1e-12)
        if not float((_f(ux).sq() + _f(uy).sq()).hi) <= 1.0:
            continue                                        # the direction must have length <= 1
        k = float(DOWN[s])
        lev_d, lev_g, lev_0 = KAPPA, KAPPA * k, KAPPA * k * 3.0 / INDEX        # ell_s = lev_d d + lev_g g + lev_0
        # u.a <= |a| = r ell_s <= r_hi ell_s   (g, d >= 0 in the class)
        row = np.zeros(15)
        row[3 + s], row[6 + s] = ux, uy
        row[14], row[13] = -float((r_hi * lev_d).hi), -float((r_hi * lev_g).hi) if k else 0.0
        rows.append(row)
        rhs.append(float((r_hi * lev_0).hi) if k else 0.0)
        # u.a >= kap |a| on the disk of radius ra around the centre, and |a| >= r_lo ell_s
        ra = rigor._norm(half[3 + s], half[6 + s])
        if not ra < float(size.lo):
            continue
        sin_psi = float((_f(ra) / float(size.lo)).hi)
        cos_psi = float((1.0 - _f(sin_psi) * sin_psi).sqrt().lo)
        dot = float((_f(ux) * ax + _f(uy) * ay).lo)
        cross = float((_f(ux) * ay - _f(uy) * ax).mag())
        num = float((_f(dot) * cos_psi - _f(cross) * sin_psi).lo)
        if not num > 0:
            continue
        bottom = r_lo * float((_f(num) / float(size.hi)).lo)
        row = np.zeros(15)
        row[3 + s], row[6 + s] = -ux, -uy
        row[14], row[13] = float((bottom * lev_d).lo), float((bottom * lev_g).lo) if k else 0.0
        rows.append(row)
        rhs.append(-float((bottom * lev_0).lo) if k else 0.0)
    # source offset b = c - q reach(q, g, d), |b_x|, |b_y| <= b_max
    q_top = [max(abs(float(region.lo[11 + axis])), abs(float(region.hi[11 + axis]))) for axis in (0, 1)]
    qq = Iv(np.float64(0.0), (_f(q_top[0]).sq() + _f(q_top[1]).sq()).hi)
    g_all, d_all = Iv(np.float64(region.lo[13]), np.float64(region.hi[13])), Iv(np.float64(region.lo[14]), np.float64(region.hi[14]))
    reach = (6.0 + g_all * 2.0 + d_all) / (1.0 - qq).sqrt() + 9.0 / (N2 - qq).sqrt()
    reach_lin = float(6 + 2 * xc[13] + xc[14] + 9 / chart.N)
    dev = float((reach - reach_lin).mag())
    for axis in (0, 1):
        row = np.zeros(15)
        row[9 + axis], row[11 + axis] = 1.0, -reach_lin
        bound = float(up(cls["b_max"] + up(q_top[axis] * dev)))
        rows += [row, -row]
        rhs += [bound, bound]
    return np.array(rows).reshape(-1, 15), np.array(rhs)


def propagate(region, cls):
    """Cut the (g, d) box using |a_s| = r_s ell_s(g, d) with r_s in the tolerance band.

    Returns the region (modified copy) or None if no class setting is left."""
    xc, half = rigor.box_of(region.lo, region.hi)
    r_hi, r_lo = _f(cls["r_hi"]), _f(cls["r_lo"])
    span = []
    for s in range(3):
        if xc[3 + s] == 0 and xc[6 + s] == 0 and half[3 + s] == 0 and half[6 + s] == 0:
            # A flat element: its tone is exactly zero in the box, and it says nothing about the
            # levers. (The enclosure of the size of a zero tone has a positive upper end; until
            # the night of November 30, 2026 that end was read as a tone, which emptied every
            # two-wedge box. Section 16 of PROOFS.md.)
            span.append(None)
            continue
        size = _size(xc[3 + s], xc[6 + s])
        rad = rigor._norm(half[3 + s], half[6 + s])
        small, large = max(float(down(size.lo - rad)), 0.0), float(up(size.hi + rad))
        span.append(((_f(small) / r_hi / KAPPA).lo, (_f(large) / r_lo / KAPPA).hi))      # bounds on d + DOWN_s (g + 3/n)
    new = region.copy()
    g_lo, g_hi, d_lo, d_hi = (float(v) for v in (new.lo[13], new.hi[13], new.lo[14], new.hi[14]))
    for _ in range(3):
        for s in range(3):
            if span[s] is None:
                continue
            k = float(DOWN[s])
            ell_lo, ell_hi = _f(span[s][0]), _f(span[s][1])
            d_lo = max(d_lo, float((ell_lo - (_f(g_hi) + 3.0 / INDEX) * k).lo))
            d_hi = min(d_hi, float((ell_hi - (_f(g_lo) + 3.0 / INDEX) * k).hi))
            if k > 0:
                g_lo = max(g_lo, float(((ell_lo - d_hi) / k - 3.0 / INDEX).lo))
                g_hi = min(g_hi, float(((ell_hi - d_lo) / k - 3.0 / INDEX).hi))
    if g_lo > g_hi or d_lo > d_hi:
        return None
    new.lo[13], new.hi[13], new.lo[14], new.hi[14] = g_lo, g_hi, d_lo, d_hi
    return new


def system(region, tau, data, cls):
    """The linear model of a box, as doubles.

    With t_k = (x_k - xc_k) / scale_k in [-1, 1] for the coordinates of positive width, every
    class setting x of the region with all coordinate errors <= e satisfies, in exact arithmetic,

        | (M t)_r - R_r | <= e + s   for every row r,        G t <= h.

    s contains the linearization error of Lemma 7 and the widths of every enclosure used."""
    xc, half = rigor.box_of(region.lo, region.hi)
    rem = rigor.remainder(certified.expansion(cls), xc, half)
    f, jac = rigor.enclose(xc, tau)
    fm, fr = f.split()
    jm, jr = jac.split()
    free = np.flatnonzero(half > 0)
    scale = half[free]
    fm, fr = fm.ravel(), fr.ravel()
    jm, jr = jm.reshape(-1, 15)[:, free], jr.reshape(-1, 15)[:, free]
    M = jm * scale
    R = np.asarray(data, dtype=float).ravel() - fm
    extra = (Iv(jr) * Iv(scale)[None] + Iv(abs(M)) * (2 * U)).sum(axis=1) + Iv(fr) + Iv(abs(R)) * (2 * U)
    s = float(up(up(rem + float(extra.hi.max())) + TINY))
    g, h = class_rows(region, xc, half, cls)
    G = g[:, free] * scale
    h = up(up((Iv(h) - (Iv(g) * Iv(xc)[None]).sum(axis=1) + (Iv(abs(G)) * (2 * U)).sum(axis=1)).hi) + TINY)
    if not (np.isfinite(s) and np.all(np.isfinite(M)) and np.all(np.isfinite(R)) and np.all(np.isfinite(G)) and np.all(np.isfinite(h))):
        raise ArithmeticError("linear model not finite")
    return SimpleNamespace(xc=xc, free=free, scale=scale, M=M, R=R, G=G, h=h, s=s)


def dot_enclose(a, lam):
    """(mid, rad) with |a^T lam - mid| <= rad in exact arithmetic, for arrays of doubles (Lemma R)."""
    mid = a.T @ lam
    n = a.shape[0] + 1
    g = n * U / (1 - n * U) * (1 + 8 * n * U)
    return mid, up(g * up(abs(a).T @ abs(lam))) + TINY


def dual_lower(cost, a, b, lower, upper, lam):
    """A lower bound of  min cost.z  over  {a z <= b, lower <= z <= upper},  for ANY lam >= 0."""
    mid, rad = dot_enclose(a, lam)
    d = Iv(cost) + Iv(down(mid - rad), up(mid + rad))
    bm, br = dot_enclose(b[:, None], lam)
    return float(down(down(-float(up(bm[0] + br[0]))) + float((d * Iv(lower, upper)).sum().lo)))


def dual_upper(cost, a, b, lower, upper, lam):
    """An upper bound of  max cost.z  over  {a z <= b, lower <= z <= upper},  for ANY lam >= 0."""
    mid, rad = dot_enclose(a, lam)
    d = Iv(cost) - Iv(down(mid - rad), up(mid + rad))
    bm, br = dot_enclose(b[:, None], lam)
    return float(up(float(up(bm[0] + br[0])) + float((d * Iv(lower, upper)).sum().hi)))


def lower_bound(sysm):
    """(bound, candidate chart point or None): every class setting of the box has its largest
    coordinate error >= bound."""
    M, R, G, h = sysm.M, sysm.R, sysm.G, sysm.h
    n = M.shape[1]
    ones = np.ones((len(M), 1))
    relax = certified.CLASS_RELAX
    a = np.vstack([np.hstack([M, -ones]), np.hstack([-M, -ones]), np.hstack([G, -relax * np.ones((len(G), 1))])])
    b = np.r_[R, -R, h]
    slack_needed = float(np.max(np.maximum(-h, 0.0) + np.sum(abs(G), axis=1), initial=0.0))
    vmax = float(np.max(abs(R)) + np.sum(abs(M), axis=1).max()) + 1.0 + slack_needed / relax
    lower, upper = np.r_[-np.ones(n), 0.0], np.r_[np.ones(n), vmax]
    cost = np.r_[np.zeros(n), 1.0]
    res = certified._solve(cost, a, b, lower, upper)
    if res is None:
        return -np.inf, None
    value = dual_lower(cost, a, b, lower, upper, np.maximum(-res.ineqlin.marginals, 0.0))
    cand = sysm.xc.copy()
    cand[sysm.free] = sysm.xc[sysm.free] + np.clip(res.x[:n], -1, 1) * sysm.scale
    if not np.isfinite(value):
        return -np.inf, cand
    return float(down(min(value, vmax) - sysm.s)), cand


def tighten(region, tau, data, eps, cls):
    """One round of bound tightening. Returns (new region or None if proven empty, s)."""
    region = propagate(region, cls)
    if region is None:
        return None, np.inf
    sysm = system(region, tau, data, cls)
    low, _ = lower_bound(sysm)
    if low > eps:
        return None, sysm.s
    room = float(up(eps + sysm.s))
    a = np.vstack([sysm.M, -sysm.M, sysm.G])
    b = np.r_[up(sysm.R + room), up(-sysm.R + room), sysm.h]
    n = len(sysm.free)
    lower, upper = -np.ones(n), np.ones(n)
    new = region.copy()
    for pos, k in enumerate(sysm.free):
        for sign in (+1, -1):
            cost = np.zeros(n)
            cost[pos] = sign
            res = certified._solve(-cost, a, b, lower, upper)
            if res is None:
                continue
            top = dual_upper(cost, a, b, lower, upper, np.maximum(-res.ineqlin.marginals, 0.0))
            if not np.isfinite(top):
                continue
            top = min(top, 1.0)
            if sign > 0:
                new.hi[k] = min(new.hi[k], float((_f(sysm.xc[k]) + _f(sysm.scale[pos]) * top).hi))
            else:
                new.lo[k] = max(new.lo[k], float((_f(sysm.xc[k]) - _f(sysm.scale[pos]) * top).lo))
        if new.lo[k] > new.hi[k]:
            return None, sysm.s
    return new, sysm.s


def enclosed_error(x, tau, data):
    """Upper bound of the largest coordinate error of the chart point x (doubles) on the data."""
    f, _ = rigor.enclose(x, tau)
    return float((f - np.asarray(data, dtype=float)).mag().max())


APERTURE = 251 / 25                       # mm: the clear radius used by the stock verifier of November 18


def member(x, cls, clock):
    """True only if the chart point x (doubles, read as exact numbers) is a setting of the class
    in exact arithmetic: speeds within the motor range, the right number of wedges, wedge slopes
    in the tolerance band, launch slopes, source offset, gap and distance within their ranges."""
    x = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(x)):
        return False
    w_cap = float((PI * 2.0 * float(cls["f_cap"]) * float(clock.half)).lo)
    if np.any(abs(x[0:3]) > w_cap):
        return False
    flat = (x[3:6] == 0) & (x[6:9] == 0)
    if cls.get("wedges", 3) == 2:
        if flat.sum() != 1 or x[0:3][flat][0] != 0:
            return False
    elif flat.any():
        return False
    g, d = float(x[13]), float(x[14])
    if not (cls["g_lo"] <= g <= cls["g_hi"] and cls["d_lo"] <= d <= cls["d_hi"]):
        return False
    for s in range(3):
        if flat[s]:
            continue
        size = _size(x[3 + s], x[6 + s])
        ell = KAPPA * (_f(d) + (_f(g) + 3.0 / INDEX) * float(DOWN[s]))
        if not (float(size.lo) >= float((ell * float(cls["r_lo"])).hi) and float(size.hi) <= float((ell * float(cls["r_hi"])).lo)):
            return False
    qx, qy = _f(x[11]), _f(x[12])
    qq = qx.sq() + qy.sq()
    if not float(qq.hi) < 0.5:
        return False
    zeta0, h0 = (1.0 - qq).sqrt(), (N2 - qq).sqrt()
    if float((qx / zeta0).mag()) > cls["t_max"] or float((qy / zeta0).mag()) > cls["t_max"]:
        return False
    reach = (6.0 + _f(g) * 2.0 + d) / zeta0 + 9.0 / h0
    bx, by = _f(x[9]) - qx * reach, _f(x[10]) - qy * reach
    return bool(float(bx.mag()) <= cls["b_max"] and float(by.mag()) <= cls["b_max"])


def interior(x, cls, clock, margin=1e-9):
    """A chart point next to x that lies a relative margin inside every range of the class.

    Linear programs return points on the edge of the class (a wedge slope exactly at the end of
    its band, a launch slope exactly at its limit). In exact arithmetic such a point can be
    outside by one rounding. This moves it inside. It is a proposal like any other: member and
    replay decide."""
    th = chart.to_native(np.asarray(x, dtype=float), clock.half, clock.tc)
    wedge = th[6:9] != 0
    th[0:3] = np.clip(th[0:3], -cls["f_cap"] * (1 - margin), cls["f_cap"] * (1 - margin))
    th[6:9] = np.where(wedge, np.clip(th[6:9], cls["r_lo"] * (1 + margin), cls["r_hi"] * (1 - margin)), 0.0)
    th[9:11] = np.clip(th[9:11], -cls["t_max"] * (1 - margin), cls["t_max"] * (1 - margin))
    th[11:13] = np.clip(th[11:13], -cls["b_max"] * (1 - margin), cls["b_max"] * (1 - margin))
    span_g, span_d = cls["g_hi"] - cls["g_lo"], cls["d_hi"] - cls["d_lo"]
    th[13] = np.clip(th[13], cls["g_lo"] + margin * span_g, cls["g_hi"] - margin * span_g)
    th[14] = np.clip(th[14], cls["d_lo"] + margin * span_d, cls["d_hi"] - margin * span_d)
    out = chart.from_native(th, clock.half)
    out[0:3] = np.where(wedge, out[0:3], 0.0)
    out[3:6], out[6:9] = np.where(wedge, out[3:6], 0.0), np.where(wedge, out[6:9], 0.0)
    return out


def replay(times, data, eps, x, cls):
    """Check of a proposed fit in interval arithmetic (PROOFS.md, section 15).

    ok is True only if, for the doubles in times, data and x read as exact numbers: the setting x
    is in the class, every ray passes the three elements forward inside the clear aperture, and
    every coordinate of every spot is within eps of the data. error_upper is an upper bound of
    the largest coordinate error."""
    clock = certified.Clock(times)
    data = np.asarray(data, dtype=float)
    tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
    out = dict(ok=False, member=member(x, cls, clock), error_upper=None, positive=None, aperture=None)
    try:
        f, positive, aperture = rigor.replay(x, tau)
    except ArithmeticError:
        return out
    out.update(positive=float(positive), aperture=float(np.sqrt(aperture)) if np.isfinite(aperture) else None)
    if f is None:
        return out
    err = float((f - data).mag().max())
    out["error_upper"] = err
    out["ok"] = bool(out["member"] and positive > 0 and aperture <= float(down(APERTURE * APERTURE)) and err <= eps)
    return out


def box_stage(regions, clock, tau, data, eps, cls, report, max_cells=200, rounds=12, pad=0.0):
    """Second stage: given boxes that together contain every class fit, decide. The steps are
    those of certified.box_stage; every bound comes from the functions above.

    Exclusions are proved for the tolerance eps + pad; a fit is accepted at eps."""
    ftau = clock.tau
    fit_eps, eps = eps, float(up(eps + pad))
    report["assignments"] = len(regions)
    survivors, history, unbounded = [], [], 0
    for region in regions:
        for rnd in range(rounds):
            before = region.half.copy()
            try:
                region, s = tighten(region, tau, data, eps, cls)
            except ArithmeticError:
                # nothing can be claimed about this box, so the final answer cannot be NO
                unbounded += 1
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
    report["history"] = history
    report["unbounded_assignments"] = unbounded
    if not survivors:
        if unbounded:
            report["status"] = "OUT"
            report["reason"] = "a box left the domain of the model bounds; nothing is claimed"
        else:
            report["status"] = "NO"
            report["reason"] = "every assignment of tones to slots is excluded by the linear programs"
        return report
    report["regions"] = [r.copy() for r in survivors]
    ex = certified.expansion(cls)

    def size(r):                                           # heuristic order and split choice only
        try:
            return ex.bounds(r.box())["remainder"]
        except ArithmeticError:
            return np.inf
    cells = sorted(survivors, key=lambda r: -size(r))
    best_point, best_err = None, np.inf
    lower_all = np.inf
    open_leaves = []
    low = s = None
    while cells and report["cells"] < max_cells:
        cell = cells.pop()
        report["cells"] += 1
        report["lps"] += 1
        try:
            sysm = system(cell, tau, data, cls)
        except ArithmeticError:
            unbounded += 1
            continue
        low, cand = lower_bound(sysm)
        s = sysm.s
        if low > eps:
            lower_all = min(lower_all, low)
            continue
        if cand is not None:
            cand, err = certified.polish(cand, cell, ftau, data, fit_eps, cls, clock)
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
        open_leaves.append((low, s))                        # the cell that produced the fit
    for cell in cells:
        try:
            sysm = system(cell, tau, data, cls)
            open_leaves.append((lower_bound(sysm)[0], sysm.s))
        except ArithmeticError:
            unbounded += 1
    report["unbounded_assignments"] = unbounded
    if open_leaves:
        lower_all = min(lower_all, min(l for l, _ in open_leaves))
    report["error_lower"] = float(lower_all) if np.isfinite(lower_all) else None
    report["error_upper"] = float(best_err) if best_point is not None else None
    if solved:
        report["status"] = "YES"
        report["chart"] = best_point
        report["native"] = chart.to_native(best_point, clock.half, clock.tc)
        report["tc"] = clock.tc
        report["error_upper_enclosed"] = enclosed_error(best_point, tau, data)
    elif unbounded:
        report["status"] = "OUT"
        report["reason"] = "a box left the domain of the model bounds; nothing is claimed"
    elif not open_leaves:
        report["status"] = "NO"
        report["reason"] = "all cells excluded"
    else:
        report["status"] = "UNDECIDED"
    return report


def decide(times, data, eps, cls=certified.BENCH, max_cells=200, rounds=12, pad=1e-12):
    """Certified decision in airtight mode. data has shape (N, 2). Same report as certified.decide.

    A NO means: no setting of the class reproduces the doubles in data within eps + pad per
    coordinate at the doubles in times. The pad (1e-12 mm by default) makes the NO hold as well for
    the decimal numbers the positions were read from (each differs from its double by less than
    1e-12 mm for positions below 4.5 m) and for the decimal tolerance (0.01 is not a double)."""
    clock = certified.Clock(times)
    data = np.asarray(data, dtype=float)
    eps = float(eps)
    no_eps = float(up(eps + pad))
    tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
    if not float(tau.mag().max()) <= 1 + 1e-12:
        raise ArithmeticError("sample positions leave [-1, 1]")
    z = data[:, 0] + 1j * data[:, 1]
    spec = spectral_stage(clock, tau, z, no_eps, cls)
    report = dict(status=spec["status"], separation_turns=spec["separation_turns"], lps=0, cells=0, airtight=True,
                  reference_first_stage=spec["reference"])
    if spec["status"] != "OK":
        report["reason"] = spec.get("reason", "spectrum does not show three separated strong tones")
        return report
    report["spectral_half_widths"] = 0.5 * (spec["hi"] - spec["lo"])
    regions = initial_regions(spec, cls)
    return box_stage(regions, clock, tau, data, eps, cls, report, max_cells, rounds, pad)
