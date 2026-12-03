"""A promise worked out for given exposure times: first attempt, November 30, 2026.

STATUS: the calculation below does not yet give a usable promise. With every step taken at its
proved worst case, the guaranteed result of the first steps is far wider than what the last step
needs (see PROOFS.md, section 13, and the diary). The code is kept because the calculator is
correct as far as it goes and shows where the worst case is lost.

Two things live here and they mirror each other step by step.

decide(times, data, eps)
    A plain path through the problem with fixed numbers of rounds: three peaks, one rotor per
    peak (Lemma 4), shrinking (Lemma 5), the two-moment scan (Lemma 6), tone disks, then the same
    scan again on the data minus the higher-order part of the model at the box centre
    (Lemma 21), first with the whole launch square and then cell by cell, and one linear
    program per cell. It returns a YES (to be replayed exactly like every YES) or None.
    Every step keeps all fits, by lemmas that are already proved.

Promise(times, eps).chain(gap, cells)
    The worst case of every one of those steps, for every workpiece on these exposure times that
    has a fit whose three speeds and zero are at least `gap` apart. If the chain closes it returns
    a margin m: such a fit with every error at most eps - m makes decide() answer YES.

Nothing here can cause a wrong answer: decide() only proposes fits.
"""
import itertools

import numpy as np

import bounds
import certified
import chart
from certified import Clock, Region, Window, _gap, class_constants, expansion
from chart import DOWN, KAPPA0, N

SHRINKS = 8          # rounds of the first shrinking of the windows
SCANS = 3            # scan passes on the raw data
FULL = 2             # passes on the reduced data with the whole launch square
CELL = 2             # passes on the reduced data per launch cell
GRID = 240           # candidate speeds per window and scan
SQRT2 = float(np.sqrt(2.0))


# ---------------------------------------------------------------------------------------------
# The path
def _errors(win, i, cand, pad, lo, hi, a_ub, eta):
    """E_0 and E_1 of PROOFS.md section 4 for candidates of rotor i (cells of half width pad)."""
    zero = min(float(_gap(0.0, lo[m], hi[m])) for m in range(3))
    out = []
    for p in (0, 1):
        leak = sum(a_ub[m] * win.sup(p, _gap(cand, lo[m], hi[m]) - pad) for m in range(3) if m != i)
        dc = win.sup(p, abs(cand) - pad)
        out.append(leak + a_ub.sum() * win.sup(0, zero) * dc + (win.m[p] + dc) * eta)
    return out


def _scan(wins, z, lo, hi, a_lo, a_ub, eta):
    """One pass of the two-moment test in each window. New (lo, hi), or None if a window empties."""
    new_lo, new_hi = lo.copy(), hi.copy()
    for i in range(3):
        step = max((hi[i] - lo[i]) / GRID, 2e-4)
        cand = np.arange(lo[i] - step / 2, hi[i] + step, step)
        keep = np.ones(len(cand), dtype=bool)
        for win in wins:
            s0, s1 = win.spectrum(z, cand, 0), win.spectrum(z, cand, 1)
            e0, e1 = _errors(win, i, cand, step / 2, lo, hi, a_ub, eta)
            slack0 = win.lipschitz(z, 0) * step / 2
            slack1 = (win.lipschitz(z, 1) + abs(win.mu1) * win.lipschitz(z, 0)) * step / 2
            keep &= abs(s0) >= a_lo[i] - e0 - slack0
            keep &= abs(s0) <= a_ub[i] + e0 + slack0
            keep &= abs(s1 - win.mu1 * s0) <= e1 + abs(win.mu1) * e0 + slack1
        if not keep.any():
            return None
        new_lo[i] = max(lo[i], cand[keep].min() - step / 2)
        new_hi[i] = min(hi[i], cand[keep].max() + step / 2)
    return new_lo, new_hi


def _disks(wins, z, lo, hi, a_ub, eta):
    """Tone disks and the disk of the constant."""
    cen, rad = np.zeros(3, dtype=complex), np.full(3, np.inf)
    for i in range(3):
        mid, hw = 0.5 * (lo[i] + hi[i]), 0.5 * (hi[i] - lo[i])
        for win in wins:
            e0 = float(_errors(win, i, np.array([mid]), 0.0, lo, hi, a_ub, eta)[0][0])
            dev = abs(win.mu1) * hw + win.m[2] * hw * hw / 2
            centre = complex(win.spectrum(z, mid, 0)[0])
            r = (e0 + abs(centre) * dev) / (1 - dev) if dev < 1 else np.inf
            if r < rad[i]:
                cen[i], rad[i] = centre, r
    hann = wins[1]
    mean = complex(np.sum(hann.w * z))
    leak = sum((abs(cen[i]) + rad[i]) * float(hann.sup(0, _gap(0.0, lo[i], hi[i]))) for i in range(3))
    return cen, rad, mean, float(leak + eta)


def first_stage(clock, z, eps, cls, wins, con):
    """Windows and disks from the raw data. Returns a dict, or None if a test fails."""
    eta = con["rho"] + SQRT2 * eps
    w_cap = 2 * np.pi * cls["f_cap"] * clock.half
    hann = wins[1]
    grid = np.arange(-w_cap - 2, w_cap + 2, 0.05)
    work = abs(hann.spectrum(z, grid, 0))
    peaks = []
    for _ in range(3):
        k = int(np.argmax(work))
        fine = grid[k] + np.arange(-0.05, 0.0501, 0.001)
        nu = float(fine[np.argmax(abs(hann.spectrum(z, fine, 0)))])
        peaks.append(nu)
        work[abs(grid - nu) < 2 * np.pi] = 0
    peaks = np.array(peaks)
    lines = np.r_[0.0, peaks]
    sep = float(min(abs(lines[i] - lines[k]) for i in range(4) for k in range(i)))
    theta = [abs(win.spectrum(z, peaks, 0)) for win in wins]
    kap0 = [abs(win.kernel(0, peaks)) for win in wins]
    if not any(np.all(3 * con["A_hi"] * (win.sup(0, sep / 2) + k0) + (1 + k0) * eta < th)
               for win, th, k0 in zip(wins, theta, kap0)):
        return None
    lo, hi = peaks - sep / 2, peaks + sep / 2
    a_ub = np.full(3, con["A_hi"])
    for _ in range(SHRINKS):
        for i in range(3):
            for win, th in zip(wins, theta):
                e0 = float(_errors(win, i, peaks[i:i + 1], 0.0, lo, hi, a_ub, eta)[0][0])
                level = (th[i] - e0) / a_ub[i]
                if level > 0:
                    reach = win.extent(level, max(hi[i] - peaks[i], peaks[i] - lo[i]))
                    lo[i], hi[i] = max(lo[i], peaks[i] - reach), min(hi[i], peaks[i] + reach)
                step = max((hi[i] - lo[i]) / 200, 1e-3)
                cand = np.arange(lo[i], hi[i] + step, step)
                top = abs(win.spectrum(z, cand, 0)) + _errors(win, i, cand, step / 2, lo, hi, a_ub, eta)[0] \
                    + win.lipschitz(z, 0) * step / 2
                a_ub[i] = min(a_ub[i], float(top.max()))
    if min(float(_gap(lo[i], lo[m], hi[m])) for i in range(3) for m in range(3) if m != i) <= 0:
        return None
    a_lo = np.full(3, con["A_lo"])
    for _ in range(SCANS):
        got = _scan(wins, z, lo, hi, a_lo, a_ub, eta)
        if got is None:
            return None
        lo, hi = got
    cen, rad, mean, rad_c = _disks(wins, z, lo, hi, a_ub, eta)
    return dict(peaks=peaks, sep=sep, lo=lo, hi=hi, a_ub=a_ub, cen=cen, rad=rad, mean=mean, rad_c=rad_c, eta=eta)


def first_region(st, perm, cls, con, q_in, w_cap):
    """Chart box for one assignment (tone i goes to rotor slot perm[i]), or None."""
    lo, hi = np.zeros(15), np.zeros(15)
    for i, slot in enumerate(perm):
        size = abs(st["cen"][i])
        if size + st["rad"][i] < con["a_lo"][slot] or size - st["rad"][i] > con["a_hi"][slot]:
            return None
        lo[slot], hi[slot] = max(st["lo"][i], -w_cap), min(st["hi"][i], w_cap)
        pad = st["rad"][i] + con["gamma"][slot]
        lo[3 + slot], hi[3 + slot] = st["cen"][i].real - pad, st["cen"][i].real + pad
        lo[6 + slot], hi[6 + slot] = st["cen"][i].imag - pad, st["cen"][i].imag + pad
    pad = st["rad_c"] + con["const"]
    lo[9], hi[9], lo[10], hi[10] = st["mean"].real - pad, st["mean"].real + pad, st["mean"].imag - pad, st["mean"].imag + pad
    lo[11:13], hi[11:13] = -q_in, q_in
    lo[13], hi[13], lo[14], hi[14] = cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"]
    if np.any(lo > hi):
        return None
    return certified.propagate(Region(lo, hi), cls)


def reduced(region, tau, z):
    """The data minus the higher-order part of the model at the box centre (Lemma 21)."""
    xc = region.centre
    f = chart.trace(xc, tau)
    a = xc[3:6] + 1j * xc[6:9]
    lead = (xc[9] + 1j * xc[10]) + (a[None, :] * np.exp(1j * tau[:, None] * xc[0:3][None, :])).sum(axis=1)
    return z - ((f[:, 0] + 1j * f[:, 1]) - lead)


def refine(region, clock, z, eps, cls, wins, trail=None):
    """One scan pass on the reduced data. Returns the smaller box, or None if it holds no fit."""
    try:
        info = expansion().bounds(region.box())
    except ArithmeticError:
        return None
    vary = info["tone_variation"] + info["const_variation"] + sum(info["line_variation"])
    eta = SQRT2 * eps + vary + certified.S_NUM
    y = reduced(region, clock.tau, z)
    c, h = region.centre, region.half
    size, spread = np.hypot(c[3:6], c[6:9]), np.hypot(h[3:6], h[6:9])
    a_ub, a_lo = size + spread, np.maximum(size - spread, 0.0)
    got = _scan(wins, y, region.lo[0:3].copy(), region.hi[0:3].copy(), a_lo, a_ub, eta)
    if got is None:
        return None
    lo, hi = got
    cen, rad, mean, rad_c = _disks(wins, y, lo, hi, a_ub, eta)
    new = region.copy()
    new.lo[0:3], new.hi[0:3] = lo, hi
    new.lo[3:6], new.hi[3:6] = np.maximum(new.lo[3:6], cen.real - rad), np.minimum(new.hi[3:6], cen.real + rad)
    new.lo[6:9], new.hi[6:9] = np.maximum(new.lo[6:9], cen.imag - rad), np.minimum(new.hi[6:9], cen.imag + rad)
    new.lo[9], new.hi[9] = max(new.lo[9], mean.real - rad_c), min(new.hi[9], mean.real + rad_c)
    new.lo[10], new.hi[10] = max(new.lo[10], mean.imag - rad_c), min(new.hi[10], mean.imag + rad_c)
    if np.any(new.lo > new.hi):
        return None
    if trail is not None:
        trail.append(dict(vary=float(vary), eta=float(eta), width=(hi - lo).copy(), rad=rad.copy(), rad_c=rad_c))
    return certified.propagate(new, cls)


def decide(times, data, eps, cls=certified.BENCH, cells=4, trail=None):
    """The plain path. Returns a report with status YES, or None (no claim either way)."""
    clock = Clock(times)
    tau = clock.tau
    z = data[:, 0] + 1j * data[:, 1]
    con = class_constants(cls)
    w_cap = 2 * np.pi * cls["f_cap"] * clock.half
    wins = [Window(clock, power, 2 * w_cap + 30) for power in (1, 2)]
    st = first_stage(clock, z, eps, cls, wins, con)
    if st is None:
        return None
    if trail is not None:
        trail.append(dict(first=st))
    q_in = cls["t_max"] / np.sqrt(1 + 2 * cls["t_max"] ** 2)
    edges = np.linspace(-q_in, q_in, cells + 1)
    order = sorted(itertools.product(range(cells), repeat=2),
                   key=lambda ij: abs(ij[0] - (cells - 1) / 2) + abs(ij[1] - (cells - 1) / 2))
    lps = 0
    for perm in itertools.permutations(range(3)):
        region = first_region(st, perm, cls, con, q_in, w_cap * (1 - 1e-12))
        steps = [] if trail is not None else None
        for _ in range(FULL):
            if region is None:
                break
            region = refine(region, clock, z, eps, cls, wins, steps)
        if region is None:
            continue
        for ix, iy in order:
            cell = region.copy()
            cell.lo[11], cell.hi[11], cell.lo[12], cell.hi[12] = edges[ix], edges[ix + 1], edges[iy], edges[iy + 1]
            inner = [] if trail is not None else None
            for _ in range(CELL):
                if cell is None:
                    break
                cell = refine(cell, clock, z, eps, cls, wins, inner)
            if cell is None:
                continue
            try:
                _, cand, s = certified.lower_bound(cell, tau, data, cls, inner=True)
            except ArithmeticError:
                continue
            lps += 1
            if trail is not None:
                trail.append(dict(perm=perm, cell=(ix, iy), full=steps, inner=inner, s=float(s), box=cell.copy()))
            if cand is None:
                continue
            err = certified.worst(cand, tau, data)
            if err <= eps * (1 - 1e-7) and certified.in_class(cand, cls, clock.half, clock.tc):
                return dict(status="YES", stage="promise", chart=cand, native=chart.to_native(cand, clock.half, clock.tc),
                            tc=clock.tc, error_upper=float(err), lps=lps, cells=cells)
    return None


# ---------------------------------------------------------------------------------------------
# The worst case of every step
class Kern:
    """Lower bounds for one window on one clock (the upper bounds are the tables of Window)."""

    def __init__(self, win, reach=14.0, step=0.004):
        self.win, self.step = win, step
        grid = np.arange(0.0, reach + step, step)
        k0, k1 = win.kernel(0, grid), win.kernel(1, grid)
        mu = abs(win.mu1)
        self.var = win.m[2] - mu * mu
        top = grid + step
        self.low0 = np.minimum.accumulate(abs(k0) - win.m[1] * step)                 # |K_0| on [0, x]
        from_grid = (abs(k1 - win.mu1 * k0) - (win.m[2] + mu * win.m[1]) * step) / top
        from_taylor = self.var - (win.m[3] + mu * win.m[2]) * top / 2
        self.slope = np.minimum.accumulate(np.maximum(from_grid, from_taylor))        # |K_1 - mu_1 K_0| / |x| on (0, x]
        self.reach = grid[-1]

    def _at(self, table, x):
        return float(table[min(int(np.floor(max(x, 0.0) / self.step)) + 1, len(table) - 1)])

    def low(self, x):
        """A lower bound of |K_0(y)| for all |y| <= x."""
        return self._at(self.low0, x)

    def slope_min(self, x):
        """A lower bound of |K_1(y) - mu_1 K_0(y)| / |y| for all 0 < |y| <= x."""
        return self._at(self.slope, x)


class Promise:
    def __init__(self, times, eps, cls=certified.BENCH):
        self.clock, self.eps, self.cls = Clock(times), eps, cls
        self.con = class_constants(cls)
        self.ex = expansion()
        self.w_cap = 2 * np.pi * cls["f_cap"] * self.clock.half
        self.wins = [Window(self.clock, power, 2 * self.w_cap + 30) for power in (1, 2)]
        self.kern = [Kern(win) for win in self.wins]
        self.q_in = cls["t_max"] / np.sqrt(1 + 2 * cls["t_max"] ** 2)
        lever_hi = KAPPA0 * (cls["d_hi"] + DOWN * (cls["g_hi"] + 3 / N))
        lever_lo = KAPPA0 * (cls["d_lo"] + DOWN * (cls["g_lo"] + 3 / N))
        self.ap_hi = cls["r_hi"] * lever_hi                      # paraxial tone, per slot
        self.ap_lo = float((cls["r_lo"] * lever_lo).min())
        self.lever_lo = lever_lo

    @staticmethod
    def sup(win, p, x):
        return float(win.sup(p, max(x, 0.0)))

    def extent(self, win, level):
        """|K_0(x)| < level for all larger |x| in the table."""
        if level <= 0:
            return np.inf
        return float(win.extent(level, win.x_max))

    def corner(self, ra, rw, rq, rc, rg, rd):
        """(remainder, variation) that bound those of every box with these radii around a class setting."""
        ex, cls, con = self.ex, self.cls, self.con
        ra, rw = np.asarray(ra, dtype=float), np.asarray(rw, dtype=float)
        rell = KAPPA0 * (rd + DOWN * rg)
        a0 = cls["r_hi"] * self.lever_lo + ra
        ell0 = self.lever_lo - rell
        qc, cc = max(con["qmax"] - rq, 0.0), con["cmax"] + rc
        tr = bounds.TAIL_RADII
        if (np.any(ell0 <= rell) or np.any(a0 + ra > float(tr["ru"]) * (ell0 - rell)) or qc + rq > float(tr["rq"])
                or cc + rc > float(tr["cmax"])):
            return np.inf, np.inf
        factors = []
        for j in range(3):
            factors.append(bounds._power(a0[j], ra[j], ex.m[:, j]))
            factors.append(bounds._inverse_power(ell0[j], rell[j], ex.m[:, j]))
        theta = abs(ex.k) @ rw
        factors.append((np.ones(len(theta)), theta, np.exp(theta)))
        factors.append(bounds._power(qc, rq, ex.pq))
        factors.append(bounds._power(cc, rc, ex.pc))
        factors.append(bounds._power(cls["g_hi"] - rg, rg, ex.pg))        # a box inside the class range
        factors.append(bounds._power(cls["d_hi"] - rd, rd, ex.pd))
        v0 = np.array([f[0] for f in factors])
        d0 = np.array([f[1] for f in factors])
        v1 = np.array([f[2] for f in factors])
        g0, g1 = v0.prod(axis=0), v1.prod(axis=0)
        gp = np.zeros_like(g0)
        for f in range(len(factors)):
            gp += d0[f] * np.delete(v0, f, axis=0).prod(axis=0)
        rem = float(np.maximum(ex.coef * (g1 - g0 - gp), 0.0).sum())
        var = float(np.maximum(ex.coef * (g1 - g0), 0.0).sum())
        a_top = self.ap_hi + ra
        lead = float(np.sum(a_top * (np.expm1(rw) - rw) + ra * np.expm1(rw)))
        return lead + rem + 2 * ex.tail + 1e-12, var + 10 * ex.tail + 5e-12

    def gd_radii(self, ra):
        """Half widths of gap and distance after certified.propagate, for tone boxes of radius ra."""
        cls = self.cls
        width = ((self.ap_hi + ra) * (1 / cls["r_lo"] - 1 / cls["r_hi"]) + ra * (1 / cls["r_lo"] + 1 / cls["r_hi"])) / KAPPA0
        rd = min(width[2] / 2, (cls["d_hi"] - cls["d_lo"]) / 2)
        rg = min((width[0] + width[2]) / 4, (cls["g_hi"] - cls["g_lo"]) / 2)
        return float(rg), float(rd)

    def _pass(self, gap, omega, a_low_term, a_top, a_bottom, a_ub, eta):
        """Worst case of one scan pass.

        omega: every point of a window is within omega of its rotor speed. A candidate that passes
        lies within x of the speed, where |K_0(x)| >= 1 - a_low_term ... (amplitude test) and
        |K_1(x) - mu_1 K_0(x)| is bounded by twice the errors (two-moment test). Returns the new
        omega and, per window, the errors used."""
        sup = self.sup
        step = max(2 * omega / GRID, 2e-4)
        best = omega
        for win, kern in zip(self.wins, self.kern):
            far = gap - omega - step / 2
            e = [2 * a_ub * sup(win, p, gap - 2 * omega - step / 2) + 3 * a_ub * sup(win, 0, gap - omega) * sup(win, p, far)
                 + (win.m[p] + sup(win, p, far)) * eta for p in (0, 1)]
            size = 2 * (3 * a_top + eta)                                    # |y_j - mean| at most this
            slack0 = win.m[1] * size * step / 2
            slack1 = (win.m[2] + abs(win.mu1) * win.m[1]) * size * step / 2
            level = a_low_term(e[0], slack0)
            x_amp = min(self.extent(win, level), omega)
            if x_amp > kern.reach:
                continue
            slope = kern.slope_min(x_amp)
            if slope <= 0:
                continue
            x_tm = (2 * (e[1] + abs(win.mu1) * e[0]) + slack1) / (a_bottom * slope)
            best = min(best, x_amp, x_tm)
        return min(omega, best + step / 2)

    def _disk(self, gap, omega, a_ub, eta):
        """Worst case of the tone disk radius and of the radius for the constant."""
        sup = self.sup
        rad = np.inf
        for win in self.wins:
            e0 = 2 * a_ub * sup(win, 0, gap - 2 * omega) + 3 * a_ub * sup(win, 0, gap - omega) ** 2 + (1 + sup(win, 0, gap - omega)) * eta
            dev = abs(win.mu1) * omega + win.m[2] * omega * omega / 2
            if dev < 1:
                rad = min(rad, (e0 + (a_ub + e0) * dev) / (1 - dev))
        return float(rad)

    def chain(self, gap, cells=4, detail=False):
        """Worst case of decide() for fits whose speeds and zero are at least gap apart.

        Returns dict(ok, margin, ...). ok False: some step cannot be guaranteed at this gap."""
        con, cls, eps, sup = self.con, self.cls, self.eps, self.sup
        cosw, hann = self.wins
        a_hi, a_lo = float(con["A_hi"]), float(con["A_lo"])
        eta1 = con["rho"] + SQRT2 * eps
        out = dict(ok=False, gap=gap, cells=cells)
        # --- the three peaks (Hann window): each within x1 of its own rotor
        kc = self.kern[1].low(0.025)
        eps_c = 2 * a_hi * sup(hann, 0, gap - 0.03) + 3 * a_hi * sup(hann, 0, gap) * sup(hann, 0, gap - 0.03) \
            + (1 + sup(hann, 0, gap - 0.03)) * eta1
        floor = a_lo * kc - eps_c
        step = hann.step
        x1 = None
        for k in range(int(np.floor(gap / 2 / step)) + 1):
            x = k * step
            rest = a_hi * (sup(hann, 0, gap - x - step) + sup(hann, 0, gap + x)) + 3 * a_hi * sup(hann, 0, gap) + 2 * eta1
            if a_lo * (kc - hann.upper[0][k]) <= rest + eps_c:
                x1 = x + step
        if x1 is None or floor <= 0:
            return dict(out, why="no bound on where a peak sits")
        zero = a_hi * (sup(hann, 0, gap / 2) + 2 * sup(hann, 0, gap)) + 3 * a_hi * sup(hann, 0, gap) + 2 * eta1
        if zero >= floor:
            return dict(out, why="a peak could sit nearer to zero than to a rotor")
        if gap - x1 - 0.025 < 2 * np.pi:
            return dict(out, why="a rotor could be masked by the peak of its neighbour")
        k_lo, k_hi = int(np.floor((2 * np.pi - x1) / step)), int(np.floor(gap / 2 / step)) + 1
        again = max(a_hi * (hann.upper[0][k] + sup(hann, 0, gap - (k + 1) * step) + sup(hann, 0, gap + k * step))
                    for k in range(k_lo, k_hi + 1)) + 3 * a_hi * sup(hann, 0, gap) + 2 * eta1
        if again >= floor:
            return dict(out, why="a second peak could be taken on the flank of the first")
        d_min = gap - 2 * x1
        # --- one rotor per peak (Lemma 4)
        theta = []
        for win, kern in zip(self.wins, self.kern):
            eps_th = 2 * a_hi * sup(win, 0, gap - x1) + 3 * a_hi * sup(win, 0, gap) * sup(win, 0, gap - x1) \
                + (1 + sup(win, 0, gap - x1)) * eta1
            theta.append(a_lo * kern.low(x1) - eps_th)
        k0 = [sup(win, 0, gap - x1) for win in self.wins]
        if not any(3 * a_hi * (sup(win, 0, d_min / 2) + k) + (1 + k) * eta1 < th for win, th, k in zip(self.wins, theta, k0)):
            return dict(out, why="the one-rotor-per-peak test can fail", x1=x1)
        # --- shrinking (Lemma 5), for the weakest rotor; u_far bounds the tone bound of any rotor
        reach, u_own, u_far = np.inf, a_hi, a_hi
        size = 2 * (3 * a_hi + eta1)
        for _ in range(SHRINKS):
            prev = reach                        # the other windows are at most this wide during the round
            for win, th in zip(self.wins, theta):
                away = max(d_min / 2, d_min - prev)
                e0 = 2 * u_far * sup(win, 0, away) + 3 * u_far * sup(win, 0, away) * sup(win, 0, d_min) + (1 + sup(win, 0, d_min)) * eta1
                reach = min(reach, self.extent(win, (th - e0) / u_own))
                if not np.isfinite(reach):
                    continue
                grid = max(2 * reach / 200, 1e-3)
                between = max(d_min / 2 - reach, d_min - reach - prev, 0.0)
                e_in = 2 * u_far * sup(win, 0, between - grid / 2) + 3 * u_far * sup(win, 0, away) * sup(win, 0, d_min - reach - grid / 2) \
                    + (1 + sup(win, 0, d_min - reach - grid / 2)) * eta1
                u_own = min(u_own, a_lo + 2 * e_in + win.m[1] * size * grid / 2)
                u_far = min(u_far, a_hi + 2 * e_in + win.m[1] * size * grid / 2)
        if not np.isfinite(reach) or d_min - 2 * reach <= 0:
            return dict(out, why="the windows are not guaranteed to separate", x1=x1)
        omega = reach + min(x1, reach)
        if getattr(self, "debug", False):
            print("   x1 %.3f d_min %.3f theta %s reach %.3f u_own %.3f u_far %.3f omega0 %.3f" % (x1, d_min, np.round(theta, 3), reach, u_own, u_far, omega))
        # --- scan passes on the raw data: tones alpha, noise eta1
        for _ in range(SCANS):
            omega = self._pass(gap, omega, lambda e0, s0: (a_lo - 2 * e0 - s0) / a_hi, a_hi, a_lo, u_far, eta1)
        rho_a = self._disk(gap, omega, u_far, eta1)
        rho_c = 3 * (a_hi + 2 * rho_a) * sup(hann, 0, gap - omega) + eta1
        if getattr(self, "debug", False):
            print("   after raw scans: omega %.4f rho_a %.4f rho_c %.4f" % (omega, rho_a, rho_c))
        if not np.isfinite(rho_a):
            return dict(out, why="no tone disk", x1=x1)
        ra = SQRT2 * (rho_a + con["gamma"])                       # per slot, box radius
        rc = SQRT2 * (rho_c + con["const"])
        rw = np.full(3, omega)
        rq_full = SQRT2 * self.q_in
        log = [dict(stage="raw", omega=omega, ra=ra.copy(), rc=rc)]
        # --- passes on the reduced data: tones a, noise from the variation of the model over the box
        ap_top = float(self.ap_hi.max())
        for stage, rq, count in (("whole launch square", rq_full, FULL), ("one launch cell", rq_full / cells, CELL)):
            for _ in range(count):
                rg, rd = self.gd_radii(ra)
                rem, vary = self.corner(ra, rw, rq, rc, rg, rd)
                if getattr(self, "debug", False):
                    print("   corner: ra %s rw %.4f rq %.4f rc %.3f rg %.2f rd %.2f -> rem %.4f vary %.4f" % (np.round(ra, 3), rw[0], rq, rc, rg, rd, rem, vary))
                if not np.isfinite(vary):
                    return dict(out, why="a box leaves the domain of the model bounds", x1=x1, log=log)
                eta = SQRT2 * eps + vary + certified.S_NUM
                spread = float(ra.max())
                a_ub = ap_top + 2 * spread
                omega = self._pass(gap, omega, lambda e0, s0: 1 - (2 * spread + 2 * e0 + s0) / self.ap_lo, ap_top, self.ap_lo, a_ub, eta)
                rho_a = self._disk(gap, omega, a_ub, eta)
                rho_c = 3 * (ap_top + 2 * rho_a) * sup(hann, 0, gap - omega) + eta
                ra = np.minimum(ra, SQRT2 * rho_a)
                rc = min(rc, SQRT2 * rho_c)
                rw = np.full(3, omega)
                log.append(dict(stage=stage, eta=eta, vary=vary, omega=omega, ra=ra.copy(), rc=rc, rg=rg, rd=rd))
        rg, rd = self.gd_radii(ra)
        rem, vary = self.corner(ra, rw, rq_full / cells, rc, rg, rd)
        if not np.isfinite(rem):
            return dict(out, why="the last box leaves the domain of the model bounds", x1=x1, log=log)
        s_last = rem + certified.S_NUM
        spread = float(ra.max())
        slope_room = 1 - np.sqrt(max(1 - (spread / (self.ap_lo - spread)) ** 2, 0.0))
        qmax = con["qmax"]
        beta = qmax * (2 * rg + rd) + qmax * ((6 + 2 * cls["g_hi"] + cls["d_hi"]) * (1 / np.sqrt(1 - qmax ** 2) - 1)
                                             + 9 * (1 / np.sqrt(N * N - qmax ** 2) - 1 / N))
        out.update(ok=True, margin=2 * s_last + 1e-6, s_last=s_last, x1=x1, reach=reach, omega=omega, ra=ra, rc=rc, rg=rg, rd=rd,
                   slope_room=float(slope_room), offset_room=float(2 * beta), programs=6 * cells * cells)
        if detail:
            out["log"] = log
        return out

    def best(self, cells=4, turns=(2.6, 2.8, 3.0, 3.2, 3.4, 3.6, 3.8, 4.0, 4.5, 5.0, 6.0)):
        """The smallest listed gap (in turns over the record) at which the chain closes."""
        for g in turns:
            got = self.chain(g * np.pi, cells)
            if got["ok"]:
                return dict(got, gap_turns=g)
        return dict(ok=False, why=self.chain(turns[-1] * np.pi, cells).get("why"))
