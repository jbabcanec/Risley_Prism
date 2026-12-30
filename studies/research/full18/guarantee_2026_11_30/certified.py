"""Certified decision for timed workpieces with three clearly separated strong tones.

Input: sample times, spots, tolerance eps (mm, per coordinate) and a class (bench triple).
Output: one of
    YES        a setting whose float residual is <= eps (to be replayed exactly by the caller)
    NO         no setting of the class fits within eps
    UNDECIDED  the best possible error is bracketed, but the bracket contains eps
    OUT        the spectrum does not show three separated strong tones; nothing is claimed

Every exclusion is a consequence of inequalities that hold for ALL settings of the class:
    spectral stage   windowed sums of the data against the exact form  c + sum a e^{iW tau} + tones
    box stage        linear programs on the exact Jacobian, with the guaranteed linearization
                     error of bounds.py and bounds from dual multipliers (valid for any multipliers)
See PROOFS.md for the statements and proofs. Floating point enters through S_NUM only.
"""
from fractions import Fraction
import itertools
import time

import numpy as np
from scipy.optimize import linprog

import bounds
import chart
from chart import DOWN, KAPPA0, N

S_NUM = 1e-9                 # mm: allowance for float evaluation of the model and its Jacobian
CLASS_RELAX = 0.01           # see lower_bound
LP_SECONDS = 2.0             # time limit per linear program and method
R_LO = np.tan(np.deg2rad(3 + 53 / 60 - 30 / 3600))
R_HI = np.tan(np.deg2rad(3 + 53 / 60 + 30 / 3600))
BENCH = dict(r_lo=R_LO, r_hi=R_HI, t_max=np.tan(np.deg2rad(0.35)), b_max=0.7,
             g_lo=6.0, g_hi=11.0, d_lo=100.0, d_hi=150.0, f_cap=2.0)
# Two-wedge scans of the stock model: the same three elements with one of them flat (any one), and
# the slow motor profile. A flat element has tone 0 and speed 0 in the chart.
PAIR = dict(BENCH, f_cap=5 / 72, wedges=2)
# The bench of the Thorlabs application note (real_scans/README.md): two PS810-A wedges close
# together and a beam profiler a few centimetres behind them. The two-wedge class with a shorter
# screen distance and a gap that may be small. Wedge band, launch, offset and motor cap as in PAIR.
# The model bounds of this class use their own radii for the tail bound of Lemma 2 (section 15):
# wedge slopes up to 3/20 in place of 1/10, at a shorter distance. The tail is then 2.7e-4 mm.
# With "cuts" a box on which the model bounds do not exist is cut into parts on which they do
# (Lemma 23). Without it such a box counts as not examined, as before; BENCH and PAIR do not set it,
# so their runs are exactly those stored.
NOTE = dict(PAIR, g_lo=0.5, g_hi=12.0, d_lo=20.0, d_hi=80.0, cuts=True,
            radii=dict(ru=Fraction(3, 20), rq=Fraction(1, 80), cmax=Fraction(4), gmax=Fraction(25, 2), dmax=Fraction(85)))
# The lengths and the source offset of the full stock family (the range of the exact verifier of
# November 18): gap 2 to 15, distance 50 to 200, offset up to 5 mm. The launch stays within 0.35
# degrees (section 17 of PROOFS.md says how far the expansion reaches). The first stage for
# clearly separated speeds is too coarse on this class, so the joint stage is used from the start
# ("joint_first"); boxes outside the domain of the model bounds are cut ("cuts").
WIDE = dict(BENCH, b_max=5.0, g_lo=2.0, g_hi=15.0, d_lo=50.0, d_hi=200.0, cuts=True, joint_first=True,
            radii=dict(ru=Fraction(1, 10), rq=Fraction(1, 80), cmax=Fraction(14), gmax=Fraction(16), dmax=Fraction(210)))
WIDE_PAIR = dict(WIDE, f_cap=5 / 72, wedges=2)
_EX = {}


def expansion(cls=None):
    """The expansion with the tail bound for the radii of the class: bounds.TAIL_RADII unless the
    class names its own under the key "radii"."""
    radii = None if cls is None else cls.get("radii")
    key = None if radii is None else tuple(sorted((k, Fraction(v)) for k, v in radii.items()))
    if key not in _EX:
        _EX[key] = bounds.Expansion() if key is None else bounds.Expansion(radii=dict(key))
    return _EX[key]


# ---------------------------------------------------------------------------------------------
class Clock:
    def __init__(self, times):
        self.t = np.asarray(times, dtype=float)
        self.tc = 0.5 * (self.t[0] + self.t[-1])
        self.half = 0.5 * (self.t[-1] - self.t[0])
        self.tau = (self.t - self.tc) / self.half


class Window:
    """Non-negative weights summing to one, and guaranteed bounds on their kernels

        K_p(x) = sum_j w_j tau_j^p exp(i x tau_j),   p = 0, 1, 2.
    """

    def __init__(self, clock, power, x_max, step=0.02):
        tau = clock.tau
        w = np.cos(0.5 * np.pi * np.clip(tau, -1, 1)) ** power * np.gradient(tau)
        self.w = w / w.sum()
        self.tau = tau
        self.m = [float(np.sum(self.w * abs(tau) ** p)) for p in range(4)]
        self.mu1 = complex(np.sum(self.w * tau))
        self.step = step
        grid = np.arange(0.0, x_max + step, step)
        phase = np.exp(1j * grid[:, None] * tau[None, :])
        self.upper, self.suffix = [], []
        for p in range(3):
            mag = abs(phase @ (self.w * tau ** p)) + self.m[p + 1] * step
            self.upper.append(mag)                 # bound on |K_p| over the grid cell [x_k, x_k + step]
            self.suffix.append(np.maximum.accumulate(mag[::-1])[::-1])
        self.x_max = grid[-1]

    def sup(self, p, lo):
        """Bound on |K_p(x)| for all lo <= |x| <= x_max."""
        lo = np.clip(np.asarray(lo, dtype=float), 0.0, self.x_max)
        return self.suffix[p][np.floor(lo / self.step).astype(int)]

    def extent(self, level, limit):
        """A number x* <= limit such that |K_0(x)| < level for all x* < |x| <= limit."""
        top = int(np.floor(min(limit, self.x_max) / self.step)) + 1
        hit = np.flatnonzero(self.upper[0][:top + 1] >= level)
        return min(limit, (hit.max() + 1) * self.step) if len(hit) else 0.0

    def kernel(self, p, x):
        x = np.atleast_1d(x)
        return (self.w * self.tau ** p * np.exp(1j * x[:, None] * self.tau)).sum(axis=1)

    def spectrum(self, z, nu, p):
        nu = np.atleast_1d(nu)
        zc = z - np.sum(self.w * z)
        return (self.w * self.tau ** p * zc * np.exp(-1j * nu[:, None] * self.tau)).sum(axis=1)

    def lipschitz(self, z, p):
        return float(np.sum(self.w * abs(self.tau) ** (p + 1) * abs(z - np.sum(self.w * z))))


def class_constants(cls):
    ex = expansion(cls)
    qmax = np.sqrt(2) * cls["t_max"]
    reach = (6 + 2 * cls["g_hi"] + cls["d_hi"]) / np.sqrt(1 - qmax ** 2) + 9 / np.sqrt(N * N - qmax ** 2)
    cmax = np.sqrt(2) * cls["b_max"] + qmax * reach
    sup = ex.native_sup([cls["r_hi"]] * 3, qmax, cmax, cls["g_hi"], cls["d_hi"])
    if cls.get("wedges", 3) == 2:
        # one element is flat: the largest of the three placements, group by group
        flat = [ex.native_sup([0.0 if j == k else cls["r_hi"] for j in range(3)], qmax, cmax, cls["g_hi"], cls["d_hi"])
                for k in range(3)]
        sup = dict(tone=max(f["tone"] for f in flat), const=max(f["const"] for f in flat),
                   line=[max(f["line"][j] for f in flat) for j in range(3)])
    lev_hi = KAPPA0 * (cls["d_hi"] + DOWN * (cls["g_hi"] + 3 / N))
    lev_lo = KAPPA0 * (cls["d_lo"] + DOWN * (cls["g_lo"] + 3 / N))
    a_hi = cls["r_hi"] * lev_hi + np.array(sup["line"])
    a_lo = cls["r_lo"] * lev_lo - np.array(sup["line"])
    return dict(qmax=qmax, cmax=cmax, rho=sup["tone"], gamma=np.array(sup["line"]), const=sup["const"],
                a_hi=a_hi, a_lo=a_lo, A_hi=float(a_hi.max()), A_lo=float(a_lo.min()))


def _gap(x, lo, hi):
    """Distance from x to the interval [lo, hi]; zero inside."""
    return np.maximum(np.maximum(lo - x, x - hi), 0.0)


# ---------------------------------------------------------------------------------------------
def spectral_stage(clock, z, eps, cls, log=None):
    """Intervals for the three rotor speeds and disks for their tones, valid for every class fit.

    status "OUT": the data condition fails, nothing is claimed.
    status "NO":  the data condition holds and no class setting can fit.
    status "OK":  every class fit has exactly one rotor speed in each interval [lo_i, hi_i],
                  and the total tone of that rotor lies in the disk (amp_c[i], amp_r[i]).
    """
    con = class_constants(cls)
    eta = con["rho"] + np.sqrt(2) * eps
    w_cap = 2 * np.pi * cls["f_cap"] * clock.half
    x_max = 2 * w_cap + 30
    wins = [Window(clock, power, x_max) for power in (1, 2)]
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
    out = dict(status="OUT", peaks=peaks, separation_turns=sep / np.pi, constants=con)
    theta = [abs(win.spectrum(z, peaks, 0)) for win in wins]
    kap0 = [abs(win.kernel(0, peaks)) for win in wins]
    # Pigeonhole: every class fit has exactly one rotor within sep/2 of each peak.
    if not any(np.all(3 * con["A_hi"] * (win.sup(0, sep / 2) + k0) + (1 + k0) * eta < th)
               for win, th, k0 in zip(wins, theta, kap0)):
        return out
    lo, hi = peaks - sep / 2, peaks + sep / 2
    a_ub = np.full(3, con["A_hi"])

    def errors(win, i, cand, pad):
        """Bounds E_0, E_1 on everything in S_p(cand) except the tone of the rotor in window i."""
        zero = min(float(_gap(0.0, lo[m], hi[m])) for m in range(3))
        found = []
        for p in (0, 1):
            leak = sum(a_ub[m] * win.sup(p, _gap(cand, lo[m], hi[m]) - pad) for m in range(3) if m != i)
            dc = win.sup(p, abs(cand) - pad)
            found.append(leak + a_ub.sum() * win.sup(0, zero) * dc + (win.m[p] + dc) * eta)
        return found

    # Window shrink from the peak value; tone-size bound from the largest value in the window.
    for sweep in range(40):
        before = (hi - lo).copy(), a_ub.copy()
        for i in range(3):
            for win, th in zip(wins, theta):
                e0 = float(errors(win, i, np.array([peaks[i]]), 0.0)[0][0])
                level = (th[i] - e0) / a_ub[i]
                if level > 0:
                    reach = win.extent(level, max(hi[i] - peaks[i], peaks[i] - lo[i]))
                    lo[i], hi[i] = max(lo[i], peaks[i] - reach), min(hi[i], peaks[i] + reach)
                step = max((hi[i] - lo[i]) / 200, 1e-3)
                cand = np.arange(lo[i], hi[i] + step, step)
                bound = abs(win.spectrum(z, cand, 0)) + errors(win, i, cand, step / 2)[0] + win.lipschitz(z, 0) * step / 2
                a_ub[i] = min(a_ub[i], float(bound.max()))
        if np.max((hi - lo) / before[0]) > 0.98 and np.max(a_ub / before[1]) > 0.98:
            break
    if min(float(_gap(lo[i], lo[m], hi[m])) for i in range(3) for m in range(3) if m != i) <= 0:
        return out
    # Scan: a rotor speed W in window i must pass the two-moment test.
    for sweep in range(12):
        new_lo, new_hi = lo.copy(), hi.copy()
        for i in range(3):
            step = max((hi[i] - lo[i]) / 600, 2e-4)
            cand = np.arange(lo[i] - step / 2, hi[i] + step, step)
            keep = np.ones(len(cand), bool)
            for win in wins:
                s0, s1 = win.spectrum(z, cand, 0), win.spectrum(z, cand, 1)
                e0, e1 = errors(win, i, cand, step / 2)
                slack0 = win.lipschitz(z, 0) * step / 2
                slack1 = (win.lipschitz(z, 1) + abs(win.mu1) * win.lipschitz(z, 0)) * step / 2
                keep &= abs(s0) >= con["A_lo"] - e0 - slack0
                keep &= abs(s0) <= a_ub[i] + e0 + slack0
                keep &= abs(s1 - win.mu1 * s0) <= e1 + abs(win.mu1) * e0 + slack1
            if not keep.any():
                out["status"] = "NO"
                out["reason"] = "no admissible speed near peak %d" % i
                return out
            new_lo[i] = max(lo[i], cand[keep].min() - step / 2)
            new_hi[i] = min(hi[i], cand[keep].max() + step / 2)
        shrink = np.max((new_hi - new_lo) / (hi - lo))
        lo, hi = new_lo, new_hi
        if shrink > 0.97:
            break
    amp_c, amp_r = np.zeros(3, complex), np.full(3, np.inf)
    for i in range(3):
        mid, hw = 0.5 * (lo[i] + hi[i]), 0.5 * (hi[i] - lo[i])
        for win in wins:
            # S_0(mid) = alpha K_0(W - mid) + e, and |K_0(x) - 1| <= |mu1| |x| + m2 x^2 / 2
            e0 = float(errors(win, i, np.array([mid]), 0.0)[0][0])
            dev = abs(win.mu1) * hw + win.m[2] * hw * hw / 2
            centre = complex(win.spectrum(z, mid, 0)[0])
            rad = (e0 + abs(centre) * dev) / (1 - dev) if dev < 1 else np.inf
            if rad < amp_r[i]:
                amp_c[i], amp_r[i] = centre, float(rad)
    out.update(status="OK", lo=lo, hi=hi, amp_c=amp_c, amp_r=amp_r, a_ub=a_ub, windows=wins, eta=eta, w_cap=w_cap)
    return out


# ---------------------------------------------------------------------------------------------
class Region:
    """A box in chart coordinates."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.array(lo, dtype=float), np.array(hi, dtype=float)

    @property
    def centre(self):
        return 0.5 * (self.lo + self.hi)

    @property
    def half(self):
        return 0.5 * (self.hi - self.lo)

    def box(self):
        c, h = self.centre, self.half
        a = c[3:6] + 1j * c[6:9]
        return bounds.Box(abs(a), np.hypot(h[3:6], h[6:9]), h[0:3], abs(c[11] + 1j * c[12]), np.hypot(h[11], h[12]),
                          abs(c[9] + 1j * c[10]), np.hypot(h[9], h[10]), c[13], h[13], c[14], h[14])

    def copy(self):
        return Region(self.lo, self.hi)


def class_rows(region, cls, inner=False):
    """Linear inequalities G x <= h in the chart point x.

    inner=False: satisfied by every class setting in the region (used for exclusions).
    inner=True:  every point of the region that satisfies them is a class setting (used to
                 propose fits), except for the launch box, which the caller checks exactly.
    """
    c, h = region.centre, region.half
    rows, rhs = [], []
    for s in range(3):
        a = c[3 + s] + 1j * c[6 + s]
        if abs(a) == 0:
            continue
        unit = a / abs(a)
        ra = np.hypot(h[3 + s], h[6 + s])
        cospsi = np.sqrt(max(1 - (ra / abs(a)) ** 2, 0.0)) if ra < abs(a) else 0.0
        proj = np.zeros(15)
        proj[3 + s], proj[6 + s] = unit.real, unit.imag
        lever = np.zeros(15)
        lever[14], lever[13] = KAPPA0, KAPPA0 * DOWN[s]
        const = KAPPA0 * DOWN[s] * 3 / N
        # proj <= |a| <= proj / cospsi on the region, and the class asks r_lo ell <= |a| <= r_hi ell
        top = cls["r_hi"] * (cospsi if inner else 1.0)
        bottom = cls["r_lo"] * (1.0 if inner else cospsi)
        rows.append(proj - top * lever)
        rhs.append(top * const)
        if inner or cospsi > 0:
            # (with cospsi = 0 the tone box reaches around the origin and proj can be negative, so
            # the outer row would not hold for every class setting; found November 30, 2026)
            rows.append(-proj + bottom * lever)
            rhs.append(-bottom * const)
    qbox = np.hypot(max(abs(region.lo[11]), abs(region.hi[11])), max(abs(region.lo[12]), abs(region.hi[12])))
    reach_lin = 6 + 2 * c[13] + c[14] + 9 / N
    beta = qbox * (2 * h[13] + h[14]) + qbox * ((6 + 2 * region.hi[13] + region.hi[14]) * (1 / np.sqrt(1 - qbox ** 2) - 1)
                                                + 9 * (1 / np.sqrt(N * N - qbox ** 2) - 1 / N))
    for axis in (0, 1):
        row = np.zeros(15)
        row[9 + axis], row[11 + axis] = 1.0, -reach_lin
        rows.append(row)
        rhs.append(cls["b_max"] + (-beta if inner else beta))
        rows.append(-row)
        rhs.append(cls["b_max"] + (-beta if inner else beta))
    return np.array(rows), np.array(rhs)


def propagate(region, cls):
    """Cut the (g, d) box using |a_s| = r_s * ell_s(g, d) with r_s in the tolerance band.

    Returns the region (modified copy) or None if no class setting is left."""
    c, h = region.centre, region.half
    size = np.hypot(c[3:6], c[6:9])
    rad = np.hypot(h[3:6], h[6:9])
    active = size + rad > 0
    ell_lo = np.maximum(size - rad, 0.0) / cls["r_hi"] / KAPPA0       # bounds on d + DOWN_s (g + 3/N)
    ell_hi = (size + rad) / cls["r_lo"] / KAPPA0
    new = region.copy()
    g_lo, g_hi, d_lo, d_hi = new.lo[13], new.hi[13], new.lo[14], new.hi[14]
    for _ in range(3):
        for s in range(3):
            if not active[s]:
                continue
            k = DOWN[s]
            d_lo, d_hi = max(d_lo, ell_lo[s] - k * (g_hi + 3 / N)), min(d_hi, ell_hi[s] - k * (g_lo + 3 / N))
            if k > 0:
                g_lo, g_hi = max(g_lo, (ell_lo[s] - d_hi) / k - 3 / N), min(g_hi, (ell_hi[s] - d_lo) / k - 3 / N)
    if g_lo > g_hi or d_lo > d_hi:
        return None
    new.lo[13], new.hi[13], new.lo[14], new.hi[14] = g_lo, g_hi, d_lo, d_hi
    return new


MAX_PARTS = 64               # parts into which one box outside the domain of the model bounds is cut
MAX_CUTS = 400               # such boxes per run
DEADLINE = None              # value of time.perf_counter() after which a run gives up (set by joint.decide)


def check_time():
    """Raises TimeoutError when the time limit of the run has passed. The caller answers OUT."""
    if DEADLINE is not None and time.perf_counter() > DEADLINE:
        raise TimeoutError


def subdivide(region, cls, accept=None, cut=None, limit=MAX_PARTS):
    """Boxes on which the model bounds exist and which together contain every class setting of the
    region (PROOFS.md, section 15). Returns (parts, complete). complete is False when the limit was
    reached; then some class settings of the region may lie in none of the parts.

    accept(box): True when the model bounds exist on the box. cut(box, cls): the (g, d) cut of
    Lemma 8 (propagate), which keeps every class setting. Where a box is halved is a heuristic."""
    ex = expansion(cls)
    cut = cut or propagate
    if accept is None:
        def accept(box):
            try:
                ex.bounds(box.box())
            except ArithmeticError:
                return False
            return True
    parts, stack, complete = [], [region], True
    while stack:
        check_time()
        box = cut(stack.pop(), cls)
        if box is None:
            continue
        probe = cut(box, cls)                  # what a round of tightening looks at first
        if probe is None:
            continue
        if accept(box) and accept(probe):
            parts.append(box)
            continue
        if len(parts) + len(stack) + 2 > limit:
            complete = False
            continue
        best = None
        for k in (13, 14, 3, 4, 5, 6, 7, 8, 11, 12, 9, 10):
            if not box.half[k] > 0:
                continue
            worst = 0.0
            for side in (0, 1):
                trial = box.copy()
                if side:
                    trial.lo[k] = box.centre[k]
                else:
                    trial.hi[k] = box.centre[k]
                trial = cut(trial, cls)
                if trial is not None:
                    worst = max(worst, float(np.max(ex.domain(trial.box()))))
            if best is None or worst < best[0]:
                best = (worst, k)
        if best is None:
            complete = False
            continue
        left, right = box.copy(), box.copy()
        left.hi[best[1]] = right.lo[best[1]] = box.centre[best[1]]
        stack += [left, right]
    return parts, complete


def _solve(cost, a, b, lower, upper):
    """Linear program min cost.x, a x <= b, lower <= x <= upper. Returns the scipy result or None.

    The solver is only a source of multipliers and proposals. It gets a time limit, because HiGHS
    occasionally stalls on these programs; a failed solve gives no bound and no proposal."""
    for method in ("highs-ds", "highs-ipm"):
        try:
            res = linprog(cost, A_ub=a, b_ub=b, bounds=list(zip(lower, upper)), method=method,
                          options={"time_limit": LP_SECONDS})
        except Exception:
            continue
        if res.status == 0 and res.x is not None and np.all(np.isfinite(res.ineqlin.marginals)):
            return res
    return None


def _safe_upper(cost, a, b, lower, upper, lam):
    """max cost.x over {a x <= b, lower <= x <= upper} is at most this, for ANY lam >= 0."""
    lam = np.maximum(lam, 0.0)
    d = cost - a.T @ lam
    value = lam @ b + np.sum(np.where(d > 0, d * upper, d * lower))
    return value + 1e-10 * (abs(lam) @ abs(b) + np.sum(abs(d) * np.maximum(abs(lower), abs(upper)))) + 1e-15


def tighten(region, tau, data, eps, cls):
    """One round of bound tightening. Returns (new region or None if proven empty, s)."""
    region = propagate(region, cls)
    if region is None:
        return None, np.inf
    low, _, s = lower_bound(region, tau, data, cls)
    if low > eps:
        return None, s
    xc = region.centre
    resid = (data - chart.trace(xc, tau)).ravel()
    jac = chart.jacobian(xc, tau).reshape(-1, 15)
    g, h = class_rows(region, cls)
    a = np.vstack([jac, -jac, g])
    b = np.r_[resid + eps + s, -resid + eps + s, h - g @ xc]
    half = region.half
    free = np.flatnonzero(half > 0)
    scale = half[free]
    a_s = a[:, free] * scale
    lower, upper = -np.ones(len(free)), np.ones(len(free))
    new = region.copy()
    for pos, k in enumerate(free):
        for sign in (+1, -1):
            cost = np.zeros(len(free))
            cost[pos] = sign
            res = _solve(-cost, a_s, b, lower, upper)
            if res is None:
                continue
            top = min(_safe_upper(cost, a_s, b, lower, upper, -res.ineqlin.marginals), 1.0)
            if sign > 0:
                new.hi[k] = min(new.hi[k], xc[k] + top * scale[pos])
            else:
                new.lo[k] = max(new.lo[k], xc[k] - top * scale[pos])
        if new.lo[k] > new.hi[k]:
            return None, s
    return new, s


def lower_bound(region, tau, data, cls, inner=False):
    """Guaranteed lower bound on the largest coordinate error over the region, and a candidate.

    Returns (bound, candidate chart point or None, s). With inner=True the bound is not a bound
    for the class (the rows are the inner ones); only the candidate is used then."""
    xc = region.centre
    s = expansion(cls).bounds(region.box())["remainder"] + S_NUM
    resid = (data - chart.trace(xc, tau)).ravel()
    jac = chart.jacobian(xc, tau).reshape(-1, 15)
    g, h = class_rows(region, cls, inner)
    half = region.half
    free = np.flatnonzero(half > 0)
    scale = half[free]
    j_s = jac[:, free] * scale
    g_s = g[:, free] * scale
    n = len(free)
    ones = np.ones((len(j_s), 1))
    # Class rows are relaxed by CLASS_RELAX * v: the program is then always feasible, and a class
    # setting in the region with error e still gives a feasible point with v = e + s, so the bound
    # stays valid for any CLASS_RELAX >= 0.
    relax = 0.0 if inner else CLASS_RELAX       # proposals must satisfy the inner rows exactly
    a = np.vstack([np.hstack([j_s, -ones]), np.hstack([-j_s, -ones]),
                   np.hstack([g_s, -relax * np.ones((len(g_s), 1))])])
    b = np.r_[resid, -resid, h - g @ xc]
    slack_needed = float(np.max(np.maximum(g @ xc - h, 0.0) + np.sum(abs(g_s), axis=1), initial=0.0))
    vmax = float(np.max(abs(resid)) + np.sum(abs(j_s), axis=1).max()) + 1.0 + slack_needed / CLASS_RELAX
    lower, upper = np.r_[-np.ones(n), 0.0], np.r_[np.ones(n), vmax]
    cost = np.r_[np.zeros(n), 1.0]
    res = _solve(cost, a, b, lower, upper)
    if res is None:
        # No multipliers, so no bound. (The outer program is feasible by construction; a solver
        # failure must never be read as an exclusion.)
        return -np.inf, None, s
    lam = np.maximum(-res.ineqlin.marginals, 0.0)
    d = cost + a.T @ lam
    value = -lam @ b + np.sum(np.where(d > 0, d * lower, d * upper))
    value -= 1e-10 * (abs(lam) @ abs(b) + np.sum(abs(d) * np.maximum(abs(lower), abs(upper)))) + 1e-15
    cand = xc.copy()
    cand[free] = xc[free] + np.clip(res.x[:n], -1, 1) * scale
    return float(value) - s, cand, s


def worst(x, tau, data):
    return float(np.max(abs(chart.trace(x, tau) - data)))


def in_class(x, cls, half, tc):
    th = chart.to_native(x, half, tc)
    flat = th[6:9] == 0
    if cls.get("wedges", 3) == 2:
        if flat.sum() != 1 or th[0:3][flat][0] != 0:
            return False
    elif flat.any():
        return False
    ok = np.all(flat | ((th[6:9] >= cls["r_lo"]) & (th[6:9] <= cls["r_hi"])))
    ok &= np.all(abs(th[9:11]) <= cls["t_max"]) and np.all(abs(th[11:13]) <= cls["b_max"])
    ok &= cls["g_lo"] <= th[13] <= cls["g_hi"] and cls["d_lo"] <= th[14] <= cls["d_hi"]
    ok &= np.all(abs(th[0:3]) <= cls["f_cap"])
    return bool(ok)


def polish(x, region, tau, data, eps, cls, clock, steps=4):
    """Heuristic: a few linear programs in a shrinking box around x. Returns the best point seen."""
    best, best_err = None, np.inf
    width = region.half.copy()
    for _ in range(steps):
        if best is not None and best_err <= eps * (1 - 1e-7):
            break
        if best is None:
            best = x
        local = Region(np.maximum(region.lo, best - width), np.minimum(region.hi, best + width))
        # launch slopes t = q / sqrt(1 - |q|^2): |q_x|, |q_y| <= q_in guarantees |t_x|, |t_y| <= t_max
        q_in = cls["t_max"] / np.sqrt(1 + 2 * cls["t_max"] ** 2)
        local.lo[11:13], local.hi[11:13] = np.maximum(local.lo[11:13], -q_in), np.minimum(local.hi[11:13], q_in)
        w_in = 2 * np.pi * cls["f_cap"] * clock.half * (1 - 1e-12)
        local.lo[0:3], local.hi[0:3] = np.maximum(local.lo[0:3], -w_in), np.minimum(local.hi[0:3], w_in)
        if np.any(local.lo > local.hi):
            width = width / 3
            continue
        _, cand, _ = lower_bound(local, tau, data, cls, inner=True)
        width = width / 3
        if cand is None:
            continue
        err = worst(cand, tau, data)
        if err < best_err and in_class(cand, cls, clock.half, clock.tc):
            best, best_err = cand, err
    if not np.isfinite(best_err):
        return None, np.inf
    return best, best_err


# ---------------------------------------------------------------------------------------------
def initial_regions(spec, z, cls):
    """One chart box per admissible assignment of the three tones to the three slots."""
    con = spec["constants"]
    win = spec["windows"][1]
    mean = complex(np.sum(win.w * z))
    leak = sum((abs(spec["amp_c"][i]) + spec["amp_r"][i]) * float(win.sup(0, _gap(0.0, spec["lo"][i], spec["hi"][i])))
               for i in range(3))
    w_cap = spec["w_cap"]
    rad_c = float(leak + spec["eta"] + con["const"])
    regions = []
    for perm in itertools.permutations(range(3)):
        lo, hi = np.zeros(15), np.zeros(15)
        feasible = True
        for i, slot in enumerate(perm):
            size = abs(spec["amp_c"][i])
            if size + spec["amp_r"][i] < con["a_lo"][slot] or size - spec["amp_r"][i] > con["a_hi"][slot]:
                feasible = False
            lo[slot], hi[slot] = max(spec["lo"][i], -w_cap), min(spec["hi"][i], w_cap)   # motor range
            if lo[slot] > hi[slot]:
                feasible = False
            rad = spec["amp_r"][i] + con["gamma"][slot]
            lo[3 + slot], hi[3 + slot] = spec["amp_c"][i].real - rad, spec["amp_c"][i].real + rad
            lo[6 + slot], hi[6 + slot] = spec["amp_c"][i].imag - rad, spec["amp_c"][i].imag + rad
        if not feasible:
            continue
        lo[9], hi[9], lo[10], hi[10] = mean.real - rad_c, mean.real + rad_c, mean.imag - rad_c, mean.imag + rad_c
        lo[11:13], hi[11:13] = -cls["t_max"], cls["t_max"]
        lo[13], hi[13], lo[14], hi[14] = cls["g_lo"], cls["g_hi"], cls["d_lo"], cls["d_hi"]
        regions.append(Region(lo, hi))
    return regions


def decide(times, data, eps, cls=BENCH, max_cells=200, rounds=12):
    """Certified decision. data has shape (N, 2). Returns a dict (see module docstring)."""
    clock = Clock(times)
    tau = clock.tau
    z = data[:, 0] + 1j * data[:, 1]
    spec = spectral_stage(clock, z, eps, cls)
    report = dict(status=spec["status"], separation_turns=spec["separation_turns"], lps=0, cells=0)
    if spec["status"] != "OK":
        report["reason"] = spec.get("reason", "spectrum does not show three separated strong tones")
        return report
    report["spectral_half_widths"] = 0.5 * (spec["hi"] - spec["lo"])
    regions = initial_regions(spec, z, cls)
    return box_stage(regions, clock, data, eps, cls, report, max_cells, rounds)


def box_stage(regions, clock, data, eps, cls, report, max_cells=200, rounds=12, early=False, budget=None,
              screen=False):
    """Second stage: given boxes that together contain every class fit, decide.

    report is the dict started by the first stage; it is completed and returned.
    early=True: the boxes are taken in order of promise, and a fit found in one box ends the run
    with YES before the other boxes are examined (they are listed in the report untouched).
    budget: a limit on the number of linear programs; boxes not examined when it is reached are
    counted like boxes outside the domain of the model bounds, so the answer cannot be NO.
    screen (with early): a box whose first lower bound already exceeds eps is dropped at once."""
    tau = clock.tau
    report["assignments"] = len(regions)
    survivors, history, unbounded = [], [], 0
    if early:
        lows = {}

        def promise(region):
            try:
                low, _, s = lower_bound(region, tau, data, cls)
            except ArithmeticError:
                return np.inf
            lows[id(region)] = low
            return low + s
        keyed = sorted((promise(r), i) for i, r in enumerate(regions))
        report["lps"] += len(regions)
        prom = {id(regions[i]): p for p, i in keyed}
        regions = [regions[i] for _, i in keyed]
        if screen:
            kept = [r for r in regions if not lows.get(id(r), -np.inf) > eps]     # Lemma 11: no fit in a dropped box
            report["screened"] = len(regions) - len(kept)
            regions = kept
    regions = list(regions)
    index, cuts, resorted = -1, 0, False
    while index + 1 < len(regions):
        check_time()
        index += 1
        region = regions[index]
        if budget is not None and report["lps"] > budget:
            unbounded += len(regions) - index
            report["budget_reached"] = True
            break
        for rnd in range(rounds):
            before = region.half.copy()
            try:
                region, s = tighten(region, tau, data, eps, cls)
            except ArithmeticError:
                # The box sticks out of the domain where the model bounds hold. Nothing can be
                # claimed about it, so the answer cannot be NO. If the class allows cuts, the box is
                # first cut into parts inside the domain (section 15), which are examined like
                # boxes of their own.
                if not cls.get("cuts"):
                    unbounded += 1
                    region = None
                    break
                if early and not resorted:
                    # The first such box in order of promise. Every box from here on that lies
                    # outside the domain is cut now; a part whose first lower bound exceeds eps
                    # holds no fit (Lemma 11) and is dropped; the rest follow in order of promise.
                    resorted = True
                    pool = []
                    for r in [region] + regions[index + 1:]:
                        p = np.inf if r is region else prom.get(id(r), np.inf)
                        if np.isfinite(p):
                            pool.append((p, len(pool), r))
                            continue
                        parts, complete = subdivide(r, cls) if cuts < MAX_CUTS else ([], False)
                        cuts += 1
                        report["domain_cuts"] = report.get("domain_cuts", 0) + 1
                        if not complete:
                            unbounded += 1
                        for part in parts:
                            p = promise(part)
                            report["lps"] += 1
                            if lows.get(id(part), -np.inf) > eps:
                                continue
                            pool.append((p, len(pool), part))
                    regions[index:] = [r for _, _, r in sorted(pool, key=lambda item: item[:2])]
                    index -= 1
                    region = None
                    break
                parts, complete = subdivide(region, cls) if cuts < MAX_CUTS else ([], False)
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
            if ratio > 0.97 or s < 0.02 * eps:          # stalled, or already far below the tolerance
                break
        if region is not None:
            survivors.append(region)
            if early:
                try:
                    _, cand, _ = lower_bound(region, tau, data, cls)
                except ArithmeticError:
                    cand = None
                report["lps"] += 1
                if cand is not None:
                    try:
                        cand, err = polish(cand, region, tau, data, eps, cls, clock)
                    except ArithmeticError:
                        cand, err = None, np.inf
                    report["lps"] += 4
                    if cand is not None and err <= eps * (1 - 1e-7):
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
    ex = expansion(cls)

    def size(r):                                 # order of examination and choice of the cut only
        try:
            return ex.bounds(r.box())["remainder"]
        except ArithmeticError:
            return np.inf
    # most refined region last, so that it is examined first
    cells = sorted(survivors, key=lambda r: -size(r))
    best_point, best_err = None, np.inf
    lower_all = np.inf
    open_leaves = []
    low = s = None
    while cells and report["cells"] < max_cells:
        check_time()
        cell = cells.pop()
        report["cells"] += 1
        report["lps"] += 1
        try:
            low, cand, s = lower_bound(cell, tau, data, cls)
        except ArithmeticError:
            parts, complete = subdivide(cell, cls) if (cls.get("cuts") and cuts < MAX_CUTS) else ([], False)
            cuts += 1
            if not complete:
                unbounded += 1
            cells += parts
            continue
        if low > eps:
            lower_all = min(lower_all, low)
            continue
        if cand is not None:
            cand, err = polish(cand, cell, tau, data, eps, cls, clock)
            report["lps"] += 4
            if cand is not None and err < best_err:
                best_point, best_err = cand, err
            if best_err <= eps * (1 - 1e-7):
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
    solved = best_point is not None and best_err <= eps * (1 - 1e-7)
    if solved:
        open_leaves.append((low, s))            # the cell that produced the fit
    for cell in cells:
        try:
            low, _, s = lower_bound(cell, tau, data, cls)
        except ArithmeticError:
            unbounded += 1
            continue
        open_leaves.append((low, s))
    if open_leaves:
        lower_all = min(lower_all, min(l for l, _ in open_leaves))
    report["error_lower"] = float(lower_all) if np.isfinite(lower_all) else None
    report["error_upper"] = float(best_err) if best_point is not None else None
    if solved:
        report["status"] = "YES"
        report["chart"] = best_point
        report["native"] = chart.to_native(best_point, clock.half, clock.tc)
        report["tc"] = clock.tc
    elif unbounded:
        report["status"] = "OUT"
        report["reason"] = "a box left the domain of the model bounds; nothing is claimed"
    elif not open_leaves:
        report["status"] = "NO"
        report["reason"] = "all cells excluded"
    else:
        report["status"] = "UNDECIDED"
    return report
