"""Local box search on the limacon scan (TARGET.md), one branch, sampled remainders.

Not a proof yet. It answers: in the right coordinates, does a box search over the near-best
region end, and with how many boxes? The remainder of each box is estimated by sampling here; the
rigorous version replaces only that step.

Branch: element 1 and element 3 carry the two tones of the scan, element 2 has no tone
(a plate of any index 1.0 to 1.55). Element 2 with a small tone is measured separately at the end
(how large a tone each excluded box can afford, from its linear-program multipliers).

Box coordinates (15): speeds f1, f3; tones A1, A3 (complex, first-order size and direction at mid
time); flat spot c (complex); hidden numbers n1, n2, n3, screen, gap, tilt x, tilt y.

Test for a box B with centre y0: minimise v over the box subject to
    |data - spot(y0) - J (y - y0)| <= v + s(B)      in every coordinate,
where s(B) bounds |spot(y) - spot(y0) - J (y - y0)| on B. Every setting in B then has largest
error at least v*. B is excluded when v* > 50 um.

    python -B local_search.py [minutes]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import heapq
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import taylor                                            # noqa: E402,F401  (installs the outward rounding)
import enclosure                                         # noqa: E402
import checkpoint_region as cr                          # noqa: E402  (sets ranges, clock, data)

blind_fit = cr.blind_fit
TIMES = blind_fit.TIMES
DATA = cr.TARGET
EPS = 0.050
TAN18 = float(np.tan(np.deg2rad(18)))
NAMES = ["f1", "f3", "ReA1", "ImA1", "ReA3", "ImA3", "cx", "cy", "n1", "n2", "n3", "screen", "gap", "tilt x", "tilt y"]
DIM = len(NAMES)


def raw(y):
    speeds = np.array([y[0], 0.0, y[1]])
    tone = np.array([y[2] + 1j * y[3], 0.0, y[4] + 1j * y[5]])
    x = np.zeros(18)
    x[0:3], x[cr.HIDDEN] = speeds, y[8:15]
    lev = cr.levers(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(tone == 0, 0.0, np.abs(tone) / ((x[9:12] - 1) * lev))
    p = (np.angle(tone) - 2 * np.pi * speeds * cr.TC + np.pi) % (2 * np.pi) - np.pi
    flip = np.abs(p) > np.pi / 2
    r[flip] *= -1
    p[flip] -= np.sign(p[flip]) * np.pi
    x[3:6], x[6:9] = r, p
    x[16:18] = y[6:8] - cr.flat_spot(x)
    return x


def spot(y):
    return blind_fit.forward(raw(y))


def jacobian(y, width):
    h = 1e-6 * width
    cols = []
    for i in range(DIM):
        e = np.zeros(DIM)
        e[i] = h[i]
        cols.append((spot(y + e) - spot(y - e)) / (2 * h[i]))
    return np.column_stack(cols)


def wedge_bounds(lo, hi):
    """Smallest and largest wedge slope of elements 1 and 3 over the box (exact: monotone)."""
    out = []
    for re, im, nj in ((2, 3, 8), (4, 5, 10)):
        a_lo = np.hypot(max(0.0, lo[re], -hi[re]), max(0.0, lo[im], -hi[im]))
        a_hi = np.hypot(max(abs(lo[re]), abs(hi[re])), max(abs(lo[im]), abs(hi[im])))
        n_lo, n_hi = lo[nj], hi[nj]
        lev_lo = lo[11] + (2 * lo[12] + 3 / hi[9] + 3 / hi[10] if nj == 8 else 0.0)
        lev_hi = hi[11] + (2 * hi[12] + 3 / lo[9] + 3 / lo[10] if nj == 8 else 0.0)
        out.append((a_lo / ((n_hi - 1) * lev_hi), a_hi / max((n_lo - 1) * lev_lo, 1e-300)))
    return out


class Box:
    __slots__ = ("lo", "hi", "depth", "parent_v", "rig", "wait")

    def __init__(self, lo, hi, depth=0, parent_v=0.0, rig=False, wait=0):
        self.lo, self.hi, self.depth, self.parent_v, self.rig, self.wait = lo, hi, depth, parent_v, rig, wait

    def __lt__(self, other):
        return self.parent_v < other.parent_v


RNG = np.random.default_rng(11)


def axis_errors(y0, f0, jac, half):
    """Linearisation error along each axis alone (sampled; used only to choose the split)."""
    axis = np.empty(DIM)
    for i in range(DIM):
        d = np.zeros(DIM)
        d[i] = half[i]
        axis[i] = max(np.max(np.abs(spot(y0 + d) - f0 - jac @ d)), np.max(np.abs(spot(y0 - d) - f0 + jac @ d)))
    axis[~np.isfinite(axis)] = np.inf
    return axis


def remainder(y0, f0, jac, half):
    """Sampled bound of the linearisation error on the box (32 corners, 16 interior points),
    times 1.3. Also the error along each axis alone, for choosing the split."""
    worst = 0.0
    for k in range(48):
        u = RNG.choice([-1.0, 1.0], DIM) if k < 32 else RNG.uniform(-1, 1, DIM)
        d = u * half
        value = np.max(np.abs(spot(y0 + d) - f0 - jac @ d))
        worst = max(worst, value if np.isfinite(value) else np.inf)
    axis = np.empty(DIM)
    for i in range(DIM):
        d = np.zeros(DIM)
        d[i] = half[i]
        axis[i] = max(np.max(np.abs(spot(y0 + d) - f0 - jac @ d)), np.max(np.abs(spot(y0 - d) - f0 + jac @ d)))
    axis[~np.isfinite(axis)] = np.inf
    return 1.3 * worst, axis


def lp_bound(r, jac, half, s):
    """min v with |r - J d| <= v + s, |d_i| <= half_i. Variables scaled to [-1, 1].
    Returns (v, d, mu, lam1, lam2): the multipliers of the two row blocks."""
    a = jac * half
    n = len(r)
    lhs = np.vstack([np.column_stack([-a, -np.ones(n)]), np.column_stack([a, -np.ones(n)])])
    rhs = np.r_[s - r, s + r]
    res = linprog(np.r_[np.zeros(DIM), 1.0], A_ub=lhs, b_ub=rhs, bounds=[(-1, 1)] * DIM + [(0, None)],
                  method="highs", options={"time_limit": 10.0})
    if not res.success:
        return None
    dual = -res.ineqlin.marginals
    mu = dual[n:] - dual[:n]
    return res.fun, res.x[:DIM] * half, mu, dual[:n], dual[n:]


def rigorous_min(c, m, rhs1, rhs2, half, lam1, lam2):
    """Lower bound, valid whatever the multipliers lam1, lam2 >= 0, on min c.d over
    {-M d <= rhs1, M d <= rhs2, |d_j| <= half_j} (rhs1, rhs2 intervals: the bound holds for every
    right-hand side in them). Weak duality: c.d >= -lam1.rhs1 - lam2.rhs2 - sum_j |c + M^T (lam2 - lam1)|_j half_j."""
    from rigor import Iv
    lam1, lam2 = np.maximum(lam1, 0.0), np.maximum(lam2, 0.0)
    mu = Iv(lam2) - Iv(lam1)
    g = (Iv(m) * Iv(mu.lo[:, None], mu.hi[:, None])).sum(axis=0) + Iv(c)
    slack = (Iv(g.mag()) * Iv(half)).sum()
    value = -((Iv(lam1) * rhs1).sum() + (Iv(lam2) * rhs2).sum() + slack)
    return float(value.lo)


def tighten_rigorous(r_iv, m, half, s, y0, lo, hi):
    """tighten() with every new face proved by rigorous_min (a face that cannot be proved is kept)."""
    from rigor import Iv
    a = m * half
    n = len(s)
    lhs = np.vstack([-a, a])
    rhs1 = Iv(EPS) + Iv(s) - r_iv
    rhs2 = Iv(EPS) + Iv(s) + r_iv
    rhs = np.r_[rhs1.hi, rhs2.hi]
    new_lo, new_hi = lo.copy(), hi.copy()
    for i in range(DIM):
        for sign in (1.0, -1.0):
            c = np.zeros(DIM)
            c[i] = sign
            res = linprog(c, A_ub=lhs, b_ub=rhs, bounds=[(-1, 1)] * DIM, method="highs", options={"time_limit": 5.0})
            if not res.success:
                continue
            dual = -res.ineqlin.marginals
            cc = np.zeros(DIM)
            cc[i] = sign / half[i]                      # objective in unscaled d: sign d_i / half_i = sign xi_i
            bound = rigorous_min(cc, m, rhs1, rhs2, half, dual[:n], dual[n:])
            if bound <= -1.0:
                continue
            if sign > 0:
                new_lo[i] = max(lo[i], y0[i] + bound * half[i] - 1e-12 * abs(half[i]))
            else:
                new_hi[i] = min(hi[i], y0[i] - bound * half[i] + 1e-12 * abs(half[i]))
            if new_lo[i] > new_hi[i]:
                return None
    return new_lo, new_hi


def tone_cost(mu):
    """sup over speed of |sum_k conj(psi_k) exp(i 2 pi f t_k)|: how much one unit of tone in element 2
    can lower the bound of this box."""
    psi = mu[0::2] + 1j * mu[1::2]
    f = np.arange(-3.5, 3.5, 0.0005)
    return float(np.max(np.abs(np.exp(2j * np.pi * np.outer(f, TIMES)) @ np.conj(psi))))


def tighten(r, jac, half, s, y0, lo, hi):
    """Shrink the box to the bounds of each coordinate over {|r - J d| <= EPS + s} (a necessary
    condition for a setting in the box with error at most EPS)."""
    a = jac * half
    n = len(r)
    lhs = np.vstack([-a, a])
    rhs = np.r_[EPS + s - r, EPS + s + r]
    new_lo, new_hi = lo.copy(), hi.copy()
    for i in range(DIM):
        for sign in (1.0, -1.0):
            c = np.zeros(DIM)
            c[i] = sign
            res = linprog(c, A_ub=lhs, b_ub=rhs, bounds=[(-1, 1)] * DIM, method="highs", options={"time_limit": 5.0})
            if res.status == 2:
                return None                                   # empty: excluded
            if not res.success:
                continue
            value = y0[i] + res.x[i] * half[i]
            if sign > 0:
                new_lo[i] = max(lo[i], value - 1e-9 * (hi[i] - lo[i]))
            else:
                new_hi[i] = min(hi[i], value + 1e-9 * (hi[i] - lo[i]))
    return new_lo, new_hi


def initial_box():
    rows = json.loads((HERE / "checkpoint_region_results.json").read_text())["random"]
    near = [np.array(r["x"]) for r in rows if np.isfinite(r["best_um"]) and r["best_um"] < 100]
    charts = [cr.to_chart(x) for x in near]
    f = np.array([c[0] for c in charts])
    a = np.array([c[1] for c in charts])
    c = np.array([ch[2] for ch in charts])
    lo = np.array([f[:, 0].min() - 0.002, f[:, 2].min() - 0.002,
                   a[:, 0].real.min() - 0.05, a[:, 0].imag.min() - 0.05, a[:, 2].real.min() - 0.05, a[:, 2].imag.min() - 0.05,
                   c[:, 0].min() - 0.05, c[:, 1].min() - 0.05])
    hi = np.array([f[:, 0].max() + 0.002, f[:, 2].max() + 0.002,
                   a[:, 0].real.max() + 0.05, a[:, 0].imag.max() + 0.05, a[:, 2].real.max() + 0.05, a[:, 2].imag.max() + 0.05,
                   c[:, 0].max() + 0.05, c[:, 1].max() + 0.05])
    # hidden numbers: the full ranges of TARGET.md. An element that carries a tone of at least
    # 1.3 mm needs (n - 1) tan(18 deg) L >= 1.3 with L <= 236, so n >= 1.017; below that it is
    # outside the class whatever the rest.
    tilt = np.tan(np.deg2rad(2))
    lo = np.r_[lo, 1.017, 1.0, 1.017, 20.0, 0.5, -tilt, -tilt]
    hi = np.r_[hi, 1.55, 1.55, 1.55, 200.0, 15.0, tilt, tilt]
    return lo, hi


RIGOROUS = False
TAU = None


def main():
    global RIGOROUS, TAU
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    global EPS
    mode = sys.argv[2] if len(sys.argv) > 2 else "sampled"
    if len(sys.argv) > 3:
        EPS = float(sys.argv[3]) / 1000.0              # tolerance in um on the command line
    print("tolerance %.1f um, mode %s" % (1000 * EPS, mode), flush=True)
    RIGOROUS = mode == "rigorous"
    hybrid = mode == "hybrid"
    TAU = enclosure.tau_of(TIMES, cr.TC)
    tag = {"rigorous": "_rigorous", "hybrid": "_hybrid"}.get(mode, "") + ("_%g" % (1000 * EPS) if len(sys.argv) > 3 else "")
    proved_lo, proved_hi, proved_v, class_lo, class_hi = [], [], [], [], []
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
    lo, hi = initial_box()
    print("initial box:", ", ".join("%s [%.5g, %.5g]" % (n, a, b) for n, a, b in zip(NAMES, lo, hi)), flush=True)
    heap = [Box(lo, hi)]
    start = time.perf_counter()
    stats = dict(examined=0, excluded_bound=0, excluded_empty=0, excluded_class=0, split=0, found=None,
                 rigorous_checks=0, rigorous_failed=0)
    costs, margins = [], []
    best_true = (np.inf, None)
    last = start
    while heap:
        if time.perf_counter() - start > 60 * minutes:
            break
        box = heapq.heappop(heap)
        stats["examined"] += 1
        (w1_lo, w1_hi), (w3_lo, w3_hi) = wedge_bounds(box.lo, box.hi)
        if w1_lo > TAN18 * (1 + 1e-9) or w3_lo > TAN18 * (1 + 1e-9):
            stats["excluded_class"] += 1
            class_lo.append(box.lo)
            class_hi.append(box.hi)
            continue
        use_rig = RIGOROUS or box.rig
        if use_rig:
            y0 = 0.5 * (box.lo + box.hi)
            half = enclosure.up(np.maximum(enclosure.up(y0 - box.lo), enclosure.up(box.hi - y0)))
            try:
                y0, f0, jac, s = enclosure.taylor_linearise(box.lo, box.hi, TAU)
            except ArithmeticError:
                f0, jac, s = spot(y0), jacobian(y0, box.hi - box.lo), np.inf
            axis = axis_errors(y0, spot(y0), jac, half)
        else:
            y0 = 0.5 * (box.lo + box.hi)
            half = 0.5 * (box.hi - box.lo)
            f0 = spot(y0)
            jac = jacobian(y0, box.hi - box.lo)
            s, axis = remainder(y0, f0, jac, half)
        r = DATA - f0
        if np.all(np.isfinite(s)):
            out = lp_bound(r, jac, half, s)
        else:
            out = None
        if out is not None:
            v, d, mu, lam1, lam2 = out
            if use_rig:
                v = enclosure.lower_bound(DATA, f0, jac, s, half, lam1, lam2)
            for trial in (y0 + d, y0):
                value = float(np.max(np.abs(spot(trial) - DATA)))
                x = raw(trial)
                inside = (np.all(np.abs(x[3:6]) <= TAN18) and cr.physical(x))
                if inside and value < best_true[0]:
                    best_true = (value, trial.copy())
                if inside and value <= EPS:
                    stats["found"] = dict(error_um=1000 * value, y=trial.tolist(), x=x.tolist())
                    break
            if stats["found"]:
                break
            if v > EPS and hybrid and not use_rig and box.wait > 0:
                v = box.parent_v                                  # a recent check failed: split first
            elif v > EPS and hybrid and not use_rig:
                # the sampled bound would exclude the box: prove it, or split it
                stats["rigorous_checks"] += 1
                vr = None
                try:
                    y0r, f0r, jacr, sr = enclosure.taylor_linearise(box.lo, box.hi, TAU)
                    halfr = enclosure.up(np.maximum(enclosure.up(y0r - box.lo), enclosure.up(box.hi - y0r)))
                    outr = lp_bound(DATA - f0r, jacr, halfr, sr)
                    if outr is not None:
                        vr = enclosure.lower_bound(DATA, f0r, jacr, sr, halfr, outr[3], outr[4])
                except ArithmeticError:
                    vr = None
                if vr is not None and vr > EPS:
                    v = vr
                else:
                    stats["rigorous_failed"] += 1
                    v = vr if vr is not None else box.parent_v       # not proved: split below
                    box.wait = 4                                      # children check again after three more splits
            if v > EPS:
                stats["excluded_bound"] += 1
                margins.append(v - EPS)
                costs.append(tone_cost(mu))
                proved_lo.append(box.lo)
                proved_hi.append(box.hi)
                proved_v.append(v)
                continue
            shrunk = None
            if use_rig:
                from rigor import Iv
                shrunk = tighten_rigorous(Iv(DATA) - Iv(f0), jac, half, s, y0, box.lo, box.hi)
                if shrunk is None:
                    stats["excluded_empty"] += 1
                    proved_lo.append(box.lo)
                    proved_hi.append(box.hi)
                    proved_v.append(np.inf)
                    continue
            elif not hybrid:
                shrunk = tighten(r, jac, half, s, y0, box.lo, box.hi)
                if shrunk is None:
                    stats["excluded_empty"] += 1
                    continue
            if shrunk is not None:
                lo2, hi2 = shrunk
                if np.max((box.hi - box.lo - (hi2 - lo2)) / (box.hi - box.lo)) > 0.2:
                    heapq.heappush(heap, Box(lo2, hi2, box.depth + 1, v, rig=use_rig))   # re-examine the shrunk box
                    continue
        else:
            v = box.parent_v
        i = int(np.argmax(axis))
        mid = y0[i]
        left_hi, right_lo = box.hi.copy(), box.lo.copy()
        left_hi[i], right_lo[i] = mid, mid
        wait = max(box.wait - 1, 0)
        heapq.heappush(heap, Box(box.lo.copy(), left_hi, box.depth + 1, v, rig=box.rig, wait=wait))
        heapq.heappush(heap, Box(right_lo, box.hi.copy(), box.depth + 1, v, rig=box.rig, wait=wait))
        stats["split"] += 1
        if time.perf_counter() - last > 30:
            last = time.perf_counter()
            lowest = heap[0].parent_v if heap else float("nan")
            print("%6.0f s  examined %6d  open %6d  excluded %d (bound %d, empty %d, class %d)  rigorous checks %d failed %d  best true %.1f um"
                  % (last - start, stats["examined"], len(heap), stats["excluded_bound"] + stats["excluded_empty"] + stats["excluded_class"],
                     stats["excluded_bound"], stats["excluded_empty"], stats["excluded_class"], stats["rigorous_checks"],
                     stats["rigorous_failed"], 1000 * best_true[0]), flush=True)
    stats["open"] = len(heap)
    stats["seconds"] = round(time.perf_counter() - start, 1)
    stats["lowest_open_bound_um"] = 1000 * min((b.parent_v for b in heap), default=np.nan)
    stats["best_true_um"] = 1000 * best_true[0]
    if costs:
        afford = np.array(margins) / np.maximum(np.array(costs), 1e-12)
        stats["element2_tone_affordable_um"] = dict(min=1000 * float(afford.min()), median=1000 * float(np.median(afford)))
        stats["tone_cost"] = dict(min=float(np.min(costs)), median=float(np.median(costs)), max=float(np.max(costs)))
    print(json.dumps(stats, indent=1), flush=True)
    (HERE / ("local_search%s_results.json" % tag)).write_text(json.dumps(stats, indent=1), encoding="utf-8")
    if mode in ("rigorous", "hybrid"):
        np.savez_compressed(HERE / ("local_search%s_leaves.npz" % tag), proved_lo=np.array(proved_lo), proved_hi=np.array(proved_hi),
                            proved_v=np.array(proved_v), class_lo=np.array(class_lo), class_hi=np.array(class_hi),
                            initial_lo=lo, initial_hi=hi, open=len(heap))


if __name__ == "__main__":
    main()
