"""Whole-field speed guarantee for the 2026-11-22 controller.  Statement and proof: CONTROLLER.md.

Zones by target radius r (native radius R):
  r <= r_t1          director zone: shaft 1 = g(t), shafts 2,3 = exact two-shaft inverse for the target
  r_t1 <= r <= r_t2  taper: director blended onto the outer section's shaft-1 angle
  r >= r_t2          outer section with rim compression (memoryless)

Director.  Reference G(z) = theta + c(r), the outer section's shaft-1 angle (affine in r
below r_cmin).  The raw director moves at rate omega_r toward G along its current
direction, reverses when the remaining angle exceeds pi + hyst, and follows G once it
has caught up.  g is the trailing average of the raw director over `window` seconds.
Envelope: remaining angle <= E(r), E = pi + hyst up to r_a, then E' = -(sqrt((omega_r/V)^2
- 1/r^2) - C1), C1 >= |c'|.  So |G - g| <= E(r) + omega_r*window/2 (mod 2 pi).

The checks below bound every shaft rate and acceleration in every zone with rational or
outward dyadic arithmetic.  Run from the repository root:
    python -B research/full18/tracking_boundary_2026_11_22/whole_field.py
"""
from fractions import Fraction as Q
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import outer_cert as oc              # noqa: E402
import outer_zone as oz              # noqa: E402
import pair_zone as pz               # noqa: E402
from outer_cert import CTX, game, magnitude   # noqa: E402

PI = CTX.pi()
PI_LO, PI_HI = PI.lower, PI.upper
A = Q(1)
OMEGA, GAMMA, EPS = Q(2, 5), Q(1), Q(1, 100)


# ---------------------------------------------------------------- rigorous angles
def _atan_unit(s, terms=26):
    s = Q(s)
    a = abs(s)
    if a > Q(1, 2):
        raise ValueError("argument outside the series chart")
    total, power, sums = Q(0), a, []
    for k in range(terms):
        total += (-1) ** k * power / (2 * k + 1)
        sums.append(total)
        power *= a * a
    lo, hi = min(sums[-2:]), max(sums[-2:])
    return (lo, hi) if s >= 0 else (-hi, -lo)


def _atan_pos(t):
    if t <= Q(2, 5):
        return _atan_unit(t)
    if t <= Q(5, 2):
        lo, hi = _atan_unit((t - 1) / (t + 1))
        return PI_LO / 4 + lo, PI_HI / 4 + hi
    lo, hi = _atan_unit(1 / t)
    return PI_LO / 2 - hi, PI_HI / 2 - lo


def _coarse(v, up, grid=1 << 40):
    n = v.numerator * grid // v.denominator
    return Q(n + 1, grid) if up else Q(n, grid)


def atan2_bounds(y, x):
    """Enclosure of atan2(y, x) in (-pi, pi], inputs rational, not both zero."""
    if x == 0:
        return (PI_LO / 2, PI_HI / 2) if y > 0 else (-PI_HI / 2, -PI_LO / 2)
    lo, hi = _atan_pos(_coarse(abs(y) / abs(x), False)), _atan_pos(_coarse(abs(y) / abs(x), True))
    lo, hi = lo[0], hi[1]
    if x > 0:
        return (lo, hi) if y >= 0 else (-hi, -lo)
    return (PI_LO - hi, PI_HI - lo) if y >= 0 else (-PI_HI + lo, -PI_LO + hi)


def box_polar(box):
    """(r2min, r2max, angle interval or None if the box contains the origin)."""
    xlo, xhi, ylo, yhi = box
    dx = max(Q(0), xlo, -xhi)
    dy = max(Q(0), ylo, -yhi)
    r2min = dx * dx + dy * dy
    r2max = max(xlo * xlo, xhi * xhi) + max(ylo * ylo, yhi * yhi)
    if r2min == 0:
        return r2min, r2max, None
    cx, cy = (xlo + xhi) / 2, (ylo + yhi) / 2
    base = atan2_bounds(cy, cx)
    rel_lo = rel_hi = Q(0)
    for px in (xlo, xhi):
        for py in (ylo, yhi):
            dot, cross = cx * px + cy * py, cx * py - cy * px
            if dot <= 0:
                return r2min, r2max, None
            a = atan2_bounds(cross, dot)
            rel_lo, rel_hi = min(rel_lo, a[0]), max(rel_hi, a[1])
    return r2min, r2max, (base[0] + rel_lo, base[1] + rel_hi)


def window_hit(ang, lo, hi):
    """Can a polar angle in `ang` equal an angle in [lo, hi] modulo 2 pi?"""
    if ang is None or hi - lo >= 2 * PI_LO:
        return True
    for k in range(-2, 3):
        a = ang[0] + 2 * k * (PI_LO if k >= 0 else PI_HI)
        b = ang[1] + 2 * k * (PI_HI if k >= 0 else PI_LO)
        if a <= hi and b >= lo:
            return True
    return False


def cos_bounds(alpha):
    """Enclosure of cos(alpha) for a rational |alpha| <= 8 (two double-angle steps)."""
    c4, _ = oc.cos_sin(Q(alpha) / 4, 0)
    c2 = c4 * c4 * 2 - 1
    c = c2 * c2 * 2 - 1
    return max(c.lower, Q(-1)), min(c.upper, Q(1))


def _contains(lo, hi, base):
    """Could the window [lo, hi] contain base + 2 pi k?  base is 0 or pi (enclosed)."""
    for k in range(-3, 4):
        m = 2 * k + (1 if base else 0)
        a, b = (m * PI_LO, m * PI_HI) if m >= 0 else (m * PI_HI, m * PI_LO)
        if lo <= b and hi >= a:
            return True
    return False


def cos_range(lo, hi):
    """Bounds for cos over the angle window [lo, hi]."""
    ends = [cos_bounds(lo), cos_bounds(hi)]
    cmin = Q(-1) if _contains(lo, hi, True) else min(e[0] for e in ends)
    cmax = Q(1) if _contains(lo, hi, False) else max(e[1] for e in ends)
    return cmin, cmax


# ---------------------------------------------------------------- envelope
def envelope(V, omega_r, C1, hyst, radii):
    """Upper bounds for E at the given increasing radii."""
    ratio2 = (omega_r / V) ** 2
    if ratio2 <= C1 * C1:
        raise ArithmeticError("the director is too slow to follow the reference")
    r_a = 1 / game.sqrt_bounds(ratio2 - C1 * C1)[0]
    E0 = PI_HI + hyst
    out, integral, prev = [], Q(0), None
    for r in radii:
        if r > r_a:
            start = r_a if prev is None or prev < r_a else prev
            # eta is increasing in s: lower Riemann sum on a fine subgrid
            n = 8
            for i in range(n):
                s = start + (r - start) * i / n
                eta = game.sqrt_bounds(ratio2 - 1 / (s * s))[0] - C1 if s * s * ratio2 > 1 else Q(0)
                integral += max(eta, Q(0)) * (r - start) / n
        prev = r
        out.append(max(Q(0), E0 - integral))
    return out, r_a


# ---------------------------------------------------------------- the certificate
DESIGN = dict(V=Q(11, 100), omega_r=Q(9, 50), window=Q(3, 2), hyst=Q(3, 10),
              r_cmin=Q(17, 5), r_t1=Q(79, 20), r_t2=Q(9, 2), band=Q(1, 10))
REGION = dict(r1=Q(47, 10), cx=Q(4924, 1000), r2=Q(39, 5), xmax=Q(7, 2))


class WholeField:
    def __init__(self, leaf=Q(1, 80), verbose=True):
        t = time.time()
        self.profile = oc.Profile(**oz.PROFILE)
        self.outer = oz.Outer(self.profile, Q(176, 100))
        self.R = self.outer.R
        if verbose:
            print(f"outer sweep: {len(self.outer.cells)} cells, {time.time() - t:.0f} s", flush=True)
        t = time.time()
        self.region = pz.Region(**REGION)
        self.cover = pz.cover(self.region, leaf=leaf)
        self.leaves = [(box_polar(box), rec) for box, rec in self.cover["leaves"]]
        if verbose:
            print(f"two-shaft cover: {len(self.leaves)} leaves on the director sheet, "
                  f"{self.cover['visited']} cells visited, {time.time() - t:.0f} s", flush=True)

    # signed enclosure of c and c' at one radius (profile vanishes there)
    def lock_point(self, r):
        for c in self.outer.cells:
            if c.rho[0] <= r <= c.rho[1]:
                slope = (c.dbeta * (-1) + 1) * (-(1 / c.dY))
                return (c.lo - c.beta.upper, c.hi - c.beta.lower), (slope.lower, slope.upper)
        raise ArithmeticError("radius outside the tau sweep")

    def c_range(self, r1, r2, r_cmin, c0, s0):
        lo = hi = None
        if r2 > r_cmin:
            d = self.outer.lock(max(r1, r_cmin), r2)
            lo, hi = d["c_lo"], d["c_hi"]
        if r1 < r_cmin:
            vals = [c0[i] + s * (r - r_cmin) for i in range(2) for s in s0 for r in (r1, min(r2, r_cmin))]
            lo = min(vals) if lo is None else min(lo, min(vals))
            hi = max(vals) if hi is None else max(hi, max(vals))
        return lo, hi

    def inside(self, r1, r2, a_lo, a_hi):
        """Is {r e^{i a}: r1 <= r <= r2, a_lo <= a <= a_hi} inside the certified region?"""
        reg = self.region
        if r2 > reg.r1:
            return False
        if a_hi - a_lo >= 2 * PI_LO:
            cmin, cmax = Q(-1), Q(1)
        else:
            cmin, cmax = cos_range(a_lo, a_hi)
        if r2 * max(cmax, Q(0)) > reg.xmax:
            return False
        return all(r * r + reg.cx ** 2 - 2 * r * reg.cx * cmin <= reg.r2 ** 2 for r in (r1, r2))

    def select(self, r1, r2, a_lo, a_hi):
        if not self.inside(r1, r2, a_lo, a_hi):
            raise ArithmeticError(f"used region leaves the certified two-shaft region near r = {float(r2):.2f}")
        out = []
        for (r2min, r2max, ang), rec in self.leaves:
            if r2min <= r2 * r2 and r2max >= r1 * r1 and window_hit(ang, a_lo, a_hi):
                out.append(rec)
        return out

    def check(self, V, omega_r, window, hyst, r_cmin, r_t1, r_t2, band, verbose=False):
        V, omega_r, window, hyst, r_cmin, r_t1, r_t2, band = map(Q, (V, omega_r, window, hyst, r_cmin, r_t1, r_t2, band))
        rep = dict(V=V)
        depth_t2 = self.R.upper - r_t2
        if depth_t2 < self.profile.x2 + Q(1, 2) or r_t2 + Q(1, 5) > self.region.r1:
            raise ArithmeticError("taper must lie where the rim profile vanishes and inside the two-shaft region")
        # --- reference: |c'| on the pursuit and lock range, value and slope at r_cmin
        lock = self.outer.lock(r_cmin, r_t2 + V * window)
        C1 = lock["d1"]
        c0, s0 = self.lock_point(r_cmin)
        # --- envelope on band edges
        nb = int(r_t1 / band) + (0 if (r_t1 / band).denominator == 1 else 1)
        edges = [min(k * band, r_t1) for k in range(nb + 1)]
        E, r_a = envelope(V, omega_r, C1, hyst, edges)
        r_lock = next((edges[k] for k in range(len(edges)) if E[k] == 0), None)
        if r_lock is None or r_t1 - V * window < r_lock:
            raise ArithmeticError("the director is not locked a full averaging window before the taper")
        rep.update(pursuit_free_radius=r_a, lock_radius=r_lock, C1=C1)
        lag = omega_r * window / 2
        gdd = 2 * omega_r / window
        worst = dict(rate=omega_r, acc=gdd)          # the director itself
        rows = []
        for k in range(nb):
            r1, r2 = edges[k], edges[k + 1]
            if r1 == r2:
                continue
            lo, hi = self.c_range(r1, r2, r_cmin, c0, s0)
            if r1 - V * window >= r_lock:            # the whole averaging window is locked
                rmin = r1 - V * window
                K = game.sqrt_bounds(1 / (rmin * rmin) + C1 * C1)[1]
                K2 = 1 / (rmin * rmin) + max(lock["d2"], C1 / rmin)
                g1 = K * V
                g2 = min(2 * K * V / window, K * A + K2 * V * V)
                M = K * V * window / 2
            else:
                g1, g2, M = omega_r, gdd, E[k] + lag
            recs = self.select(r1, r2, -hi - M, -lo + M)
            if not recs:
                raise ArithmeticError("no leaf covers a used band")
            rate = acc = Q(0)
            for rec in recs:
                for gz, Qg, Hn, Qzg, Qgg in rec:
                    rate = max(rate, gz * V + Qg * g1)
                    acc = max(acc, gz * A + Qg * g2 + Hn * V * V + 2 * Qzg * V * g1 + Qgg * g1 * g1)
            rows.append((r1, r2, M, len(recs), rate, acc))
            worst["rate"], worst["acc"] = max(worst["rate"], rate), max(worst["acc"], acc)
        rep.update(director_zone_rate=worst["rate"], director_zone_acc=worst["acc"])
        # --- taper
        width = r_t2 - r_t1
        chi1, chi2 = Q(3, 2) / width, 6 / (width * width)
        rmin = r_t1 - V * window
        K = game.sqrt_bounds(1 / (rmin * rmin) + C1 * C1)[1]
        K2 = 1 / (rmin * rmin) + max(lock["d2"], C1 / rmin)
        D = K * V * window / 2
        gc1 = K * V + chi1 * V * D
        gc2 = (K * A + K2 * V * V) + 4 * chi1 * K * V * V + (chi2 * V * V + chi1 * (A + V * V / r_t1)) * D
        lo, hi = self.c_range(r_t1, r_t2, r_cmin, c0, s0)
        recs = self.select(r_t1, r_t2, -hi - D, -lo + D)
        if not recs:
            raise ArithmeticError("no leaf covers the taper")
        t_rate, t_acc = gc1, gc2
        for rec in recs:
            for gz, Qg, Hn, Qzg, Qgg in rec:
                t_rate = max(t_rate, gz * V + Qg * gc1)
                t_acc = max(t_acc, gz * A + Qg * gc2 + Hn * V * V + 2 * Qzg * V * gc1 + Qgg * gc1 * gc1)
        rep.update(taper_rate=t_rate, taper_acc=t_acc, taper_director_rate=gc1, taper_director_acc=gc2,
                   taper_misalignment=D)
        # --- outer zone, and the lock must hold there too
        out = self.outer.demands(V, depth_t2)
        rep.update(outer_rate=out["rate"], outer_acc=out["acc"])
        if out["rate"] > omega_r:
            raise ArithmeticError("the reference outruns the raw director in the outer zone")
        err, slope = self.outer.error_bound()
        rep.update(spot_error=err, profile_slope=slope)
        rep["rate"] = max(worst["rate"], t_rate, out["rate"])
        rep["acc"] = max(worst["acc"], t_acc, out["acc"])
        rep["ok"] = bool(rep["rate"] <= OMEGA and rep["acc"] <= GAMMA and err < EPS and slope > 0)
        if verbose:
            for r1, r2, M, n, rate, acc in rows:
                print(f"   r in [{float(r1):.2f},{float(r2):.2f}] misalign<= {float(M):.3f} leaves {n:5d} "
                      f"rate<= {float(rate):.4f} acc<= {float(acc):.4f}", flush=True)
        return rep


def show(rep):
    return {k: (float(v) if isinstance(v, Q) else v) for k, v in rep.items()}


def outward(v, up, places=8):
    """Decimal string rounded up (bounds from above) or down (bounds from below)."""
    scale = 10 ** places
    n = v * scale
    n = n.__ceil__() if up else n.__floor__()
    digits = f"{abs(n):0{places + 1}d}"
    return ("-" if n < 0 else "") + digits[:-places] + "." + digits[-places:]


if __name__ == "__main__":
    wf = WholeField()
    rep = wf.check(**DESIGN, verbose="--bands" in sys.argv)
    lower = {"profile_slope", "pursuit_free_radius", "V"}
    out = {k: (outward(v, k not in lower) if isinstance(v, Q) else v) for k, v in rep.items()}
    out["design"] = {k: str(v) for k, v in DESIGN.items()}
    out["profile"] = {k: str(v) for k, v in oz.PROFILE.items()}
    out["two_shaft_region"] = {k: str(v) for k, v in REGION.items()}
    out["leaves"] = len(wf.leaves)
    text = json.dumps(out, indent=2)
    print(text)
    (HERE / "whole_field_report.json").write_text(text + chr(10))
    if not rep["ok"]:
        raise SystemExit("the design does not certify")
