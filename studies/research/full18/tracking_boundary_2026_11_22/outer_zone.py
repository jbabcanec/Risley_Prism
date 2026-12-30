"""Certified shaft demands of the outer (memoryless) zone, including the rim.

For a target at depth x below the native rim and bearing theta the shafts are
    q_j = theta - beta(tau) + u_j * tau,      tau = T(x) = Y^{-1}(x + e(x)).
With polar target velocity (v_r, v_t) and acceleration (a_r, a_t), radius r = R - x:
    dq_j/dt   = v_t/r + (u_j - beta') T' (-v_r)
    d2q_j/dt2 = a_t/r - 2 v_r v_t/r^2 + (u_j - beta') [ -T'(a_r + v_t^2/r) + T'' v_r^2 ] - beta'' T'^2 v_r^2
so, with |a| <= A, |v| <= V and v_r^2 <= w(x) := min(V^2, 2 A x),
    |d2q_j/dt2| <= A sqrt(1/r^2 + W_j^2 T'^2) + 2 sqrt(w) V / r^2 + W_j (|T'| V^2/r + |T''| w) + |beta''| T'^2 w
    |dq_j/dt|   <= V/r + W_j |T'| sqrt(w),                      W_j = |u_j - beta'|.
T' = (1 + e')/Y',  T'' = e''/Y' - (1 + e')^2 Y''/Y'^3.

The bound v_r^2 <= 2 A x holds for every admissible target: its radial acceleration is at
least -A, it starts at rest and it never leaves the disk of radius R.
"""
from fractions import Fraction as Q

import outer_cert as oc
from outer_cert import CTX, iv, magnitude, game

A = Q(1)


def tau_grid(tau_first, tau_last, rel=Q(1, 1000), abs_step=Q(1, 500)):
    """Edges from tau_first to tau_last: geometric steps while they are below abs_step."""
    edges = [Q(tau_first)]
    while edges[-1] < tau_last:
        step = min(edges[-1] * rel, abs_step)
        edges.append(min(edges[-1] + step, Q(tau_last)))
    return edges


def sqrt_up(x):
    return game.sqrt_bounds(x)[1]


class Outer:
    def __init__(self, profile, tau_last):
        self.profile = profile
        self.R = oc.native_radius()
        e0 = profile.eval(0, 0)[0]
        if e0.lower < 0:
            raise ArithmeticError("the profile must start with the beam inside the field")
        # first cell must start at or below T(0) = Y^{-1}(e(0)); depth ~ 4.85 tau^2 near the rim
        tau0 = game.sqrt_bounds(e0.lower / 5)[0]
        self.cells = oc.sweep(tau_grid(tau0, tau_last), self.R)
        if self.cells[0].depth_hi > e0.lower:
            # make sure the sweep starts below the first used depth
            first = self.cells[0]
            if first.depth_lo > e0.lower:
                raise ArithmeticError("tau grid starts above the innermost beam depth")
        self._ranges = {}

    def x_range(self, k):
        """Target depths whose beam depth x + e(x) can fall in tau cell k (cached)."""
        if k not in self._ranges:
            c = self.cells[k]
            self._ranges[k] = (self.profile.invert(c.depth_lo, upper=False), self.profile.invert(c.depth_hi, upper=True))
        return self._ranges[k]

    def demands(self, V, depth_max):
        """Largest rate and acceleration bound over target depths in [0, depth_max]."""
        V = Q(V)
        worst_rate, worst_acc, where = Q(0), Q(0), None
        prof = self.profile
        covered_to = None
        first_depth = prof.xi_bounds(Q(0))[0]
        for k, c in enumerate(self.cells):
            # target depths x whose beam depth x + e(x) can fall in this cell
            if c.depth_hi < first_depth:
                continue
            x_lo, x_hi = self.x_range(k)
            if x_lo > depth_max:
                break
            x_hi = min(x_hi, Q(depth_max) + Q(1, 1000))
            covered_to = x_hi
            e, de, dde = prof.eval(x_lo, x_hi)
            one = de + 1
            if one.lower <= 0:
                raise ArithmeticError("x + e(x) is not increasing")
            Tp = one / c.dY
            Tpp = dde / c.dY - one * one * c.ddY / (c.dY * c.dY * c.dY)
            r_lo = self.R.lower - x_hi
            if r_lo <= 0:
                raise ArithmeticError("depth range reaches the axis")
            w = min(V * V, 2 * A * x_hi)
            sw = sqrt_up(w)
            tp, tpp = magnitude(Tp), magnitude(Tpp)
            for uj in oc.U:
                W = magnitude(c.dbeta * (-1) + uj)
                acc = (A * sqrt_up(1 / (r_lo * r_lo) + W * W * tp * tp) + 2 * sw * V / (r_lo * r_lo)
                       + W * (tp * V * V / r_lo + tpp * w) + magnitude(c.ddbeta) * tp * tp * w)
                rate = V / r_lo + W * tp * sw
                if acc > worst_acc:
                    worst_acc, where = acc, (c.lo, x_lo, x_hi)
                worst_rate = max(worst_rate, rate)
        if covered_to is None or covered_to < depth_max:
            raise ArithmeticError("the tau sweep does not reach the requested depth")
        return dict(rate=worst_rate, acc=worst_acc, acc_at=where)

    def error_bound(self, step=Q(1, 50000)):
        """Rigorous bound for sup |e| and inf (1 + e')."""
        prof = self.profile
        worst, slope = Q(0), None
        x = Q(0)
        end = prof.x2
        while x < end:
            nxt = min(x + (step if x < prof.xJ + prof.d else Q(1, 100)), end)
            e, de, _ = prof.eval(x, nxt)
            worst = max(worst, magnitude(e))
            slope = (de.lower + 1) if slope is None else min(slope, de.lower + 1)
            x = nxt
        return worst, slope

    def lock(self, r_lo, r_hi):
        """Director data on r in [r_lo, r_hi], where e = 0: c = tau - beta, its derivatives in r."""
        prof = self.profile
        if self.R.upper - r_hi < prof.x2:
            raise ArithmeticError("the lock zone must lie where the profile vanishes")
        c_lo = c_hi = None
        d1 = d2 = Q(0)
        dtau = Q(0)
        seen = False
        for c in self.cells:
            rho_lo, rho_hi = c.rho
            if rho_hi < r_lo or rho_lo > r_hi:
                continue
            seen = True
            tr = -1 / c.dY                                   # d tau / d r
            trr = -(c.ddY) / (c.dY * c.dY * c.dY)
            one = c.dbeta * (-1) + 1
            cg1 = one * tr
            cg2 = one * trr - c.ddbeta * tr * tr
            lo = c.lo - c.beta.upper
            hi = c.hi - c.beta.lower
            c_lo = lo if c_lo is None else min(c_lo, lo)
            c_hi = hi if c_hi is None else max(c_hi, hi)
            d1, d2 = max(d1, magnitude(cg1)), max(d2, magnitude(cg2))
            dtau = max(dtau, magnitude(tr))
        if not seen:
            raise ArithmeticError("no tau cell meets the requested radius range")
        return dict(c_lo=c_lo, c_hi=c_hi, d1=d1, d2=d2, dtau=dtau)


PROFILE = dict(p0=Q(99, 1000), gd=Q(107, 50), c0=Q(193, 100000), L=Q(169, 10000), xJ=Q(89, 1000),
               d=Q(1, 100), x1=Q(3, 2), x2=Q(19, 5))


if __name__ == "__main__":
    import time
    t = time.time()
    prof = oc.Profile(**PROFILE)
    out = Outer(prof, Q(176, 100))
    print("cells", len(out.cells), "sweep seconds", round(time.time() - t, 1), flush=True)
    err, slope = out.error_bound()
    print("sup |e| <=", float(err), "  inf(1 + e') >=", float(slope), flush=True)
    for V in (Q(11, 100), Q(12, 100)):
        t = time.time()
        d = out.demands(V, Q(95, 10))
        print("V =", float(V), "rate <=", float(d["rate"]), "acc <=", float(d["acc"]),
              "worst near tau", float(d["acc_at"][0]), "x in", [float(v) for v in d["acc_at"][1:]], round(time.time() - t, 1), "s", flush=True)
    lk = out.lock(Q(26, 10), Q(44, 10))
    print("lock zone 2.6..4.4:", {k: float(v) for k, v in lk.items()})
