"""Checks of airtight_joint.py against 50-digit arithmetic and against known settings.

1. Phase tables: exp(i w tau_j) at the exact sample positions lies within the stated radius of
   the middle.
2. Columns: every sampled entry of the exact columns of Lemma 13 lies within the stated radius
   of its middle; the bounds on the coefficients and on the remainder v are not below their
   floating point counterparts.
3. Inner products: the bounds used in Lemmas 14 and 15 against 50-digit sums over the exact
   columns, for random vectors.
4. Disks: the claimed disk contains the disk that Lemma 16 gives in exact arithmetic for the
   same rows.
5. Mode constants: not below joint.mode_constants, and within 1e-9 relative of them.
6. Known settings (three wedges with a close pair, and two wedges), errors of full size +-eps on
   every coordinate: at every level the cell of the setting is kept, its disks contain the true
   total tones and the true constant, the forced-rotor step never loses a rotor, the final cells
   contain the setting, and one of the boxes contains it.
7. Two-wedge boxes (one element flat, classes PAIR and NOTE) with a class setting inside, against
   50-digit arithmetic: the (g, d) cut keeps the setting, the linear model of Lemma 22 and the
   class rows hold for it, the lower bound does not exceed its true error, and one round of
   tightening at a tolerance that the setting meets keeps it. (Added after the cut was found to
   empty every two-wedge box: the size of a zero tone was enclosed by an interval with a positive
   upper end and then read as a tone.)

    python -B test_airtight_joint.py [COUNT]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import sys

import mpmath as mp
import numpy as np

import airtight_joint as aj
import certified
import chart
import joint
import model
import rigor
import airtight
from evidence_close import draw_close
from evidence_two import draw_pair
from test_airtight import M, mp_chart
from test_cells import total_tones
from test_rigor import mp_trace

mp.mp.dps = 50
EPS = 0.010
FAIL = []


def check(ok, text):
    if not ok:
        FAIL.append(text)
        print("FAIL", text, flush=True)


def exact_tau(clock):
    tc, half = mp.mpf(float(clock.tc)), mp.mpf(float(clock.half))
    return [(mp.mpf(float(t)) - tc) / half for t in clock.t]


def exact_column(kind, w, tau_j, mode=None):
    """Entry of an exact column of Lemma 13. kind: 0 constant, 1 tone, 2 first, 3 second derivative, 4 combination."""
    if kind == 0:
        return mp.mpc(1)
    if kind == 4:
        return mp.expj(sum(int(k) * mp.mpf(float(v)) for k, v in zip(mode, w)) * tau_j)
    e = mp.expj(mp.mpf(float(w)) * tau_j)
    return e if kind == 1 else (mp.mpc(0, 1) * tau_j * e if kind == 2 else -tau_j * tau_j * e / 2)


def column_list(stage, centre, sharp):
    """(kind, speed or speeds, mode) for every column, in the order of Columns."""
    w = stage.wedges
    out = [(0, None, None)]
    for kind in (1, 2, 3):
        out += [(kind, centre[i], None) for i in range(w)]
    if sharp:
        out += [(4, centre, mode) for mode in stage.mc["modes"]]
    return out


def make_stage(cls, rng):
    if cls.get("wedges", 3) == 2:
        t, data, th, gap = draw_pair(rng, 5)
    else:
        t, data, th, gap, kind = draw_close(rng)
    clock = certified.Clock(t)
    tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
    z = data[:, 0] + 1j * data[:, 1]
    return aj.AirJoint(clock, tau, z, EPS, cls), clock, th, t


def numeric_checks(cls, rng, label):
    stage, clock, th, t = make_stage(cls, rng)
    tau = exact_tau(clock)
    n, w = stage.n, stage.wedges
    # 1. phase table
    ws = np.r_[0.0, rng.uniform(-stage.w_cap, stage.w_cap, 5), stage.w_cap]
    cm, sm, rho = stage.table(ws)
    worst = 0.0
    for a, wv in enumerate(ws):
        for j in rng.choice(n, 25, replace=False):
            dev = abs(mp.expj(mp.mpf(float(wv)) * tau[j]) - mp.mpc(float(cm[a, j]), float(sm[a, j])))
            worst = max(worst, float(dev))
            check(dev <= rho, "%s: phase table entry outside its radius" % label)
    print("%s: phase table, 175 entries: largest distance %.2e, stated radius %.2e" % (label, worst, rho), flush=True)
    # reference constants in floating point
    ref = joint.Joint(clock, stage.z, EPS, cls)
    check(stage.A >= ref.A and stage.A <= ref.A * (1 + 1e-9), "%s: A" % label)
    check(stage.A_lo <= ref.A_lo and stage.A_lo >= ref.A_lo * (1 - 1e-9), "%s: A_lo" % label)
    check(stage.cmax >= ref.cmax and stage.cmax <= ref.cmax * (1 + 1e-9), "%s: cmax" % label)
    # 5. mode constants
    fmc = joint.mode_constants(cls)
    order = {tuple(int(v) for v in k): i for i, k in enumerate(fmc["modes"])}
    for k, bound in zip(stage.mc["modes"], stage.mc["rho"]):
        want = fmc["rho"][order[tuple(int(v) for v in k)]] / (1 + 1e-12)
        check(bound >= want * (1 - 1e-15) and bound <= want * (1 + 1e-9), "%s: mode bound %s" % (label, k))
    check(stage.mc["rest"] >= fmc["rest"] - 2e-12 and stage.mc["rest"] <= fmc["rest"] * (1 + 1e-9), "%s: rest" % label)
    for level in (0, 3, joint.LEVELS):
        h = joint.H0 / 2 ** level
        kmax = int(stage.w_cap / (2 * h))
        keys = np.sort(rng.integers(-kmax, kmax, (3, w)) * 2 + (1 if level else 0), axis=1)
        table = (np.unique(keys),) + stage.table(np.unique(keys) * h)
        for sharp in (False, True):
            col = stage.columns(keys, h, sharp, table)
            fcols, fnoise = ref.columns(keys * h, h, sharp)
            check(col.noise >= fnoise - joint.NUM - 3e-12 and col.noise <= fnoise + 1e-9,      # the float value carries 1e-9 and 1e-12 of slack
                   "%s: noise %s %s" % (label, level, sharp))
            # 2. sampled column entries
            worst = 0.0
            for m in range(len(keys)):
                names = column_list(stage, keys[m] * h, sharp)
                for k in rng.choice(len(names), min(len(names), 8), replace=False):
                    for j in rng.choice(n, 6, replace=False):
                        kind, speed, mode = names[k]
                        dev = abs(exact_column(kind, speed, tau[j], mode) - mp.mpc(float(col.br[m, k, j]), float(col.bi[m, k, j])))
                        worst = max(worst, float(dev) / max(col.rho[k], 1e-300) if col.rho[k] > 0 else float(dev) * 1e300)
                        check(dev <= col.rho[k], "%s: column entry outside its radius (kind %d)" % (label, kind))
                    scaled = abs(fcols[m, k] / col.x[k] - (col.br[m, k] + 1j * col.bi[m, k])).max()
                    check(scaled < 1e-9, "%s: column differs from the floating point column" % label)
            # 3. inner products for one cell and one random vector
            m = 0
            names = column_list(stage, keys[m] * h, sharp)
            r = rng.normal(size=n) + 1j * rng.normal(size=n)
            tb, s1 = stage.conj_inner(r.real[None].copy(), r.imag[None].copy(), col.take(np.array([True, False, False])))
            rz = [mp.mpc(float(v.real), -float(v.imag)) for v in r]
            check(s1[0] >= mp.fsum(abs(v) for v in rz), "%s: sum of |r_j|" % label)
            for k, (kind, speed, mode) in enumerate(names):
                true = abs(mp.fsum(rz[j] * exact_column(kind, speed, tau[j], mode) for j in range(n)))
                check(tb[0, k] >= true, "%s: bound on |<r, b_k>| too small" % label)
                check(tb[0, k] <= true + 1e-9 * (1 + float(true)), "%s: bound on |<r, b_k>| needlessly large" % label)
            zz = [mp.mpc(float(v.real), float(v.imag)) for v in stage.z]
            true = abs(mp.fsum(rz[j] * zz[j] for j in range(n)))
            low = stage.data_inner(r.real[None].copy(), r.imag[None].copy())[0]
            check(low <= true and low >= true - 1e-9 * (1 + float(true)), "%s: lower bound on |<r, y>|" % label)
            # 4. disks for that cell
            one = col.take(np.array([True, False, False]))
            free = stage.free
            centre, radius, rows = stage.disks(one, free, detail=True)
            for pos in range(w + 1):
                lrow = [mp.mpc(float(v.real), float(v.imag)) for v in rows[0, pos]]
                ly = mp.fsum(lrow[j] * zz[j] for j in range(n))
                rhs = mp.mpf(float(one.noise)) * mp.fsum(abs(v) for v in lrow)
                for k, (kind, speed, mode) in enumerate(names):
                    lb = mp.fsum(lrow[j] * exact_column(kind, speed, tau[j], mode) for j in range(n))
                    rhs += abs(mp.mpf(float(one.x[k])) * lb - (1 if k == free[pos] else 0))
                gap = mp.mpf(float(radius[0, pos])) - (abs(mp.mpc(complex(centre[0, pos])) - ly) + rhs)
                check(gap >= 0, "%s: disk smaller than Lemma 16 allows" % label)
                check(gap <= 1e-9 * (1 + float(rhs)), "%s: disk needlessly large" % label)
    print("%s: columns, inner products and disks checked at three levels" % label, flush=True)


def truth_checks(cls, rng, count, label):
    wedges = int(cls.get("wedges", 3))
    kept = disks = boxes = finals = total = 0
    for trial in range(count):
        if wedges == 2:
            t, _, th, gap = draw_pair(rng, 5)
        else:
            t, _, th, gap, kind = draw_close(rng)
        clock = certified.Clock(t)
        truth = chart.from_native(th, clock.half)
        clean = model.trace(th, t, clock.tc)
        clean = clean[:, 0] + 1j * clean[:, 1]
        c_tot, alpha = total_tones(truth)
        active = np.flatnonzero(np.hypot(truth[3:6], truth[6:9]) > 0)
        order = active[np.argsort(truth[:3][active])]
        speeds = truth[:3][order]
        want = np.r_[c_tot, alpha[order]]
        err = EPS * (rng.choice([-1.0, 1.0], len(t)) + 1j * rng.choice([-1.0, 1.0], len(t)))
        tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
        stage = aj.AirJoint(clock, tau, clean + err, EPS, cls)
        for level in range(joint.LEVELS + 1):
            h = joint.H0 / 2 ** level
            key = np.round(speeds / (2 * h)) * 2 if level == 0 else 2 * np.floor(speeds / (2 * h)) + 1
            cell = key[None, :].astype(int)
            got, cen, rad = stage.examine(cell, h)
            total += 1
            if len(got) != 1:
                check(False, "%s: the cell of the setting was dropped (trial %d, level %d)" % (label, trial, level))
                continue
            kept += 1
            inside = np.all(abs(cen[0] - want) <= rad[0])
            disks += inside
            check(inside, "%s: a disk misses the true tone (trial %d, level %d)" % (label, trial, level))
        status, cells, info = stage.locate()
        if status == "OUT":
            continue
        check(status == "OK", "%s: first stage says NO for a scan with a fit (trial %d)" % (label, trial))
        if status != "OK":
            continue
        h = cells["h"]
        hit = np.all(abs(cells["keys"] * h - speeds[None, :]) <= h * (1 + 1e-12), axis=1)
        finals += 1
        check(hit.any(), "%s: no final cell contains the speeds of the setting (trial %d)" % (label, trial))
        regions, _ = stage.regions(cells)
        inside = any(np.all((truth >= r.lo) & (truth <= r.hi)) for r in regions)
        boxes += inside
        check(inside, "%s: no box contains the setting (trial %d)" % (label, trial))
    print("%s: %d settings; cell of the setting kept in %d of %d tests, true tones inside the disks in %d; "
          "first stage answered for %d settings, the setting was inside a box in %d" % (label, count, kept, total, disks, finals, boxes), flush=True)


def box_checks(cls, rng, count, label):
    used = skipped = 0
    slack, gap = [0.0], [np.inf, 0.0]
    n = 12
    for trial in range(count):
        t = np.sort(rng.uniform(0, 100, n))
        clock = certified.Clock(t)
        tau = rigor.exact_tau(clock.t, clock.tc, clock.half)
        tau_mp = [(M(v) - M(clock.tc)) / M(clock.half) for v in clock.t]
        flat = int(rng.integers(3))
        f = rng.uniform(-cls["f_cap"], cls["f_cap"], 3)
        p = rng.uniform(-np.pi, np.pi, 3)
        r = rng.uniform(cls["r_lo"], cls["r_hi"], 3)
        f[flat], p[flat], r[flat] = 0.0, 0.0, 0.0
        th = np.r_[f, p, r, rng.uniform(-cls["t_max"], cls["t_max"], 2), rng.uniform(-cls["b_max"], cls["b_max"], 2),
                   rng.uniform(cls["g_lo"], cls["g_hi"]), rng.uniform(cls["d_lo"], cls["d_hi"])]
        x = mp_chart(th, clock.half)
        xf = np.array([float(v) for v in x])
        width = np.r_[rng.uniform(0.001, 0.08, 3), rng.uniform(0.005, 0.15, 6), rng.uniform(0.005, 0.15, 2),
                      rng.uniform(1e-4, 0.002, 2), rng.uniform(0.01, 0.5), rng.uniform(0.05, 2)]
        if trial % 4 == 3:
            width = width * 0.02
        width[[flat, 3 + flat, 6 + flat]] = 0.0
        lo, hi = xf - width * rng.uniform(0.05, 1, 15), xf + width * rng.uniform(0.05, 1, 15)
        check(xf[flat] == 0 and xf[3 + flat] == 0 and xf[6 + flat] == 0, "%s: flat element not exactly flat" % label)
        region = certified.Region(lo, hi)
        exact_f = [mp_trace(x, tj) for tj in tau_mp]
        y = np.array([[float(a), float(b)] for a, b in exact_f]) + rng.integers(-5, 6, (n, 2)) / 1000
        err = max(max(abs(a - M(y[j, 0])), abs(b - M(y[j, 1]))) for j, (a, b) in enumerate(exact_f))
        try:
            cut = airtight.propagate(region, cls)
            if cut is None:
                check(False, "%s: the (g, d) cut emptied a box that holds a class setting (trial %d)" % (label, trial))
                continue
            check(M(cut.lo[13]) <= x[13] <= M(cut.hi[13]) and M(cut.lo[14]) <= x[14] <= M(cut.hi[14]),
                  "%s: the (g, d) cut lost a class setting (trial %d)" % (label, trial))
            sysm = airtight.system(cut, tau, y, cls)
        except ArithmeticError:
            skipped += 1
            continue
        used += 1
        tm = [(x[k] - M(sysm.xc[k])) / M(sysm.scale[pos]) for pos, k in enumerate(sysm.free)]
        check(all(abs(v) <= 1 for v in tm), "%s: setting outside the scaled box" % label)
        flat_f = [v for pair in exact_f for v in pair]
        worst = mp.mpf(0)
        for row in range(2 * n):
            lin = mp.fsum(M(sysm.M[row, pos]) * tm[pos] for pos in range(len(tm)))
            worst = max(worst, abs(lin - M(sysm.R[row]) - (flat_f[row] - M(y.ravel()[row]))))
        check(worst <= M(sysm.s), "%s: Lemma 22 violated (trial %d)" % (label, trial))
        slack[0] = max(slack[0], float(worst / M(sysm.s)))
        for row in range(len(sysm.h)):
            check(mp.fsum(M(sysm.G[row, pos]) * tm[pos] for pos in range(len(tm))) <= M(sysm.h[row]),
                  "%s: a class row fails for a class setting (trial %d)" % (label, trial))
        low, _ = airtight.lower_bound(sysm)
        check(M(low) <= err, "%s: lower bound above the true error (trial %d)" % (label, trial))
        gap[0], gap[1] = min(gap[0], float(err - M(low))), max(gap[1], float(err - M(low)))
        try:
            new, _ = airtight.tighten(region, tau, y, float(err) * 1.0001 + 1e-9, cls)
        except ArithmeticError:
            continue
        if new is None:
            check(False, "%s: tightening emptied a box that holds a fit (trial %d)" % (label, trial))
        else:
            check(all(M(new.lo[k]) <= x[k] <= M(new.hi[k]) for k in range(15)), "%s: tightening lost a fit (trial %d)" % (label, trial))
        replay = airtight.replay(t, y, float(err) * 1.0001 + 1e-9, airtight.interior(xf, cls, clock), cls)
        check(replay["member"] and replay["positive"] > 0, "%s: a class setting fails the interval replay (trial %d)" % (label, trial))
    print("%s boxes: %d with a class setting inside (%d more outside the domain of the model bounds); largest (model error)/s %.3f; "
          "lower bound below the true error by %.2e to %.2e mm" % (label, used, skipped, slack[0], gap[0], gap[1]), flush=True)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    rng = np.random.default_rng(20261221)
    box_checks(certified.PAIR, np.random.default_rng(20261222), 3 * count, "two wedges")
    box_checks(certified.NOTE, np.random.default_rng(20261223), 3 * count, "note class")
    numeric_checks(certified.PAIR, rng, "two wedges")
    numeric_checks(certified.BENCH, rng, "three wedges")
    numeric_checks(certified.NOTE, rng, "note class")
    truth_checks(certified.PAIR, rng, count, "two wedges")
    truth_checks(certified.BENCH, rng, count, "three wedges")
    print("FAILURES", len(FAIL), flush=True)
