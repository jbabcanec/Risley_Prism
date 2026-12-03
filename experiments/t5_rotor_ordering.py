"""T5, 2026-09-18: shape-free ordering test for the rotor coordinates, its
blind spot, and the gain structure needed to close it.

Modes (results to experiments/results/t5_rotor_2026_09_18/<mode>.json):
  tiltmono   position increasing in every tilt sine over the prior (uniform
             and adversarial samples); the lemma the ordering test rests on.
  gainmono   sign consistency of d(gain)/d(coordinate) over the prior: which
             coordinates admit exact corner ranges of the tilt gain.
  sound      ordering test on all 30 battery truths at four rotor widths.
  power      exclusion rate of random rotor boxes (shape at full prior).
  rotor_bb   rotor-only branch-and-bound (6 dims) on cases 0 and 7.
  blind      sampling proxy: magnitude violations of in-sync families.
  jac        containment and tightness of the exact-range Jacobian.
Run from the repo root.  No archive input; battery scans only.
"""
import os
import sys
import json
import time
import itertools

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                                       # noqa: E402
from risley_lattice.model import battery_cases, vec2pat, LO, HI, RG, NAMES  # noqa: E402
from risley_lattice import monotone as mono                              # noqa: E402
from risley_lattice import ordering, chainjac                            # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 't5_rotor_2026_09_18')
K = np.arange(200)
DEG = mono.DEG
ROT = [0, 1, 2, 6, 7, 8]
ETA = 1e-5


def pos_axis(theta0, s, n, gap, dW, p):
    c = mono.chain(theta0, s, n)
    if c['clip'].any():
        return None
    pp = p + mono.SRC * np.tan(theta0)
    for i in range(1, 4):
        ta, tb, mi = c['t%d' % (2 * i - 1)], c['t%d' % (2 * i)], c['m%d' % i]
        pp = (pp + mono.THK * ta) / (1.0 - mi * ta)
        pp = pp * (1.0 - mi * tb) + (gap if i < 3 else dW) * tb
    return pp


def mode_tiltmono(n_uniform=20000, n_adv=100000):
    rng = np.random.default_rng(2)
    out = {}
    for label, N, adv in (('uniform', n_uniform, False), ('adversarial_half', n_adv, True)):
        tot = neg = 0; mn = np.inf; ratios = []
        for t in range(N):
            v = LO + RG * rng.random(18)
            if adv and t % 2:
                v[12] = rng.uniform(50, 60); v[13] = rng.uniform(12, 15)
                v[16] = rng.choice([-5, 5]) * rng.uniform(0.8, 1)
                v[14] = rng.choice([-1, 1]) * rng.uniform(18, 25)
                v[3:6] = rng.choice([-1, 1], 3) * rng.uniform(12, 18, 3)
                v[9:12] = rng.uniform(1.6, 1.8, 3)
            amp = np.sin(v[3:6] * DEG); g = rng.uniform(0, 2 * np.pi, 3)
            s = [np.array([amp[i] * np.cos(g[i])]) for i in range(3)]
            base = pos_axis(v[14] * DEG, s, list(v[9:12]), v[13], v[12], v[16])
            if base is None:
                continue
            tot += 1; h = 1e-6
            for i in range(3):
                s2 = [x.copy() for x in s]; s2[i] = s2[i] + h
                val = pos_axis(v[14] * DEG, s2, list(v[9:12]), v[13], v[12], v[16])
                if val is None:
                    continue
                d = float((val - base)[0] / h)
                mn = min(mn, d); neg += d <= 0
                if not adv:
                    c1 = mono.chain(v[14] * DEG, s, list(v[9:12])); c2 = mono.chain(v[14] * DEG, s2, list(v[9:12]))
                    dd = float((c2['t6'] - c1['t6'])[0] / h) * v[12]
                    if dd:
                        ratios.append(d / dd)
        out[label] = {'admissible': tot, 'negative': neg, 'min_derivative': mn}
        if ratios:
            out[label]['ratio_full_over_direction_quantiles_1_10_50_90_99'] = np.quantile(ratios, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist()
    return out


def mode_gainmono(N=10000):
    COORDS = ['th0', 's1', 's2', 's3', 'n1', 'n2', 'n3', 'dW', 'gap', 'p']
    rng = np.random.default_rng(4)
    stats = {}

    def gain(i, th0, s, n, gap, dW, p, h=1e-5):
        s2 = [x.copy() for x in s]; s2[i] = s2[i] + h
        a = pos_axis(th0, s, n, gap, dW, p); b = pos_axis(th0, s2, n, gap, dW, p)
        if a is None or b is None:
            return None
        return float((b - a)[0] / h)
    for t in range(N):
        v = LO + RG * rng.random(18)
        amp = np.sin(v[3:6] * DEG); g = rng.uniform(0, 2 * np.pi, 3)
        s = [np.array([amp[i] * np.cos(g[i])]) for i in range(3)]
        th0 = v[14] * DEG; n = list(v[9:12]); gap, dW, p = v[13], v[12], v[16]
        for i in range(3):
            g0 = gain(i, th0, s, n, gap, dW, p)
            if g0 is None:
                continue
            for coord in COORDS:
                hh = 1e-4
                th1, s1, n1, gap1, dW1, p1 = th0, [x.copy() for x in s], list(n), gap, dW, p
                if coord == 'th0': th1 = th0 + hh
                elif coord.startswith('s'): j = int(coord[1]) - 1; s1[j] = s1[j] + hh
                elif coord.startswith('n'): j = int(coord[1]) - 1; n1[j] = n1[j] + hh
                elif coord == 'dW': dW1 = dW + hh
                elif coord == 'gap': gap1 = gap + hh
                elif coord == 'p': p1 = p + hh
                g1 = gain(i, th1, s1, n1, gap1, dW1, p1)
                if g1 is None:
                    continue
                d = (g1 - g0) / hh
                if coord[0] in 'sn':
                    j = int(coord[1]) - 1; cond = 'tilt%d%s' % (j + 1, '+' if s[j][0] >= 0 else '-')
                elif coord == 'th0':
                    cond = 'th0%s' % ('+' if th0 >= 0 else '-')
                else:
                    cond = '-'
                st = stats.setdefault('G%d/d%s|%s' % (i + 1, coord, cond), [0, 0, 0.0])
                st[0] += d > 0; st[1] += d < 0; st[2] += abs(d) / max(abs(g0), 1e-9)
    return {k: {'frac_positive': v[0] / max(v[0] + v[1], 1), 'n': v[0] + v[1], 'mean_abs_dlogG': v[2] / max(v[0] + v[1], 1)} for k, v in stats.items()}


def sign_box(c):
    lo = LO.copy(); hi = HI.copy()
    for i in range(3):
        if c[3 + i] >= 0:
            lo[3 + i] = 0.0
        else:
            hi[3 + i] = 0.0
    return lo, hi


def mode_sound():
    out = []
    for ci, c in enumerate(battery_cases()):
        ydat = vec2pat(c); lo, hi = sign_box(c); res = []
        for wN, way in [(0.2, 36.0), (0.05, 5.0), (0.01, 1.0), (0.002, 0.2)]:
            l = lo.copy(); h = hi.copy()
            l[:3] = np.maximum(LO[:3], c[:3] - wN / 2); h[:3] = np.minimum(HI[:3], c[:3] + wN / 2)
            l[6:9] = np.maximum(LO[6:9], c[6:9] - way / 2); h[6:9] = np.minimum(HI[6:9], c[6:9] + way / 2)
            nv, nc = ordering.order_test((l, h), ydat, ETA, return_count=True)
            res.append({'wN': wN, 'way': way, 'violations': nv, 'constraints': nc})
        out.append({'case': ci, 'tests': res})
    return {'cases': out, 'total_violations': int(sum(t['violations'] for o in out for t in o['tests']))}


def mode_power(case=0, n=200):
    c = battery_cases()[case]; ydat = vec2pat(c); lo, hi = sign_box(c)
    rng = np.random.default_rng(3); rows = []
    for wN, way in [(1.0, 36.0), (0.5, 36.0), (0.25, 36.0), (0.25, 18.0), (0.1, 18.0), (0.05, 4.5), (0.02, 2.0)]:
        ex = 0; ncs = []; t0 = time.time()
        for t in range(n):
            l = lo.copy(); h = hi.copy()
            cN = rng.uniform(LO[:3] + wN / 2, HI[:3] - wN / 2); cA = rng.uniform(LO[6:9] + way / 2, HI[6:9] - way / 2)
            l[:3] = cN - wN / 2; h[:3] = cN + wN / 2; l[6:9] = cA - way / 2; h[6:9] = cA + way / 2
            nv, nc = ordering.order_test((l, h), ydat, ETA, return_count=True)
            ex += nv > 0; ncs.append(nc)
        rows.append({'wN': wN, 'way': way, 'boxes': n, 'excluded': int(ex), 'mean_constraints': float(np.mean(ncs)), 'ms_per_box': (time.time() - t0) / n * 1000})
    return {'case': case, 'rows': rows}


def rotor_bb(ydat, lo0, hi0, tolN=0.02, tolA=2.0, max_boxes=20000):
    stack = [(lo0.copy(), hi0.copy())]
    n = ne = 0; surv = []; t0 = time.time()
    while stack:
        lo, hi = stack.pop(); n += 1
        if ordering.order_test((lo, hi), ydat, ETA):
            ne += 1; continue
        w = hi - lo; sc = np.zeros(18)
        sc[:3] = np.where(w[:3] > tolN, w[:3] / 3.5, 0); sc[6:9] = np.where(w[6:9] > tolA, w[6:9] / 36.0, 0)
        if sc.max() <= 0:
            surv.append((lo, hi)); continue
        j = int(np.argmax(sc)); m = 0.5 * (lo[j] + hi[j])
        if j < 3 and lo[j] < 0 < hi[j]:
            m = 0.0
        lo2 = lo.copy(); lo2[j] = m; hi1 = hi.copy(); hi1[j] = m
        stack.append((lo, hi1)); stack.append((lo2, hi))
        if n >= max_boxes:
            break
    return {'processed': n, 'excluded': ne, 'survivors': surv, 'pending': len(stack), 'time_s': time.time() - t0}


def mode_rotor_bb(max_boxes=20000):
    out = {}
    for ci in (0, 7):
        c = battery_cases()[ci]; ydat = vec2pat(c); lo, hi = sign_box(c)
        r = rotor_bb(ydat, lo, hi, max_boxes=max_boxes)
        S = np.array([[l[ROT], h[ROT]] for l, h in r['survivors']]) if r['survivors'] else np.zeros((0, 2, 6))
        inside = [bool(np.all((c[ROT] >= l[ROT] - 1e-9) & (c[ROT] <= h[ROT] + 1e-9))) for l, h in r['survivors']]
        out['case%d' % ci] = {'wedge_signs': [int(np.sign(c[3 + i])) for i in range(3)], 'processed': r['processed'],
                              'excluded': r['excluded'], 'survivors': len(r['survivors']), 'pending': r['pending'],
                              'truth_in_survivor': bool(any(inside)), 'time_s': round(r['time_s'], 1),
                              'survivor_hull_N': ([S[:, 0, :3].min(0).tolist(), S[:, 1, :3].max(0).tolist()] if len(S) else None),
                              'survivor_hull_ay': ([S[:, 0, 3:].min(0).tolist(), S[:, 1, 3:].max(0).tolist()] if len(S) else None),
                              'truth_N': c[:3].tolist(), 'truth_ay': c[6:9].tolist()}
    return out


def mode_blind(nsamp=300):
    c = battery_cases()[0]; ydat = vec2pat(c); rng = np.random.default_rng(10)
    lo0, hi0 = sign_box(c)

    def proxy(box_lo, box_hi, kmax, infl=0.3):
        P = box_lo + (box_hi - box_lo) * rng.random((nsamp, 18))
        X = np.array([mono.point_pattern(p, K[:kmax])[0] for p in P]); Y = np.array([mono.point_pattern(p, K[:kmax])[1] for p in P])
        PK, PJ = np.triu_indices(kmax, 1); res = []
        for D, dat in ((X, ydat[:kmax, 0]), (Y, ydat[:kmax, 1])):
            dd = D[:, PJ] - D[:, PK]; lo = dd.min(0); hi = dd.max(0); mid = 0.5 * (lo + hi); half = 0.5 * (hi - lo)
            d = dat[PJ] - dat[PK]
            res.append(int(((d < mid - (1 + infl) * half - infl * np.abs(mid)) | (d > mid + (1 + infl) * half + infl * np.abs(mid))).sum()))
        return res, len(PK)
    rows = []
    for wN, way, kmax in [(0.02, 2, 60), (0.1, 5, 60), (0.25, 9, 40), (0.5, 9, 30), (1.0, 18, 15)]:
        for Nc, ayc in [(3.29, 17.0), (2.0, 0.0), (1.0, -10.0)]:
            lo = lo0.copy(); hi = hi0.copy()
            lo[:3] = max(LO[0], Nc - wN / 2); hi[:3] = min(HI[0], Nc + wN / 2); lo[6:9] = max(-18, ayc - way / 2); hi[6:9] = min(18, ayc + way / 2)
            r, npairs = proxy(lo, hi, kmax)
            rows.append({'family': 'in-sync', 'N': Nc, 'ay': ayc, 'wN': wN, 'way': way, 'kmax': kmax, 'pairs': npairs, 'viol_x': r[0], 'viol_y': r[1]})
        lo = lo0.copy(); hi = hi0.copy()
        lo[:3] = np.maximum(LO[:3], c[:3] - wN / 2); hi[:3] = np.minimum(HI[:3], c[:3] + wN / 2); lo[6:9] = np.maximum(-18, c[6:9] - way / 2); hi[6:9] = np.minimum(18, c[6:9] + way / 2)
        r, npairs = proxy(lo, hi, kmax)
        rows.append({'family': 'truth', 'wN': wN, 'way': way, 'kmax': kmax, 'pairs': npairs, 'viol_x': r[0], 'viol_y': r[1]})
    return {'case': 0, 'inflation': 0.3, 'rows': rows}


def mode_jac():
    rng = np.random.default_rng(21); cases = battery_cases(); rows = []

    def fd(v):
        x0, y0 = mono.point_pattern(v, K); J = np.zeros((400, 18))
        for j in range(18):
            h = 1e-7 * RG[j]; p1 = v.copy(); p1[j] += h; p2 = v.copy(); p2[j] -= h
            x1, y1 = mono.point_pattern(p1, K); x2, y2 = mono.point_pattern(p2, K)
            J[0::2, j] = (x1 - x2) / (2 * h); J[1::2, j] = (y1 - y2) / (2 * h)
        return J

    def ok(p):
        for axis in ('x', 'y'):
            ib = 14 if axis == 'x' else 15; s = []
            for i in range(3):
                g = p[6 + i] * DEG + mono.OMEGA_K * K * p[i]
                s.append(np.sin(p[3 + i] * DEG) * (np.cos(g) if axis == 'x' else np.sin(g)))
            if mono.chain(p[ib] * DEG, s, list(p[9:12]))['clip'].any():
                return False
        return True
    for w in [0.5, 0.25, 0.125, 0.0625, 0.03, 0.01]:
        viol = tests = 0; rel = []
        for trial in range(6):
            c = cases[rng.integers(30)]; rad = 0.5 * w * RG; rad[:3] = 0; rad[6:9] = 0
            lo = np.maximum(LO, c - rad); hi = np.minimum(HI, c + rad)
            Jlo, Jhi, clip = chainjac.jacobian_box((lo, hi), K)
            okr = np.repeat(~(clip[0] | clip[1]), 2)
            if not okr.any():
                continue
            for s in range(10):
                p = lo + (hi - lo) * rng.random(18)
                if not ok(p):
                    continue
                J = fd(p); tests += 1
                if (np.maximum(Jlo - J, J - Jhi)[okr] > 1e-5 * (1 + np.abs(J[okr]))).any():
                    viol += 1
            Jm = fd(0.5 * (lo + hi)); cols = [3, 4, 5, 9, 10, 11, 14, 15]
            rel.append(float(np.median((Jhi - Jlo)[okr][:, cols] / np.maximum(np.abs(Jm[okr][:, cols]), 1e-9))))
        rows.append({'width': w, 'tests': tests, 'violations': viol, 'median_relative_width': float(np.median(rel)) if rel else None})
    return {'rows': rows}


if __name__ == '__main__':
    modes = sys.argv[1:] or ['tiltmono', 'sound', 'power', 'jac', 'blind', 'rotor_bb', 'gainmono']
    os.makedirs(OUT, exist_ok=True)
    for m in modes:
        t0 = time.time()
        res = {'tiltmono': mode_tiltmono, 'gainmono': mode_gainmono, 'sound': mode_sound, 'power': mode_power,
               'rotor_bb': mode_rotor_bb, 'blind': mode_blind, 'jac': mode_jac}[m]()
        res['_mode'] = m; res['_time_s'] = round(time.time() - t0, 1)
        with open(os.path.join(OUT, m + '.json'), 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=1, default=float)
        print(m, 'done in %.0fs' % (time.time() - t0), flush=True)
        print(json.dumps({k: v for k, v in res.items() if not k.startswith('_')}, default=float)[:1500], flush=True)
