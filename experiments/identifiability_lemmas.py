"""Numerical checks of the identifiability lemmas in
paper/IDENTIFIABILITY_THEORY_2026_09_18.md (2026-09-18).

  taylor        normal-incidence Taylor coefficients of the per-axis position
                in the tilt sines at the flat configuration, hand-derived
                closed forms against finite differences of the exact model.
  polarization  handedness of the lattice lines of the complex scan on a
                long synthetic record: generators positive, second
                harmonics and pair sums/differences exactly linear, triple
                sums and third harmonics negative.
  dominance     Lemma D (added 2026-09-20): every lattice line involving
                rotor i is strictly smaller than generator i, with the
                explicit margin kappa |A_i| (g_x + g_y), kappa = (1 - 2/pi)/2,
                g the certified minimum tilt gains; and the greedy
                identification (largest line, then largest line outside the
                module generated so far) returns the three generators with
                no visibility condition.
  continuation  rigor pass of Lemma C: square-root exponent at the TIR
                point, no singularity on the upper side of the real axis
                between it and the lateral pole, and the residue formula
                Q (1 - m t6)/(-tau (1 - s^2)^(-3/2)), at 30 digits.
  strip         layer stripping, upstream prisms: (n, A) from the first two
                coefficients of the exit direction and its value at zero
                tilt, F = 2 c1^2 T/(2 c2 - c1^2 T), A = c1/F, in 40-digit
                arithmetic.
  strata        singular values of the record map at one fixed system per
                exceptional stratum (zero wedge, stationary prism, in-sync
                and low-order relations): exact null directions, weak
                directions and regular ones.  A check of the fiber
                dimensions of Theorem 3, not a proof.
Run from the repo root.  Battery scans only; no archive input.
"""
import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                            # noqa: E402
from risley_lattice.model import battery_cases, vec2pat        # noqa: E402
from risley_lattice import monotone as mono                   # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')


def X(s, n, th0, g, dW, p):
    c = mono.chain(th0, [np.array([s[i]]) for i in range(3)], list(n))
    pp = p + mono.SRC * np.tan(th0)
    for i in range(1, 4):
        ta, tb, mi = c['t%d' % (2 * i - 1)], c['t%d' % (2 * i)], c['m%d' % i]
        pp = (pp + mono.THK * ta) / (1.0 - mi * ta)
        pp = pp * (1.0 - mi * tb) + (g if i < 3 else dW) * tb
    return float(pp[0])


def derivs(f, h=1e-3):
    f0 = f(0); f1 = f(h); fm1 = f(-h); f2 = f(2 * h); fm2 = f(-2 * h)
    d1 = (-f2 + 8 * f1 - 8 * fm1 + fm2) / (12 * h)
    d2 = (-f2 + 16 * f1 - 30 * f0 + 16 * fm1 - fm2) / (12 * h * h)
    d3 = (f2 - 2 * f1 + 2 * fm1 - fm2) / (2 * h ** 3)
    return d1, d2, d3


def mode_taylor(trials=20):
    rng = np.random.default_rng(1); rows = []; worst = {'H_i': 0, 'H_ii': 0, 'H_iii': 0, 'H_ij': 0}
    for t in range(trials):
        n = rng.uniform(1.3, 1.8, 3); g = rng.uniform(2, 15); dW = rng.uniform(50, 200); p = rng.uniform(-5, 5)
        L = [2 * g + dW + 3 / n[1] + 3 / n[2], g + dW + 3 / n[2], dW]; D = [2 * g + dW, g + dW, dW]
        for i in range(3):
            d1, d2, d3 = derivs(lambda s: X([s if k == i else 0.0 for k in range(3)], n, 0.0, g, dW, p))
            c3 = (n[i] - 1) * (n[i] ** 2 - n[i] + 1) / 2
            plate = sum(3 * ((n[i] - 1) * (n[i] ** 2 + n[i] + 1) / (6 * n[j]) + (3 - n[j] ** 2) * (n[i] - 1) ** 3 / (6 * n[j] ** 3)) for j in range(i + 1, 3))
            pred = {'H_i': (n[i] - 1) * L[i], 'H_ii': -2 * (n[i] - 1) * p, 'H_iii': 6 * (D[i] * c3 + plate)}
            num = {'H_i': d1, 'H_ii': d2, 'H_iii': d3}
            for k in pred:
                worst[k] = max(worst[k], abs(num[k] - pred[k]) / max(abs(pred[k]), 1e-9))
        for i in range(3):
            for j in range(i + 1, 3):
                h = 1e-3

                def fx(a, b):
                    s = [0.0] * 3; s[i] = a; s[j] = b; return X(s, n, 0.0, g, dW, p)
                d2 = (fx(h, h) - fx(h, -h) - fx(-h, h) + fx(-h, -h)) / (4 * h * h)
                pred = -(n[i] - 1) * (n[j] - 1) * p / n[j]
                worst['H_ij'] = max(worst['H_ij'], abs(d2 - pred) / max(abs(pred), 1e-9))
        rows.append({'n': n.tolist(), 'g': g, 'dW': dW, 'p': p})
    # dilation-breaking function r(n) strictly decreasing
    ns = np.linspace(1.01, 3.0, 400); r = (ns ** 2 - ns + 1) / (2 * (ns - 1) ** 2)
    return {'trials': trials, 'worst_relative_error': worst, 'r_strictly_decreasing': bool(np.all(np.diff(r) < 0))}


def mode_polarization(case=3, T=400.0, n_pts=8000):
    c = battery_cases()[case]
    pat = vec2pat(c, n_points=n_pts, time_limit=T)
    z = (pat[:, 0] - pat[:, 0].mean()) + 1j * (pat[:, 1] - pat[:, 1].mean())
    Z = np.fft.fft(z * np.hanning(n_pts)); f = np.fft.fftfreq(n_pts, 1 / 20.0)

    def amp(fr):
        return float(np.abs(Z[np.argmin(np.abs(f - fr))]))
    N = c[:3]
    lines = {'w1': (N[0], 1), 'w2': (N[1], 1), 'w3': (N[2], 1), '2w1': (2 * N[0], 2), '2w2': (2 * N[1], 2),
             'w1+w2': (N[0] + N[1], 2), 'w1-w2': (N[0] - N[1], 0), '2w1-w2': (2 * N[0] - N[1], 1),
             '2w2-w1': (2 * N[1] - N[0], 1), 'w1+w2+w3': (N[0] + N[1] + N[2], 3), 'w1+w2-w3': (N[0] + N[1] - N[2], 1),
             '3w1': (3 * N[0], 3)}
    out = {}; ok = True
    for name, (fr, k) in lines.items():
        a, b = amp(fr), amp(-fr)
        pred = {0: 'linear', 2: 'linear', 1: '+', 3: '-'}[k % 4]
        obs = '+' if a > 5 * b else ('-' if b > 5 * a else 'linear')
        if pred == 'linear':
            obs = 'linear' if abs(a - b) <= 1e-6 * (a + b) else obs
        out[name] = {'freq': fr, 'amp_plus': a, 'amp_minus': b, 'k': k, 'predicted': pred, 'observed': obs}
        ok &= (pred == obs)
    return {'case': case, 'signed_speeds': N.tolist(), 'wedges_deg': c[3:6].tolist(), 'lines': out, 'all_agree': bool(ok)}


def mode_dominance(G=32):
    """Lemma D on every battery truth whose torus is TIR-free."""
    sys.path.insert(0, os.path.join(ROOT, 'experiments'))
    from identifiability_layer2 import lattice
    cert_path = os.path.join(OUT, 'tilt_monotone_certificates.json')
    cert = json.load(open(cert_path)) if os.path.exists(cert_path) else {}
    kappa = 0.5 * (1.0 - 2.0 / np.pi)
    rows = {}; all_dom = True; all_greedy = True; all_margin = True; old_vis_fail = []
    for ci in range(30):
        c = battery_cases()[ci]; L = lattice(c, G)
        if L is None:
            rows['case%d' % ci] = 'torus reaches TIR; outside the class'; continue
        amp = np.abs(L['zeta']); m = L['m']; nonzero = m.any(1)
        ce = cert.get('case%d' % ci, {})
        gx = (ce.get('axes', {}).get('x', {}) or {}).get('min_certified_lower_bound')
        gy = (ce.get('axes', {}).get('y', {}) or {}).get('min_certified_lower_bound')
        gens = []
        for i in range(3):
            e = np.zeros(3, int); e[i] = 1
            is_e = (m == e).all(1); is_me = (m == -e).all(1); a_gen = float(amp[is_e][0])
            inv = (m[:, i] != 0) & ~is_e
            j = int(np.argmax(np.where(inv, amp, 0)))
            comb = inv & ~is_me
            margin_comb = a_gen - float(amp[comb].max()); margin_neg = a_gen - float(amp[is_me][0])
            Ai = abs(np.sin(c[3 + i] * mono.DEG))
            row = {'generator_amplitude': a_gen, 'largest_line_with_rotor': m[j].tolist(), 'ratio': float(amp[j] / a_gen),
                   'margin_vs_combination_lines': margin_comb, 'margin_vs_negative_partner': margin_neg}
            if gx and gy:
                row['bound_combination'] = kappa * Ai * (gx + gy); row['bound_negative_partner'] = Ai * min(gx, gy)
                all_margin &= (margin_comb >= row['bound_combination']) and (margin_neg >= row['bound_negative_partner'])
            all_dom &= row['ratio'] < 1.0
            gens.append(row)
        # greedy identification on (frequency-free) lattice data: module membership by support
        found = []; order = np.argsort(-amp)
        for j in order:
            if not nonzero[j]:
                continue
            sup_found = set(int(np.nonzero(f_)[0][0]) for f_ in found)
            if all(m[j][k] == 0 for k in range(3) if k not in sup_found):
                continue                                   # inside the module generated so far
            found.append(m[j].copy())
            if len(found) == 3:
                break
        greedy_ok = sorted(tuple(f_) for f_ in found) == [(0, 0, 1), (0, 1, 0), (1, 0, 0)]
        all_greedy &= greedy_ok
        gen_amp = min(g_['generator_amplitude'] for g_ in gens)
        non_gen = nonzero & ~((np.abs(m).sum(1) == 1) & (m.sum(1) == 1))
        if float(amp[non_gen].max()) >= gen_amp:
            old_vis_fail.append(ci)
        rows['case%d' % ci] = {'wedges_deg': c[3:6].tolist(), 'generators': gens, 'greedy_returns_generators': bool(greedy_ok)}
    return {'kappa': kappa, 'grid': G, 'cases': rows, 'dominance_holds_everywhere': bool(all_dom),
            'greedy_identifies_generators_everywhere': bool(all_greedy), 'explicit_margins_respected': bool(all_margin),
            'cases_where_three_largest_lines_are_not_the_generators': old_vis_fail}


def mode_strata(case=0):
    """Local structure of the record map on the exceptional strata."""
    from risley_lattice.model import RG, NAMES
    K = np.arange(0, 4000) * 0.37                          # 74 s, off the 20 Hz grid

    def record(v):
        x, y = mono.point_pattern(v, K)
        return np.concatenate([x, y])

    def analyse(v):
        J = np.zeros((2 * len(K), 18))
        for j in range(18):
            h = 1e-6 * RG[j]; p1 = v.copy(); p1[j] += h; p2 = v.copy(); p2[j] -= h
            J[:, j] = (record(p1) - record(p2)) / (2 * h) * RG[j]
        _, sv, Vt = np.linalg.svd(J, full_matrices=False); rel = sv / sv[0]
        exact = int((rel < 1e-12).sum()); weak = int(((rel >= 1e-12) & (rel < 1e-7)).sum())
        dirs = []
        for r in range(exact + weak):
            vec = Vt[-1 - r]
            dirs.append({'relative_singular_value': float(rel[-1 - r]),
                         'components': {NAMES[i]: round(float(vec[i]), 3) for i in np.argsort(-np.abs(vec))[:6] if abs(vec[i]) > 0.02}})
        return {'exact_null_directions': exact, 'weak_directions_below_1e-7': weak,
                'smallest_relative_singular_values': [float(x) for x in rel[-4:]], 'directions': dirs}

    base = battery_cases()[case].copy(); out = {}
    out['generic'] = analyse(base)
    for i in range(3):
        v = base.copy(); v[3 + i] = 0.0; out['zero_wedge_prism_%d' % (i + 1)] = analyse(v)
    for i in range(3):
        v = base.copy(); v[i] = 0.0; out['stationary_prism_%d' % (i + 1)] = analyse(v)
    for name, idx, val in (('in_sync_N2_eq_N1', 1, base[0]), ('in_sync_N3_eq_N2', 2, base[1]),
                           ('counter_N2_eq_minus_N1', 1, -base[0]), ('relation_N2_eq_2N1', 1, 2 * base[0])):
        v = base.copy(); v[idx] = val; out[name] = analyse(v)
    table = {k: (v['exact_null_directions'], v['weak_directions_below_1e-7']) for k, v in out.items()}
    return {'case': case, 'record': '4000 points over 74 s, off the sampling grid', 'finite_difference_noise_floor': 1e-12,
            'exact_and_weak_counts': table, 'strata': out}


def mode_strip(trials=300, seed=8):
    """Explicit recovery of an upstream prism from its exit direction."""
    from mpmath import mp, mpf, asin, sin, tan, diff, sqrt
    mp.dps = 40
    rng = np.random.default_rng(seed); worst = 0.0; count = 0
    for _ in range(trials):
        n = mpf(rng.uniform(1.3, 1.8)); A = mpf(np.sin(np.radians(rng.uniform(1, 18)))) * (1 if rng.random() < 0.5 else -1)
        th_in = mpf(np.radians(rng.uniform(-35, 35)))
        if abs(th_in) < 0.02:
            continue

        def th_out(u):
            phi = asin(A * u); a = asin(sin(th_in) / n)
            return asin(n * sin(a + phi)) - phi
        T = tan(th_out(mpf(0))); c1 = diff(th_out, 0, 1); c2 = diff(th_out, 0, 2) / 2
        F = 2 * c1**2 * T / (2 * c2 - c1**2 * T)
        worst = max(worst, float(abs(sqrt(((F + 1)**2 + T**2) / (1 + T**2)) - n)), float(abs(c1 / F - A))); count += 1
    return {'prisms': count, 'digits': 40, 'worst_error_in_n_and_A': worst}


def mode_continuation(trials=200, seed=12):
    """Continuation of the last-prism response past the TIR point."""
    from mpmath import mp, mpf, mpc, asin, sin, cos, tan, pi, log
    mp.dps = 30
    rng = np.random.default_rng(seed)

    def Xf(s, n, th_in, dW, Q):
        alpha = asin(sin(th_in) / n); tau = tan(alpha); phi = asin(s); m = tan(phi)
        c = asin(n * sin(alpha + phi)); t6 = tan(c - phi)
        return dW * t6 + Q * (1 - m * t6) / (1 - m * tau)
    tested = 0; blowups = 0; vanishing = 0; worst_sqrt = 0.0; worst_res = 0.0
    for _ in range(trials):
        n = mpf(rng.uniform(1.3, 1.8)); th_in = mpf(np.radians(rng.uniform(3, 50))) * (1 if rng.random() < 0.5 else -1)
        dW = mpf(rng.uniform(50, 200)); Q = mpf(rng.uniform(2, 30)) * (1 if rng.random() < 0.5 else -1)
        beta = asin(1 / n); alpha = asin(sin(th_in) / n)
        if beta + abs(alpha) >= pi / 2 - mpf('0.02'):
            continue
        sg = 1 if alpha > 0 else -1; s_tir = sg * sin(beta - abs(alpha)); s_pole = sg * cos(alpha); tested += 1
        e1, e2 = mpf('1e-8'), mpf('1e-10'); X0 = Xf(s_tir - sg * mpf('1e-25'), n, th_in, dW, Q)
        d1 = abs(Xf(s_tir - sg * e1, n, th_in, dW, Q) - X0); d2 = abs(Xf(s_tir - sg * e2, n, th_in, dW, Q) - X0)
        worst_sqrt = max(worst_sqrt, abs(float(log(d1 / d2) / log(e1 / e2)) - 0.5))
        grid = [s_tir + (s_pole - s_tir) * mpf(k) / 400 for k in range(1, 396)]
        if max(abs(Xf(mpc(sv, mpf('1e-9')), n, th_in, dW, Q)) for sv in grid) > 1e7:
            blowups += 1
        tau = tan(alpha); sp = mpc(s_pole, mpf('1e-12')); lim = (sp - s_pole) * Xf(sp, n, th_in, dW, Q)
        phi = asin(sp); m = tan(phi); c = asin(n * sin(alpha + phi)); t6 = tan(c - phi)
        res = Q * (1 - m * t6) / (-tau * (1 - s_pole**2) ** mpf('-1.5'))
        worst_res = max(worst_res, float(abs(lim - res) / abs(res)))
        vanishing += int(abs(1 - m * t6) < 1e-6)
    return {'draws': tested, 'digits': 30, 'worst_abs_exponent_minus_half': worst_sqrt,
            'singularities_between_branch_point_and_pole': blowups, 'vanishing_residues': vanishing,
            'worst_relative_residue_error': worst_res}


if __name__ == '__main__':
    modes = sys.argv[1:] or ['taylor', 'polarization']
    os.makedirs(OUT, exist_ok=True)
    for m in modes:
        t0 = time.time()
        res = {'taylor': mode_taylor, 'polarization': mode_polarization, 'dominance': mode_dominance, 'strata': mode_strata, 'strip': mode_strip, 'continuation': mode_continuation}[m]()
        res['_mode'] = m; res['_time_s'] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(OUT, m + '.json'), 'w'), indent=1, default=float)
        print(m, 'done', json.dumps({k: v for k, v in res.items() if k in ('worst_relative_error', 'r_strictly_decreasing', 'all_agree', 'dominance_holds_everywhere', 'greedy_identifies_generators_everywhere', 'explicit_margins_respected', 'cases_where_three_largest_lines_are_not_the_generators', 'exact_and_weak_counts', 'worst_error_in_n_and_A', 'worst_abs_exponent_minus_half', 'singularities_between_branch_point_and_pole', 'vanishing_residues', 'worst_relative_residue_error')}))
