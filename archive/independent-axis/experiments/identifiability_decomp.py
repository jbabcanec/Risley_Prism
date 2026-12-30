"""Decomposition F = E C_d + R_d of the sampled shape map (rotor known) and
numerical global injectivity of the last prism's five-coefficient map
(paper/IDENTIFIABILITY_THEORY_2026_09_18.md, section 3.3a), 2026-09-18.

  decomp   per truncation degree d: sigma_min of the monomial evaluation
           matrix at the 200 sample tilt points, sup of the remainder at
           the samples, the coefficient map's smallest singular value, and
           the contest E J_C v against J_R v in the weakest direction.
  inject   the map (A, F, tan theta_0, d_W, Q) -> (c_0..c_4) of the last
           prism's single-tilt response, in closed form, solved from random
           starts; counts exact fits and spurious distinct solutions.
Run from the repo root.  Battery scans only; no archive input; no search.
"""
import os
import sys
import json
import time
import itertools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                            # noqa: E402
from scipy.optimize import least_squares                      # noqa: E402
from risley_lattice.model import battery_cases, RG, NAMES     # noqa: E402
from risley_lattice import monotone as mono                   # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')


def h_axis(theta, axis, U):
    ib, ip = (14, 16) if axis == 'x' else (15, 17)
    A = np.sin(theta[3:6] * mono.DEG); s = [A[i] * U[:, i] for i in range(3)]
    ch = mono.chain(theta[ib] * mono.DEG, s, list(theta[9:12]))
    p = theta[ip] + mono.SRC * np.tan(theta[ib] * mono.DEG)
    for i in range(1, 4):
        ta, tb, mi = ch['t%d' % (2 * i - 1)], ch['t%d' % (2 * i)], ch['m%d' % i]
        p = (p + mono.THK * ta) / (1.0 - mi * ta)
        p = p * (1.0 - mi * tb) + (theta[13] if i < 3 else theta[12]) * tb
    return p


def mode_decomp(case=0, degrees=(4, 5, 6, 7, 8)):
    c = battery_cases()[case]; K = np.arange(200)
    g = [c[6 + i] * mono.DEG + mono.OMEGA_K * K * c[i] for i in range(3)]
    Ux = np.stack([np.cos(gi) for gi in g], 1); Uy = np.stack([np.sin(gi) for gi in g], 1)
    cheb = np.cos(np.pi * (np.arange(14) + 0.5) / 14); G = np.array(list(itertools.product(cheb, repeat=3)))
    shape = [3, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17]; rows = []
    for DEG in degrees:
        mons = [m for m in itertools.product(range(DEG + 1), repeat=3) if sum(m) <= DEG]

        def monomials(U):
            return np.stack([np.prod(U ** np.array(m), axis=1) for m in mons], 1)
        Ex, Ey, EG = monomials(Ux), monomials(Uy), monomials(G); pinv = np.linalg.pinv(EG)

        def coeffs(t):
            return np.concatenate([pinv @ h_axis(t, 'x', G), pinv @ h_axis(t, 'y', G)])

        def rem(t):
            cx = pinv @ h_axis(t, 'x', G); cy = pinv @ h_axis(t, 'y', G)
            return np.concatenate([h_axis(t, 'x', Ux) - Ex @ cx, h_axis(t, 'y', Uy) - Ey @ cy])
        c0 = coeffs(c); r0 = rem(c); JC = np.zeros((len(c0), 12)); JR = np.zeros((len(r0), 12))
        for j, idx in enumerate(shape):
            h = 1e-5 * RG[idx]; p1 = c.copy(); p1[idx] += h; p2 = c.copy(); p2[idx] -= h
            JC[:, j] = (coeffs(p1) - coeffs(p2)) / (2 * h) * RG[idx]
            JR[:, j] = (rem(p1) - rem(p2)) / (2 * h) * RG[idx]
        E2 = np.zeros((400, len(c0))); E2[:200, :len(mons)] = Ex; E2[200:, len(mons):] = Ey
        EJ = E2 @ JC; v = np.linalg.svd(EJ)[2][-1]
        rows.append({'degree': DEG, 'monomials': len(mons),
                     'sigma_min_Ex': float(np.linalg.svd(Ex, compute_uv=False)[-1]),
                     'sigma_min_Ey': float(np.linalg.svd(Ey, compute_uv=False)[-1]),
                     'sup_R_samples': float(np.abs(r0).max()),
                     'sigma_min_JC': float(np.linalg.svd(JC, compute_uv=False)[-1]),
                     'JR_2norm': float(np.linalg.svd(JR, compute_uv=False)[0]),
                     'weak_dir_EJCv': float(np.linalg.norm(EJ @ v)), 'weak_dir_JRv': float(np.linalg.norm(JR @ v)),
                     'weak_dir': dict(zip([NAMES[i] for i in shape], np.round(v, 3).tolist()))})
    JF = np.zeros((400, 12))
    for j, idx in enumerate(shape):
        h = 1e-5 * RG[idx]; p1 = c.copy(); p1[idx] += h; p2 = c.copy(); p2[idx] -= h
        JF[:, j] = np.concatenate([h_axis(p1, 'x', Ux) - h_axis(p2, 'x', Ux),
                                   h_axis(p1, 'y', Uy) - h_axis(p2, 'y', Uy)]) / (2 * h) * RG[idx]
    return {'case': case, 'rows': rows, 'full_shape_jacobian_sigma_min': float(np.linalg.svd(JF, compute_uv=False)[-1])}


def sig_rho(F, T):
    S = 1 + T * T; tau = T / (F + 1)
    Th2 = F * (F + 2) * T; Th3 = F * (F + 2) * (F + 1) * (1 + 3 * T * T) + F
    Th4 = F * (F + 2) * T * ((F + 1) ** 2 * (9 + 15 * T * T) - (1 + 3 * T * T) + 4)
    s1 = S * F; s2 = S * Th2 / 2 + S * T * F * F
    s3 = S * Th3 / 6 + S * T * F * Th2 + S * (1 + 3 * T * T) * F ** 3 / 3
    s4 = (S * Th4 / 24 + S * T * (F * Th3 / 3 + Th2 * Th2 / 4) + S * (1 + 3 * T * T) * F * F * Th2 / 2
          + S * T * (2 + 3 * T * T) * F ** 4 / 3)
    r1 = tau - T; r2 = tau * (tau - T) - s1
    r3 = tau / 2 + tau ** 3 - T * tau * tau - s1 * tau - s2 - T / 2
    r4 = tau * tau + tau ** 4 - T * (tau / 2 + tau ** 3) - s1 * tau * tau - tau * (s2 + T / 2) - s3 - s1 / 2
    return [s1, s2, s3, s4], [r1, r2, r3, r4]


def coeffs5(A, F, T, d, Q):
    s, r = sig_rho(F, T)
    return np.array([d * T + Q] + [A ** k * (d * s[k - 1] + Q * r[k - 1]) for k in range(1, 5)])


def coeffs2(p):
    """Two-axis map: (A, n, theta_x, theta_y, d_W, Q_x, Q_y) -> (c_0..c_4)_x, (c_0..c_4)_y."""
    A, n, thx, thy, d, Qx, Qy = p
    out = []
    for th, Q in ((thx, Qx), (thy, Qy)):
        F = (np.sqrt(n * n - np.sin(th) ** 2) - np.cos(th)) / np.cos(th); T = np.tan(th)
        out.append(coeffs5(A, F, T, d, Q))
    return np.concatenate(out)


def mode_inject(trials=60, starts=40):
    """Numerical global injectivity: one axis (five coefficients, ill conditioned) and both axes (ten)."""
    rng = np.random.default_rng(5)
    lo = np.array([np.sin(np.radians(0.5)), 0.30, -0.47, 50.0, -40.0]); hi = np.array([np.sin(np.radians(18)), 0.95, 0.47, 200.0, 40.0])
    out = {}
    # one axis
    sp = 0; conv = 0; ex = []
    for t in range(trials):
        n = rng.uniform(1.3, 1.8); th = np.radians(rng.uniform(-25, 25)); d = rng.uniform(50, 200); Q = rng.uniform(-30, 30); A = np.sin(np.radians(rng.uniform(1, 18)))
        F = (np.sqrt(n * n - np.sin(th) ** 2) - np.cos(th)) / np.cos(th); T = np.tan(th)
        true = np.array([A, F, T, d, Q]); ct = coeffs5(*true); scale = np.abs(ct) + 1e-3
        for s in range(starts):
            p0 = lo + (hi - lo) * rng.random(5)
            r = least_squares(lambda q: (coeffs5(*q) - ct) / scale, p0, bounds=(lo, hi), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=3000)
            if np.max(np.abs(r.fun)) < 1e-10:
                conv += 1
                if np.max(np.abs(r.x - true) / (hi - lo)) > 1e-5:
                    sp += 1; ex.append({'true': true.tolist(), 'found': r.x.tolist()})
    out['one_axis_five_coefficients'] = {'exact_fits': conv, 'spurious': sp, 'examples': ex[:3]}
    # both axes
    lo2 = np.array([np.sin(np.radians(0.5)), 1.3, -0.44, -0.44, 50.0, -40.0, -40.0]); hi2 = np.array([np.sin(np.radians(18)), 1.8, 0.44, 0.44, 200.0, 40.0, 40.0])
    sp = 0; conv = 0; worst = 0.0
    for t in range(trials):
        p = lo2 + (hi2 - lo2) * rng.random(7); ct = coeffs2(p); scale = np.abs(ct) + 1e-3
        for s in range(starts):
            p0 = lo2 + (hi2 - lo2) * rng.random(7)
            r = least_squares(lambda q: (coeffs2(q) - ct) / scale, p0, bounds=(lo2, hi2), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
            if np.max(np.abs(r.fun)) < 1e-10:
                conv += 1; dev = float(np.max(np.abs(r.x - p) / (hi2 - lo2)))
                if dev > 1e-5:
                    sp += 1; worst = max(worst, dev)
    out['two_axes_ten_coefficients'] = {'exact_fits': conv, 'spurious': sp, 'worst_deviation_of_range': worst}
    return {'trials': trials, 'starts': starts, **out}


if __name__ == '__main__':
    modes = sys.argv[1:] or ['decomp', 'inject']
    os.makedirs(OUT, exist_ok=True)
    for m in modes:
        t0 = time.time()
        res = {'decomp': mode_decomp, 'inject': mode_inject}[m]()
        res['_mode'] = m; res['_time_s'] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(OUT, m + '.json'), 'w'), indent=1, default=float)
        print(m, 'done in %.0fs' % (time.time() - t0))
