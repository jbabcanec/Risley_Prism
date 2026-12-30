"""Layer 2 (finite record) per-instance constants for the identifiability
theory (paper/IDENTIFIABILITY_THEORY_2026_09_18.md), 2026-09-18.

  rotor   torus Fourier coefficients of the complex scan on a 32^3 phase
          grid, their decay per lattice shell, the Hann-window leakage onto
          each generator at K samples (normalized by the window DC gain),
          the nearest strong line, and the nearest lattice relations.
  torus   the orbit-to-torus fixed-point bound: each coefficient of the
          difference of two admissible torus functions is bounded by the
          sample tolerance plus window leakage of the others, iterated
          downward from the class profile 2|zeta_m|; the sup bound sums the
          lines; scanned over K = 200 .. 3200.
  coverage the covering radius of the rotor orbit on the torus as a function
          of the record length (full torus for the complex scan, folded
          cube for one axis), and the pointwise error of k-th order local
          interpolation of the torus function implied by its derivative
          norms sum |m|^k |zeta_m|.  An estimate: it uses the derivative
          norms of the true system and ignores the interpolation constant.
Battery scans only; no archive input; no search.
"""
import os
import sys
import json
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'reverse_problem_v2')):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np                                     # noqa: E402
from risley_lattice.model import battery_cases          # noqa: E402
from risley_lattice import monotone as mono            # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')


def torus_function(c, G=32):
    g = 2 * np.pi * np.arange(G) / G
    g1, g2, g3 = np.meshgrid(g, g, g, indexing='ij')
    A = np.sin(c[3:6] * mono.DEG)
    out = {}
    for axis in ('x', 'y'):
        ib, ip = (14, 16) if axis == 'x' else (15, 17)
        trig = np.cos if axis == 'x' else np.sin
        s = [A[i] * trig(gi).ravel() for i, gi in enumerate((g1, g2, g3))]
        ch = mono.chain(c[ib] * mono.DEG, s, list(c[9:12]))
        if ch['clip'].any():
            return None
        p = c[ip] + mono.SRC * np.tan(c[ib] * mono.DEG)
        for i in range(1, 4):
            ta, tb, mi = ch['t%d' % (2 * i - 1)], ch['t%d' % (2 * i)], ch['m%d' % i]
            p = (p + mono.THK * ta) / (1.0 - mi * ta)
            p = p * (1.0 - mi * tb) + (c[13] if i < 3 else c[12]) * tb
        out[axis] = p.reshape(G, G, G)
    return out['x'] + 1j * out['y']


def hann_dtft(x, K):
    x = np.atleast_1d(x).astype(float)

    def D(u):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.sin(K * u / 2) / (K * np.sin(u / 2))
        return np.where(np.abs(np.sin(u / 2)) < 1e-12, 1.0, r)
    return np.abs(0.5 * D(x) + 0.25 * D(x - 2 * np.pi / K) + 0.25 * D(x + 2 * np.pi / K))


def lattice(c, G=32):
    Z = torus_function(c, G)
    if Z is None:
        return None
    zeta = np.fft.fftn(Z) / Z.size
    M = np.fft.fftfreq(G, 1 / G).astype(int)
    m1, m2, m3 = np.meshgrid(M, M, M, indexing='ij')
    omega = mono.OMEGA_K * c[:3]
    f = ((m1 * omega[0] + m2 * omega[1] + m3 * omega[2]).ravel() + np.pi) % (2 * np.pi) - np.pi
    return {'zeta': zeta.ravel(), 'm': np.stack([m1.ravel(), m2.ravel(), m3.ravel()], 1),
            'L1': (np.abs(m1) + np.abs(m2) + np.abs(m3)).ravel(), 'f': f, 'scale': float(np.abs(Z).max()), 'omega': omega}


def mode_rotor(cases=(0, 3, 7), K=200):
    out = {}
    W0 = hann_dtft(np.array([0.0]), K)[0]
    for ci in cases:
        c = battery_cases()[ci]; L = lattice(c)
        if L is None:
            out['case%d' % ci] = 'torus not TIR-free'; continue
        amp = np.abs(L['zeta']); L1 = L['L1']; f = L['f']; omega = L['omega']; m = L['m']
        shells = [float(amp[L1 == l].max()) for l in range(0, 9)]
        ls = np.arange(2, 9); eta = float(-np.polyfit(ls, np.log([amp[L1 == l].max() for l in ls]), 1)[0])
        gens = []
        for i in range(3):
            e = np.zeros(3, int); e[i] = 1
            gen = (m == e).all(1); a_gen = float(amp[gen][0])
            others = ~gen & (L1 > 0)
            fi = (omega[i] + np.pi) % (2 * np.pi) - np.pi
            lk = float((amp[others] * hann_dtft(f[others] - fi, K) / W0).sum())
            strong = others & (amp > 0.01 * a_gen)
            d = np.abs((f - fi + np.pi) % (2 * np.pi) - np.pi); d[~strong] = np.inf; j = int(np.argmin(d))
            gens.append({'amplitude': a_gen, 'leakage': lk, 'leakage_ratio': lk / a_gen,
                         'nearest_strong_line': m[j].tolist(), 'its_amplitude': float(amp[j]),
                         'distance_rad_per_sample': float(d[j]), 'resolution_2pi_over_K': 2 * np.pi / K})
        q = np.array([(a, b, cc) for a in range(-6, 7) for b in range(-6, 7) for cc in range(-6, 7) if (a, b, cc) != (0, 0, 0)])
        r = np.abs((q @ omega + np.pi) % (2 * np.pi) - np.pi); k = np.argsort(r)[:3]
        out['case%d' % ci] = {'speeds': c[:3].tolist(), 'wedges_deg': c[3:6].tolist(), 'scale': L['scale'],
                              'shell_max': shells, 'decay_eta': eta, 'generators': gens,
                              'nearest_relations': [{'q': q[j].tolist(), 'dist': float(r[j])} for j in k]}
    return {'K': K, 'window': 'Hann', 'cases': out}


def mode_torus(cases=(0, 3, 7), Ks=(200, 400, 800, 1600, 3200), eps_rel=1e-5):
    out = {}
    for ci in cases:
        c = battery_cases()[ci]; L = lattice(c)
        if L is None:
            continue
        amp = np.abs(L['zeta']); L1 = L['L1']; f = L['f']; scale = L['scale']
        beta = 2 * amp; keep = (beta > 1e-7 * scale) & (L1 > 0); idx = np.where(keep)[0]
        fs = f[idx]; bs = beta[idx]
        d = (fs[None, :] - fs[:, None] + np.pi) % (2 * np.pi) - np.pi
        rows = []
        for K in Ks:
            W0 = hann_dtft(np.array([0.0]), K)[0]
            Lam = hann_dtft(d.ravel(), K).reshape(d.shape) / W0; np.fill_diagonal(Lam, 0.0)
            eps1 = eps_rel * scale; b = bs.copy()
            for it in range(500):
                nb = np.minimum(bs, eps1 / W0 + Lam @ b)
                if np.max(np.abs(nb - b)) < 1e-13:
                    break
                b = nb
            det = b < 0.999 * bs
            sup_bound = float(b.sum() + beta[~keep & (L1 > 0)].sum())
            rows.append({'K': K, 'T_s': K / 20, 'lines': int(len(idx)), 'improved': int(det.sum()),
                         'sup_bound_over_scale': sup_bound / scale, 'undetermined_mass_over_scale': float(bs[~det].sum() / scale),
                         'floor_lines_times_eps': float(len(idx) * eps1 / W0 / scale)})
        out['case%d' % ci] = {'scale': scale, 'eps_rel': eps_rel, 'rows': rows}
    return out


def mode_coverage(cases=(0, 3, 7), Ts=(10, 30, 100, 300, 1000, 3000), seed=0):
    import math
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed); out = {}
    Qfull = rng.uniform(0, 2 * np.pi, (6000, 3)); Qfold = rng.uniform(0, np.pi, (6000, 3))
    for ci in cases:
        c = battery_cases()[ci]; L = lattice(c, 32)
        if L is None:
            continue
        om = 2 * np.pi * c[:3]; ay = np.radians(c[6:9]); speed = float(np.linalg.norm(om))
        amp = np.abs(L['zeta']); m1 = np.abs(L['m']).sum(1).astype(float); scale = L['scale']
        Lk = {k: float((amp * m1 ** k).sum()) for k in range(1, 9)}
        rows = []
        for T in Ts:
            t = np.arange(0, T, min(0.02 / speed, 1e-3))
            g = (ay[None, :] + om[None, :] * t[:, None]) % (2 * np.pi)
            rho_full = float(cKDTree(g, boxsize=2 * np.pi).query(Qfull)[0].max())
            rho_fold = float(cKDTree(np.arccos(np.cos(g))).query(Qfold)[0].max())
            err, k = min((Lk[k] * rho_fold ** k / math.factorial(k), k) for k in Lk)
            rows.append({'T_s': T, 'covering_radius_full_torus_rad': rho_full, 'covering_radius_one_axis_rad': rho_fold,
                         'interpolation_error_over_scale': err / scale, 'order': k})
        out['case%d' % ci] = {'speeds': c[:3].tolist(), 'scale': scale,
                              'derivative_norms_over_scale': {str(k): v / scale for k, v in Lk.items()}, 'rows': rows}
    return {'cases': out}


if __name__ == '__main__':
    modes = sys.argv[1:] or ['rotor', 'torus']
    os.makedirs(OUT, exist_ok=True)
    for mmode in modes:
        t0 = time.time()
        res = {'rotor': mode_rotor, 'torus': mode_torus, 'coverage': mode_coverage}[mmode]()
        res['_mode'] = mmode; res['_time_s'] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(OUT, mmode + '.json'), 'w'), indent=1, default=float)
        print(mmode, 'done in %.0fs' % (time.time() - t0))
