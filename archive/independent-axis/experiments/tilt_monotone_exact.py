"""Exact form of Assumption T for every prism
(paper/IDENTIFIABILITY_THEORY_2026_09_18.md, section 1), 2026-09-20.

For prism i with tilt slope m_i, exit-face point p_i, internal incidence
b_i = a_i + phi_i, sin c_i = n_i sin b_i, exit direction theta_i = c_i - phi_i:

    dX/dm_i = Lambda_{i+1} (cos phi_i sin(c_i - b_i) / cos theta_i)
              [ l_i cos phi_i / (sin b_i cos c_i cos theta_i) - p_i / cos b_i ],

    l_i = D_i - m_i p_i + E_{i+1}                 (effective remaining distance),
    E_j = tau_j' (3 + m_j p_j) + (D_j - m_j p_j + E_{j+1}) T_j' / lambda_j,   E_4 = 0,
    lambda_j = (1 - m_j t_out,j)/(1 - m_j tau_j),  Lambda_{i+1} = prod_{j>i} lambda_j,

tau_j' = d tan(a_j)/d tan(theta_in,j), T_j' = d tan(theta_out,j)/d tan(theta_in,j),
D_1 = D_2 = gap, D_3 = d_W.  Every ingredient of E_j is positive when the
glass path 3 + m_j p_j and the air path D_j - m_j p_j are positive, so the
position is increasing in tilt i if and only if

    l_i cos phi_i > p_i tan b_i cos c_i cos theta_i,

and max |tan b| cos c = n - sqrt(n^2 - 1) gives the sufficient condition
l_i cos phi_i > (n_i - sqrt(n_i^2 - 1)) |p_i|.

  verify   the closed form against central finite differences of the exact
           transfer, all three prisms, random admissible states.
  battery  on a 24^3 phase grid of each battery truth: the physical path
           conditions and the margin of the criterion (grid evaluation; the
           rigorous per-instance statement remains certify_tilt_monotone.py).
Run from the repo root.  No archive input; no search over parameters.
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
from risley_lattice.model import battery_cases, LO, HI        # noqa: E402
from risley_lattice import monotone as mono                   # noqa: E402

OUT = os.path.join(ROOT, 'experiments', 'results', 'identifiability_2026_09_18')
SRC, THK = mono.SRC, mono.THK


def transfer(th0, m, n, g, dW, p0):
    """Exact per-axis transfer with tilt slopes m (arrays).  Returns X and
    the per-prism quantities used by the closed form, or None at TIR."""
    th = np.broadcast_to(np.asarray(th0, float), np.shape(m[0])).copy()
    y = p0 + SRC * np.tan(th)
    st = []
    for j in range(3):
        phi = np.arctan(m[j]); a = np.arcsin(np.sin(th) / n[j]); b = a + phi
        q = n[j] * np.sin(b)
        if np.any(np.abs(q) >= 1.0):
            return None
        c = np.arcsin(q); tho = c - phi
        if np.any(np.abs(tho) >= np.pi / 2):
            return None
        tau = np.tan(a); t_in = np.tan(th); t_out = np.tan(tho)
        pe = (y + THK * tau) / (1.0 - m[j] * tau)
        lam = (1.0 - m[j] * t_out) / (1.0 - m[j] * tau)
        D = g if j < 2 else dW
        st.append({'phi': phi, 'a': a, 'b': b, 'c': c, 'th_in': th, 'th_out': tho, 'tau': tau, 't_in': t_in,
                   't_out': t_out, 'pe': pe, 'lam': lam, 'D': D, 'm': m[j], 'n': n[j]})
        y = pe * (1.0 - m[j] * t_out) + D * t_out
        th = tho
    return y, st


def closed_form(st):
    """dX/dm_i for i = 1..3, the criterion margins and the path conditions."""
    E = 0.0; Lam = 1.0; out = [None] * 3
    for j in (2, 1, 0):
        s = st[j]
        l_eff = s['D'] - s['m'] * s['pe'] + E
        sb = np.sin(s['b']); ratio = np.where(np.abs(sb) > 1e-9, np.sin(s['c'] - s['b']) / np.where(np.abs(sb) > 1e-9, sb, 1.0), s['n'] - 1.0)
        dX = Lam * np.cos(s['phi']) / np.cos(s['th_out']) * (
            l_eff * np.cos(s['phi']) * ratio / (np.cos(s['c']) * np.cos(s['th_out'])) - s['pe'] * np.sin(s['c'] - s['b']) / np.cos(s['b']))
        margin = l_eff * np.cos(s['phi']) - s['pe'] * np.tan(s['b']) * np.cos(s['c']) * np.cos(s['th_out'])
        suff = l_eff * np.cos(s['phi']) - (s['n'] - np.sqrt(s['n']**2 - 1.0)) * np.abs(s['pe'])
        out[j] = {'dX': dX, 'margin': margin, 'sufficient_margin': suff, 'l_eff': l_eff,
                  'glass_path': THK + s['m'] * s['pe'], 'air_path': s['D'] - s['m'] * s['pe']}
        # recursion to the entry of prism j
        tau_p = s['n']**2 / (s['n']**2 + (s['n']**2 - 1.0) * s['t_in']**2) ** 1.5
        T_p = (np.cos(s['th_in'])**2 / np.cos(s['th_out'])**2) * np.cos(s['b']) * np.cos(s['th_in']) / (np.cos(s['c']) * np.cos(s['a']))
        E = tau_p * (THK + s['m'] * s['pe']) + (s['D'] - s['m'] * s['pe'] + E) * T_p / s['lam']
        Lam = Lam * s['lam']
    return out


def mode_verify(trials=60000, seed=4):
    rng = np.random.default_rng(seed)
    worst = [0.0, 0.0, 0.0]; count = 0; sign_agree = True
    for _ in range(trials):
        n = rng.uniform(1.3, 1.8, 3); th0 = np.radians(rng.uniform(-25, 25)); g = rng.uniform(2, 15); dW = rng.uniform(50, 200)
        p0 = rng.uniform(-5, 5); m = [np.array([np.tan(np.arcsin(np.sin(np.radians(rng.uniform(-18, 18))) * rng.uniform(-1, 1)))]) for _ in range(3)]
        base = transfer(th0, m, n, g, dW, p0)
        if base is None:
            continue
        cf = closed_form(base[1]); ok = True; fd = []
        for i in range(3):
            h = 1e-6; mp = [x.copy() for x in m]; mm = [x.copy() for x in m]; mp[i] = mp[i] + h; mm[i] = mm[i] - h
            rp, rm = transfer(th0, mp, n, g, dW, p0), transfer(th0, mm, n, g, dW, p0)
            if rp is None or rm is None:
                ok = False; break
            fd.append((rp[0] - rm[0]) / (2 * h))
        if not ok:
            continue
        count += 1
        for i in range(3):
            worst[i] = max(worst[i], float(np.max(np.abs(fd[i] - cf[i]['dX']) / (1.0 + np.abs(cf[i]['dX'])))))
            sign_agree &= bool(np.all(np.sign(cf[i]['dX']) == np.sign(cf[i]['margin'])))
    return {'states': count, 'worst_relative_error_prism_1_2_3': worst, 'sign_of_derivative_equals_sign_of_margin': bool(sign_agree)}


def mode_battery(G=24):
    ph = 2 * np.pi * (np.arange(G) + 0.5) / G
    g1, g2, g3 = [x.ravel() for x in np.meshgrid(ph, ph, ph, indexing='ij')]
    rows = {}
    for ci in range(30):
        c = battery_cases()[ci]; A = np.sin(c[3:6] * mono.DEG); rep = {}
        for axis, trig, ib, ip in (('x', np.cos, 14, 16), ('y', np.sin, 15, 17)):
            s = [A[i] * trig(gg) for i, gg in enumerate((g1, g2, g3))]
            m = [si / np.sqrt(1.0 - si * si) for si in s]
            r = transfer(c[ib] * mono.DEG, m, c[9:12], c[13], c[12], c[ip])
            if r is None:
                rep[axis] = 'torus reaches TIR'; continue
            cf = closed_form(r[1])
            rep[axis] = {'min_margin': [float(o['margin'].min()) for o in cf],
                         'min_sufficient_margin': [float(o['sufficient_margin'].min()) for o in cf],
                         'min_glass_path': [float(o['glass_path'].min()) for o in cf],
                         'min_air_path': [float(o['air_path'].min()) for o in cf],
                         'max_abs_exit_position': [float(np.abs(st_['pe']).max()) for st_ in r[1]],
                         'min_dX_dm': [float(o['dX'].min()) for o in cf]}
        rows['case%d' % ci] = rep
    good = [k for k, v in rows.items() if all(isinstance(v[a], dict) for a in ('x', 'y'))]
    summary = {'cases_evaluated': len(good),
               'criterion_positive_everywhere': all(min(rows[k][a]['min_margin']) > 0 for k in good for a in ('x', 'y')),
               'sufficient_condition_everywhere': all(min(rows[k][a]['min_sufficient_margin']) > 0 for k in good for a in ('x', 'y')),
               'smallest_glass_path': min(min(rows[k][a]['min_glass_path']) for k in good for a in ('x', 'y')),
               'smallest_air_path': min(min(rows[k][a]['min_air_path']) for k in good for a in ('x', 'y')),
               'smallest_margin': min(min(rows[k][a]['min_margin']) for k in good for a in ('x', 'y')),
               'smallest_sufficient_margin': min(min(rows[k][a]['min_sufficient_margin']) for k in good for a in ('x', 'y')),
               'largest_exit_position': max(max(rows[k][a]['max_abs_exit_position']) for k in good for a in ('x', 'y'))}
    return {'grid': G, 'summary': summary, 'cases': rows}


if __name__ == '__main__':
    modes = sys.argv[1:] or ['verify', 'battery']
    os.makedirs(OUT, exist_ok=True)
    for mname in modes:
        t0 = time.time()
        res = {'verify': mode_verify, 'battery': mode_battery}[mname]()
        res['_mode'] = mname; res['_time_s'] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(OUT, 'tilt_exact_' + mname + '.json'), 'w'), indent=1, default=float)
        print(mname, json.dumps({k: v for k, v in res.items() if k not in ('cases',)}, default=float))
