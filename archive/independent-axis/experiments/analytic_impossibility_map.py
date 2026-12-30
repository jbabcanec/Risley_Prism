#!/usr/bin/env python3
"""Analytic impossibility map for the independent-axis three-prism model.

Companion to experiments/ANALYTIC_IMPOSSIBILITY_MAP.md. Every inequality is
the complement of the margin class C(g, nu, a_min, a_max, beta_max, m_TIR)
defined there. This script

  1. regenerates the campaign truths (risley_lattice.model.case_at, seed
     424242) for the 18,402 archived failures (exact IDs) and for a labelled
     SURROGATE recovered population (all other indices in 0..995899; the
     campaign archive that lists the 651,172 recovered IDs is not on disk);
  2. evaluates the closed-form map at eta = 1e-5 and 1e-7, tau = 1e-3
     (native units), T = 80 s;
  3. checks the uniform derivative bounds against the exact Jacobian
     (fmodel.forward_iv) and the witness record bounds against the actual
     record difference on random class machines;
  4. interval-verifies the constructed witness pairs (ambiguity.certify_pair,
     all 1600 samples) for every flagged witnessed failure and a random
     subsample of flagged surrogate cases;
  5. saves counts, ratio distributions, the constants table and input hashes
     to experiments/results/analytic_map_2026_10_22/.

No solver is run. No truth-initialized recovery. Nothing is committed.
Run from the repository root:  python experiments/analytic_impossibility_map.py
"""
import os
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.model import LO, HI, RG, N_PAR, NAMES, SRC, THK, case_at  # noqa: E402
from risley_lattice.model import vec2pat  # noqa: E402

DEG = np.pi / 180.0
N_LO, N_HI = 1.3, 1.8                 # glass box
GAP_HI, DW_HI, BP_HI = 15.0, 200.0, 5.0
AX_HI = 18.0 * DEG
TAU = 1e-3                            # native tolerance, every coordinate
TAUP = TAU * (1.0 + 1e-6)             # witness separation 2 tau+ (strictness)
TOBS = 80.0
NPTS = 1600
ETAS = (1e-5, 1e-7)
SEED0 = 424242
ID_MAX = 995899                        # retained campaign IDs lie in 0..995899
CLASS_PATH = ROOT / 'experiments/results/lisa_2026_09_10/classification_all/cases.jsonl'
OUT = ROOT / 'experiments/results/analytic_map_2026_10_22'
FAMILIES = ('TIR', 'INV', 'PHASE', 'SPEED', 'SIGN', 'PAIR', 'THIN')


# ----------------------------------------------------------------- chain
def tir_chain(V):
    """Vectorised closed-form worst-case angle chain (Lisa C1, re-derived in
    the note). V: (N,18). Returns margins (N,2,3) in rad (a prism after a
    nonpositive margin gets -inf) and m_tir = min margin (N,)."""
    V = np.atleast_2d(V)
    N = V.shape[0]
    margins = np.full((N, 2, 3), -np.inf)
    for ax, bcol in enumerate((14, 15)):
        s = np.abs(V[:, bcol]) * DEG
        alive = np.ones(N, bool)
        for i in range(3):
            n = V[:, 9 + i]
            a = np.abs(V[:, 3 + i]) * DEG
            with np.errstate(invalid='ignore'):
                u = np.arcsin(np.sin(s) / n)
                m = np.arcsin(1.0 / n) - (u + a)
            m = np.where(alive, m, -np.inf)
            margins[:, ax, i] = m
            alive = alive & (m > 0)
            with np.errstate(invalid='ignore'):
                s = np.where(alive, np.arcsin(np.clip(n * np.sin(u + a), -1, 1)) - a, np.nan)
    return margins, margins.reshape(N, -1).min(axis=1)


def class_constants(m_star, A, B, Tobs=TOBS):
    """Uniform constants over the class C(., ., ., A, B, m_star) (all rad).
    Vectorised over machines; everything else at the box extreme. Entries
    are upper bounds valid for every point of the class and every t."""
    m_star = np.asarray(m_star, float); A = np.asarray(A, float); B = np.asarray(B, float)
    ok = m_star > 0
    ms = np.where(ok, m_star, 1e-300)
    zeta = np.clip(np.cos(ms) - np.sqrt(N_LO ** 2 - 1.0) * np.sin(ms), 0.0, 1.0)
    kappa = np.sqrt(np.clip(1.0 - zeta ** 2, 0.0, 1.0))
    kappa = np.where(ok, kappa, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inv_kappa = np.where(kappa > 0, 1.0 / kappa, np.inf)
    icap = np.arcsin(1.0 / N_LO) - ms
    asz = np.arcsin(zeta)
    s = [B]; u = []; iota = []; dev = []
    for i in range(3):
        ui = np.arcsin(np.clip(np.sin(s[i]) / N_LO, 0, 1))
        ii = np.minimum(ui + A, icap)
        # sup over the admissible (n, iota) region of asin(n sin iota) - iota
        capped = N_HI * np.sin(ii) > zeta
        d_unc = np.arcsin(np.clip(N_HI * np.sin(ii), 0, 1)) - ii
        d_cap = asz - np.arcsin(np.clip(zeta / N_HI, 0, 1))
        di = np.where(capped, d_cap, d_unc)
        arg3 = N_HI * np.sin(ui + A)
        with np.errstate(invalid='ignore'):
            c3 = np.where(arg3 < 1.0, np.arcsin(np.clip(arg3, 0, 1)) - A, np.inf)
        s.append(np.minimum(np.minimum(asz, s[i] + di), c3))
        u.append(ui); iota.append(ii); dev.append(di)
    s = np.stack(s, -1); u = np.stack(u, -1); iota = np.stack(iota, -1); dev = np.stack(dev, -1)
    T = np.tan(s); Q = 1.0 + T ** 2
    M = np.tan(A)
    Delta = np.array([THK + GAP_HI, THK + GAP_HI, THK + DW_HI])
    P = [BP_HI + SRC * np.tan(B)]
    S = []; Dm = []; V = []
    tu = np.tan(u)
    for i in range(3):
        dm = 1.0 - M * tu[..., i]
        Si = (THK + M * P[i]) / dm
        # |tan theta' - tan theta_1| <= min(T + tan u, Q * max deviation)
        Vi = np.minimum(T[..., i + 1] + tu[..., i], Q[..., i + 1] * dev[..., i])
        S.append(Si); Dm.append(dm); V.append(Vi)
        P.append(P[i] + Delta[i] * T[..., i + 1] + Si * Vi)
    S = np.stack(S, -1); Dm = np.stack(Dm, -1); V = np.stack(V, -1); P = np.stack(P, -1)
    ik = inv_kappa[..., None]
    err = np.errstate(invalid='ignore', over='ignore', divide='ignore'); err.__enter__()
    Ch = ik / np.cos(u)                                  # |dtheta'/dtheta|
    Dh = N_HI * ik - 1.0                                 # |dtheta'/dphi|
    Eh = np.sin(A)[..., None] * ik / np.cos(u)           # |dtheta'/dn|
    Ah = 1.0 + M[..., None] * V / Dm                     # |dp'/dp|
    sec2u = 1.0 + tu ** 2
    Q1 = Q[..., 1:]
    Bh = Delta * Q1 * Ch + S * (Q1 * Ch + sec2u / N_LO) + V * S * M[..., None] * sec2u / (N_LO * Dm)
    Pih = (Delta + S) * Q1 * Dh + V * (1.0 + M[..., None] ** 2) * (P[..., :3] + THK * tu) / Dm ** 2
    Nh = (Delta + S) * Q1 * Eh + V * S * M[..., None] * sec2u * tu / (N_LO * Dm) + S * sec2u * tu / N_LO
    Acal = np.ones(P.shape[:-1] + (4,))
    for i in range(2, -1, -1):
        Acal[..., i] = Acal[..., i + 1] * Ah[..., i]
    Gcal = np.zeros_like(Acal)
    for i in range(2, -1, -1):
        Gcal[..., i] = Bh[..., i] * Acal[..., i + 1] + Ch[..., i] * Gcal[..., i + 1]
    Wphi = Pih * Acal[..., 1:] + Dh * Gcal[..., 1:]      # per radian of phi_i
    Gn = Nh * Acal[..., 1:] + Eh * Gcal[..., 1:]         # per unit n_i
    err.__exit__(None, None, None)
    return dict(ok=ok, zeta=zeta, kappa=kappa, s=s, u=u, iota=iota, dev=dev, T=T, Q=Q, M=M,
                Delta=Delta, P=P, S=S, Dm=Dm, V=V, Ch=Ch, Dh=Dh, Eh=Eh, Ah=Ah, Bh=Bh, Pih=Pih,
                Nh=Nh, Acal=Acal, Gcal=Gcal, Wphi=Wphi, Gn=Gn, G_dW=T[..., 3],
                G_gap=T[..., 1] * Acal[..., 1] + T[..., 2] * Acal[..., 2], G_bp=Acal[..., 0],
                G_ba=SRC * (1.0 + np.tan(B) ** 2) * Acal[..., 0] + Gcal[..., 0], Tobs=Tobs)


def machine_class(V):
    """Class symbols of each machine: g, nu [Hz], a_min, a_max, beta_max,
    m_tir [rad]."""
    V = np.atleast_2d(V)
    Nn = V[:, :3]
    g = np.inf * np.ones(V.shape[0])
    for i in range(3):
        for j in range(i + 1, 3):
            g = np.minimum(g, np.minimum(np.abs(Nn[:, i] - Nn[:, j]), np.abs(Nn[:, i] + Nn[:, j])))
    a = np.abs(V[:, 3:6]) * DEG
    _, m = tir_chain(V)
    return dict(g=g, nu=np.abs(Nn).min(1), a_min=a.min(1), a_max=a.max(1),
                beta_max=np.maximum(np.abs(V[:, 14]), np.abs(V[:, 15])) * DEG, m_tir=m)


def gains_native(V, c):
    """Uniform bounds on |dF/dtheta_j| in native units (per Hz, per degree,
    per unit index, per length), valid for all t in [0,T]. (N,18)."""
    V = np.atleast_2d(V)
    a = np.abs(V[:, 3:6]) * DEG
    W = np.sin(a) * c['Wphi']
    G = np.zeros((V.shape[0], N_PAR))
    G[:, 0:3] = 2 * np.pi * c['Tobs'] * W
    G[:, 3:6] = c['Wphi'] * DEG
    G[:, 6:9] = W * DEG
    G[:, 9:12] = c['Gn']
    G[:, 12] = c['G_dW']; G[:, 13] = c['G_gap']
    G[:, 14] = c['G_ba'] * DEG; G[:, 15] = c['G_ba'] * DEG
    G[:, 16] = c['G_bp']; G[:, 17] = c['G_bp']
    return G


# ------------------------------------------------------------- thin trade
def d_fun(x, nu):
    return np.sqrt(nu * nu + (nu * nu - 1.0) * x) - 1.0


def sup_Hx(X, nlo, nhi, klo, khi, nx=16, nn=2):
    """Rigorous sup over x in [0,X], nu in [nlo,nhi], kappa in [klo,khi] of
    |nu(nu^2+1+(nu^2-1)x)/(2R^3) + kappa(nu^2-1)/(2R)|, R = sqrt(nu^2+(nu^2-1)x),
    by interval evaluation on sub-boxes using the monotone pieces. Vectorised
    over machines (leading axis)."""
    X = np.asarray(X, float)[:, None, None]
    nlo = np.asarray(nlo, float)[:, None, None]; nhi = np.asarray(nhi, float)[:, None, None]
    klo = np.asarray(klo, float)[:, None, None]; khi = np.asarray(khi, float)[:, None, None]
    fx = np.linspace(0, 1, nx + 1); fn = np.linspace(0, 1, nn + 1)
    xa = X * fx[None, :-1, None]; xb = X * fx[None, 1:, None]
    na = nlo + (nhi - nlo) * fn[None, None, :-1]; nb = nlo + (nhi - nlo) * fn[None, None, 1:]

    def R(n, x):
        return np.sqrt(n * n + (n * n - 1.0) * x)

    def num(n, x):
        return n * (n * n + 1.0 + (n * n - 1.0) * x)
    Rlo = R(na, xa); Rhi = R(nb, xb)
    E1lo = num(na, xa) / (2 * Rhi ** 3); E1hi = num(nb, xb) / (2 * Rlo ** 3)
    E2lo = (na * na - 1.0) / (2 * Rhi); E2hi = (nb * nb - 1.0) / (2 * Rlo)
    prods = np.stack([klo * E2lo, klo * E2hi, khi * E2lo, khi * E2hi])
    lo = E1lo + prods.min(0); hi = E1hi + prods.max(0)
    best = np.maximum(np.abs(lo), np.abs(hi)).reshape(X.shape[0], -1).max(1)
    return best * (1 + 1e-12)


def plate_dnu(sb, nlo, nhi):
    """sup over |theta| <= sb, nu in [nlo,nhi] of |d/dnu tan(asin(sin theta/nu))|
    = nu sin theta (nu^2 - sin^2 theta)^(-3/2)."""
    si = np.sin(sb)
    return nhi * si / (nlo ** 2 - si ** 2) ** 1.5


def plate_dnu_dtheta(sb, nlo, nhi):
    """sup of |d^2/(dtheta dnu) tan(asin(sin theta/nu))|
    = nu cos theta (nu^2 + 2 sin^2 theta)(nu^2 - sin^2 theta)^(-5/2)."""
    si = np.sin(sb)
    return nhi * (nhi ** 2 + 2 * si ** 2) / (nlo ** 2 - si ** 2) ** 2.5


def thin_trade(V, i, delta, declared=None):
    """Glass/angle/beam trade of prism i for every machine:
        n -> n + delta,  sin(ax') = rho sin(ax),  rho = d(x*,n)/d(x*,n'),
        bm_px -> bm_px - THK [pi(beta_x,n') - pi(beta_x,n)]  (same for y),
    pi(theta,nu) = tan(asin(sin theta/nu)) the internal slope, so the constant
    part of the plate displacement is compensated by the beam position.
    Returns the closed-form record-difference bound (N,), the partner
    machines (N,18), an admissibility mask, and diagnostics. declared =
    (m_star, A, B) in rad evaluates the bound on the declared class instead
    of the machine-specific margins (constants table)."""
    V = np.atleast_2d(V)
    n = V[:, 9 + i]; a = np.abs(V[:, 3 + i]) * DEG
    sgn = np.where(V[:, 3 + i] < 0, -1.0, 1.0)
    n2 = n + delta
    cls = machine_class(V)
    if declared is not None:
        for key, val in zip(('m_tir', 'a_max', 'beta_max'), declared):
            cls[key] = np.full(V.shape[0], float(val))
    c0 = class_constants(cls['m_tir'], cls['a_max'], cls['beta_max'])
    s_i = c0['s'][:, i]; X = np.tan(s_i) ** 2; xstar = X / 2.0
    rho = d_fun(xstar, n) / d_fun(xstar, n2)
    a2 = np.arcsin(np.clip(rho * np.sin(a), 0, 1))
    Bm = V.copy(); Bm[:, 9 + i] = n2; Bm[:, 3 + i] = sgn * a2 / DEG

    def pi_fun(theta_deg, nu):
        st = np.sin(theta_deg * DEG)
        return st / np.sqrt(nu * nu - st * st)
    Cx = THK * (pi_fun(V[:, 14], n2) - pi_fun(V[:, 14], n))
    Cy = THK * (pi_fun(V[:, 15], n2) - pi_fun(V[:, 15], n))
    Bm[:, 16] = V[:, 16] - Cx; Bm[:, 17] = V[:, 17] - Cy
    adm = ((Bm[:, 9 + i] >= LO[9 + i]) & (Bm[:, 9 + i] <= HI[9 + i]) & (np.abs(Bm[:, 3 + i]) <= HI[3 + i])
           & (np.abs(Bm[:, 16]) <= HI[16]) & (np.abs(Bm[:, 17]) <= HI[17]))
    # constants at the worst corner of the (n, a) rectangle spanned by the
    # two machines (largest index, largest wedge): the chain margin is
    # decreasing in both, so every point of the rectangle has a larger margin
    Cm = V.copy(); Cm[:, 9 + i] = np.maximum(n, n2); Cm[:, 3 + i] = sgn * np.maximum(a, a2) / DEG
    _, m_c = tir_chain(Cm)
    m_use = cls['m_tir'] if declared is not None else np.minimum(cls['m_tir'], m_c)
    A_use = np.maximum(cls['a_max'], a2)
    c = class_constants(m_use, A_use, cls['beta_max'])
    nlo, nhi = np.minimum(n, n2), np.maximum(n, n2); ag = np.maximum(a, a2)
    kstar = (rho - 1.0) / delta
    kl = np.minimum(kstar, kstar / rho); kh = np.maximum(kstar, kstar / rho)
    Kk = np.maximum(np.abs(kl), np.abs(kh))
    sig = np.sin(ag); w = 1.0 / np.cos(ag)
    Hstar = (1 + xstar) * xstar / nlo ** 3 + (1 + xstar) ** 2 / d_fun(xstar, nlo)
    Hx = sup_Hx(X, nlo, nhi, kl, kh)
    kap = c['kappa']; io = c['iota'][:, i]; u = c['u'][:, i]; tu = np.tan(u); si = np.sin(io)
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ik = np.where(kap > 0, 1.0 / kap, np.inf)
        D = nhi * ik - 1.0
        D2 = nhi * (nhi ** 2 - 1) * si * ik ** 3
        D3 = nhi * (nhi ** 2 - 1) * (1 + 2 * nhi ** 2 * si ** 2) * ik ** 5
        dnD = (1.0 + (nhi ** 2 - 1) * si * tu) * ik ** 3
        dnD2 = (si * (3 * nhi ** 2 - 1) + (nhi ** 2 - 1) * (1 + 2 * nhi ** 2 * si ** 2) * tu) * ik ** 5
        I2 = dnD2 * w ** 2 + dnD * sig * w ** 3 + Kk * (2 * (D2 * w ** 2 + D * sig * w ** 3)
                                                      + sig * (D3 * w ** 3 + 3 * D2 * sig * w ** 4 + D * (1 + 2 * sig ** 2) * w ** 5))
        # exit-angle mismatch of prism i (first order in sigma with the
        # cancellation at x*, plus the second-order remainder)
        dth = abs(delta) * (sig * (abs(delta) * Hstar + (X / 2.0) * Hx) + 0.5 * sig ** 2 * I2)
        # internal slope change from the index alone (plate displacement)
        dt1 = abs(delta) * plate_dnu(s_i, nlo, nhi)
        dm = np.abs(rho - 1.0) * np.sin(a) * w ** 3
        P = c['P'][:, i]; S = c['S'][:, i]; M = c['M']; Dm = c['Dm'][:, i]
        Q = c['Q'][:, i + 1]; Delta = c['Delta'][i]; Tn = c['T'][:, i + 1]
        Mo = np.tan(ag)                      # the traded prism's own slope bound
        ds = (P + THK * tu) / Dm ** 2 * dm + S * Mo / Dm * dt1
        dh_dm = tu * (THK * tu + P) / Dm ** 2
        dh_dt = Mo * (2 * THK * tu + P + THK * Mo * tu ** 2) / Dm ** 2
        E = Delta * Q * dth + dh_dm * dm + dh_dt * dt1 + ds * Tn + S * Q * dth
        # beam-position compensation: residual from upstream modulation of
        # the incidence (Dev_up) and from the upstream and own position gains
        dev_up = c['dev'][:, :i].sum(1) if i > 0 else np.zeros(V.shape[0])
        comp_mod = THK * abs(delta) * dev_up * plate_dnu_dtheta(s_i, nlo, nhi)
        C_abs = THK * abs(delta) * plate_dnu(cls['beta_max'], nlo, nhi)
        dev_own = np.arcsin(np.clip(nhi * np.sin(u + ag), 0, 1)) - (u + ag)
        dev_own = np.where(nhi * np.sin(u + ag) < 1.0, dev_own, c['dev'][:, i])
        Ah_own = 1.0 + np.tan(ag) * np.minimum(Tn + tu, Q * dev_own) / (1.0 - np.tan(ag) * tu)
        prod_up = np.prod(c['Ah'][:, :i], axis=1) if i > 0 else np.ones(V.shape[0])
        comp_gain = C_abs * (prod_up * Ah_own - 1.0)
        bound = c['Acal'][:, i + 1] * (comp_mod + comp_gain + E) + c['Gcal'][:, i + 1] * dth
    bound = np.where(np.isfinite(bound) & (c['ok']), bound, np.inf)
    return bound, Bm, adm, dict(rho=rho, a2=a2, X=X, Hstar=Hstar, Hx=Hx, I2=I2, dth=dth, E=E,
                                comp_mod=comp_mod, comp_gain=comp_gain, C=np.maximum(np.abs(Cx), np.abs(Cy)))


# ---------------------------------------------------------- the map
def evaluate_map(V, Tobs=TOBS):
    """Closed-form eta-thresholds of every family for every machine.
    A machine is flagged at eta iff some threshold <= eta (TIR: m_tir <= 0).
    'cls' thresholds are the class-form statements (a_min / a_max / g / nu
    with the position-maximal constants); 'pp' are the per-prism/per-pair
    forms used to build the witnesses (same constants, own wedge/position)."""
    V = np.atleast_2d(V)
    N = V.shape[0]
    cls = machine_class(V)
    c = class_constants(cls['m_tir'], cls['a_max'], cls['beta_max'], Tobs)
    a = np.abs(V[:, 3:6]) * DEG
    Wphi = np.where(c['ok'][:, None], c['Wphi'], np.inf)
    Wmax = Wphi.max(1)
    Wg = np.sin(a) * Wphi                              # per radian of gamma_i
    taup_rad = TAUP * DEG
    out = {}
    out['TIR'] = cls['m_tir']                           # flagged iff <= 0
    # per-prism forms
    pp = {}
    pp['INV'] = 0.5 * Wphi * a
    pp['PHASE'] = Wg * taup_rad
    pp['SPEED'] = Wg * np.pi * Tobs * TAUP
    pp['SIGN'] = np.where(np.abs(V[:, :3]) >= TAUP, Wg * 2 * np.pi * np.abs(V[:, :3]) * Tobs, np.inf)
    # PAIR: for each pair and target sign, move the smaller-wedge prism
    pair = np.full((N, 3, 2), np.inf); pair_cls = np.full((N, 3, 2), np.inf)
    pairs = [(0, 1), (0, 2), (1, 2)]
    for q, (i, j) in enumerate(pairs):
        k = np.where(a[:, i] <= a[:, j], i, j); o = np.where(a[:, i] <= a[:, j], j, i)
        idx = np.arange(N)
        Nk = V[idx, k]; No = V[idx, o]; ayk = V[idx, 6 + k]; Wk = Wg[idx, k]
        for t, sgn in enumerate((1.0, -1.0)):
            tgt = sgn * No
            gq = np.abs(tgt - Nk)
            ay2 = ayk - 180.0 * Tobs * (tgt - Nk)
            admis = (gq > 0) & (ay2 >= -18.0) & (ay2 <= 18.0) & ((180.0 * Tobs * gq >= 2 * TAUP) | (gq >= 2 * TAUP))
            pair[:, q, t] = np.where(admis, 0.5 * Wk * np.pi * Tobs * gq, np.inf)
            pair_cls[:, q, t] = np.where(admis, 0.5 * np.sin(a.max(1)) * Wmax * np.pi * Tobs * gq, np.inf)
    pp['PAIR'] = pair.reshape(N, -1)
    thin = np.full((N, 3), np.inf); thin_b = np.zeros((N, 3, N_PAR))
    for i in range(3):
        delta_sign = np.where(V[:, 9 + i] + 2 * TAUP <= HI[9 + i], 1.0, -1.0)
        for sgn in (1.0, -1.0):
            m = delta_sign == sgn
            if not m.any():
                continue
            bd, Bm, adm, _ = thin_trade(V[m], i, sgn * 2 * TAUP)
            thin[m, i] = np.where(adm, 0.5 * bd, np.inf)
            thin_b[m, i] = Bm
    pp['THIN'] = thin
    out['pp'] = pp
    out['thin_b'] = thin_b
    # class forms (a_min, a_max, g, nu with the position-maximal constant)
    amin = cls['a_min']; amax = cls['a_max']
    cf = {}
    cf['INV'] = 0.5 * Wmax * amin
    cf['PHASE'] = np.sin(amin) * Wmax * taup_rad
    cf['SPEED'] = np.sin(amin) * Wmax * np.pi * Tobs * TAUP
    cf['SIGN'] = np.where(cls['nu'] >= TAUP, np.sin(amax) * Wmax * 2 * np.pi * cls['nu'] * Tobs, np.inf)
    # class form: the position-free constant with a_max, over the admissible
    # pair witnesses (g_pair >= g for every pair, so this is conservative)
    cf['PAIR'] = pair_cls.reshape(N, -1).min(1)
    # THIN class form: flattest prism's wedge at each position, worst position
    thin_cf = np.full((N, 3), np.inf)
    for i in range(3):
        Vm = V.copy(); Vm[:, 3 + i] = np.sign(V[:, 3 + i] + 1e-300) * amin / DEG
        delta_sign = np.where(Vm[:, 9 + i] + 2 * TAUP <= HI[9 + i], 1.0, -1.0)
        for sgn in (1.0, -1.0):
            m = delta_sign == sgn
            if not m.any():
                continue
            bd, _, adm, _ = thin_trade(Vm[m], i, sgn * 2 * TAUP)
            thin_cf[m, i] = np.where(adm, 0.5 * bd, np.inf)
    cf['THIN'] = thin_cf.max(1)
    out['cls'] = cf
    out['class_symbols'] = cls
    out['Wphi'] = Wphi
    out['Wmax'] = Wmax
    return out


def flags(res, eta, form='pp'):
    """Boolean flags per family at eta. form 'pp' (per-prism) or 'cls'."""
    f = {'TIR': res['TIR'] <= 0.0}
    src = res[form]
    for fam in FAMILIES[1:]:
        thr = src[fam]
        f[fam] = (thr <= eta).any(1) if thr.ndim == 2 else (thr <= eta)
        f[fam] &= ~f['TIR']            # ambiguity families need a TIR-free machine
    return f


def best_threshold(res, form='pp'):
    """Smallest eta at which some ambiguity family flags (inf if none)."""
    src = res[form]
    best = np.full(res['TIR'].shape, np.inf)
    fam_of = np.full(res['TIR'].shape, '', dtype=object)
    for fam in FAMILIES[1:]:
        thr = src[fam]
        t = thr.min(1) if thr.ndim == 2 else thr
        better = t < best
        best = np.where(better, t, best); fam_of[better] = fam
    best = np.where(res['TIR'] <= 0.0, np.inf, best)
    return best, fam_of


# ---------------------------------------------------- witness builders
def build_witness(v, res_row, fam, idx):
    """Partner machine b for the per-prism witness of family fam at index
    idx (prism, or pair*2+target for PAIR). Returns b or None."""
    v = np.asarray(v, float)
    b = v.copy()
    if fam == 'PHASE':
        sh = 2 * TAUP
        b[6 + idx] = v[6 + idx] + sh if v[6 + idx] + sh <= HI[6 + idx] else v[6 + idx] - sh
    elif fam == 'INV':
        b[3 + idx] = 0.0
        sh = 2 * TAUP
        b[idx] = v[idx] + sh if v[idx] + sh <= HI[idx] else v[idx] - sh
    elif fam == 'SPEED':
        for s in (2 * TAUP, -2 * TAUP):
            bb = v.copy(); bb[idx] = v[idx] + s; bb[6 + idx] = v[6 + idx] - 180.0 * TOBS * s
            if LO[idx] <= bb[idx] <= HI[idx] and LO[6 + idx] <= bb[6 + idx] <= HI[6 + idx]:
                return bb
        return None
    elif fam == 'SIGN':
        b[idx] = -v[idx]
    elif fam == 'PAIR':
        pairs = [(0, 1), (0, 2), (1, 2)]
        q, t = divmod(idx, 2)
        i, j = pairs[q]
        a = np.abs(v[3:6])
        k, o = (i, j) if a[i] <= a[j] else (j, i)
        tgt = (1.0, -1.0)[t] * v[o]
        b[k] = tgt; b[6 + k] = v[6 + k] - 180.0 * TOBS * (tgt - v[k])
    elif fam == 'THIN':
        b = res_row['thin_b'][idx]
    else:
        return None
    if np.any(b < LO) or np.any(b > HI):
        return None
    return b


def _verify_one(args):
    """Interval check of a constructed pair on all NPTS samples at T."""
    from risley_lattice.ambiguity import certify_pair
    case, a, b, eta, fam, idx, bound = args
    try:
        r = certify_pair(np.asarray(a), np.asarray(b), n_points=NPTS, time_limit=TOBS,
                         eta=eta, tolerance=np.full(N_PAR, TAU))
    except Exception as e:                                  # noqa: BLE001
        return dict(case=int(case), family=fam, index=int(idx), ok=False, error=str(e))
    if not r['ok']:
        return dict(case=int(case), family=fam, index=int(idx), ok=False, reason=r.get('reason'))
    return dict(case=int(case), family=fam, index=int(idx), ok=True, eta=eta,
                analytic_bound=float(bound), certified_separation=r['separation_upper'],
                common_eta=r['common_observation_eta'],
                ambiguous=bool(r['ambiguous_common_observation']),
                exceeds=[NAMES[j] for j in np.flatnonzero(r['exceeds_tolerance'])],
                impossible=bool(r['uniform_accuracy_impossible']),
                margins=r['margins'])


def _jacobian_check(args):
    """Exact Jacobian (forward_iv, radii 0) vs uniform gains."""
    from risley_lattice.fmodel import forward_iv
    from risley_lattice.ivx import MarginError
    v, n_pts, Tobs = args
    v = np.asarray(v)
    cls = machine_class(v[None])
    c = class_constants(cls['m_tir'], cls['a_max'], cls['beta_max'], Tobs)
    G = gains_native(v[None], c)[0]
    try:
        Fm, Fr, Jm, Jr, marg = forward_iv(v, np.zeros(N_PAR), n_pts, Tobs)
    except MarginError as e:
        return dict(refused=str(e), m_tir=float(cls['m_tir'][0]))
    jmax = np.max(np.abs(Jm) + Jr, axis=0)
    return dict(ratio=(G / jmax).tolist(), m_tir=float(cls['m_tir'][0]))


def _witness_float_check(args):
    """Closed-form record bound vs actual record difference (core float)."""
    v, = args
    v = np.asarray(v)
    res = evaluate_map(v[None])
    Fa = vec2pat(v, NPTS, TOBS)
    out = []
    for fam in FAMILIES[1:]:
        thr = res['pp'][fam][0]
        for idx in range(thr.shape[0]):
            if not np.isfinite(thr[idx]):
                continue
            b = build_witness(v, {'thin_b': res['thin_b'][0]}, fam, idx)
            if b is None:
                continue
            act = float(np.max(np.abs(Fa - vec2pat(b, NPTS, TOBS))))
            out.append((fam, idx, float(2 * thr[idx]), act))
    return out


def random_class_machines(rng, n, close_pairs=False):
    out = []
    while len(out) < n:
        V = LO + RG * rng.random((4 * n, N_PAR))
        if close_pairs:
            g = 10 ** rng.uniform(-7, -3.3, len(V)) * rng.choice([-1, 1], len(V))
            V[:, 1] = np.where(rng.random(len(V)) < 0.5, V[:, 0] + g, -V[:, 0] + g)
        # bias one wedge toward small values half the time
        pick = rng.random(len(V)) < 0.5
        j = rng.integers(0, 3, len(V))
        scale = 10 ** (-rng.uniform(0, 3, len(V)))
        rows = np.flatnonzero(pick)
        V[rows, 3 + j[rows]] *= scale[rows]
        _, m = tir_chain(V)
        out.extend(V[m > 0].tolist())
    return [np.array(x) for x in out[:n]]


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def constants_table():
    """Uniform constants and thresholds for a grid of class margins."""
    rows = []
    for A_deg in (2.0, 5.0, 10.0, 18.0):
        for B_deg in (10.0, 25.0):
            for m_deg in (1.0, 2.0, 5.0, 10.0, 20.0):
                m, A, B = m_deg * DEG, A_deg * DEG, B_deg * DEG
                c = class_constants(np.array([m]), np.array([A]), np.array([B]))
                if not c['ok'][0] or not np.isfinite(c['Wphi']).all():
                    continue
                Wmax = float(c['Wphi'].max())
                row = dict(m_tir_deg=m_deg, a_max_deg=A_deg, beta_max_deg=B_deg,
                           zeta=float(c['zeta'][0]), kappa=float(c['kappa'][0]),
                           s_deg=(c['s'][0] / DEG).round(3).tolist(),
                           Wphi=c['Wphi'][0].round(3).tolist(), Gn=c['Gn'][0].round(3).tolist(),
                           G_dW=float(c['G_dW'][0]), G_gap=float(c['G_gap'][0]),
                           G_bp=float(c['G_bp'][0]), G_ba_per_deg=float(c['G_ba'][0] * DEG),
                           Acal=c['Acal'][0].round(4).tolist(), Gcal=c['Gcal'][0].round(3).tolist())
                for eta in ETAS:
                    row[f'a_inv_deg@{eta:g}'] = float(2 * eta / Wmax / DEG)
                    row[f'a_phase_deg@{eta:g}'] = float(np.degrees(np.arcsin(min(1.0, eta / (TAUP * DEG * Wmax)))))
                    row[f'a_speed_deg@{eta:g}'] = float(np.degrees(np.arcsin(min(1.0, eta / (np.pi * TOBS * TAUP * Wmax)))))
                    row[f'g_pair_Hz@{eta:g}'] = float(2 * eta / (np.pi * TOBS * Wmax * np.sin(A)))
                    row[f'nu_sign_Hz@{eta:g}'] = float(eta / (2 * np.pi * TOBS * Wmax * np.sin(A)))
                rows.append(row)
    return rows


def thin_threshold_table():
    """a_thin (deg): largest flattest-wedge value flagged by THIN at the
    declared class margins (m*, A, B), for each position of the flattest
    prism and glass n of that prism; geometric bisection on the closed form
    (the bound is monotone increasing in the wedge)."""
    rows = []
    for pos in range(3):
        for n_val in (1.3, 1.5, 1.8):
            for m_deg in (2.0, 5.0, 10.0, 20.0):
                for B_deg in (10.0, 25.0):
                    for A_deg in (2.0, 5.0, 10.0):
                        decl = (m_deg * DEG, A_deg * DEG, B_deg * DEG)
                        for eta in ETAS:
                            def flagged(a_rad):
                                v = np.array([1.0, -2.0, 3.0, A_deg, A_deg, A_deg, 0, 0, 0, 1.5, 1.5, 1.5,
                                              DW_HI, GAP_HI, B_deg, B_deg, 0, 0], float)
                                v[3 + pos] = a_rad / DEG; v[9 + pos] = n_val
                                delta = 2 * TAUP if n_val + 2 * TAUP <= N_HI else -2 * TAUP
                                bd, _, adm, _ = thin_trade(v[None], pos, delta, declared=decl)
                                return bool(adm[0] and np.isfinite(bd[0]) and 0.5 * bd[0] <= eta)
                            lo, hi = 1e-8 * DEG, A_deg * DEG
                            row = dict(position=pos + 1, n=n_val, m_tir_deg=m_deg, beta_max_deg=B_deg,
                                       a_max_deg=A_deg, eta=eta)
                            if not flagged(lo):
                                row['a_thin_deg'] = 0.0
                            elif flagged(hi):
                                row['a_thin_deg'] = A_deg
                            else:
                                for _ in range(50):
                                    mid = np.sqrt(lo * hi)
                                    if flagged(mid):
                                        lo = mid
                                    else:
                                        hi = mid
                                row['a_thin_deg'] = float(lo / DEG)
                            rows.append(row)
    return rows


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--surrogate-verify', type=int, default=2000)
    ap.add_argument('--jac-machines', type=int, default=2000)
    ap.add_argument('--jac-long', type=int, default=200)
    ap.add_argument('--float-machines', type=int, default=800)
    ap.add_argument('--skip-surrogate', action='store_true')
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = open(OUT / 'map_run_log.txt', 'w', encoding='utf-8')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True); log.write(s + '\n'); log.flush()

    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in [
        CLASS_PATH, ROOT / 'risley_lattice/model.py', ROOT / 'reverse_problem_v2/core.py',
        ROOT / 'risley_lattice/fmodel.py', ROOT / 'risley_lattice/ivx.py',
        ROOT / 'risley_lattice/ambiguity.py', Path(__file__)]}
    say('hashes', json.dumps(hashes, indent=1))

    # ---- failures (exact IDs) ------------------------------------------
    fail = []
    with open(CLASS_PATH, encoding='utf-8') as f:
        for line in f:
            d = json.loads(line)
            fail.append(dict(case=d['case'], status=d['physical']['status'],
                             eta_star=d.get('native_ambiguity_eta'),
                             wcoord=[w.get('coordinate') for w in (d.get('witnesses') or [])],
                             classes=d['classes'], exact_eq=bool(d.get('exact_equal_speed_magnitudes')),
                             stored_tir=d['physical'].get('margins', {}).get('tir')))
    fail_ids = np.array([r['case'] for r in fail])
    say('failures', len(fail))
    Vf = np.array([case_at(int(i), SEED0) for i in fail_ids])
    # identity check against stored truths (first 2000 lines)
    with open(CLASS_PATH, encoding='utf-8') as f:
        mism = 0
        for k, line in enumerate(f):
            if k >= 2000:
                break
            d = json.loads(line)
            if np.max(np.abs(np.array(d['truth']) - Vf[k])) > 0:
                mism += 1
    say('stored-truth mismatches in first 2000:', mism)

    res_f = evaluate_map(Vf)
    status = np.array([r['status'] for r in fail])
    adm = status == 'certified_admissible'
    viol = ~adm
    eta_star = np.array([r['eta_star'] if r['eta_star'] is not None else np.nan for r in fail])
    best_pp, fam_pp = best_threshold(res_f, 'pp')
    best_cf, fam_cf = best_threshold(res_f, 'cls')
    summary = dict(scope='Closed-form impossibility map; no solver, no recovery; witnesses interval-checked below',
                   parameters=dict(tau=TAU, tau_plus=TAUP, T=TOBS, n_points=NPTS, etas=list(ETAS), seed0=SEED0),
                   hashes=hashes, failures=dict(total=len(fail), admissible=int(adm.sum()), violations=int(viol.sum())))
    # TIR coverage of the 2,643
    m_tir_f = res_f['TIR']
    summary['tir'] = dict(violations_with_m_tir_le_0=int((m_tir_f[viol] <= 0).sum()),
                          violations_total=int(viol.sum()),
                          admissible_with_m_tir_le_0=int((m_tir_f[adm] <= 0).sum()),
                          admissible_m_tir_deg_quantiles={str(q): float(np.quantile(m_tir_f[adm & (m_tir_f > 0)] / DEG, q))
                                                          for q in (0, .01, .1, .5, .9, 1)})
    say('TIR:', summary['tir'])
    # coverage of witnessed failures
    cov = {}
    for eta in ETAS:
        for form in ('pp', 'cls'):
            fl = flags(res_f, eta, form)
            anyamb = np.zeros(len(fail), bool)
            per = {}
            for fam in FAMILIES[1:]:
                per[fam] = int((fl[fam] & adm).sum()); anyamb |= fl[fam]
            stored_imp = np.isfinite(eta_star) & (eta_star <= eta) & adm
            cov[f'{form}@{eta:g}'] = dict(
                flagged_admissible=int((anyamb & adm).sum()), of=int(adm.sum()), per_family=per,
                flagged_among_stored_impossible=int((anyamb & stored_imp).sum()), stored_impossible=int(stored_imp.sum()),
                flagged_among_unresolved=int((anyamb & adm & ~stored_imp).sum()),
                flagged_tir_reachable_admissible=int((anyamb & adm & (m_tir_f <= 0)).sum()))
    summary['coverage'] = cov
    say('coverage', json.dumps(cov, indent=1))
    # ratio of the map's threshold to the stored eta*
    ok = adm & np.isfinite(best_pp) & np.isfinite(eta_star)
    ratio = best_pp[ok] / eta_star[ok]
    summary['threshold_ratio_pp'] = dict(n_finite=int(ok.sum()), of_admissible=int(adm.sum()),
                                         quantiles={str(q): float(np.quantile(ratio, q)) for q in (0, .1, .25, .5, .75, .9, 1)} if ok.any() else {},
                                         fraction_le_1=float((ratio <= 1).mean()) if ok.any() else None)
    ok2 = adm & np.isfinite(best_cf) & np.isfinite(eta_star)
    ratio2 = best_cf[ok2] / eta_star[ok2]
    summary['threshold_ratio_cls'] = dict(n_finite=int(ok2.sum()),
                                          quantiles={str(q): float(np.quantile(ratio2, q)) for q in (0, .1, .25, .5, .75, .9, 1)} if ok2.any() else {},
                                          fraction_le_1=float((ratio2 <= 1).mean()) if ok2.any() else None)
    say('ratio pp', summary['threshold_ratio_pp'])
    # by stored witness coordinate and by flattest wedge
    cls_f = res_f['class_symbols']
    amin_deg = cls_f['a_min'] / DEG
    bins = [0, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 40]
    by_bin = []
    fl5 = flags(res_f, 1e-5, 'pp'); any5 = np.zeros(len(fail), bool)
    for fam in FAMILIES[1:]:
        any5 |= fl5[fam]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = adm & (amin_deg >= lo) & (amin_deg < hi)
        by_bin.append(dict(a_min_deg=[lo, hi], admissible=int(m.sum()), flagged_pp_1e_5=int((m & any5).sum()),
                           stored_le_1e_5=int((m & np.isfinite(eta_star) & (eta_star <= 1e-5)).sum())))
    summary['coverage_by_flattest_wedge'] = by_bin
    wc = {}
    for r, fflag in zip(fail, any5):
        for cst in r['wcoord']:
            key = NAMES[cst] if cst is not None else 'archived'
            wc.setdefault(key, [0, 0]); wc[key][0] += 1; wc[key][1] += int(fflag)
    summary['flagged_by_stored_witness_coordinate'] = {k: dict(total=v[0], flagged_pp_1e_5=v[1]) for k, v in wc.items()}
    # exact strata among failures
    Nn = Vf[:, :3]
    summary['exact_strata_failures'] = dict(
        zero_wedge=int((Vf[:, 3:6] == 0).any(1).sum()), zero_speed=int((Nn == 0).any(1).sum()),
        equal_speed_magnitude=int(sum(1 for r in fail if r['exact_eq'])),
        equal_speed_magnitude_recomputed=int(((np.abs(Nn[:, 0]) == np.abs(Nn[:, 1])) | (np.abs(Nn[:, 0]) == np.abs(Nn[:, 2]))
                                              | (np.abs(Nn[:, 1]) == np.abs(Nn[:, 2]))).sum()))
    np.savez_compressed(OUT / 'failures_map.npz', case=fail_ids, truth=Vf, m_tir=m_tir_f, eta_star=eta_star,
                        admissible=adm, best_pp=best_pp, fam_pp=fam_pp.astype(str), best_cls=best_cf,
                        fam_cls=fam_cf.astype(str), **{f'pp_{k}': v for k, v in res_f['pp'].items()},
                        **{f'cls_{k}': v for k, v in res_f['cls'].items()},
                        **{f'sym_{k}': v for k, v in cls_f.items()})
    say('failures done', time.time() - t0)

    # ---- surrogate recovered population ---------------------------------
    if not args.skip_surrogate:
        all_ids = np.setdiff1d(np.arange(ID_MAX + 1), fail_ids)
        say('surrogate ids', len(all_ids))
        sur = dict(note='SURROGATE: all indices 0..995899 not among the 18,402 failures; campaign membership unknown '
                        '(the archive listing the 651,172 recovered IDs is not on disk). Flags here are counts, not bugs.',
                   n=int(len(all_ids)))
        chunk = 50000
        counts = {f'{form}@{eta:g}': {fam: 0 for fam in FAMILIES} | {'any_ambiguity': 0}
                  for eta in ETAS for form in ('pp', 'cls')}
        m_tir_all = np.empty(len(all_ids)); best_all = np.empty(len(all_ids)); fam_all = np.empty(len(all_ids), dtype=object)
        amin_all = np.empty(len(all_ids)); best_cls_all = np.empty(len(all_ids))
        strata = dict(zero_wedge=0, zero_speed=0, equal_speed_magnitude=0)
        hist_bins = [0, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 40]
        hist = np.zeros((len(hist_bins) - 1, 3), int)   # count, flagged pp 1e-5, flagged cls 1e-5
        for s0 in range(0, len(all_ids), chunk):
            ids = all_ids[s0:s0 + chunk]
            V = np.array([case_at(int(i), SEED0) for i in ids])
            r = evaluate_map(V)
            bp, fp = best_threshold(r, 'pp'); bc, _ = best_threshold(r, 'cls')
            m_tir_all[s0:s0 + len(ids)] = r['TIR']; best_all[s0:s0 + len(ids)] = bp; fam_all[s0:s0 + len(ids)] = fp
            best_cls_all[s0:s0 + len(ids)] = bc
            am = r['class_symbols']['a_min'] / DEG; amin_all[s0:s0 + len(ids)] = am
            for eta in ETAS:
                for form in ('pp', 'cls'):
                    fl = flags(r, eta, form); anyamb = np.zeros(len(ids), bool)
                    for fam in FAMILIES:
                        counts[f'{form}@{eta:g}'][fam] += int(fl[fam].sum())
                        if fam != 'TIR':
                            anyamb |= fl[fam]
                    counts[f'{form}@{eta:g}']['any_ambiguity'] += int(anyamb.sum())
            fl5 = flags(r, 1e-5, 'pp'); fc5 = flags(r, 1e-5, 'cls')
            a5 = np.zeros(len(ids), bool); c5 = np.zeros(len(ids), bool)
            for fam in FAMILIES[1:]:
                a5 |= fl5[fam]; c5 |= fc5[fam]
            for b, (lo, hi) in enumerate(zip(hist_bins[:-1], hist_bins[1:])):
                m = (am >= lo) & (am < hi)
                hist[b] += [m.sum(), (m & a5).sum(), (m & c5).sum()]
            Nn = V[:, :3]
            strata['zero_wedge'] += int((V[:, 3:6] == 0).any(1).sum())
            strata['zero_speed'] += int((Nn == 0).any(1).sum())
            strata['equal_speed_magnitude'] += int(((np.abs(Nn[:, 0]) == np.abs(Nn[:, 1])) | (np.abs(Nn[:, 0]) == np.abs(Nn[:, 2]))
                                                    | (np.abs(Nn[:, 1]) == np.abs(Nn[:, 2]))).sum())
            say(f'surrogate {s0 + len(ids)}/{len(all_ids)}', time.time() - t0)
        sur['counts'] = counts
        sur['tir_reachable'] = int((m_tir_all <= 0).sum())
        sur['exact_strata'] = strata
        sur['by_flattest_wedge'] = [dict(a_min_deg=[lo, hi], n=int(hist[b, 0]), flagged_pp_1e_5=int(hist[b, 1]),
                                         flagged_cls_1e_5=int(hist[b, 2]))
                                    for b, (lo, hi) in enumerate(zip(hist_bins[:-1], hist_bins[1:]))]
        summary['surrogate'] = sur
        np.savez_compressed(OUT / 'surrogate_map.npz', case=all_ids, m_tir=m_tir_all, best_pp=best_all,
                            fam_pp=fam_all.astype(str), best_cls=best_cls_all, a_min_deg=amin_all)
        say('surrogate', json.dumps(sur, indent=1))

    # ---- constants tables -------------------------------------------------
    with open(OUT / 'constants_table.json', 'w', encoding='utf-8') as f:
        json.dump(constants_table(), f, indent=1)
    with open(OUT / 'thin_threshold_table.json', 'w', encoding='utf-8') as f:
        json.dump(thin_threshold_table(), f, indent=1)
    say('tables done', time.time() - t0)

    # ---- derivative-bound check ------------------------------------------
    rng = np.random.default_rng(20261022)
    mach = random_class_machines(rng, args.jac_machines)
    with Pool(args.workers) as pool:
        jr = pool.map(_jacobian_check, [(v, 200, 10.0) for v in mach], chunksize=20)
        jr_long = pool.map(_jacobian_check, [(v, NPTS, TOBS) for v in mach[:args.jac_long]], chunksize=5)
    def jac_summary(jr):
        R = np.array([x['ratio'] for x in jr if 'ratio' in x])
        return dict(checked=int(len(R)), refused=int(sum('refused' in x for x in jr)),
                    violations=int((R < 1).any(1).sum()),
                    min_ratio={NAMES[j]: float(R[:, j].min()) for j in range(N_PAR)},
                    median_ratio={NAMES[j]: float(np.median(R[:, j])) for j in range(N_PAR)})
    summary['jacobian_check_T10_200'] = jac_summary(jr)
    summary['jacobian_check_T80_1600'] = jac_summary(jr_long)
    say('jacobian check', json.dumps(summary['jacobian_check_T10_200'], indent=1))
    say('jacobian check long', json.dumps(summary['jacobian_check_T80_1600'], indent=1))

    # ---- witness float check ----------------------------------------------
    mach2 = random_class_machines(rng, args.float_machines // 2) + random_class_machines(rng, args.float_machines // 2, close_pairs=True)
    with Pool(args.workers) as pool:
        wr = pool.map(_witness_float_check, [(v,) for v in mach2], chunksize=10)
    fam_ratios = {fam: [] for fam in FAMILIES[1:]}
    for lst in wr:
        for fam, idx, bd, act in lst:
            if act > 0:
                fam_ratios[fam].append(bd / act)
    summary['witness_float_check'] = {fam: dict(n=len(r), min_ratio=float(min(r)) if r else None,
                                                median_ratio=float(np.median(r)) if r else None,
                                                violations=int(sum(x < 1 for x in r)))
                                      for fam, r in fam_ratios.items()}
    say('witness float check', json.dumps(summary['witness_float_check'], indent=1))

    # ---- interval verification of constructed witnesses ---------------------
    jobs = []
    for eta in ETAS:
        fl = flags(res_f, eta, 'pp')
        for k in np.flatnonzero(adm):
            if not np.isfinite(best_pp[k]) or best_pp[k] > eta:
                continue
            fam = fam_pp[k]; thr = res_f['pp'][fam][k]; idx = int(np.argmin(thr))
            b = build_witness(Vf[k], {'thin_b': res_f['thin_b'][k]}, fam, idx)
            if b is None:
                continue
            jobs.append((int(fail_ids[k]), Vf[k].tolist(), b.tolist(), eta, fam, idx, float(2 * thr[idx])))
    n_fail_jobs = len(jobs)
    if not args.skip_surrogate and args.surrogate_verify > 0:
        flagged = np.flatnonzero(np.isfinite(best_all) & (best_all <= 1e-5))
        pick = rng.choice(flagged, size=min(args.surrogate_verify, len(flagged)), replace=False) if len(flagged) else []
        for k in pick:
            cid = int(all_ids[k]); v = case_at(cid, SEED0); r = evaluate_map(v[None])
            bp, fp = best_threshold(r, 'pp'); fam = fp[0]; thr = r['pp'][fam][0]; idx = int(np.argmin(thr))
            b = build_witness(v, {'thin_b': r['thin_b'][0]}, fam, idx)
            if b is None:
                continue
            jobs.append((cid, v.tolist(), b.tolist(), 1e-5, fam, idx, float(2 * thr[idx])))
    say('interval verification jobs', len(jobs), 'of which failures', n_fail_jobs)
    with Pool(args.workers) as pool:
        ver = pool.map(_verify_one, jobs, chunksize=8)
    with open(OUT / 'witness_verification.jsonl', 'w', encoding='utf-8') as f:
        for r in ver:
            f.write(json.dumps(r) + '\n')
    vs = dict(jobs=len(ver), failures_side=n_fail_jobs, ok=int(sum(r['ok'] for r in ver)),
              impossible_confirmed=int(sum(r.get('impossible', False) for r in ver)),
              ambiguous_but_separation_short=int(sum(r['ok'] and r['ambiguous'] and not r['impossible'] for r in ver)),
              not_ambiguous=int(sum(r['ok'] and not r['ambiguous'] for r in ver)),
              refused=int(sum(not r['ok'] for r in ver)),
              bound_over_certified_separation_quantiles={})
    rr = np.array([r['analytic_bound'] / r['certified_separation'] for r in ver if r['ok'] and r['certified_separation'] > 0])
    if len(rr):
        vs['bound_over_certified_separation_quantiles'] = {str(q): float(np.quantile(rr, q)) for q in (0, .1, .5, .9, 1)}
        vs['analytic_bound_below_certified_separation'] = int((rr < 1).sum())
    per_fam = {}
    for r in ver:
        d = per_fam.setdefault(r['family'], dict(n=0, impossible=0))
        d['n'] += 1; d['impossible'] += int(r.get('impossible', False))
    vs['per_family'] = per_fam
    summary['witness_interval_verification'] = vs
    say('interval verification', json.dumps(vs, indent=1))

    summary['elapsed_seconds'] = time.time() - t0
    summary['numpy'] = np.__version__
    summary['python'] = sys.version
    with open(OUT / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, default=float)
    say('saved', OUT / 'summary.json')


if __name__ == '__main__':
    main()
