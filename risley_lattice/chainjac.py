"""Exact-range Jacobian enclosure along the monotone chain (2026-09-18).

For a parameter box, every intermediate angle of the per-axis chain has an
exact range (mono.py).  The stage derivatives are explicit functions of the
local angles, so their enclosures come from short interval expressions on
those exact ranges, and the chain rule propagates interval derivatives with
respect to the seven primitives (beam angle, three tilt sines, three
indices).  Native-parameter derivatives follow from d s_i / d(ax, ay, N).
Affine coordinates (d_W, gap, p_x, p_y) enter linearly with coefficient
ranges.  The result is a rigorous enclosure [J](X) of the 400 x 18 Jacobian
over the box, without the dependency blow-up of interval automatic
differentiation, valid at any width where the box is admissible.

Validation (experiments/t5_rotor_ordering.py, mode jac): zero containment
violations at box widths 0.03 to 0.5 of the prior; midpoint equals central
finite differences to 2e-7 at points.  Tightness (median relative width of
the nonlinear columns): 0.17 at 1% width, 0.45 at 3%, 1.1 at 6%, 1.9 at 12%,
8 at 25%: a product of seven exact factor ranges, loose at coarse widths.
"""
import numpy as np

from . import monotone as mono
from .monotone import Iv

DEG = mono.DEG
OMEGA_K = mono.OMEGA_K
PRIM = ['th0', 's1', 's2', 's3', 'n1', 'n2', 'n3']


def iv_const(x, shape):
    a = np.broadcast_to(np.asarray(x, float), shape).copy()
    return Iv(a, a)


def iv_sin(a):
    lo, hi = mono.sin_range(a.lo, a.hi); return Iv(lo, hi)


def iv_cos(a):
    lo, hi = mono.cos_range(a.lo, a.hi); return Iv(lo, hi)


def iv_tan(a):
    """tan over an angle interval; intervals reaching +-CLIP are flagged by
    the caller (the chain clips theta_out) and get an infinite enclosure."""
    bad = (a.lo <= -mono.CLIP_ANG) | (a.hi >= mono.CLIP_ANG) | (a.hi - a.lo >= np.pi)
    lo = np.where(bad, -np.inf, np.tan(np.clip(a.lo, -mono.CLIP_ANG, mono.CLIP_ANG)))
    hi = np.where(bad, np.inf, np.tan(np.clip(a.hi, -mono.CLIP_ANG, mono.CLIP_ANG)))
    return Iv(lo, hi)


def iv_sec2(a):
    t = iv_tan(a)
    m = np.maximum(np.abs(t.lo), np.abs(t.hi))
    m = np.where(np.isfinite(m), m, np.inf)
    lo = np.where((t.lo <= 0) & (t.hi >= 0), 1.0, 1.0 + np.minimum(t.lo ** 2, t.hi ** 2))
    return Iv(lo, 1.0 + m * m)


def iv_arcsin(q):
    return Iv(np.arcsin(np.clip(q.lo, -1, 1)), np.arcsin(np.clip(q.hi, -1, 1)))


def iv_absmax(a):
    return np.maximum(np.abs(a.lo), np.abs(a.hi))


def iv_absmin(a):
    return np.where((a.lo <= 0) & (a.hi >= 0), 0.0, np.minimum(np.abs(a.lo), np.abs(a.hi)))


def dadd(d1, d2):
    out = dict(d1)
    for k, v in d2.items():
        out[k] = out[k] + v if k in out else v
    return out


def dscale(d, f):
    return {k: v * f for k, v in d.items()}


def dsub(d1, d2):
    return dadd(d1, dscale(d2, -1.0))


def chain_jac(box, axis, k, sr=None):
    """Interval values and derivatives (w.r.t. PRIM) of the direction slopes,
    tilt slopes and lambda factors for one axis at samples k over the box."""
    lo, hi = box
    ib = 14 if axis == 'x' else 15
    shape = np.shape(k)
    th = Iv(np.full(shape, lo[ib] * DEG), np.full(shape, hi[ib] * DEG))
    D_th = {'th0': iv_const(1.0, shape)}
    if sr is None:
        sr = mono.tilt_ranges(box, axis, k)
    n_iv = [Iv(np.full(shape, lo[9 + i]), np.full(shape, hi[9 + i])) for i in range(3)]
    t = {}; Dt = {}; m = {}; Dm = {}; lam = {}; Dlam = {}
    clip = np.zeros(shape, bool)
    q_all = []
    for i in range(3):
        s = Iv(sr[i][0], sr[i][1])
        n = n_iv[i]
        # entry face
        sinth = iv_sin(th)
        a = iv_arcsin(sinth / n)
        cos_a = iv_cos(a)
        A = iv_cos(th) / (n * cos_a)
        da_dn = -(iv_tan(a) / n)
        D_a = dscale(D_th, A)
        D_a = dadd(D_a, {'n%d' % (i + 1): da_dn})
        # tilt
        phi = iv_arcsin(s)
        cos_phi = Iv(np.sqrt(1.0 - iv_absmax(s) ** 2), np.sqrt(1.0 - iv_absmin(s) ** 2))
        D_phi = {'s%d' % (i + 1): Iv(1.0 / cos_phi.hi, 1.0 / cos_phi.lo)}
        b = a + phi
        D_b = dadd(D_a, D_phi)
        q = n * iv_sin(b)
        clip |= (q.lo <= -1.0) | (q.hi >= 1.0)
        q_all.append(q)
        c = iv_arcsin(q)
        cos_c = iv_cos(c)
        Q = n * iv_cos(b) / cos_c
        dc_dn = iv_sin(b) / cos_c
        D_c = dadd(dscale(D_b, Q), {'n%d' % (i + 1): dc_dn})
        tho = c - phi
        clip |= (tho.lo <= -mono.CLIP_ANG) | (tho.hi >= mono.CLIP_ANG)
        tho = Iv(np.clip(tho.lo, -mono.CLIP_ANG, mono.CLIP_ANG), np.clip(tho.hi, -mono.CLIP_ANG, mono.CLIP_ANG))
        D_tho = dsub(D_c, D_phi)
        # slopes
        t_in = iv_tan(a); t_out = iv_tan(tho)
        D_tin = dscale(D_a, iv_sec2(a)); D_tout = dscale(D_tho, iv_sec2(tho))
        mm = s / cos_phi
        D_m = {'s%d' % (i + 1): Iv(1.0 / cos_phi.hi ** 3, 1.0 / cos_phi.lo ** 3)}
        # lambda
        den = 1.0 - mm * t_in
        num = 1.0 - mm * t_out
        lm = num / den
        lam_m = (t_in - t_out) / (den * den)
        lam_tout = -(mm / den)
        lam_tin = mm * num / (den * den)
        D_lam = dadd(dadd(dscale(D_m, lam_m), dscale(D_tout, lam_tout)), dscale(D_tin, lam_tin))
        t[2 * i + 1], t[2 * i + 2] = t_in, t_out
        Dt[2 * i + 1], Dt[2 * i + 2] = D_tin, D_tout
        m[i + 1], Dm[i + 1], lam[i + 1], Dlam[i + 1] = mm, D_m, lm, D_lam
        th, D_th = tho, D_tho
    tan0 = iv_tan(Iv(np.full(shape, lo[ib] * DEG), np.full(shape, hi[ib] * DEG)))
    D_tan0 = {'th0': iv_sec2(Iv(np.full(shape, lo[ib] * DEG), np.full(shape, hi[ib] * DEG)))}
    return {'t': t, 'Dt': Dt, 'm': m, 'Dm': Dm, 'lam': lam, 'Dlam': Dlam, 'clip': clip,
            'tan0': tan0, 'D_tan0': D_tan0, 'sr': sr}


def prod_rule(vals, Ds):
    """Product of interval quantities with derivative dicts."""
    v = vals[0]; D = dict(Ds[0])
    for x, Dx in zip(vals[1:], Ds[1:]):
        D = dadd(dscale(D, x), dscale(Dx, v))
        v = v * x
    return v, D


def coeff_jac(box, axis, k, sr=None):
    """Coefficient ranges and their derivatives w.r.t. PRIM:
    C_d = t6, C_p = l1 l2 l3, C_g = l2 l3 t2 + l3 t4,
    C_0 = l1 l2 l3 (6 tan th0 + 3 t1) + 3 l2 l3 t3 + 3 l3 t5."""
    R = chain_jac(box, axis, k, sr=sr)
    t, Dt, lam, Dlam = R['t'], R['Dt'], R['lam'], R['Dlam']
    Cd, DCd = t[6], Dt[6]
    Cp, DCp = prod_rule([lam[1], lam[2], lam[3]], [Dlam[1], Dlam[2], Dlam[3]])
    l23, Dl23 = prod_rule([lam[2], lam[3]], [Dlam[2], Dlam[3]])
    g1, Dg1 = prod_rule([l23, t[2]], [Dl23, Dt[2]])
    g2, Dg2 = prod_rule([lam[3], t[4]], [Dlam[3], Dt[4]])
    Cg, DCg = g1 + g2, dadd(Dg1, Dg2)
    P0 = R['tan0'] * 6.0 + t[1] * 3.0
    DP0 = dadd(dscale(R['D_tan0'], 6.0), dscale(Dt[1], 3.0))
    c1, Dc1 = prod_rule([Cp, P0], [DCp, DP0])
    c2, Dc2 = prod_rule([l23, t[3]], [Dl23, Dt[3]])
    c3, Dc3 = prod_rule([lam[3], t[5]], [Dlam[3], Dt[5]])
    C0 = c1 + c2 * 3.0 + c3 * 3.0
    DC0 = dadd(dadd(Dc1, dscale(Dc2, 3.0)), dscale(Dc3, 3.0))
    return {'Cd': (Cd, DCd), 'Cp': (Cp, DCp), 'Cg': (Cg, DCg), 'C0': (C0, DC0), 'clip': R['clip'], 'sr': R['sr']}


def native_factors(box, axis, k):
    """d s_i / d(ax_i deg, ay_i deg, N_i) as intervals over the box."""
    lo, hi = box
    out = []
    for i in range(3):
        sax = Iv(np.sin(lo[3 + i] * DEG), np.sin(hi[3 + i] * DEG))
        cax = iv_cos(Iv(np.full(np.shape(k), lo[3 + i] * DEG), np.full(np.shape(k), hi[3 + i] * DEG)))
        g_lo = lo[6 + i] * DEG + OMEGA_K * k * lo[i]
        g_hi = hi[6 + i] * DEG + OMEGA_K * k * hi[i]
        cg = Iv(*mono.cos_range(g_lo, g_hi)); sg = Iv(*mono.sin_range(g_lo, g_hi))
        saxb = Iv(np.full(np.shape(k), sax.lo), np.full(np.shape(k), sax.hi))
        if axis == 'x':
            d_ax = cax * cg * DEG; d_ay = -(saxb * sg) * DEG; d_N = -(saxb * sg) * (OMEGA_K * k)
        else:
            d_ax = cax * sg * DEG; d_ay = saxb * cg * DEG; d_N = saxb * cg * (OMEGA_K * k)
        out.append((d_ax, d_ay, d_N))
    return out


def jacobian_box(box, k):
    """Enclosure of the Jacobian dF/dtheta (2*len(k) x 18, interleaved x,y)
    and of F's affine coefficients over the box.  Returns (Jlo, Jhi, clip)."""
    lo, hi = box
    nk = len(k)
    Jlo = np.zeros((2 * nk, 18)); Jhi = np.zeros((2 * nk, 18))
    clip = np.zeros((2, nk), bool)
    aff = {'d_W': Iv(np.full(nk, lo[12]), np.full(nk, hi[12])), 'gap': Iv(np.full(nk, lo[13]), np.full(nk, hi[13]))}
    for ai, axis in enumerate(('x', 'y')):
        ip = 16 if axis == 'x' else 17
        pv = Iv(np.full(nk, lo[ip]), np.full(nk, hi[ip]))
        C = coeff_jac(box, axis, k)
        clip[ai] = C['clip']
        nf = native_factors(box, axis, k)
        rows = slice(ai, 2 * nk, 2)
        # affine columns
        for col, key in ((12, 'Cd'), (13, 'Cg'), (ip, 'Cp')):
            v = C[key][0]; Jlo[rows, col] = v.lo; Jhi[rows, col] = v.hi
        # nonlinear columns: dF/dprim = dCd/dp*dW + dCg/dp*gap + dCp/dp*p + dC0/dp
        def dF(prim):
            tot = None
            for key, wgt in (('Cd', aff['d_W']), ('Cg', aff['gap']), ('Cp', pv), ('C0', None)):
                D = C[key][1].get(prim)
                if D is None:
                    continue
                term = D * wgt if wgt is not None else D
                tot = term if tot is None else tot + term
            return tot if tot is not None else Iv(np.zeros(nk), np.zeros(nk))
        dth0 = dF('th0') * DEG
        Jlo[rows, 14 if axis == 'x' else 15] = dth0.lo; Jhi[rows, 14 if axis == 'x' else 15] = dth0.hi
        for i in range(3):
            ds = dF('s%d' % (i + 1)); dn = dF('n%d' % (i + 1))
            d_ax, d_ay, d_N = nf[i]
            for col, f in ((3 + i, d_ax), (6 + i, d_ay), (i, d_N)):
                v = ds * f; Jlo[rows, col] = v.lo; Jhi[rows, col] = v.hi
            Jlo[rows, 9 + i] = dn.lo; Jhi[rows, 9 + i] = dn.hi
    return Jlo, Jhi, clip
