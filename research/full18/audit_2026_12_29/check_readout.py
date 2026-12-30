"""Read-off formulas for the last prism, checked against direct continuation.

One general wedge, incoming real ray, screen. Null coordinates v_+ = v_x + i v_y,
v_- = v_x - i v_y. zeta = exp(i theta) -> infinity along theta = alpha - iT.

Notation: entrance vertex at axial c_a = 0, exit vertex at h, screen at h + D.
z_X is the (complex) axial coordinate of the point of the incoming ray where
x_- = 0, ell = h + D - z_X, delta_a = -z_X, delta_b = h - z_X.

Formulas under test (sigma means the + component of a slope, sbar its - component):
  bounded sheet (+,+):  y -> a0 = bare spot,  (y_- - a0_-) zeta -> ell nu k / Z^2,
                        k = 1/sigma_a - 1/sigma_b
  sheet (+,-):  y_+ / zeta -> kappa1 = -sigma_b ell,   y_- zeta -> lam1 = (ell - 2 delta_b)/sigma_b
  sheet (-,+):  y_+ / zeta -> kappa2 = -sigma_a ell,   y_- zeta -> lam2 = (ell - 2 delta_a)/sigma_a
  sheet (-,-):  with Xab = 2 sigma_a - sigma_b + sbar_b sigma_a^2,
                tau = 2 (sigma_a h + delta_a (sigma_a - sigma_b)) / Xab,
                rho = (-sigma_a^2 D_b + sigma_b Xab) / (sigma_a D_b - Xab),
                rhom = (D_b + sbar_b Xab) / (sigma_a D_b - Xab),
                kappa3 = -sigma_a tau + (ell - tau) rho,
                lam3 = (tau - 2 delta_a)/sigma_a + (ell - tau) rhom
Consequences: Pi_i = kappa_i lam_i, ell = (Pi_1 - Pi_2)/(2h), D = (ell - Pi_2/ell)/2 - h.
"""
import random
import sys
from pathlib import Path

import mpmath as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_wedges import draw_general, physical
from check_infinity import spot_angles, H, L0

mp.mp.dps = 90


def setup(seed):
    rng = random.Random(seed)
    while True:
        W = draw_general(rng)
        if physical(W):
            break
    W = [mp.mpf(v) for v in W]
    for j in (1, 2):
        W[15 + j] = mp.mpf(1)
        W[3 + 2 * j] = W[4 + 2 * j] = W[9 + 2 * j] = W[10 + 2 * j] = mp.mpf(0)
    return W


def predicted(W):
    h = mp.mpf(H[0])
    D = (W[19] + H[1]) + (W[19] + H[2]) + W[18]
    s0 = (W[20], W[21])
    norm = mp.sqrt(1 + s0[0] ** 2 + s0[1] ** 2)
    Z = 1 / norm
    p = (W[22] + L0 * s0[0], W[23] + L0 * s0[1])
    r_m = s0[0] - 1j * s0[1]
    zX = -(p[0] - 1j * p[1]) / r_m
    ell = h + D - zX
    da, db = -zX, h - zX
    sa, sb = W[3] + 1j * W[4], W[9] + 1j * W[10]
    sab, sbb = mp.conj(sa), mp.conj(sb)
    nu = W[15] ** 2 - 1
    Db = 1 + sb * sbb
    k = 1 / sa - 1 / sb
    out = {}
    out["a0"] = (p[0] + (h + D) * s0[0], p[1] + (h + D) * s0[1])
    out["a1m"] = ell * nu * k / Z ** 2
    out["k1"], out["l1"] = -sb * ell, (ell - 2 * db) / sb
    out["k2"], out["l2"] = -sa * ell, (ell - 2 * da) / sa
    Xab = 2 * sa - sb + sbb * sa ** 2
    tau = 2 * (sa * h + da * (sa - sb)) / Xab
    rho = (-sa ** 2 * Db + sb * Xab) / (sa * Db - Xab)
    rhom = (Db + sbb * Xab) / (sa * Db - Xab)
    out["k3"] = -sa * tau + (ell - tau) * rho
    out["l3"] = (tau - 2 * da) / sa + (ell - tau) * rhom
    out["ell"], out["D"], out["h"] = ell, D, h
    return out


def measured(W, T, alpha=mp.mpf("0.9")):
    th = [alpha - 1j * T, mp.mpf(0), mp.mpf(0)]
    zeta = mp.exp(1j * th[0])
    res = {}
    for name, a, b in (("1", "+", "-"), ("2", "-", "+"), ("3", "-", "-")):
        y = spot_angles(W, th, [a, b, "p", "p", "p", "p"])
        res["k" + name] = (y[0] + 1j * y[1]) / zeta
        res["l" + name] = (y[0] - 1j * y[1]) * zeta
    y = spot_angles(W, th, ["+", "+", "p", "p", "p", "p"])
    res["y"] = y
    res["zeta"] = zeta
    return res


def rel(a, b):
    return mp.nstr(abs(a - b) / abs(b), 3)


for seed in (3, 8):
    W = setup(seed)
    pr = predicted(W)
    print(f"setup {seed}: ell = {mp.nstr(pr['ell'], 10)}, D = {mp.nstr(pr['D'], 10)}")
    for T in (30, 45):
        me = measured(W, T)
        a1m = ((me["y"][0] - pr["a0"][0]) - 1j * (me["y"][1] - pr["a0"][1])) * me["zeta"]
        print(f"  T = {T}: relative errors  kappa1 {rel(me['k1'], pr['k1'])}  lam1 {rel(me['l1'], pr['l1'])}"
              f"  kappa2 {rel(me['k2'], pr['k2'])}  lam2 {rel(me['l2'], pr['l2'])}"
              f"  kappa3 {rel(me['k3'], pr['k3'])}  lam3 {rel(me['l3'], pr['l3'])}  a1_minus {rel(a1m, pr['a1m'])}")
    me = measured(W, 45)
    Pi = [me["k" + c] * me["l" + c] for c in "123"]
    h = pr["h"]
    ell = (Pi[0] - Pi[1]) / (2 * h)
    D = (ell - Pi[1] / ell) / 2 - h
    print("  read-off from the measured germs: ell", mp.nstr(ell, 12), " D", mp.nstr(D, 12))
    print("  wrong labellings (i, j) give D_ij = (ell_ij - Pi_j/ell_ij)/2 - h with ell_ij = (Pi_i - Pi_j)/(2h):")
    for i, j in ((2, 1), (1, 3), (3, 1), (2, 3), (3, 2)):
        e = (Pi[i - 1] - Pi[j - 1]) / (2 * h)
        Dij = (e - Pi[j - 1] / e) / 2 - h
        print(f"     ({i},{j}): D = {mp.nstr(Dij, 10)}")
