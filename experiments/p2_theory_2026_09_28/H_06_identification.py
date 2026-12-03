"""H_06: the recurrence as identification equations (normal incidence, odd part).

(1) Builds the odd-harmonic recurrence of Theorem H3 symbolically:
    E_k = sum_j c_j(k; A, n) zeta_{k-j},  from
    p2(AU)[D K^2 - U K] + A p1(AU)(U^2 - 1) K + A^2 p0(AU)(U^2 - 1) D,
    with (p2, p1, p0) the exact order-2 operator of t (H_03).  Checks the
    antisymmetry E_{-k} = -E_k on symmetric sequences and lists the index
    windows of the instances k = 2, 4, 6.
(2) At ONE declared instance (A = 3/10, n = 3/2, d = 100, Q = 5, sigma = 0),
    60-digit evaluation of: the coefficient magnitudes; the intrinsic local
    modulus of (A, n, d) -> (zeta_1, zeta_3, ..., zeta_15); and the local
    Lipschitz constant of the readout "solve E_2 = E_4 = 0 for (A, n), then
    d = zeta_1/t_1(A, n)".  This is a fixed-point evaluation used only as the
    evidence stated for Conjecture H6 in the note, not as a proof.
"""
import sympy as sp
import mpmath as mp

s, n, A, k, u = sp.symbols('s n A k u')
p2 = s**2*(s - 1)*(s + 1)*(n*s - 1)*(n*s + 1)*(n**2*s**2 + s**2 - 1)
p1 = s*(3*n**4*s**6 - 2*n**4*s**4 + 3*n**2*s**6 - 3*n**2*s**4 - n**2*s**2 - 2*s**4 - s**2 + 3)
p0 = n**2*s**2 + s**2 - 3

# operator as dict: (shift j, power m of K) -> coefficient; S^j acts first? We need
# (poly(S) K^m zeta)_k = sum coeff_j (k - j)^m zeta_{k-j}.
def poly_in_S(expr_u, extra):
    """expr_u polynomial in u; returns dict shift->coef for expr(U) * extra(S) where
    extra is a dict shift->coef (for D or U^2-1 factors)."""
    P = sp.Poly(sp.expand(expr_u), u)
    out = {}
    for (e,), co in P.terms():
        for i in range(e + 1):
            sh = e - 2 * i
            val = co * sp.binomial(e, i) / sp.Integer(2)**e
            for sh2, c2 in extra.items():
                out[sh + sh2] = sp.expand(out.get(sh + sh2, 0) + val * c2)
    return out
Dm = {1: sp.Rational(1, 2), -1: -sp.Rational(1, 2)}
Um = {1: sp.Rational(1, 2), -1: sp.Rational(1, 2)}
U2m1 = {2: sp.Rational(1, 4), 0: sp.Rational(1, 2) - 1, -2: sp.Rational(1, 4)}
def compose(a, b):
    out = {}
    for s1, c1 in a.items():
        for s2, c2 in b.items():
            out[s1 + s2] = sp.expand(out.get(s1 + s2, 0) + c1 * c2)
    return out
P2 = sp.expand(p2.subs(s, A * u)); P1 = sp.expand(A * p1.subs(s, A * u)); P0 = sp.expand(A**2 * p0.subs(s, A * u))
terms = []   # (shiftdict, m)
terms.append((poly_in_S(P2, Dm), 2))
terms.append(({sh: -c for sh, c in poly_in_S(P2, Um).items()}, 1))
terms.append((poly_in_S(P1, U2m1), 1))
terms.append((poly_in_S(P0, compose(U2m1, Dm)), 0))
cj = {}
for dct, m in terms:
    for sh, co in dct.items():
        cj[sh] = sp.expand(cj.get(sh, 0) + co * (k - sh)**m)
cj = {sh: sp.factor(c) for sh, c in cj.items() if sp.simplify(c) != 0}
print("(1) shifts present:", sorted(cj))
# antisymmetry: E_{-k} = sum_j c_j(-k) zeta_{-k-j} = sum_j c_j(-k) zeta_{k+j}; need c_{-j}(k) = -c_j(-k)
anti = all(sp.simplify(cj[sh].subs(k, -k) + cj.get(-sh, 0)) == 0 for sh in cj)
print("(1) antisymmetry c_{-j}(k) = -c_j(-k):", anti)
for kk in [0, 2, 4, 6]:
    idx = sorted(set(abs(kk - sh) for sh in cj))
    print("(1) instance k=%d involves |indices| %s" % (kk, idx))
print("(1) degree in k of each c_j:", {sh: sp.Poly(cj[sh], k).degree() for sh in sorted(cj)})
print("(1) lowest power of A in each c_j:", {sh: min(mon[0] for mon in sp.Poly(sp.expand(cj[sh]), A).monoms()) for sh in sorted(cj)})

# (2) one declared instance.
mp.mp.dps = 60
Mq = 256
def coeffs(Av, nv, dv, Qv, kmax=22):
    mu = nv**2 + 1
    def X(uu):
        ss = Av * uu
        t = ss * (nv * mp.sqrt(1 - nv**2 * ss**2) - mp.sqrt(1 - ss**2)) / (1 - mu * ss**2)
        l = (1 - nv**2 * ss**2) / (1 - mu * ss**2) - nv * ss**2 * mp.sqrt(1 - ss**2) * mp.sqrt(1 - nv**2 * ss**2) / ((1 - ss**2) * (1 - mu * ss**2))
        return dv * t + Qv * l
    vals = [X(mp.cos(2 * mp.pi * j / Mq)) for j in range(Mq)]
    return [mp.fsum(vals[j] * mp.cos(2 * mp.pi * j * kk / Mq) for j in range(Mq)) / Mq for kk in range(kmax)]
A0, n0, d0, Q0 = mp.mpf(3) / 10, mp.mpf(3) / 2, mp.mpf(100), mp.mpf(5)
z0 = coeffs(A0, n0, d0, Q0)
print("(2) |zeta_k|, k = 0..21:", [mp.nstr(abs(z), 3) for z in z0])
h = mp.mpf(10)**-20
odd = list(range(1, 16, 2))
def jac(params, which):
    cols = []
    for i in range(len(params)):
        pp = list(params); pm = list(params)
        pp[i] += h; pm[i] -= h
        zp = coeffs(*pp); zm = coeffs(*pm)
        cols.append([(zp[j] - zm[j]) / (2 * h) for j in which])
    return mp.matrix(cols).T
J = jac([A0, n0, d0, Q0], odd)[:, 0:3]
U_, S_, V_ = mp.svd_r(J)
print("(2) intrinsic odd map (A,n,d) -> zeta_1..zeta_15: singular values", [mp.nstr(x, 4) for x in S_])
Jp = mp.inverse(J.T * J) * J.T
print("    best local readout row norms (per unit l2 coefficient error): A %s, n %s, d %s" %
      tuple(mp.nstr(mp.norm(Jp[i, :]), 4) for i in range(3)))
# recurrence readout
cfun = {sh: sp.lambdify((k, A, n), cj[sh], 'mpmath') for sh in cj}
def zeta_of(zlist, i):
    i = abs(i)
    return zlist[i] if i < len(zlist) else mp.mpf(0)
def G(Av, nv, zlist):
    return [mp.fsum(cfun[sh](kk, Av, nv) * zeta_of(zlist, kk - sh) for sh in cj) for kk in (2, 4)]
print("    residuals of E_2, E_4 at the truth:", [mp.nstr(x, 3) for x in G(A0, n0, z0)])
def dG_dparams(Av, nv, zlist):
    g1 = G(Av + h, nv, zlist); g2 = G(Av - h, nv, zlist); g3 = G(Av, nv + h, zlist); g4 = G(Av, nv - h, zlist)
    return mp.matrix([[(g1[r] - g2[r]) / (2 * h), (g3[r] - g4[r]) / (2 * h)] for r in range(2)])
Gp = dG_dparams(A0, n0, z0)
nz = 22
Gz = mp.matrix(2, nz)
for i in range(nz):
    zp = list(z0); zm = list(z0); zp[i] += h; zm[i] -= h
    gp = G(A0, n0, zp); gm = G(A0, n0, zm)
    for r in range(2):
        Gz[r, i] = (gp[r] - gm[r]) / (2 * h)
dAn = -mp.inverse(Gp) * Gz
# d = zeta_1 / t_1(A, n); t_1 = zeta_1 of the d = 1, Q = 0 response
t1 = lambda Av, nv: coeffs(Av, nv, 1, 0, kmax=2)[1]
t1v = t1(A0, n0)
dt1 = [(t1(A0 + h, n0) - t1(A0 - h, n0)) / (2 * h), (t1(A0, n0 + h) - t1(A0, n0 - h)) / (2 * h)]
dd = mp.matrix(1, nz)
for i in range(nz):
    dd[0, i] = (1 / t1v if i == 1 else 0) - z0[1] / t1v**2 * (dt1[0] * dAn[0, i] + dt1[1] * dAn[1, i])
print("    recurrence readout row norms (odd zetas only enter): A %s, n %s, d %s" %
      (mp.nstr(mp.norm(dAn[0, :]), 4), mp.nstr(mp.norm(dAn[1, :]), 4), mp.nstr(mp.norm(dd[0, :]), 4)))
print("    recurrence readout: weight on each |zeta_i| for n:", [mp.nstr(abs(dAn[1, i]), 2) for i in range(nz)])
# the leading-order harmonic ratio route (uses zeta_0..zeta_3, needs Q != 0)
def ratio(Av, nv):
    z = coeffs(Av, nv, d0, Q0, kmax=4)
    return (z[2] / z[0]) / (z[3] / z[1])
r0 = ratio(A0, n0)
lead = -2 * (n0 - 1) / (n0**2 - n0 + 1)
print("(2) harmonic ratio (z2/z0)/(z3/z1) = %s ; leading-order value -2(n-1)/(n^2-n+1) = %s" % (mp.nstr(r0, 8), mp.nstr(lead, 8)))

# (3) same instance: intrinsic modulus with the even (lateral) harmonics, and the
# two-ratio readout (Psi, T31) -> (A, n), Psi = (z2/z0)/(z3/z1), T31 = z3/z1.
allk = list(range(0, 16))
Jf = jac([A0, n0, d0, Q0], allk)
Uf, Sf, Vf = mp.svd_r(Jf)
print("(3) intrinsic full map (A,n,d,Q) -> zeta_0..zeta_15: singular values", [mp.nstr(x, 4) for x in Sf])
Jfp = mp.inverse(Jf.T * Jf) * Jf.T
print("    best local readout row norms: A %s, n %s, d %s, Q %s" % tuple(mp.nstr(mp.norm(Jfp[i, :]), 4) for i in range(4)))
def two_ratios(zl):
    return [(zl[2] / zl[0]) / (zl[3] / zl[1]), zl[3] / zl[1]]
def ratios_of_params(Av, nv):
    return two_ratios(coeffs(Av, nv, d0, Q0, kmax=4))
Rp = mp.matrix(2, 2)
for c_, (dA, dn) in enumerate([(h, 0), (0, h)]):
    rp = ratios_of_params(A0 + dA, n0 + dn); rm = ratios_of_params(A0 - dA, n0 - dn)
    for r in range(2):
        Rp[r, c_] = (rp[r] - rm[r]) / (2 * h)
Rz = mp.matrix(2, 4)
for i in range(4):
    zp = list(z0[:4]); zm = list(z0[:4]); zp[i] += h; zm[i] -= h
    a1 = two_ratios(zp); a2 = two_ratios(zm)
    for r in range(2):
        Rz[r, i] = (a1[r] - a2[r]) / (2 * h)
dAn2 = mp.inverse(Rp) * Rz
print("    two-ratio readout (uses zeta_0..zeta_3 only) row norms: A %s, n %s" % (mp.nstr(mp.norm(dAn2[0, :]), 4), mp.nstr(mp.norm(dAn2[1, :]), 4)))
print("    det d(Psi, T31)/d(A, n): exact %s ; leading order n(2-n)A/(2(n^2-n+1)) = %s" % (mp.nstr(mp.det(Rp), 6), mp.nstr(n0 * (2 - n0) * A0 / (2 * (n0**2 - n0 + 1)), 6)))
print("    T31 = z3/z1 exact %s ; leading order A^2 (n^2-n+1)/8 = %s" % (mp.nstr(z0[3] / z0[1], 6), mp.nstr(A0**2 * (n0**2 - n0 + 1) / 8, 6)))
