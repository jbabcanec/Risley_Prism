"""H_05: controls for Theorem H4 (torus moments at normal incidence as Appell /
Lauricella functions) and Proposition H2b (Darboux constant of the harmonics).

(a) sigma = 0, mu = n^2 + 1, x = cos^2(gamma) (arcsine law on [0, 1]):
    t_1 := <t cos gamma> = (A/2)[ n F1(3/2; -1/2, 1; 2; n^2 A^2, mu A^2)
                                   - F1(3/2; -1/2, 1; 2; A^2, mu A^2) ],
    l_0 := <l> = n^2/mu + 1/(mu sqrt(1 - mu A^2))
                 - (n A^2/2) FD3(3/2; -1/2, 1/2, 1; 2; n^2 A^2, A^2, mu A^2).
(b) Darboux: for the nearest TIR point s_* = sin(beta_T - a) (a > 0),
    u_* = s_*/A, rho_+ = u_* + sqrt(u_*^2 - 1),
    zeta_k ~ K (u_*^2 - 1)^(1/4) k^(-3/2) rho_+^(-k) / (2 sqrt(pi)),
    K = sqrt(A) L_* sqrt(2 sqrt(n^2 - 1)/c_*) / s_*^2,
    L_* = d - m_* Q/(1 - m_* tau), m_* = s_*/c_*, c_* = sqrt(1 - s_*^2).
"""
import mpmath as mp
mp.mp.dps = 40

# (a)
def FD3(a, b1, b2, b3, c, z1, z2, z3, N=160):
    tot = mp.mpf(0)
    for i in range(N):
        for j in range(N - i):
            base = mp.rf(b1, i) * z1**i / mp.factorial(i) * mp.rf(b2, j) * z2**j / mp.factorial(j)
            for l in range(N - i - j):
                tot += mp.rf(a, i + j + l) / mp.rf(c, i + j + l) * base * mp.rf(b3, l) * z3**l / mp.factorial(l)
    return tot
def quad_mean(fun):
    return mp.quad(lambda g: fun(mp.cos(g)), [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi]) / (2 * mp.pi)
for A, n in [(mp.mpf(3) / 10, mp.mpf(3) / 2), (mp.mpf(1) / 5, mp.mpf(17) / 10)]:
    mu = n**2 + 1
    def t(s): return s * (n * mp.sqrt(1 - n**2 * s**2) - mp.sqrt(1 - s**2)) / (1 - mu * s**2)
    def l(s): return (1 - n**2 * s**2) / (1 - mu * s**2) - n * s**2 * mp.sqrt(1 - s**2) * mp.sqrt(1 - n**2 * s**2) / ((1 - s**2) * (1 - mu * s**2))
    t1_q = quad_mean(lambda uu: t(A * uu) * uu)
    l0_q = quad_mean(lambda uu: l(A * uu))
    t1_f = (A / 2) * (n * mp.appellf1(mp.mpf(3) / 2, -mp.mpf(1) / 2, 1, 2, n**2 * A**2, mu * A**2)
                      - mp.appellf1(mp.mpf(3) / 2, -mp.mpf(1) / 2, 1, 2, A**2, mu * A**2))
    l0_f = n**2 / mu + 1 / (mu * mp.sqrt(1 - mu * A**2)) - (n * A**2 / 2) * FD3(mp.mpf(3) / 2, -mp.mpf(1) / 2, mp.mpf(1) / 2, 1, 2, n**2 * A**2, A**2, mu * A**2, N=70)
    print("(a) A=%s n=%s: t_1 quad %s  Appell %s  diff %s" % (mp.nstr(A, 3), mp.nstr(n, 3), mp.nstr(t1_q, 15), mp.nstr(t1_f, 15), mp.nstr(t1_q - t1_f, 3)))
    print("               l_0 quad %s  Lauricella %s  diff %s" % (mp.nstr(l0_q, 15), mp.nstr(l0_f, 15), mp.nstr(l0_q - l0_f, 3)))
    print("               bounds: t_1 >= (n-1)A/2 = %s ; min l >= sqrt(1-n^2A^2) = %s" % (mp.nstr((n - 1) * A / 2, 6), mp.nstr(mp.sqrt(1 - n**2 * A**2), 6)))

# (b) Darboux constant at a nonzero-incidence instance (90 digits: zeta_160 ~ 1e-77).
mp.mp.dps = 90
A = mp.mpf(3) / 10; n = mp.mpf(3) / 2; sg = mp.mpf(3) / 10; d = mp.mpf(100); Q = mp.mpf(5)
kap = mp.sqrt(n**2 - sg**2); tau = sg / kap; a = mp.asin(sg / n); bT = mp.asin(1 / n)
def X(s):
    m = s / mp.sqrt(1 - s**2); w = sg + kap * m; g = 1 + m**2 - w**2; N = 1 - m * tau; R = d * N - Q * m
    return (Q * g - d * m * N + w * R * mp.sqrt(g)) / ((1 - w**2) * N)
sst = mp.sin(bT - a); ust = sst / A; rho = ust + mp.sqrt(ust**2 - 1)
cst = mp.sqrt(1 - sst**2); mst = sst / cst
Lst = d - mst * Q / (1 - mst * tau)
Ks = Lst * mp.sqrt(2 * mp.sqrt(n**2 - 1) / cst) / sst**2
K = mp.sqrt(A) * Ks
print("(b) s_* = %s, u_* = %s, rho_+ = %s, other TIR u = %s" % (mp.nstr(sst, 8), mp.nstr(ust, 8), mp.nstr(rho, 8), mp.nstr(-mp.sin(bT + a) / A, 8)))
# local check of the Puiseux coefficient
for h in [mp.mpf(10)**-6, mp.mpf(10)**-8]:
    est = (X(sst) - X(sst - h)) / mp.sqrt(h)
    print("    Puiseux check: (X(s*) - X(s* - h))/sqrt(h) = %s vs K_s = %s (h=%s)" % (mp.nstr(est, 10), mp.nstr(Ks, 10), mp.nstr(h, 2)))
M = 1024
vals = [X(A * mp.cos(2 * mp.pi * j / M)) for j in range(M)]
for kk in [10, 20, 40, 80, 120, 160]:
    zk = mp.fsum(vals[j] * mp.cos(2 * mp.pi * j * kk / M) for j in range(M)) / M
    pred = K * (ust**2 - 1)**mp.mpf(0.25) / (2 * mp.sqrt(mp.pi)) * mp.mpf(kk)**(-1.5) * rho**(-kk)
    print("    k=%d: zeta_k = %s, Darboux = %s, ratio = %s, k(1-ratio) = %s" % (kk, mp.nstr(zk, 8), mp.nstr(pred, 8), mp.nstr(zk / pred, 8), mp.nstr(kk * (1 - zk / pred), 5)))
