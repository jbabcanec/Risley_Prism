"""Target F: evaluation of the explicit constants of F_upstream_lipschitz.md.

mpmath at 50 digits; every constant is a closed-form expression of the note
and is printed rounded in the safe direction (up for upper bounds, down for
lower bounds). Section 2 evaluates the linear coefficients (limit eps -> 0)
of the a priori bounds of Theorems F2 to F4 at declared parameter points.
This is evaluation of stated formulas, not a solver run or a fit.
"""
import mpmath as mp

mp.mp.dps = 50
deg = mp.pi / 180
up = lambda v, d=4: mp.ceil(v * 10**d) / 10**d
dn = lambda v, d=4: mp.floor(v * 10**d) / 10**d

# ---- 1. regime constants (prior box; D Proposition 2.4 applied to prism 1)
TH1 = mp.mpf('52.50') * deg                    # |theta| <= Theta_1 for rays leaving prism 1
TIR1 = mp.mpf('0.1114')                        # exit tir margin of prism 1 on the prior box
c = dict(
    cosTH1=dn(mp.cos(TH1)), sec2TH1=up(1 / mp.cos(TH1)**2), tanTH1=up(mp.tan(TH1)),
    C_B=up(mp.mpf('1.8') - mp.cos(TH1)),
    K_S=up(2 / (mp.sqrt(TIR1) * mp.cos(TH1)**2)),
    Y0=up(5 + 21 * mp.tan(25 * deg) + 3 * mp.tan(mp.asin(mp.sin(25 * deg) / mp.mpf('1.3')))),
    B_min=dn(mp.sqrt(mp.mpf('1.69') - mp.sin(25 * deg)**2)),
    tau_max=up(mp.tan(mp.asin(mp.sin(25 * deg) / mp.mpf('1.3')))),
    W0=up(mp.tan(18 * deg)), A_max=up(mp.sin(18 * deg)), cos18=dn(mp.cos(18 * deg)),
    tan25=up(mp.tan(25 * deg)),
    L_theta=up(mp.mpf('1.69') / (mp.mpf('1.69') - mp.sin(TH1)**2)**mp.mpf(1.5)),
    L_n=up(mp.mpf('1.3') * mp.sin(TH1) / (mp.mpf('1.69') - mp.sin(TH1)**2)**mp.mpf(1.5)),
)
c['G0'] = dn(1 - c['W0'] * c['tau_max'])
for k_, v in c.items():
    print(f'{k_:8s} = {mp.nstr(v, 8)}')


# ---- 2. linear coefficients of the a priori bounds
def coeffs(phi_deg, n, beta_deg, u2=mp.mpf('0.5'), g_hi=15):
    phi, beta = phi_deg * deg, beta_deg * deg
    A, W, a = mp.sin(phi), mp.tan(phi), abs(mp.sin(beta))
    out = {}
    # Theorem F2 (incidence route), needs a != 0
    if a > 0:
        D0 = a * mp.sin((n - 1) * phi)
        k_w2 = (2 + c['W0']) / D0
        k_B2 = 1 + (1 + c['C_B'] * k_w2) / W
        out['F2'] = dict(D0=D0, w=k_w2, A=k_w2, B=k_B2, n=mp.sqrt(1 + k_B2**2))
    # Theorem F3 (incidence-free route)
    cst = n * (n - 1) * A**3 * (1 - u2**2) / 2
    k_r = (2 + (1 + 1 / u2) / A) / cst
    k_A3 = A**2 * k_r
    k_B3 = 1 + 1 / A + c['C_B'] * W * k_r / c['cos18']
    out['F3'] = dict(c_star=cst, r=k_r, A=k_A3, w=k_A3 / c['cos18']**3, B=k_B3,
                     n=mp.sqrt(1 + k_B3**2))
    # best route for (w, B)
    best = min((out[r_] for r_ in out), key=lambda d: d['w'])
    k_w, k_B = best['w'], best['B']
    # Theorem F4 (position step): coefficients of eps_theta and eps_y separately
    k_t = c['sec2TH1']
    tau_a = a / c['B_min']
    k_tau = (1 + tau_a * k_B) / c['B_min']
    W0, G0, tb = c['W0'], c['G0'], c['tanTH1']
    LamM = ((c['K_S'] * a + 4 * W0 * tau_a * tb) * k_w / G0**2
            + 2 * W0 * k_t / G0 + 2 * W0 * (1 + W0 * tb) * k_tau / G0**2)
    Mbar = W0 * (c['K_S'] * a + 2 * W0 * tb * tau_a) / G0
    t0 = mp.tan(abs(beta))
    Eg = 2 * (n - 1) * phi
    g_th = (c['Y0'] * LamM + g_hi * ((2 + Mbar) * k_t + t0 * LamM)) / Eg   # coefficient of eps_theta
    g_y = (2 + Mbar) / Eg                                                   # coefficient of eps_y
    Q_th, Q_y = g_hi * k_t + t0 * g_th, 1 + t0 * g_y
    out['F4'] = dict(LamM=LamM, Mbar=Mbar, E_g_floor=Eg, g_theta=g_th, g_y=g_y,
                     p_theta=Q_th + 6 * k_t + 3 * k_tau, p_y=Q_y)
    return out


for pt in [(10, mp.mpf('1.3'), 10), (10, mp.mpf('1.3'), 0), (18, mp.mpf('1.5'), 20)]:
    print(f'\npoint ax_1 = {pt[0]} deg, n_1 = {pt[1]}, beta = {pt[2]} deg')
    for route, d in coeffs(*pt).items():
        print(' ', route, {k_: mp.nstr(up(v, 3) if v > 1 else v, 5) for k_, v in d.items()})
