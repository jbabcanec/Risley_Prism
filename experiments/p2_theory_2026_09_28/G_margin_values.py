"""Values of the explicit order margin of G_order_separation.md (Theorem 1).

This evaluates a closed-form expression at stated parameter values in
40-digit arithmetic (mpmath). It is not a solver run, a fit, or a battery:
no optical trace is evaluated and no parameter is estimated. Run from the
repo root:

    python experiments/p2_theory_2026_09_28/G_margin_values.py

E_plus(ax, n, n_pl, g, beta): the exact slice margin of Lemma 3,
    phi = |ax|, alpha = asin(sin|beta| / n), c = asin(n sin(alpha + phi)),
    theta = c - phi, M = cos c cos alpha / (cos(alpha + phi) cos theta),
    W(u) = g u / sqrt(1 - u^2) + 3 u / sqrt(n_pl^2 - u^2),
    E_plus = W(sin theta) - M W(sin|beta|).
E_simple = (g + 3/n_pl) (n - 1) phi cos(theta): the lower bound of Lemma 3.
Also the pieces W(sin theta) - W(sin beta) and (1 - M) W(sin beta), both >= 0.
"""
from mpmath import mp, mpf, asin, sin, cos, sqrt, radians, degrees, pi

mp.dps = 40


def pieces(ax_deg, n, n_pl, g, beta_deg):
    phi = radians(abs(mpf(ax_deg)))
    sb = sin(radians(abs(mpf(beta_deg))))
    alpha = asin(sb / n)
    q = n * sin(alpha + phi)
    assert q < 1, "TIR at the extreme tilt"
    c = asin(q)
    theta = c - phi
    M = cos(c) * cos(alpha) / (cos(alpha + phi) * cos(theta))
    W = lambda u: g * u / sqrt(1 - u**2) + 3 * u / sqrt(n_pl**2 - u**2)
    E = W(sin(theta)) - M * W(sb)
    first = W(sin(theta)) - W(sb)
    second = (1 - M) * W(sb)
    simple = (g + mpf(3) / n_pl) * (n - 1) * phi * cos(theta)
    return E, first, second, simple, theta


print("ax  n   n_pl  g   beta |  E_plus   (W diff, (1-M)W)  | simple bound | theta_+ deg")
for ax in (5, 10, 17, 18):
    for g in (2, 15):
        for beta in (0, 25):
            for (n, n_pl) in ((mpf('1.5'), mpf('1.5')), (mpf('1.3'), mpf('1.8')),
                              (mpf('1.8'), mpf('1.3'))):
                E, f1, f2, s, th = pieces(ax, n, n_pl, mpf(g), beta)
                print(f"{ax:2d} {float(n):4.2f} {float(n_pl):4.2f} {g:3d} {beta:4d} | "
                      f"{float(E):8.4f} ({float(f1):7.4f}, {float(f2):6.4f}) | "
                      f"{float(s):8.4f}     | {float(degrees(th)):6.2f}")

# Uniform constant of Corollary 2: (2 + 3/1.8) * 0.3 * cos(52.50 deg)
kappa = (2 + mpf(3) / mpf('1.8')) * mpf('0.3') * cos(radians(mpf('52.50')))
print("\nCorollary 2 constant (2 + 3/1.8)(0.3) cos(52.50 deg) =", mp.nstr(kappa, 10))
for ax in (1, 5, 10, 17, 18):
    print(f"  uniform margin at max|ax| = {ax:2d} deg: {float(kappa * radians(ax)):.4f}")

# Same-shape margin at the example of G_taylor_p2.py (T4): A1 = 1/6, A2 = 2/7,
# n1 = n2 = 3/2, g = 5, beta = 0 (the slice value does not depend on d_W, p).
from mpmath import asin as _asin
for name, A in (("prism 2 active (A = 2/7)", mpf(2) / 7), ("prism 1 active (A = 1/6)", mpf(1) / 6)):
    axd = degrees(_asin(A))
    E, f1, f2, s, th = pieces(axd, mpf('1.5'), mpf('1.5'), mpf(5), 0)
    print(f"T4 example, {name}: |ax| = {float(axd):.4f} deg, E_plus = {float(E):.4f}, simple bound = {float(s):.4f}")
