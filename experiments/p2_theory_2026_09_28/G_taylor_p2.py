"""Exact Taylor coefficients of the P = 2 torus function at the doubly flat
state, normal incidence, through total order 3 (target G, section 5).

Exact symbolic computation (sympy, truncated power series in a grading
variable eps); no floating point, no optical evaluation, no solver. Run from
the repo root:

    python experiments/p2_theory_2026_09_28/G_taylor_p2.py

Model (BRIEF.md section 1, angle form of the transfer proved in
G_order_identities.py, G1): per prism with incoming external sine a, index n
and tilt sine s:
    phi = asin s, alpha = asin(a/n), c = asin(n sin(alpha + phi)),
    theta = c - phi, M = cos c cos alpha / (cos(alpha + phi) cos theta),
    P_next = M (P + 3 tan alpha) + G tan theta.
P = 2 chain on one axis, beam angle 0, beam offset p: P_0 = p (+ 6 tan 0),
prism 1 then gap g, prism 2 then distance d_W. Tilt sines s_i = A_i u_i.

Checks:
  T1  the coefficients of the theory note (section 2.4, normal incidence)
      specialised to P = 2 (D_1 = g + d_W, D_2 = d_W, L_1 = g + d_W + 3/n_2,
      L_2 = d_W): orders 0, 1, 2 and the pure cubes;
  T2  prints the mixed cubic coefficients [u_1^2 u_2] and [u_1 u_2^2], which
      the note does not list, and checks the closed forms stated in
      G_order_separation.md;
  T3  swapped order (rotor 2 upstream) = the same polynomial with the labels
      exchanged; prints the coefficients of the difference true - swapped.
"""
import sympy as sp

ORDER = 3
eps = sp.symbols('eps')
u1, u2 = sp.symbols('u1 u2', real=True)
A1, A2, g, dW, p = sp.symbols('A1 A2 g d_W p', real=True)
n1, n2 = sp.symbols('n1 n2', positive=True)
h = sp.symbols('h')


def trunc(e):
    e = sp.expand(e)
    return sum(e.coeff(eps, j) * eps**j for j in range(ORDER + 1))


def compose(fun_series, x):
    """fun_series: polynomial in h (series of f(h) about 0); x: series in eps
    with zero constant term. Returns truncated f(x)."""
    out = 0
    xp = 1
    for j in range(ORDER + 1):
        out += fun_series.coeff(h, j) * xp
        xp = trunc(xp * x)
    return trunc(out)


def ser(f):
    return sp.series(f, h, 0, ORDER + 1).removeO()


S_ASIN, S_SIN, S_TAN = ser(sp.asin(h)), ser(sp.sin(h)), ser(sp.tan(h))
S_COSM1 = ser(sp.cos(h) - 1)          # cos(h) - 1
S_INV1 = ser(1 / (1 + h))             # 1/(1 + h)


def f_asin(x): return compose(S_ASIN, x)
def f_sin(x): return compose(S_SIN, x)
def f_tan(x): return compose(S_TAN, x)
def f_cos(x): return 1 + compose(S_COSM1, x)
def f_inv(x):                         # 1/x for a series with constant term 1
    return compose(S_INV1, trunc(x - 1))


def prism(a, P, n, s, G):
    """Returns (b, P_next) as truncated series; a, s have zero constant term."""
    phi = f_asin(s)
    alpha = f_asin(trunc(a / n))
    bang = trunc(alpha + phi)
    c = f_asin(trunc(n * f_sin(bang)))
    theta = trunc(c - phi)
    M = trunc(f_cos(c) * f_cos(alpha) * f_inv(trunc(f_cos(bang) * f_cos(theta))))
    P_next = trunc(M * trunc(P + 3 * f_tan(alpha)) + G * f_tan(theta))
    return f_sin(theta), P_next


def chain(Aup, nup, uup, Adn, ndn, udn):
    s_up = eps * Aup * uup
    s_dn = eps * Adn * udn
    b1, P1 = prism(sp.Integer(0), p, nup, s_up, g)
    b2, X = prism(b1, P1, ndn, s_dn, dW)
    return sp.expand(X.subs(eps, 1))


X_true = chain(A1, n1, u1, A2, n2, u2)
X_swap = chain(A2, n2, u2, A1, n1, u1)


def coef(poly, i, j):
    return sp.simplify(sp.Poly(poly, u1, u2).coeff_monomial(u1**i * u2**j))


ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:62s} {'OK' if cond else 'FAIL'}")


c3 = lambda n: (n - 1) * (n**2 - n + 1) / 2
L1 = g + dW + 3 / n2
claims = {
    (0, 0): p,
    (1, 0): A1 * (n1 - 1) * L1,
    (0, 1): A2 * (n2 - 1) * dW,
    (2, 0): -A1**2 * (n1 - 1) * p,                       # h_11 / 2
    (0, 2): -A2**2 * (n2 - 1) * p,                       # h_22 / 2
    (1, 1): -A1 * A2 * (n1 - 1) * (n2 - 1) * p / n2,     # h_12
    (3, 0): A1**3 * ((g + dW) * c3(n1)                   # h_111 / 6
                     + 3 * ((n1 - 1) * (n1**2 + n1 + 1) / (6 * n2)
                            + (3 - n2**2) * (n1 - 1)**3 / (6 * n2**3))),
    (0, 3): A2**3 * dW * c3(n2),                         # h_222 / 6
}
for (i, j), val in claims.items():
    report(f"T1 [u1^{i} u2^{j}] == theory-note formula (P = 2)",
           sp.simplify(coef(X_true, i, j) - val) == 0)

# T2: mixed cubes. Closed forms stated in the note (section 5).
m21 = coef(X_true, 2, 1)
m12 = coef(X_true, 1, 2)
print("\n[u1^2 u2] =", sp.factor(m21))
print("[u1 u2^2] =", sp.factor(m12))
claim21 = A1**2 * A2 * (n1 - 1)**2 * (n2 - 1) * (dW * n2 * (3 * n2 + 1) - 2 * (g * n2 + 3)) / (2 * n2**2)
claim12 = A1 * A2**2 * (n1 - 1) * (n2 - 1) * (dW * n2 * (3 * n2 - 1) - 2 * (g * n2 + 3)) / (2 * n2)
report("T2 [u1^2 u2] == A1^2 A2 (n1-1)^2 (n2-1)(d_W n2 (3n2+1) - 2(g n2+3))/(2 n2^2)",
       sp.simplify(m21 - claim21) == 0)
report("T2 [u1 u2^2] == A1 A2^2 (n1-1)(n2-1)(d_W n2 (3n2-1) - 2(g n2+3))/(2 n2)",
       sp.simplify(m12 - claim12) == 0)

# T3: difference of the orders, coefficient by coefficient
print("\nCoefficients of X_true - X_swap (same shape, labels kept):")
Dpoly = sp.expand(X_true - X_swap)
for i in range(ORDER + 1):
    for j in range(ORDER + 1 - i):
        cij = sp.factor(coef(Dpoly, i, j))
        print(f"  [u1^{i} u2^{j}] = {cij}")
report("T3 first-order difference [u1] == A1 (n1-1)(g + 3/n2)",
       sp.simplify(coef(Dpoly, 1, 0) - A1 * (n1 - 1) * (g + 3 / n2)) == 0)
report("T3 first-order difference [u2] == -A2 (n2-1)(g + 3/n1)",
       sp.simplify(coef(Dpoly, 0, 1) + A2 * (n2 - 1) * (g + 3 / n1)) == 0)

# T4: a one-parameter family of swapped-order shapes (rotor 2 upstream)
# matching every Taylor coefficient of total order <= 2 of the true system.
# Parameter r > 0; r2 = (1 + (n1 - 1) r^2)/(n2 r).
r = sp.symbols('r', positive=True)
r2 = (1 + (n1 - 1) * r**2) / (n2 * r)
A1p, n1p = A1 / r, 1 + (n1 - 1) * r**2
A2p, n2p = A2 / r2, 1 + (n2 - 1) * r2**2
dWp = (g + dW + 3 / n2) / r
gp = dW / r2 - dWp - 3 / n1p
# Closed forms of every coefficient of total order <= 3 (all verified against
# the series above by T1 and T2). The swapped system is the same chain with
# the labels (A1, n1, u1) and (A2, n2, u2) exchanged, so its [u1^i u2^j]
# coefficient is the true-order formula for [u1^j u2^i] with the labels
# exchanged.
F = dict(claims)
F[(2, 1)] = claim21
F[(1, 2)] = claim12
Sym = sp.symbols('A1s n1s A2s n2s gs dWs')
def cf_true(i, j, a1, m1, a2, m2, gg, dd):
    return F[(i, j)].subs({A1: Sym[0], n1: Sym[1], A2: Sym[2], n2: Sym[3], g: Sym[4], dW: Sym[5]}, simultaneous=True)                     .subs({Sym[0]: a1, Sym[1]: m1, Sym[2]: a2, Sym[3]: m2, Sym[4]: gg, Sym[5]: dd}, simultaneous=True)
def cf_swap(i, j, a1, m1, a2, m2, gg, dd):
    return cf_true(j, i, a2, m2, a1, m1, gg, dd)
report("T4 swapped formulas reproduce the series of X_swap (orders <= 3)",
       all(sp.simplify(cf_swap(i, j, A1, n1, A2, n2, g, dW) - coef(X_swap, i, j)) == 0
           for i in range(4) for j in range(4 - i)))
print("T4 family: n1' - n2 r r2 =", sp.simplify(n1p - n2 * r * r2))
for i in range(3):
    for j in range(3 - i):
        report(f"T4 competitor [u1^{i} u2^{j}] == true",
               sp.simplify(cf_swap(i, j, A1p, n1p, A2p, n2p, gp, dWp) - F[(i, j)]) == 0)
cub = {(i, 3 - i): sp.simplify(F[(i, 3 - i)] - cf_swap(i, 3 - i, A1p, n1p, A2p, n2p, gp, dWp))
       for i in range(4)}

# Illustration at exact rational parameters (not a bound; see note section 5):
# A1 = 1/6, A2 = 2/7, n1 = n2 = 3/2, g = 5, d_W = 100, p = 0, r = 11/10.
ex = {A1: sp.Rational(1, 6), A2: sp.Rational(2, 7), n1: sp.Rational(3, 2),
      n2: sp.Rational(3, 2), g: 5, dW: 100, p: 0, r: sp.Rational(11, 10)}
print("T4 example competitor: A1' =", A1p.subs(ex), " n1' =", n1p.subs(ex),
      " A2' =", sp.nsimplify(A2p.subs(ex)), " n2' =", sp.nsimplify(n2p.subs(ex)),
      " d_W' =", dWp.subs(ex), " g' =", sp.nsimplify(gp.subs(ex)))
print("   as decimals:", [sp.N(e.subs(ex), 6) for e in (A1p, n1p, A2p, n2p, dWp, gp)])
cub_ex = {k: sp.nsimplify(v.subs(ex)) for k, v in cub.items()}
print("T4 example cubic coefficients of the difference:",
      {k: sp.N(v, 6) for k, v in cub_ex.items()})
# sup over the square [-1,1]^2 of |cubic form|: homogeneous, so on the boundary.
x_ = sp.symbols('x_', real=True)
best = 0
for fixed in (0, 1):
    for sgn in (1, -1):
        if fixed == 0:
            f_edge = sum(c * sgn**i * x_**j for (i, j), c in cub_ex.items())
        else:
            f_edge = sum(c * x_**i * sgn**j for (i, j), c in cub_ex.items())
        cands = [sp.Integer(-1), sp.Integer(1)] + [
            z for z in sp.real_roots(sp.Poly(sp.diff(f_edge, x_), x_)) if -1 <= z <= 1]
        best = max([best] + [abs(sp.N(f_edge.subs(x_, z), 30)) for z in cands])
print("T4 example: sup over [-1,1]^2 of |cubic part of the difference| =", sp.N(best, 6))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
