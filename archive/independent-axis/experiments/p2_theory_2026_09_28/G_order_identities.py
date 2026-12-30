"""Exact symbolic checks for G_order_separation.md (target G, physical order).

Every check is an identity verified by sympy on symbols; no floating point,
no optical evaluation, no solver. Run from the repo root:

    python experiments/p2_theory_2026_09_28/G_order_identities.py

Checks (numbers refer to the lemmas of the note):
  G1a prism transfer in angle form: with a = n sin alpha, b = sin(c - phi),
      B = n cos alpha, v = cos(c - phi) and sin c = n sin(alpha + phi), the
      RAY_STATE_INVERSE magnification M = B (Z - 1)/(v (n^2 - Z)) equals
      cos c cos alpha / (cos(alpha + phi) cos(c - phi));
  G1b H = M tan alpha (so P_next = M (P + 3 tan alpha) + G tan theta_out);
  G2  M - 1 = sin phi sin(alpha - theta_out) / (cos(alpha + phi) cos theta_out);
  G3  plate-slice identity: for the two-prism chain with the rotor-1 prism at
      its plate state, X_true - X_swap = M_2 W(t_in) - W(t_out), where
      W(T) = g T + 3 T / sqrt(n_1^2 + (n_1^2 - 1) T^2) is the gap-plus-plate
      displacement at tangent T (tangent form), built from the two
      propagation steps of _trace_axis for each prism;
  G3' the same identity in sine form: W(u) = g u/sqrt(1 - u^2)
      + 3 u/sqrt(n_1^2 - u^2) with T = u/sqrt(1 - u^2);
  G4  d theta_out / d phi = n cos(alpha + phi)/cos c - 1 and
      n cos(alpha + phi)/cos c = sqrt(1 + (n^2 - 1)/cos^2 c)  (so >= n);
  G5  W is odd, increasing and convex on [0, 1) (explicit derivatives);
  G6  d(sin theta)/d theta bound used in Lemma 3: sin x - sin y >= (x - y) cos x
      for 0 <= y <= x <= pi/2 is the concavity of sin; checked as the sign of
      the derivative of the difference in x.
"""
import sympy as sp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:62s} {'OK' if cond else 'FAIL'}")


# ----------------------------------------------------------------- G1
alpha, phi = sp.symbols('alpha phi', real=True)
k = sp.symbols('k', positive=True)
n = sp.sqrt(1 + k)                    # n > 1
# c is defined by sin c = n sin(alpha + phi); keep cos c as a symbol cc with
# cc^2 = 1 - n^2 sin^2(alpha + phi) and eliminate it polynomially.
cc = sp.symbols('cc', positive=True)
bang = alpha + phi
sc = n * sp.sin(bang)                 # sin c
# theta_out = c - phi: sin, cos in terms of (sc, cc)
s_out = sc * sp.cos(phi) - cc * sp.sin(phi)
c_out = cc * sp.cos(phi) + sc * sp.sin(phi)
a_ = n * sp.sin(alpha)
B_ = n * sp.cos(alpha)
b_ = s_out
v_ = c_out
Z_ = a_ * b_ + B_ * v_
M_rs = B_ * (Z_ - 1) / (v_ * (n**2 - Z_))
H_rs = a_ * (Z_ - 1) / (v_ * (n**2 - Z_))
M_ang = cc * sp.cos(alpha) / (sp.cos(bang) * c_out)


def reduce_cc(expr):
    """Expand and eliminate cc^2 = 1 - n^2 sin^2(alpha+phi)."""
    e = sp.expand(sp.expand_trig(expr))
    e = e.subs(cc**2, 1 - n**2 * sp.sin(bang)**2)
    e = sp.expand(sp.expand_trig(e))
    e = e.subs(cc**2, 1 - n**2 * sp.sin(bang)**2)
    return sp.simplify(e)


# Cross-multiplied form of G1a: cos(bang) (n cos(bang - c) - 1) == cos c (n - cos(bang - c))
# with cos(bang - c) = cos(bang) cc + sin(bang) sc.
cos_bmc = sp.cos(bang) * cc + sp.sin(bang) * sc
lhs = sp.cos(bang) * (n * cos_bmc - 1)
rhs = cc * (n - cos_bmc)
report("G1a cross-multiplied angle identity", reduce_cc(lhs - rhs) == 0)
# and the ratio identity itself, via Z = n cos(bang - c):
report("G1a Z == n cos(bang - c)", reduce_cc(Z_ - n * cos_bmc) == 0)
report("G1a M(RAY_STATE_INVERSE) == cos c cos alpha/(cos(alpha+phi) cos theta_out)",
       reduce_cc(sp.together(M_rs - M_ang).as_numer_denom()[0]) == 0)
report("G1b H == M tan alpha",
       sp.simplify(H_rs - M_rs * sp.tan(alpha)) == 0)

# ----------------------------------------------------------------- G2
M_minus_1_claim = sp.sin(phi) * (sp.sin(alpha) * c_out - sp.cos(alpha) * s_out) / (sp.cos(bang) * c_out)
report("G2 M - 1 == sin phi sin(alpha - theta_out)/(cos(alpha+phi) cos theta_out)",
       reduce_cc(sp.together(M_ang - 1 - M_minus_1_claim).as_numer_denom()[0]) == 0)

# ----------------------------------------------------------------- G3
# Trace-level building block (same as D_plate_transfer.py): propagate to the
# next surface z = z_next + slope * x along tangent tcur.
THK = sp.Integer(3)


def propagate(p, z, tcur, z_next, slope):
    den = 1 - slope * tcur
    step = (z_next + slope * p - z) / den
    return p + step * tcur, z + step


def prism_position(P, z, tau_int, t_out, slope, G):
    """Position on the next entry face after a prism whose internal tangent
    is tau_int, exit tangent t_out, exit-face slope `slope`, followed by the
    air gap G (thickness 3 on the axis)."""
    p1, z1 = propagate(P, z, tau_int, z + THK, slope)
    p2, z2 = propagate(p1, z1, t_out, z + THK + G, 0)
    return p2, z2


k1 = sp.symbols('k1', positive=True)
n1 = sp.sqrt(1 + k1)
t, T2, TAU2, MS, g, dW, P0, z0 = sp.symbols('t T2 TAU2 MS g dW P0 z0', real=True)


def tau_plate(T, nn):
    return T / sp.sqrt(nn**2 + (nn**2 - 1) * T**2)


# Prism 2 (active) is described abstractly by its internal tangent TAU2, exit
# tangent T2 and slope MS at incoming tangent t; the plate of index n_1 has
# internal tangent tau_plate(., n_1), exit tangent = incoming, slope 0.
# True order: plate (index n_1), gap g, prism 2, distance dW.
pA, zA = prism_position(P0, z0, tau_plate(t, n1), t, 0, g)          # plate first
X_true, _ = prism_position(pA, zA, TAU2, T2, MS, dW)                # then prism 2
# Swapped order: prism 2, gap g, plate (index n_1), distance dW.
pB, zB = prism_position(P0, z0, TAU2, T2, MS, g)                    # prism 2 first
X_swap, _ = prism_position(pB, zB, tau_plate(T2, n1), T2, 0, dW)    # then plate
M2 = (1 - MS * T2) / (1 - MS * TAU2)
W_tan = lambda T: g * T + 3 * tau_plate(T, n1)
report("G3 X_true - X_swap == M_2 W(t_in) - W(t_out)  (tangent form)",
       sp.simplify(X_true - X_swap - (M2 * W_tan(t) - W_tan(T2))) == 0)
report("G3 d_W and P0 cancel in the difference",
       sp.diff(sp.simplify(X_true - X_swap), dW) == 0
       and sp.diff(sp.simplify(X_true - X_swap), P0) == 0)

# G3' sine form: T = u/sqrt(1-u^2) gives W(T) = g u/sqrt(1-u^2) + 3 u/sqrt(n_1^2 - u^2)
u = sp.symbols('u', real=True)
Tu = u / sp.sqrt(1 - u**2)
W_sin = g * u / sp.sqrt(1 - u**2) + 3 * u / sp.sqrt(n1**2 - u**2)
report("G3' W(tangent form) at T = u/sqrt(1-u^2) == sine form",
       sp.simplify((W_tan(Tu) - W_sin).subs(u, sp.Rational(3, 7))) == 0
       and sp.simplify(sp.expand((3 * tau_plate(Tu, n1))**2 - (3 * u / sp.sqrt(n1**2 - u**2))**2)) == 0)

# ----------------------------------------------------------------- G4
c_sym = sp.asin(n * sp.sin(alpha + phi))
theta_out = c_sym - phi
dtheta = sp.diff(theta_out, phi)
K_claim = n * sp.cos(alpha + phi) / sp.cos(c_sym)
report("G4 d theta_out/d phi == n cos(alpha+phi)/cos c - 1",
       sp.simplify(dtheta - (K_claim - 1)) == 0)
# n^2 cos^2(bang) = n^2 - sin^2 c = (n^2 - 1) + cos^2 c, so K^2 = 1 + (n^2-1)/cos^2 c
K2 = (n * sp.cos(bang))**2 / cc**2
report("G4 K^2 == 1 + (n^2 - 1)/cos^2 c",
       reduce_cc(sp.together(K2 - (1 + (n**2 - 1) / cc**2)).as_numer_denom()[0]) == 0)

# ----------------------------------------------------------------- G5
gpos = sp.symbols('g_pos', positive=True)
Wu = gpos * u / sp.sqrt(1 - u**2) + 3 * u / sp.sqrt(n1**2 - u**2)
W1 = sp.simplify(sp.diff(Wu, u))
W2 = sp.simplify(sp.diff(Wu, u, 2))
report("G5 W'(u) == g (1-u^2)^(-3/2) + 3 n_1^2 (n_1^2-u^2)^(-3/2)",
       sp.simplify(W1 - (gpos * (1 - u**2)**sp.Rational(-3, 2)
                         + 3 * n1**2 * (n1**2 - u**2)**sp.Rational(-3, 2))) == 0)
report("G5 W''(u) == 3 u [g (1-u^2)^(-5/2) + 3 n_1^2 (n_1^2-u^2)^(-5/2)]",
       sp.simplify(W2 - 3 * u * (gpos * (1 - u**2)**sp.Rational(-5, 2)
                                 + 3 * n1**2 * (n1**2 - u**2)**sp.Rational(-5, 2))) == 0)
report("G5 W odd", sp.simplify(Wu.subs(u, -u) + Wu) == 0)
report("G5 W'(0) == g + 3/n_1", sp.simplify(W1.subs(u, 0) - (gpos + 3 / n1)) == 0)

# ----------------------------------------------------------------- G6
x, y = sp.symbols('x y', real=True)
f = sp.sin(x) - sp.sin(y) - (x - y) * sp.cos(x)
report("G6 d/dx [sin x - sin y - (x-y) cos x] == (x - y) sin x  (>= 0 on 0<=y<=x<=pi/2)",
       sp.simplify(sp.diff(f, x) - (x - y) * sp.sin(x)) == 0 and f.subs(x, y) == 0)

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
