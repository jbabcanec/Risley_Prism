"""Audit of D_plate_state_reduction.md, sections 2 and 4 (optics).

Independent exact re-derivation, sympy only. Every square root that the
code of risley_lattice/fmodel.py::_trace_axis takes is replaced by an
explicit positive candidate whose square is checked to equal the radicand
modulo the defining relations below; identities are then checked as
polynomial identities modulo those relations (normal form with respect to
a lex Groebner basis whose leading terms are pairwise coprime squares, so
normal form zero is ideal membership). No floating point, no solver.

Variables (one axis):
  S   = sin(beta)             incoming air horizontal component, |S| < 1
  V0  = sqrt(1 - S^2) > 0     incoming air vertical component
  n_i = sqrt(B_i^2 + S^2)     glass index; B_i = sqrt(n_i^2 - S^2) > 0
  s_i, c_i = sqrt(1 - s_i^2)  exit-face tilt sine / cosine (Lemma 2.1)
  K_i = sqrt(1 - W_i^2) > 0   cos(c_out) at a tilted exit face (tir guard)

Run from the repo root:
    python experiments/p2_theory_2026_09_28/AUDIT_D_optics.py
"""
import sympy as sp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:72s} {'OK' if cond else 'FAIL'}")


# ------------------------------------------------------------ relations
S, V0 = sp.symbols('S V0', real=True)
B1, B2, B3 = sp.symbols('B1 B2 B3', positive=True)
n1, n2, n3 = sp.symbols('n1 n2 n3', positive=True)
s1, s2, s3 = sp.symbols('s1 s2 s3', real=True)
c1, c2, c3 = sp.symbols('c1 c2 c3', positive=True)
K1, K2, K3 = sp.symbols('K1 K2 K3', positive=True)
p, g, dW, w1, w2 = sp.symbols('p g dW w1 w2', real=True)


def normal_form(expr, rels, gens):
    """Numerator of expr reduced modulo rels (lex, gens order)."""
    num = sp.numer(sp.together(sp.expand(expr)))
    num = sp.expand(num)
    if num == 0:
        return 0
    # rels have pairwise coprime leading monomials (distinct squares) in
    # lex order, so they already form a Groebner basis (Buchberger's first
    # criterion) and the remainder is the canonical normal form.
    _, r = sp.reduced(num, rels, *gens, order='lex')
    return sp.expand(r)


def is_zero(expr, rels, gens):
    return normal_form(expr, rels, gens) == 0


# ------------------------------------------------------------ code transcription
def snell_code(tcur, nrs, sphi, cphi, root_Sn, root_tir, rels, gens):
    """One interface of _trace_axis, lines 98-106, with explicit roots.
    root_Sn must be a positive expression with root_Sn^2 = tcur^2 + 1;
    root_tir a positive expression with root_tir^2 = 1 - (nrs cy)^2.
    Both are checked modulo the relations."""
    assert is_zero(root_Sn**2 - (tcur**2 + 1), rels, gens), 'Sn root'
    sn = root_Sn
    si0, si2 = tcur / sn, 1 / sn
    cy = (-cphi) * si0 - sphi * si2
    sq_ = 1 - (nrs * cy)**2
    assert is_zero(root_tir**2 - sq_, rels, gens), 'tir root'
    sqv = root_tir
    sf0 = nrs * (-cphi) * cy - sphi * sqv
    sf2 = -(nrs * sphi * cy) + cphi * sqv
    return sf0, sf2, sq_


def propagate_code(p_, z_, tcur, z_next, slope):
    """_trace_axis lines 108-112."""
    den = 1 - slope * tcur
    step = (z_next + slope * p_ - z_) / den
    return p_ + step * tcur, z_ + step, den


# ------------------------------------------------------------ Lemma 2.1
print("Lemma 2.1 (face data from _trace_axis lines 81-84)")
u, w = sp.symbols('u w', real=True)
q = sp.sqrt(w**2 + 1)
nrm = sp.sqrt(u**2 + w**2 + 1)
sphi_c, cphi_c, m_c = u / nrm, q / nrm, u / q
report("  (q/nrm)^2 == 1 - (u/nrm)^2", sp.simplify((q / nrm)**2 - (1 - (u / nrm)**2)) == 0)
report("  u/q == (u/nrm)/(q/nrm) (slope = s/sqrt(1-s^2), q/nrm > 0)",
       sp.simplify(m_c - sphi_c / cphi_c) == 0)
report("  u = 0: (sin phi, cos phi, m) == (0, 1, 0) for all w",
       (sphi_c.subs(u, 0), sp.simplify(cphi_c.subs(u, 0)), m_c.subs(u, 0)) == (0, 1, 0))
gam, T = sp.symbols('gamma T', real=True)          # T = tan(ax), |ax| < pi/2
ux, wx = sp.cos(gam) * T, sp.sin(gam) * T           # x axis: (cs, sn)
sx = ux / sp.sqrt(ux**2 + wx**2 + 1)
sinax = T / sp.sqrt(1 + T**2)                        # sin(ax) when cos(ax) > 0
report("  x axis: s = sin(ax) cos(gamma)", sp.simplify(sx - sinax * sp.cos(gam)) == 0)
uy, wy = sp.sin(gam) * T, sp.cos(gam) * T           # y axis: (sn, cs)
sy = uy / sp.sqrt(uy**2 + wy**2 + 1)
report("  y axis: s = sin(ax) sin(gamma)", sp.simplify(sy - sinax * sp.sin(gam)) == 0)

# ------------------------------------------------------------ Lemma 2.2 / 2.3, face law
print("\nLemma 2.2 (d) and the face-from-two-rays relation")
W2 = S * c2 + B2 * s2                     # n2 sin(a2 + phi2) = sin(c_out)
rels_1p = [K2**2 - (1 - W2**2), c2**2 - (1 - s2**2), n2**2 - B2**2 - S**2,
           V0**2 - (1 - S**2)]
gens_1p = [K2, c2, n2, V0, B2, S, s2]
tau2 = S / B2                              # glass tangent after the flat face
# exit face of prism 2 from inside glass (nrs = n2); Sn root: n2/B2
sf0, sf2, tir2 = snell_code(tau2, n2, s2, c2, n2 / B2, K2, rels_1p, gens_1p)
report("  sf0 == sin(c_out - phi) = W c - K s", is_zero(sf0 - (W2 * c2 - K2 * s2), rels_1p, gens_1p))
report("  sf2 == cos(c_out - phi) = K c + W s", is_zero(sf2 - (K2 * c2 + W2 * s2), rels_1p, gens_1p))
report("  exit tir guard == 1 - W^2 = 1 - n^2 sin^2(a + phi)", is_zero(tir2 - (1 - W2**2), rels_1p, gens_1p))
report("  sf0^2 + sf2^2 == 1 (outgoing unit air vector: b = sf0, v = sf2)",
       is_zero(sf0**2 + sf2**2 - 1, rels_1p, gens_1p))
report("  face relation (b - a) c == (B - v) s  [tan phi = Delta/C]",
       is_zero((sf0 - S) * c2 - (B2 - sf2) * s2, rels_1p, gens_1p))

# RAY_STATE_INVERSE section 1 transfer versus the direct propagation
print("\nLemma 2.3 and RAY_STATE_INVERSE section 1 transfer")
y, d, m, tau, t = sp.symbols('y d m tau t', real=True)
pe, ze, den_g = propagate_code(y, 0, tau, 3, m)          # glass to exit face
pW, zW, den_a = propagate_code(pe, ze, t, 3 + d, 0)      # air to workpiece
report("  X == d t + (y + 3 tau)(1 - m t)/(1 - m tau)",
       sp.simplify(pW - (d * t + (y + 3 * tau) * (1 - m * t) / (1 - m * tau))) == 0)
report("  exit-face hit point x_e == (y + 3 tau)/(1 - m tau), height 3 + m x_e",
       sp.simplify(pe - (y + 3 * tau) / (1 - m * tau)) == 0
       and sp.simplify(ze - (3 + m * pe)) == 0)
report("  base-plane coordinate x_e - t (z_e - 3) == x_e (1 - m t) == M (y + 3 tau)",
       sp.simplify(pe - t * (ze - 3) - pe * (1 - m * t)) == 0
       and sp.simplify(pe * (1 - m * t) - (y + 3 * tau) * (1 - m * t) / (1 - m * tau)) == 0)
# M, H with a = S, B = B2, b = sf0, v = sf2
b_, v_ = W2 * c2 - K2 * s2, K2 * c2 + W2 * s2
Z_ = S * b_ + B2 * v_
M_ = B2 * (Z_ - 1) / (v_ * (n2**2 - Z_))
H_ = S * (Z_ - 1) / (v_ * (n2**2 - Z_))
m2 = s2 / c2
report("  M == (1 - m t)/(1 - m tau) with m = s/c, t = b/v, tau = a/B",
       is_zero(M_ - (1 - m2 * b_ / v_) / (1 - m2 * tau2), rels_1p, gens_1p))
report("  H == tau M", is_zero(H_ - tau2 * M_, rels_1p, gens_1p))
# plate: b = a
Zp = S * S + B2 * V0
Mp = B2 * (Zp - 1) / (V0 * (n2**2 - Zp))
Hp = S * (Zp - 1) / (V0 * (n2**2 - Zp))
report("  plate b = a: M == 1, H == a/B = tan(arcsin(S/n))",
       is_zero(Mp - 1, rels_1p, gens_1p) and is_zero(Hp - S / B2, rels_1p, gens_1p))

# ------------------------------------------------------------ Theorem 2, P = 2
print("\nTheorem 2: full P = 2 trace at the x plate state of prism 1")
rels2 = [K2**2 - (1 - W2**2), c2**2 - (1 - s2**2), n1**2 - B1**2 - S**2,
         n2**2 - B2**2 - S**2, V0**2 - (1 - S**2)]
gens2 = [K2, c2, n1, n2, V0, B1, B2, S, s2]


def face_of(uu, ww):
    qq = sp.sqrt(ww**2 + 1)
    nn = sp.sqrt(uu**2 + ww**2 + 1)
    return sp.simplify(uu / nn), sp.simplify(qq / nn), sp.simplify(uu / qq)


sph1, cph1, sl1 = face_of(sp.Integer(0), w1)      # u_1 = 0, secondary w_1 free
report("  prism 1 face at u_1 = 0 is (0, 1, 0) for free w_1", (sph1, cph1, sl1) == (0, 1, 0))
zs = [6, 9, 9 + g, 12 + g, 12 + g + dW]
t0 = S / V0
pp, zz, tc = p + 6 * t0, sp.Integer(6), t0                # _trace_axis line 92-94
# j = 0: entry face 1 (flat, nrs = 1/n1)
f0, f2, _ = snell_code(tc, 1 / n1, 0, 1, 1 / V0, B1 / n1, rels2, gens2)
tc = f0 / f2
report("  inside prism 1: tangent == S/B1 = tan a_1", is_zero(tc - S / B1, rels2, gens2))
pp, zz, den = propagate_code(pp, zz, tc, zs[1], sl1)
# j = 1: exit face 1 at its plate state (sin phi = 0, cos phi = 1, nrs = n1)
f0, f2, _ = snell_code(tc, n1, sph1, cph1, n1 / B1, V0, rels2, gens2)
tc = f0 / f2
report("  after prism 1: tangent == S/V0 = tan beta", is_zero(tc - t0, rels2, gens2))
pp, zz, den = propagate_code(pp, zz, tc, zs[2], 0)
y_claim = p + 6 * t0 + 3 * S / B1 + g * t0
report("  entry face 2 reached at z == 9 + g", sp.simplify(zz - (9 + g)) == 0)
report("  entry position == p + 6 tan b + 3 tan(arcsin(sin b/n1)) + g tan b",
       is_zero(pp - y_claim, rels2, gens2))
# j = 2: entry face 2 (flat, nrs = 1/n2)
f0, f2, _ = snell_code(tc, 1 / n2, 0, 1, 1 / V0, B2 / n2, rels2, gens2)
tc = f0 / f2
pp, zz, den = propagate_code(pp, zz, tc, zs[3], s2 / c2)
# j = 3: exit face 2 (s2, c2, nrs = n2)
f0, f2, _ = snell_code(tc, n2, s2, c2, n2 / B2, K2, rels2, gens2)
tc = f0 / f2
pp, zz, den = propagate_code(pp, zz, tc, zs[4], 0)
t2 = (W2 * c2 - K2 * s2) / (K2 * c2 + W2 * s2)            # tan(c_out - phi)
Qx = p + (6 + g) * t0 + 3 * S / B1 + 3 * S / B2
X_closed = dW * t2 + Qx * (1 - m2 * t2) / (1 - m2 * tau2)
report("  G_x(plate) == X_{n2, dW, beta, Q}(s2), Q = y + 3 tan a_2", is_zero(pp - X_closed, rels2, gens2))
# the same through the RAY_STATE transfer: P2 = M1 P1 + 3 H1 + g tau, P_W = M2 P2 + 3 H2 + dW b/v
P1 = p + 6 * t0
P2 = 1 * P1 + 3 * (S / B1) + g * (S / V0)
PW = M_ * P2 + 3 * H_ + dW * b_ / v_
report("  RAY_STATE composition (M1 = 1, H1 = S/B1 at the plate) gives the same",
       is_zero(PW - pp, rels2, gens2))

# ------------------------------------------------------------ Theorem 3, P = 3
print("\nTheorem 3 (a): P = 3, prisms 1 and 2 at plate states")
W3 = S * c3 + B3 * s3
rels3 = [K3**2 - (1 - W3**2), c3**2 - (1 - s3**2), n1**2 - B1**2 - S**2,
         n2**2 - B2**2 - S**2, n3**2 - B3**2 - S**2, V0**2 - (1 - S**2)]
gens3 = [K3, c3, n1, n2, n3, V0, B1, B2, B3, S, s3]
zs3 = [6, 9, 9 + g, 12 + g, 12 + 2 * g, 15 + 2 * g, 15 + 2 * g + dW]
pp, zz, tc = p + 6 * t0, sp.Integer(6), t0
for (nn, BB), (zin, zout) in zip([(n1, B1), (n2, B2)], [(1, 2), (3, 4)]):
    f0, f2, _ = snell_code(tc, 1 / nn, 0, 1, 1 / V0, BB / nn, rels3, gens3)
    tc = f0 / f2
    pp, zz, _ = propagate_code(pp, zz, tc, zs3[zin], 0)
    f0, f2, _ = snell_code(tc, nn, 0, 1, nn / BB, V0, rels3, gens3)
    tc = f0 / f2
    pp, zz, _ = propagate_code(pp, zz, tc, zs3[zout], 0)
report("  entry face 3 at z == 12 + 2g", sp.simplify(zz - (12 + 2 * g)) == 0)
f0, f2, _ = snell_code(tc, 1 / n3, 0, 1, 1 / V0, B3 / n3, rels3, gens3)
tc = f0 / f2
pp, zz, _ = propagate_code(pp, zz, tc, zs3[5], s3 / c3)
f0, f2, _ = snell_code(tc, n3, s3, c3, n3 / B3, K3, rels3, gens3)
tc = f0 / f2
pp, zz, _ = propagate_code(pp, zz, tc, zs3[6], 0)
t3 = (W3 * c3 - K3 * s3) / (K3 * c3 + W3 * s3)
Q3 = p + (6 + 2 * g) * t0 + 3 * (S / B1 + S / B2 + S / B3)
X3 = dW * t3 + Q3 * (1 - (s3 / c3) * t3) / (1 - (s3 / c3) * (S / B3))
report("  G_x == X_{n3, dW, beta, Q3}(s3), Q3 = p + (6+2g) tan b + 3 sum tan a_i",
       is_zero(pp - X3, rels3, gens3))

print("\nTheorem 3 (b): translation invariance in z of the propagation step")
pz, zz0, tt, zn, sl, cst = sp.symbols('pz zz0 tt zn sl cst', real=True)
pa, za, _ = propagate_code(pz, zz0, tt, zn, sl)
pb, zb, _ = propagate_code(pz, zz0 + cst, tt, zn + cst, sl)
report("  propagate(p, z + c, t, z' + c, m) == (p', z'' + c)",
       sp.simplify(pa - pb) == 0 and sp.simplify(zb - za - cst) == 0)
report("  P = 3 surfaces after entry face 2, shifted by 3 + g, are the P = 2 surfaces",
       [sp.simplify(zz_ - (3 + g)) for zz_ in zs3[2:]] == [6, 9, 9 + g, 12 + g, 12 + g + dW])
pprime = p + g * t0 + 3 * S / B1
report("  p' + 6 tan b == state after plate 1 (p + 6 tan b + 3 tan a1 + g tan b)",
       is_zero((pprime + 6 * t0) - (p + 6 * t0 + 3 * S / B1 + g * t0), rels3, gens3))

print("\nTheorem 3 (c): tilted prism 1, plate prism 2")
xe, zb1, t1, m1, tau2p = sp.symbols('x_e z_b t1 m1 tau2p', real=True)
# ray leaves exit face 1 at lateral x_e, height 9 + m1 x_e, tangent t1
pA, zA, _ = propagate_code(xe, 9 + m1 * xe, t1, 9 + g, 0)         # to entry face 2
pB, zB, _ = propagate_code(pA, zA, tau2p, 12 + g, 0)              # through plate 2
pC, zC, _ = propagate_code(pB, zB, t1, 12 + 2 * g, 0)             # gap to entry face 3
note_claim = xe + g * t1 + 3 * tau2p + g * t1                     # note, with P_1 = x_e
report("  entry face 3 position == x_e (1 - m1 t1) + 3 tau_2(t1) + 2 g t1",
       sp.simplify(pC - (xe * (1 - m1 * t1) + 3 * tau2p + 2 * g * t1)) == 0)
diff = sp.simplify(pC - note_claim)
print("    note's formula with P_1 = hit point on exit face 1: error =", diff)
report("  note's formula holds only if P_1 := base-plane coordinate x_e (1 - m1 t1)",
       sp.simplify(pC - ((xe * (1 - m1 * t1)) + g * t1 + 3 * tau2p + g * t1)) == 0
       and diff != 0)

# ------------------------------------------------------------ symmetry used in the guard audit
print("\nOdd symmetry (beta, phi) -> (-beta, -phi) of the one-prism guards")
Sg, sg, ng = sp.symbols('S_g s_g n_g', real=True)
Bg = sp.sqrt(ng**2 - Sg**2)
cg = sp.sqrt(1 - sg**2)
Wg = Sg * cg + Bg * sg
Kg = sp.sqrt(1 - Wg**2)
tir_g = 1 - Wg**2
fwd_g = Kg * cg + Wg * sg
graze_g = 1 - (sg / cg) * (Sg / Bg)
flip = {Sg: -Sg, sg: -sg}
report("  tir, fwd, graze invariant under (S, s) -> (-S, -s)",
       sp.simplify(tir_g.subs(flip, simultaneous=True) - tir_g) == 0
       and sp.simplify(fwd_g.subs(flip, simultaneous=True) - fwd_g) == 0
       and sp.simplify(graze_g.subs(flip, simultaneous=True) - graze_g) == 0)

# ------------------------------------------------------------ negative controls
print("\nNegative controls (each wrong claim must NOT reduce to zero)")
wrongQ = dW * t2 + (Qx - 3 * S / B2) * (1 - m2 * t2) / (1 - m2 * tau2)
report("  Q without 3 tan a_2 is rejected", not is_zero(wrongQ - X_closed, rels2, gens2))
report("  sign-flipped cos(c_out) in sf0 is rejected",
       not is_zero(sf0 - (W2 * c2 + K2 * s2), rels_1p, gens_1p))
report("  plate M == 2 is rejected", not is_zero(Mp - 2, rels_1p, gens_1p))
wrongQ3 = dW * t3 + (Q3 - g * t0) * (1 - (s3 / c3) * t3) / (1 - (s3 / c3) * (S / B3))
report("  P = 3 with (6 + g) in place of (6 + 2g) is rejected",
       not is_zero(X3 - wrongQ3, rels3, gens3))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
