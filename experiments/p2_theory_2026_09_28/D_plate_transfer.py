"""Exact symbolic checks for D_plate_state_reduction.md (target D).

Every check is an identity verified by sympy on symbols; no floating point,
no optical evaluation, no solver. Run from the repo root:

    python experiments/p2_theory_2026_09_28/D_plate_transfer.py

Checks (numbers refer to the lemmas of the note):
  D0  per-axis face data depend on the primary/secondary normal components
      (u, w) only through s = u / sqrt(u^2 + w^2 + 1);
  D1a flat entry face: tan(a) = t / sqrt(n^2 + (n^2 - 1) t^2);
  D1b flat exit face restores tan(theta) = t, and the fwd guard is 1/(1+t^2);
  D1c the plate displaces the ray by 3 tan(a) + G t (den = 1 in the trace);
  D1d tilted face: sf0 = sin(c - phi), sf2 = cos(c - phi), sin c = n sin(a + phi);
  D2  one-prism response: X = d t + Q (1 - m t)/(1 - m tau), Q = y + 3 tau,
      derived from the two propagation steps of _trace_axis;
  D2' RAY_STATE_INVERSE transfer: M = (1 - m t)/(1 - m tau), H = tau M, and
      at b = a (plate) M = 1, H = a/B;
  D3  full two-prism trace of _trace_axis at u_1 = 0, generic w_1: the state
      at the entry face of prism 2 is (tan beta, plate-shifted position,
      9 + g); the prism-2 map equals the closed form; plus an exact
      end-to-end control at one rational point with negative controls.

Revised 2026-09-29 after AUDIT_D.md: the tautological composition check is
replaced by the exact end-to-end control, and check D2 now tests the glass
step itself, not only its denominator.
"""
import sympy as sp

ok_all = True


def report(name, cond):
    global ok_all
    ok_all = ok_all and bool(cond)
    print(f"{name:55s} {'OK' if cond else 'FAIL'}")


# ----------------------------------------------------------------- D0
u, w = sp.symbols('u w', real=True)
q = sp.sqrt(w**2 + 1)
nrm = sp.sqrt(u**2 + w**2 + 1)
s = u / nrm                       # sin phi as _trace_axis computes it
cphi = q / nrm                    # cos phi
m = u / q                         # slope
report("D0 cos phi^2 == 1 - s^2", sp.simplify(cphi**2 - (1 - s**2)) == 0)
report("D0 slope == s / sqrt(1 - s^2)  (squared and sign)",
       sp.simplify(m**2 - s**2 / (1 - s**2)) == 0
       and sp.simplify(m / s - nrm / q) == 0)          # m/s = nrm/q > 0
report("D0 at u = 0: (s, cos phi, m) == (0, 1, 0) for every w",
       (s.subs(u, 0), sp.simplify(cphi.subs(u, 0)), m.subs(u, 0)) == (0, 1, 0))

# ----------------------------------------------------------------- D1
# The index is written n = sqrt(1 + k) with k > 0, so that n > 1 is part of
# the symbol assumptions (sympy needs n^2 + (n^2 - 1) t^2 > 0 to cancel
# sqrt(X) sqrt(1/X)); this loses no generality.
t = sp.symbols('t', real=True)
k = sp.symbols('k', positive=True)
n = sp.sqrt(1 + k)


def snell_flat(tcur, nrs):
    """One flat interface (sphi = 0, cphi = 1) exactly as in _trace_axis."""
    sn = sp.sqrt(tcur**2 + 1)
    si0 = tcur / sn
    cy = -si0
    sq_ = 1 - (nrs * cy)**2           # tir guard
    sqv = sp.sqrt(sq_)
    sf0 = nrs * (-1) * cy
    sf2 = sqv                         # fwd guard
    return sf0 / sf2, sq_, sf2


tau_claim = t / sp.sqrt(n**2 + (n**2 - 1) * t**2)
tau_out, tir_in, fwd_in = snell_flat(t, 1 / n)
report("D1a entry: tan(a)^2 == t^2/(n^2 + (n^2-1) t^2)",
       sp.simplify(tau_out**2 - tau_claim**2) == 0)
report("D1a entry: tan(a)/t > 0 (same sign as t)",
       sp.simplify(tau_out / t - 1 / sp.sqrt(n**2 + (n**2 - 1) * t**2)) == 0)
report("D1a entry tir guard == 1 - t^2/(n^2 (1+t^2)) > 0",
       sp.simplify(tir_in - (1 - t**2 / (n**2 * (t**2 + 1)))) == 0)

t_back, tir_out, fwd_out = snell_flat(tau_claim, n)
report("D1b exit: tan(theta_out)^2 == t^2",
       sp.simplify(t_back**2 - t**2) == 0)
report("D1b exit: tan(theta_out)/t == 1",
       sp.simplify(t_back / t) == 1)
report("D1b exit tir guard == 1/(1+t^2)",
       sp.simplify(tir_out - 1 / (1 + t**2)) == 0)
report("D1b exit fwd guard == 1/sqrt(1+t^2)",
       sp.simplify(fwd_out - 1 / sp.sqrt(1 + t**2)) == 0)

# D1d tilted face: _trace_axis computes tan(c - phi) with sin c = n sin(a + phi).
# Symbols: incoming unit direction (sa, ca) = (sin a, cos a), face (sp_, cp_) =
# (sin phi, cos phi), and cc = cos c = sqrt(1 - n^2 sin^2(a + phi)) kept as a
# symbol; the identity is then polynomial.
sa, ca, sp_, cp_, cc, nn_ = sp.symbols('sa ca sp_ cp_ cc nn_', real=True)
cy_t = (-cp_) * sa - sp_ * ca                 # = -sin(a + phi)
sc = nn_ * (-cy_t)                            # sin c = n sin(a + phi)
sf0_t = nn_ * (-cp_) * cy_t - sp_ * cc        # as in _trace_axis with sqv = cc
sf2_t = -(nn_ * sp_ * cy_t) + cp_ * cc
report("D1d tilted face: sf0 == sin(c - phi) = sin c cos phi - cos c sin phi",
       sp.expand(sf0_t - (sc * cp_ - cc * sp_)) == 0)
report("D1d tilted face: sf2 == cos(c - phi) = cos c cos phi + sin c sin phi",
       sp.expand(sf2_t - (cc * cp_ + sc * sp_)) == 0)

# D1c propagation across a plate: two flat propagations of _trace_axis
p0, z0, G = sp.symbols('p0 z0 G', real=True)
THK = sp.Integer(3)


def propagate(p, z, tcur, z_next, slope):
    den = 1 - slope * tcur
    step = (z_next + slope * p - z) / den
    return p + step * tcur, z + step, den


p1, z1, den1 = propagate(p0, z0, tau_claim, z0 + THK, 0)     # inside glass
p2, z2, den2 = propagate(p1, z1, t, z1 + G, 0)               # air gap
report("D1c plate: den == 1 on both steps", (den1, den2) == (1, 1))
report("D1c plate: exit position == p0 + 3 tan(a) + G t",
       sp.simplify(p2 - (p0 + 3 * tau_claim + G * t)) == 0
       and sp.simplify(z2 - (z0 + THK + G)) == 0)

# ----------------------------------------------------------------- D2
y, d, mm, tau_s, t_s = sp.symbols('y d m tau t_s', real=True)
# entry face at z = 0, exit face z = 3 + m x, workpiece z = 3 + d
px, pz, den_a = propagate(y, 0, tau_s, THK, mm)      # glass path to exit face
xW, zW, den_b = propagate(px, pz, t_s, THK + d, 0)   # air path to workpiece
Q = y + 3 * tau_s
report("D2 one-prism: X == d t + Q (1 - m t)/(1 - m tau)",
       sp.simplify(xW - (d * t_s + Q * (1 - mm * t_s) / (1 - mm * tau_s))) == 0)
report("D2 one-prism: glass step == (3 + m y)/(1 - m tau), den == 1 - m tau",
       sp.simplify(pz - (3 + mm * y) / (1 - mm * tau_s)) == 0      # pz = 0 + step
       and sp.simplify(den_a - (1 - mm * tau_s)) == 0 and den_b == 1)

# ----------------------------------------------------------------- D2'
a, b = sp.symbols('a b', real=True)
n_g = sp.symbols('n_g', positive=True)      # generic n > 0 suffices here
B = sp.sqrt(n_g**2 - a**2)
v = sp.sqrt(1 - b**2)
Z = a * b + B * v
M_rs = B * (Z - 1) / (v * (n_g**2 - Z))
H_rs = a * (Z - 1) / (v * (n_g**2 - Z))
m_face = (b - a) / (B - v)          # slope s/c from the face-from-two-rays formulas
t_out = b / v
tau_in = a / B
report("D2' M == (1 - m t)/(1 - m tau) with m = (b-a)/(B-v)",
       sp.simplify(M_rs - (1 - m_face * t_out) / (1 - m_face * tau_in)) == 0)
report("D2' H == tau M", sp.simplify(H_rs - tau_in * M_rs) == 0)
report("D2' plate b = a: M == 1, H == a/B",
       sp.simplify(M_rs.subs(b, a) - 1) == 0
       and sp.simplify(H_rs.subs(b, a) - a / B) == 0)

# ----------------------------------------------------------------- D3
# Full x-axis trace of _trace_axis for P = 2 (interfaces: entry1, exit1,
# entry2, exit2; then the workpiece), with prism 1 at u_1 = 0 and generic
# secondary component w_1, compared with the one-prism trace of prism 2
# started from the plate-shifted state (direction t, position
# p + 6 t + 3 tan(a_1) + g t, z = 9 + g).
k1, k2 = sp.symbols('k1 k2', positive=True)
n1, n2 = sp.sqrt(1 + k1), sp.sqrt(1 + k2)     # n_i > 1 by assumption
u2, w1, w2, g, dW, p_src = sp.symbols('u2 w1 w2 g dW p_src', real=True)
SRC = sp.Integer(6)


def face(uu, ww):
    qq = sp.sqrt(ww**2 + 1)
    nn = sp.sqrt(uu**2 + ww**2 + 1)
    return uu / nn, qq / nn, uu / qq


def snell(tcur, nrs, sphi, cphi):
    sn = sp.sqrt(tcur**2 + 1)
    si0, si2 = tcur / sn, 1 / sn
    cy = (-cphi) * si0 - sphi * si2
    sqv = sp.sqrt(1 - (nrs * cy)**2)
    sf0 = nrs * (-cphi) * cy - sphi * sqv
    sf2 = -(nrs * sphi * cy) + cphi * sqv
    return sf0 / sf2


def trace(interfaces, tcur, p, z, z_next_list):
    """interfaces: list of (nrs, sphi, cphi); z_next_list: next surface base
    heights with their slopes, one per interface (the last one is the
    workpiece plane, slope 0)."""
    for (nrs, sphi, cphi), (zn, slope) in zip(interfaces, z_next_list):
        tcur = snell(tcur, nrs, sphi, cphi)
        p, z, _ = propagate(p, z, tcur, zn, slope)
    return tcur, p, z


s1, c1, m1 = face(sp.Integer(0), w1)         # prism 1 at its x plate state
s2, c2, m2 = face(u2, w2)
zs = [SRC, SRC + 3, SRC + 3 + g, SRC + 6 + g, SRC + 6 + g + dW]

# state at the source plane -> entry face 1
t0 = t
pA = p_src + SRC * t0
# prism 1 (plate): entry then exit, propagate to entry face 2
# Entry faces are flat in _trace_axis (sphi = 0, cphi = 1 at j = 0, 2); the
# first version passed the exit-face orientation to the entry faces as well,
# which is harmless for prism 1 at its plate state but wrong for prism 2;
# the exact end-to-end control below detected it.
ZERO, ONE = sp.Integer(0), sp.Integer(1)
tB, pB, zB = trace([(1 / n1, ZERO, ONE), (n1, s1, c1)], t0, pA, zs[0],
                   [(zs[1], m1), (zs[2], 0)])
tB_s, pB_s, zB_s = sp.simplify(tB), sp.simplify(pB), sp.simplify(zB)
tau1 = t / sp.sqrt(n1**2 + (n1**2 - 1) * t**2)
report("D3 state after plate: direction == t",
       sp.simplify(tB_s**2 - t**2) == 0 and sp.simplify(tB_s / t) == 1)
report("D3 state after plate: position == p + 6 t + 3 tan(a_1) + g t",
       sp.simplify(pB_s - (p_src + 6 * t + 3 * tau1 + g * t)) == 0)
report("D3 state after plate: z == 9 + g", sp.simplify(zB_s - (9 + g)) == 0)

# Composition. The prism-2 part of trace() reads only the state (tcur, p, z)
# at the entry face of prism 2; the three state checks above prove that this
# state is (t, y_entry, 9 + g), and the prism-2 map is checked in closed form
# below. The first version also "checked" pC.subs(state) == pD, which
# substitutes the claimed state into the expression and so has no content of
# its own (AUDIT_D.md); it is replaced by the exact end-to-end control below.
tC, pC, zC = trace([(1 / n2, ZERO, ONE), (n2, s2, c2)], tB, pB, zB,
                   [(zs[3], m2), (zs[4], 0)])
y_entry = p_src + 6 * t + 3 * tau1 + g * t

# One-prism trace of prism 2 equals the closed form of D2 with
# tau_2 = tan(a_2), t_2 = tan(theta_out), Q_2 = y_entry + 3 tau_2. The two
# Snell steps of prism 2 in trace() are snell(t, 1/n2, 0, 1) (flat entry
# face, giving tau_2) and snell(tau_2, n2, s2, c2) (giving t_2); the two
# propagation steps are then rational in (tau_2, t_2, m_2, y_entry, dW):
# the surface offsets are zs[3] - (9 + g) = 3 and zs[4] - zs[3] = dW.
T2, TAU2, Y, MS = sp.symbols('T2 TAU2 Y MS', real=True)
pE, zE, _ = propagate(Y, 9 + g, TAU2, zs[3], MS)
pF, zF, _ = propagate(pE, zE, T2, zs[4], 0)
closed_abs = dW * T2 + (Y + 3 * TAU2) * (1 - MS * T2) / (1 - MS * TAU2)
report("D3 prism-2 trace == closed form d t + Q (1 - m t)/(1 - m tau)",
       sp.simplify(pF - closed_abs) == 0
       and sp.simplify(zs[3] - (9 + g) - 3) == 0
       and sp.simplify(zs[4] - zs[3] - dW) == 0)

# End-to-end exact control at one rational point (a control, not a proof;
# the proof is the composition above). The FULL traced expression pC, built
# from the untouched traced plate state, is evaluated exactly and compared
# with the closed form of Theorem 2 computed independently from sines and
# cosines. The point: tan beta = 3/4 (sin 3/5, cos 4/5), n_1 = 601/400
# (sqrt(n_1^2 - 9/25) = 551/400), n_2 = 377/225 (sqrt(n_2^2 - 9/25) =
# 352/225), prism 1 at u_1 = 0 with w_1 = 7/5, prism 2 with (u_2, w_2) =
# (9/32, 3/4), so s_2 = 9/41, cos phi_2 = 40/41. Every radical is rational
# except the last Snell root sqrt(1 - (8568/9225)^2), so both sides lie in
# Q(sqrt(11690001)) and equality is decided exactly. Negative controls (a
# wrong Q) must be rejected.
R_ = sp.Rational
pt = {t: R_(3, 4), k1: R_(601, 400)**2 - 1, k2: R_(377, 225)**2 - 1,
      u2: R_(9, 32), w2: R_(3, 4), w1: R_(7, 5), g: 7, dW: 120, p_src: 2}


def closed_form_x(tt, n1v, n2v, sv, gv, dWv, pv, gap_count=1, drop_plate=False,
                  tau2_index=None):
    S = tt / sp.sqrt(1 + tt**2)
    tau1_ = S / sp.sqrt(n1v**2 - S**2)                 # tan a_1
    n_for_tau2 = n2v if tau2_index is None else tau2_index
    tau2_ = S / sp.sqrt(n_for_tau2**2 - S**2)          # tan a_2
    sa2, ca2 = S / n2v, sp.sqrt(n2v**2 - S**2) / n2v
    cph = sp.sqrt(1 - sv**2)
    mv = sv / cph
    W = n2v * (sa2 * cph + ca2 * sv)                   # sin c = n sin(a_2 + phi)
    cc = sp.sqrt(1 - W**2)
    t2_ = (W * cph - cc * sv) / (cc * cph + W * sv)    # tan(c - phi)
    y_ = pv + 6 * tt + (0 if drop_plate else 3 * tau1_) + gap_count * gv * tt
    Q_ = y_ + 3 * tau2_
    return dWv * t2_ + Q_ * (1 - mv * t2_) / (1 - mv * tau2_)


def exact_zero(expr):
    """Exact decision for an algebraic number given by radicals: the
    minimal polynomial of a number is X exactly when the number is 0."""
    e = sp.simplify(sp.radsimp(expr))
    if e == 0:
        return True
    X_ = sp.symbols('X_')
    return sp.minimal_polynomial(e, X_) == X_


full_val = pC.subs(pt)
args = (R_(3, 4), R_(601, 400), R_(377, 225), R_(9, 41), 7, 120, 2)
report("D3 exact control: full P = 2 trace == closed form of Theorem 2",
       exact_zero(full_val - closed_form_x(*args)))
report("D3 negative control: Q without the plate term 3 tan a_1 is rejected",
       not exact_zero(full_val - closed_form_x(*args, drop_plate=True)))
report("D3 negative control: Q with 2 g tan beta is rejected",
       not exact_zero(full_val - closed_form_x(*args, gap_count=2)))
report("D3 negative control: tan a_2 with n_1 in place of n_2 is rejected",
       not exact_zero(full_val - closed_form_x(*args, tau2_index=R_(601, 400))))

print("\nALL CHECKS PASSED" if ok_all else "\nSOME CHECK FAILED")
