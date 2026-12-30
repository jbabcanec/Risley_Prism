> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/AUDIT_D.md)

# Audit of D_plate_state_reduction.md

2026-09-28. Adversarial audit of target D against BRIEF.md,
`risley_lattice/fmodel.py` (`_trace_axis`), `reverse_problem_v2/core.py`
and `RAY_STATE_INVERSE.md` section 1. The note itself was not edited.

## Method

Every statement was re-derived by hand and then checked by one of three new
scripts (sympy identities, exact rationals, validated intervals; no solver,
no optical battery, no statistics):

- `experiments/p2_theory_2026_09_28/AUDIT_D_reconstruction.py`: lattice
  counts by enumeration and by symbolic summation; the series of Lemma
  1.1(b) proved by telescoping (F(R) - F(R+1) = R^j x^R and F(R) -> 0),
  not by `sympy.summation`; the tail and S_1 closed forms; rigorous
  interval enclosures of every quoted number; an exact counterexample to
  Theorem 1 as written; the pigeonhole bound on delta.
- `experiments/p2_theory_2026_09_28/AUDIT_D_optics.py`: a transcription
  of the `_trace_axis` loop in which every square root the code takes is
  replaced by an explicit positive candidate whose square is checked
  against the radicand. Identities are then proved as polynomial
  identities modulo the defining relations (V0^2 = 1 - S^2, n_i^2 = B_i^2
  + S^2, c^2 = 1 - s^2, K^2 = 1 - W^2); the relations have pairwise coprime
  leading monomials in lex order, so they are a Groebner basis and normal
  form zero is ideal membership. Four negative controls (wrong Q, wrong
  sign, wrong M, wrong gap count) are rejected.
- `experiments/p2_theory_2026_09_28/AUDIT_D_guards.py`: validated interval
  arithmetic (mpmath.iv, 80 bits, outward rounding). Computer-assisted
  proof: adaptive bisection over the whole one-prism box (S in [0, sin 25
  deg], s in [-sin 18 deg, sin 18 deg], n in [1.3, 1.8]; beta < 0 by the
  exact odd symmetry checked in the optics script) of each guard lower
  bound of Proposition 2.4, without the note's monotonicity arguments.

The note's own scripts `D_constants.py` and `D_plate_transfer.py` were also
re-run (both print ALL CHECKS PASSED) and read line by line.

## Verdicts

| Statement | Verdict |
|---|---|
| Section 0 (geometry, noise model, black boxes) | VERIFIED, with one remark |
| Lemma 1.1 (counts L_2, L_3, shells; series) | VERIFIED |
| Proposition 1.2 (tail tau, S_1, table) | VERIFIED |
| Theorem 1 (pointwise reconstruction) | VERIFIED WITH CORRECTION (missing phase factor) |
| Theorem 1, Remark (iii) (20.1 eta + 15.2 tau(9)) | NOT VERIFIED (premise infeasible) |
| Proposition 1.4 (rotor error) | VERIFIED |
| Lemma 2.1 (face data depend on s only) | VERIFIED |
| Lemma 2.2 (flat faces, plate, tilted face) | VERIFIED |
| Lemma 2.3 (one-prism response, RAY_STATE form) | VERIFIED |
| Theorem 2 (plate-state reduction, P = 2) | VERIFIED |
| Proposition 2.4 (guards 0.111, 0.608, 0.888) | VERIFIED WITH CORRECTION (one intermediate constant) |
| Section 3, data and guarantee | VERIFIED (given the Theorem 1 correction) |
| Section 3, box of E: 0 < A_2 and the sign convention | NOT VERIFIED as written (gap) |
| Section 3, abs(Q) <= 16.86 | VERIFIED |
| Theorem 3 (a), abs(Q) <= 24.89 | VERIFIED |
| Theorem 3 (b), abs(p') <= 13.03 | VERIFIED |
| Theorem 3 (c) | VERIFIED WITH CORRECTION (definition of P_1) |
| Section 4, P = 3 reconstruction, L_3, tau_3 | VERIFIED; two quoted values rounded down |
| Section 5 constants | VERIFIED, inherits the Theorem 1 correction |

## Section 0

VERIFIED. Surfaces at z = 6, 9, 9 + g, 12 + g, 12 + g + d_W and entry
position p + 6 tan(beta) agree with `_trace_axis` lines 73-94 and with
`core.py` `_build_interface_model` at n_prisms = 2 (int_dist = [6, 3, g,
3, d_W]). |e_k| <= sqrt(2) eta is correct for the stated per-axis noise.
Taking M = M_x + M_y for Z is correct when both axes have the same strip
widths; with different widths use the smaller one per index (unstated,
harmless).

Remark. `fmodel.py` has no P = 2 path (the loop is fixed at three prisms),
so the P = 2 statements are about the model of BRIEF.md section 1, which is
`core.py` with n_prisms = 2 and the same per-interface code. The P = 3
`fmodel` with ax_3 = 0 is not the P = 2 model: a trailing plate adds
g t + 3 t / sqrt(n_3^2 + (n_3^2 - 1) t^2) after prism 2, which is not a
change of d_W. Anyone checking P = 2 claims numerically against `fmodel`
must not use a zero third wedge.

## Lemma 1.1

VERIFIED. Shell counts 4r (Z^2) and 4r^2 + 2 (Z^3), L_2 = 2 Kmax^2 +
2 Kmax + 1 and L_3 = (4 Kmax^3 + 6 Kmax^2 + 8 Kmax + 3)/3 by enumeration
(r <= 20, resp. 12) and by symbolic summation of the shells. L_2(9) = 181,
L_2(10) = 221, L_3(4) = 129, L_3(5) = 231. The three one-sided series and
the two two-sided series hold (telescoping proof in the audit script).

## Proposition 1.2

VERIFIED. tau(Kmax) = 4 M sum_{r >= Kmax + 1} r e^{-s r} equals the stated
closed form identically. The factorization of S_1 into one-dimensional sums
is correct (also checked against an exact rational truncated double sum at
x = (1/3, 1/5)). Every entry of the tail table and the four S_1/M values
are upper bounds of the formula (rigorous enclosures).

## Theorem 1

VERIFIED WITH CORRECTION.

The error. E_{k,m} = exp(2 pi i (m . N) t_k) does not contain the phases,
while the record is z_k = Z(ay + omega t_k) + e_k = sum_m zeta_m e^{i m .
ay} e^{2 pi i (m . N) t_k} + e_k. So the least-squares vector estimates
c_m = zeta_m e^{i m . ay}, not zeta_m. The first line of the proof,
"z_k = (E zeta_Lambda)_k + r_k", is false when ay is not 0 (its tail term
correctly carries e^{i m . ay}, the head does not), and the reconstruction
as defined, Z_hat(gamma) = sum zeta_hat_m e^{i m . gamma}, approximates
Z(gamma + ay), not Z(gamma).

Counterexample (exact, `AUDIT_D_reconstruction.py`): Lambda = {|m|_1 <= 1},
N = (1, 3) Hz, K = 200, Z(gamma) = e^{i gamma_1}, eta = 0. The five lines
0, +-1, +-3 Hz are distinct mod 20 Hz and E^H E = 200 I exactly. C holds
with sigma_1 = sigma_2 = 20, M = e^20, so eps_G < 1e-7, but Z_hat(gamma) -
Z(gamma) = (e^{i ay_1} - 1) e^{i gamma_1}, of modulus 2 |sin(ay_1/2)| =
0.3129 at ay_1 = 18 deg.

Correction. Define Z_hat(gamma) = sum_{m in Lambda} zeta_hat_m e^{i m .
(gamma - ay)} (this is Proposition 1.4 at dN = dphi = 0, which the note says
Theorem 1 is, but as written it is not). The bound eps_G is unchanged,
since |e^{-i m . ay}| = 1. Section 3 evaluates Z_hat at the plate states
gamma_1 = pi/2, 3 pi/2; with the uncorrected definition those evaluations
would be at gamma_1 = pi/2 + ay_1, so the correction is needed for Theorem 2
to apply.

The remaining steps are correct: z = E c_Lambda + r with |r_k| <= sqrt(2)
eta + tau; E^+ E = I from full column rank; |E^+|_2 = 1/sigma_min(E);
|r|_2 <= sqrt(K) max |r_k|; the passage l2 to sup norm by |sum_Lambda
(c_hat_m - c_m) e^{i m . gamma}| <= |c_hat - c|_1 <= sqrt(L) |c_hat - c|_2
(Cauchy-Schwarz, sharp as an inequality between these two norms); the
tail sup <= tau; the per-axis
bounds from |Re w|, |Im w| <= |w|.

Complex versus per-axis. The complex formulation is valid but not the
tightest: fitting G_x alone to the same E with real data |y_k - G_x| <= eta
gives sqrt(L K) (eta + tau_x)/sigma_min + tau_x, with tau_x from M_x only.
The complex route loses a factor up to sqrt(2) on eta and (M_x + M_y)/M_x on
the tail. Not an error.

Remark (ii) is correct as a necessary condition. Remark (iv) is correct
(G_x even in each gamma_i; G_y invariant under gamma_i -> pi - gamma_i, so
coefficients agree up to (-1)^{m_i}).

### Remark (iii): NOT VERIFIED

The arithmetic is right (sqrt(181) = 13.4536, sqrt(200/180) = 1.05409,
product times sqrt(2) = 20.056, plus one = 15.18), but the premise is
impossible. L distinct lines on the circle R / 20 Z have minimum circular
separation delta <= 20/L Hz (pigeonhole; this is also Proposition 1 of
B_large_sieve_coefficients.md). At Kmax = 9, L = 181 and delta <= 0.1105
Hz, so "delta = 1 Hz" and "delta = 0.2 Hz" cannot occur at Kmax = 9.
delta = 1 Hz needs Kmax <= 2; delta = 0.2 Hz needs Kmax <= 6. At Kmax = 9,
K = 200 the Montgomery-Vaughan factor sqrt(K/(K - 20/delta)) is at least
sqrt(200/19) = 3.244 even for exactly equally spaced lines, so the best
bound the Montgomery-Vaughan form can give there is eps_G <= 61.73 eta +
44.65 tau(9); for actual lattice lines delta is smaller and the factor is
larger, or the form gives nothing (K <= 20/delta). `J_assembly.md` (step 4) quotes
the infeasible "eps_G <= 20.1 eta + 15.2 tau(9) at delta = 1 Hz, K = 200"
and inherits the problem. For P = 3, Kmax = 4: delta <= 20/129 Hz and the
factor is at least sqrt(200/71) = 1.678.

## Proposition 1.4

VERIFIED. c_m = zeta_m e^{i m . ay}; the frequency error enters each
sample through |e^{ia} - e^{ib}| <= |a - b| and |m . (omega - omega_hat)|
t_k <= 2 pi |m|_1 dN T_K, summed to 2 pi T_K dN S_1; the vector norm
|r|_2 <= sqrt(K) max |r_k| gives the factor sqrt(K), not K; the phase term
is sum_Lambda |zeta_m| |m . (ay - ay_hat)| <= dphi S_1; the tail is tau. The
separation claim delta - 2 Kmax dN is correct (for m, m' in Lambda the two
line shifts add to at most (|m|_1 + |m'|_1) dN).

Remarks (not errors). (1) sigma_min_hat > 0 implicitly requires delta -
2 Kmax dN > 0 when B's constant is used. (2) The drift bound is valid but
not sharp: sqrt(sum_k t_k^2) = T_K sqrt(K (2K - 1)/(6 (K - 1))), which at
K = 200 is 0.578 sqrt(K) T_K, so 2 pi dN S_1 sqrt(sum t_k^2) may replace
sqrt(K) 2 pi T_K dN S_1 (about sqrt(3) smaller).

## Lemma 2.1

VERIFIED against `_trace_axis` lines 81-84: q = sqrt(w^2 + 1), nrm =
sqrt(u^2 + w^2 + 1), faces = (u/nrm, q/nrm, u/q). With s = u/nrm:
(q/nrm)^2 = 1 - s^2, q/nrm > 0, u/q = s/sqrt(1 - s^2). w3 is read nowhere
else in the loop. x axis (`forward_iv` passes (cs, sn)): u = cos(gamma)
tan(ax), w = sin(gamma) tan(ax), s = sin(ax) cos(gamma); y axis (sn, cs):
s = sin(ax) sin(gamma). At u = 0 the face is (0, 1, 0) for every w. The same
holds in `core.py` (phi_eff = arcsin(n1_0/n1_norm), surface z = z0 + tan(phi)
p). Unstated hypothesis: cos(ax) > 0, true on the prior (|ax| <= 18 deg).

## Lemma 2.2

VERIFIED. (a) tan a = S/B = t/sqrt(n^2 + (n^2 - 1) t^2), tir guard 1 -
S^2/n^2, fwd guard B/n. (b) exit restores tan beta; tir guard 1 - S^2 =
cos^2 beta, fwd guard cos beta. (c) both propagation denominators equal 1
and the displacement is 3 tan a + G t; the ray leaves the flat exit face at
height exactly 9. (d) sf0 = W c - K s = sin(c_out - phi), sf2 = K c + W s =
cos(c_out - phi) with W = n sin(a + phi) = S c + B s and K = sqrt(1 - W^2);
also sf0^2 + sf2^2 = 1 and (sf0 - S) c = (B - sf2) s, which is the
face-from-two-rays relation tan(phi) = Delta/C of RAY_STATE_INVERSE.

## Lemma 2.3

VERIFIED. Own derivation: the glass ray x = y + tau z meets z = 3 + m x at
x_e = (y + 3 tau)/(1 - m tau), height z_e = 3 + m x_e; the air ray reaches
z = 3 + d at X = y + (tau - t)(3 + m y)/(1 - m tau) + (3 + d) t = d t +
(y + 3 tau)(1 - m t)/(1 - m tau). With a = S, B, b = sf0, v = sf2: 1 - m t =
(Z - 1)/((B - v) v), 1 - m tau = (n^2 - Z)/((B - v) B), so M = B (Z - 1)/
(v (n^2 - Z)) = (1 - m t)/(1 - m tau) and H = tau M; at b = a, M = 1 and H =
a/B. The transfer P_next = M P + 3 H + G b/v is the same map.

Useful byproduct (used below): the lateral coordinate of the outgoing ray on
the base plane of the exit face is x_e (1 - m t) = M (y + 3 tau), not the
hit point x_e.

## Theorem 2

VERIFIED by two independent routes, both symbolic identities:

1. Code route. Full P = 2 transcription of the `_trace_axis` loop with
   prism 1 at u_1 = 0 and free w_1: inside prism 1 the tangent is S/B_1;
   after it the tangent is S/V0 = tan beta; the entry face of prism 2 is
   reached at z = 9 + g exactly, at position p + 6 tan beta + 3
   tan(arcsin(sin beta / n_1)) + g tan beta; the final position equals
   X_{n_2, d_W, beta, Q}(s_2) with Q = y + 3 tan(arcsin(sin beta / n_2)).
2. RAY_STATE route. P_2 = M_1 P_1 + 3 H_1 + g tau with the plate values
   M_1 = 1, H_1 = S/B_1, tau = S/V0, then P_W = M_2 P_2 + 3 H_2 + d_W b/v.
   Equal to route 1 modulo the relations.

(z) holds because the face tuple at u_1 = 0 does not depend on w_1. The y
axis is the same computation with (sn, cs) and the plate states sin gamma_1
= 0. The hypothesis on guards is automatic on the prior box by Proposition
2.4. Note on `D_plate_transfer.py` check D3 "full trace == one-prism trace
from the plate-shifted state": it substitutes the traced state by the
claimed state and compares two identical expressions, so it has no content
of its own; the content is in the three state checks before it, which are
correct. Check D2's label "glass step == (3 + m y)/(1 - m tau)" tests the
denominator, not the step.

## Proposition 2.4

VERIFIED WITH CORRECTION.

The five margins are correct as lower bounds on the whole prior box, and
this was proved independently of the note's monotonicity arguments by
validated bisection (`AUDIT_D_guards.py`): entry tir > 0.8943 (1 box),
entry fwd > 0.9456 (1 box), exit tir > 0.1114 (93 boxes), exit fwd >
0.6087 (485 boxes), exit graze > 0.8883 (1 box). Enclosures of the corner
values: entry tir 0.894316, entry fwd 0.945683, W = 0.942616, exit tir
0.111475, exit fwd 0.608822 (theta_out = 52.4956 deg), graze 0.888305. The
monotonicity arguments for beta, phi >= 0 are also correct (checked by
hand: d/dphi = B cos phi - S sin phi > 0; d/dbeta has the factor cos phi -
S sin phi / B > cos 18 - 0.1063 > 0; d/dn = sin phi / cos a; dc/dphi >= 1
iff n^2 >= 1).

Correction. In the opposite-sign case the proof bounds |S cos phi - B
sin|phi|| by max(S cos phi, B sin|phi|) <= 0.5407, computing B sin|phi| at
S = sin 25 deg. The supremum of B sin|phi| = sqrt(n^2 - S^2) sin|phi| is at
S = 0: 1.8 sin 18 deg = 0.55623, approached by S -> 0+, s = -sin 18 deg,
n = 1.8 (witness in the script). Corrected: |sin c| <= 0.5563, |c| <=
33.80 deg, |theta_out| <= 51.80 deg < 52.50 deg. The conclusion is
unchanged. `D_constants.py` prints the same wrong value ("opposite-sign
|sin c| bound = 0.54068206").

Unstated step. The case beta < 0 (or both beta, phi <= 0) follows from the
exact odd symmetry (S, s) -> (-S, -s), under which tir, fwd and graze are
invariant (checked symbolically). The note uses it without saying so.

## Section 3

Data and guarantee: VERIFIED, given the Theorem 1 correction. X_hat_x,
X_hat_y are trigonometric polynomials, so E may evaluate them anywhere; the
averaging keeps the bound eps. The closed form t(s) = tan(arcsin(n
sin(arcsin(sin beta / n) + arcsin s)) - arcsin s) agrees with Lemma 2.2(d).
Re-indexing X_hat_y(gamma + pi/2) gives A_2 cos gamma: correct. The plate
state equations for the upstream problem (two equations in n_1, g, p_x,
p_y, with A_1 absent) are correct.

abs(Q) <= 16.86: VERIFIED. The bound is 5 + 21 tan 25 deg + 6 tan(arcsin(
sin 25 deg / 1.3)) = 16.85504 (enclosure), using tan(arcsin(S/n)) = S/
sqrt(n^2 - S^2) increasing in |S| and decreasing in n.

Sign convention: NOT VERIFIED as written (gap). The note says the phase box
|ay| <= 18 deg removes the symmetry (A_i, ay_i) -> (-A_i, ay_i + pi) "and
then A_2 > 0 may be assumed". Once ay_2 is fixed in its box, the sign of
A_2 is determined and can be negative (ax_2 in [-18, 0) is in the prior).
A_2 > 0 is obtained only by the re-indexing gamma -> gamma + pi of both
data functions (X_hat_x(gamma + pi) = X(|A_2| cos gamma), X_hat_y(gamma +
pi) = X(|A_2| sin gamma)), which the note does not state, or by giving E the
signed box 0 < |A_2| <= sin 18 deg. Under Hypothesis R the sign is not part
of the rotor; it must be read from the data (Lemma B: with c_{e_2} the fitted
generator coefficient, c_{e_2} e^{-i ay_2} = zeta_{e_2} = (a_{e_2} +
b_{e_2})/2 is real with the sign of A_2), and under a finite allowance that
decision needs a margin (|zeta_{e_2}| larger than the coefficient error),
which neither D nor its Hypothesis R supplies.

Minor. "sin(18 deg) = 0.3091": sin 18 deg = 0.309017, so 0.3091 is a valid
upper bound but not the rounded value (0.3090). "25 deg (0.4363 rad)" is
correct.

## Theorem 3

(a) VERIFIED. Full P = 3 transcription with prisms 1 and 2 at their plate
states: entry face 3 reached at z = 12 + 2g, final position X_{n_3, d_W,
beta, Q3}(s_3) with Q3 = p + (6 + 2g) tan beta + 3 (tan a_1 + tan a_2 +
tan a_3); the wrong gap count (6 + g) is rejected. abs(Q3) <= 5 + 36 tan 25
deg + 9 tan(arcsin(sin 25 deg / 1.3)) = 24.88094 <= 24.89.

(b) VERIFIED. propagate is invariant under z -> z + c; the P = 3 surfaces
after entry face 2, shifted by 3 + g, are 6, 9, 9 + g, 12 + g, 12 + g +
d_W; p' + 6 tan beta equals the state after the first plate. abs(p') <=
5 + 15 tan 25 deg + 3 tan(arcsin(sin 25 deg / 1.3)) = 13.02590 <= 13.03.
Composition with Theorem 2 gives Q^(3) again (consistent with (a)).

(c) VERIFIED WITH CORRECTION. With P_1 "the position on the exit face of
prism 1" (the hit point x_e on the tilted face, height 9 + m_1 x_e), the
position on the entry face of prism 3 is x_e (1 - m_1 t_1) + 2 g t_1 + 3
t_1 / sqrt(n_2^2 + (n_2^2 - 1) t_1^2); the note's formula is off by
-m_1 t_1 x_e. The formula is right if P_1 is defined as the lateral
coordinate of the outgoing ray on the base plane z = 9 of the exit face,
P_1 = x_e (1 - m_1 t_1) = M_1 (P_0 + 3 tau_1) (the RAY_STATE convention).
The item is marked unused, so nothing downstream changes.

## Section 4, P = 3 reconstruction

VERIFIED. L_3 and the shell count 4r^2 + 2; tau_3 = M sum_{r > Kmax} (4r^2 +
2) e^{-s r} = M [4 S_2 + 2 S_0] with the closed forms of Lemma 1.1(b); the
P = 3 S_1 formula; Kmax <= 4 at K = 200. Quoted values: six are upper
bounds; two are rounded to nearest and lie below the formula value (s = 2,
Kmax = 2: 0.12206, quoted 0.122; s = 2, Kmax = 9: 9.9008e-7, quoted
9.90e-7). If used as bounds, write 0.123 and 9.91e-7.

## Section 5

VERIFIED with the Theorem 1 correction (the eps_G formula is unchanged; the
reconstruction must carry the factor e^{-i m . ay}). The constants listed
there do not include the infeasible Remark (iii) numbers.

## Summary of errors and gaps

1. Theorem 1: Z_hat lacks the phase factor e^{-i m . ay}; as written the
   theorem is false for ay != 0 (exact counterexample: error 0.3129 with
   eps_G < 1e-7). Fix: Z_hat(gamma) = sum zeta_hat_m e^{i m . (gamma - ay)};
   eps_G unchanged.
2. Theorem 1, Remark (iii): delta = 1 Hz (or 0.2 Hz) is impossible at
   Kmax = 9 (delta <= 20/181 Hz). Best case at Kmax = 9, K = 200:
   61.73 eta + 44.65 tau(9). J_assembly.md repeats the infeasible figure.
3. Proposition 2.4: opposite-sign bound 0.5407 should be 1.8 sin 18 deg =
   0.5563 (|theta_out| <= 51.80 deg); conclusion unchanged. Same error in
   D_constants.py. The beta < 0 case uses an unstated odd symmetry (true).
4. Section 3: "A_2 > 0 may be assumed" needs the unstated re-indexing
   gamma -> gamma + pi, or a signed box; the sign decision from noisy data
   needs a margin not supplied.
5. Theorem 3(c): P_1 must be the base-plane coordinate, else the formula is
   off by -m_1 t_1 P_1 (unused item).
6. Minor: sin 18 deg written as 0.3091; two P = 3 tail values rounded
   down; D_plate_transfer.py check D3 is tautological (the content is in
   the preceding state checks) and D2 is mislabelled.
7. Remarks: the complex formulation is valid but loses up to sqrt(2) on eta
   against a per-axis fit; the sqrt(K) T_K drift factor can be sharpened
   to sqrt(sum t_k^2) = 0.578 sqrt(K) T_K at K = 200; fmodel has no P = 2
   path and a zero third wedge in fmodel is not the P = 2 model.
