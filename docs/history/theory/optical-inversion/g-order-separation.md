> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/G_order_separation.md)

# G. Physical order with explicit separation (P = 2)

2026-09-28. Target G of BRIEF.md. Exact symbolic checks are in
`experiments/p2_theory_2026_09_28/G_order_identities.py` (sympy, all checks
pass) and `experiments/p2_theory_2026_09_28/G_taylor_p2.py` (sympy, exact
truncated power series, all checks pass). The numerical values quoted in
sections 4 and 6 are evaluations of closed forms, in 40-digit arithmetic
(`experiments/p2_theory_2026_09_28/G_margin_values.py`) or exact rational
arithmetic (`G_taylor_p2.py`, T4); no optical trace is evaluated and
nothing is fitted.

## 0. Status

2026-09-29 update: G3_global_order_curvature.md supplies the previously
missing explicit free-shape margin for arbitrary native incidence and
offset, using a computer-assisted rational inequality. It compares all
native wrong-order shapes and does not require whole-torus guards on
the competitor for its local tilt-function test. The original results
and the historical open-problem discussion below are retained; G3 is
the current resolution of the free-shape order question. The moving
finite-record reconstruction and useful-noise requirements remain in J.

Proved (section 4, Theorem 1). Swap the two prisms and keep every other
parameter (same rotors, wedges, indices, gap, workpiece distance, beam).
On the whole prior box, with no regime condition, there is an explicit
point of the torus at which the two responses differ, on one axis, by
exactly

    m_same = max over the four plate slices of E_plus,

a closed form in (A_i, n_1, n_2, g, |beta_x|, |beta_y|) that does not involve
d_W, p_x, p_y, the speeds or the phases (Lemmas 2 and 3). Uniformly on the
prior box, m_same >= 0.6696 max(|ax_1|, |ax_2|) with the wedge in radians
(Corollary 2). The statement is on the torus, not on the 200 samples. It
reaches the record through the pointwise reconstruction of target D
(Proposition 3): the order is decided when 2 eps_G(eta) < m_same.

Proved, qualitative (section 6, Proposition 4). For every system in a
declared regime, the infimum m_free over all swapped-order shapes of the
sup-norm distance on the torus is positive. The constant is not explicit.

Proved, negative (Propositions 5 and 6). The Taylor coefficients of the
P = 2 torus function at the doubly flat state through order 3 are given in
closed form. At normal incidence there is an explicit one-parameter family
of swapped-order shapes inside the prior box that matches every
coefficient of order 0, 1 and 2 on both axes. Hence m_free is at most of
cubic order in the wedges (Proposition 6(c)), while m_same is linear in
them. The statement the assembly needs (explicit m_free) is open (section
7), and this is the reason it is harder than m_same.

## 1. Setting

Model, geometry and notation as in BRIEF.md section 1 and
D_plate_state_reduction.md section 0: source plane z = 0, entry face 1 at
z = 6, exit face 1 at z = 9, entry face 2 at z = 9 + g, exit face 2 at
z = 12 + g, workpiece at z = 12 + g + d_W. Per axis the tilt sine of the
exit face of the prism driven by rotor i is s_i = A_i cos gamma_i (x) or
A_i sin gamma_i (y), A_i = sin(ax_i) (D, Lemma 2.1).

Parameter count. For P prisms the unknowns listed in BRIEF.md section 1
are 4P + 6 in number (N, ax, ay, n for each prism, then d_W, g, beta_x,
beta_y, p_x, p_y): 14 for P = 2, 18 for P = 3. BRIEF.md writes "3P + 6;
12 for P = 2", which is a slip; J_assembly.md already uses 14.

Orders. The system theta has the prism of rotor 1 (phase gamma_1) at
position 1. Its swapped counterpart theta^s has the same 14 parameters with
the prism of rotor 2 at position 1 and the prism of rotor 1 at position 2.
Both are evaluated at the same torus point gamma = (gamma_1, gamma_2), since
the torus coordinates are the rotor phases. G = (G_x, G_y) is the torus
function of theta and G^s that of theta^s. A free swapped competitor is a
system theta' with the order of theta^s and arbitrary shape (A_1', A_2',
n_1', n_2', g', d_W', beta_x', beta_y', p_x', p_y'), the rotors being
shared.

For an active prism of index n with incoming direction beta and tilt sine
s (phi = arcsin s), write

    alpha = arcsin(sin beta / n),   b = alpha + phi,   sin c = n sin b,
    theta_out = c - phi,   M = cos c cos alpha / (cos b cos theta_out),

and for a plate of index n' followed by the gap g, the displacement of a ray
of direction sine u,

    W(u) = W_{n', g}(u) = g u / sqrt(1 - u^2) + 3 u / sqrt(n'^2 - u^2).

## 2. Two lemmas on one prism and one plate

### Lemma 1 (transfer in angle form)

On the transmitted branch (cos c > 0, cos theta_out > 0), with P the
lateral position on the entry face and G the air distance after the exit
face,

    P_next = M (P + 3 tan alpha) + G tan theta_out,                  (1.1)
    M > 0,   M - 1 = sin phi sin(alpha - theta_out) / (cos b cos theta_out),   (1.2)
    d theta_out / d phi = K - 1,   K = n cos b / cos c = sqrt(1 + (n^2 - 1)/cos^2 c) >= n.   (1.3)

Proof. D, Lemma 2.3 gives P_next = M (P + 3 tau) + G t with M = (1 - m t)/(1 -
m tau), tau = tan alpha, t = tan theta_out, m = tan phi. Since 1 - tan phi
tan x = cos(phi + x)/(cos phi cos x), and c = theta_out + phi, b = alpha +
phi, M = [cos c/(cos phi cos theta_out)] / [cos b/(cos phi cos alpha)],
which is the stated form (check G1a also verifies it against the formula
M = B (Z - 1)/(v (n^2 - Z)) of RAY_STATE_INVERSE.md; G1b checks H = M tan
alpha). All four cosines are positive on the branch (|b| < arcsin(1/n)
because n sin |b| = |sin c| < 1), so M > 0. For (1.2), cos c cos alpha -
cos b cos theta_out = cos(theta_out + phi) cos alpha - cos(alpha + phi) cos
theta_out = sin phi (sin alpha cos theta_out - cos alpha sin theta_out)
(check G2). For (1.3), differentiate c = arcsin(n sin b) with alpha fixed;
and n^2 cos^2 b = n^2 - sin^2 c = (n^2 - 1) + cos^2 c (check G4). QED.

### Lemma 2 (plate-slice identity)

Let theta be any system of the prior box. Define, for an active prism of
index n at incidence beta and a plate of index n',

    E(s; n, n', g, beta) = W_{n', g}(sin theta_out(s)) - M(s) W_{n', g}(sin beta).

Then for every gamma_2 and gamma_1 in {pi/2, 3 pi/2},

    G_x(gamma) - G^s_x(gamma) = -E(A_2 cos gamma_2; n_2, n_1, g, beta_x),       (2.1)

for every gamma_1 and gamma_2 in {pi/2, 3 pi/2},

    G_x(gamma) - G^s_x(gamma) = +E(A_1 cos gamma_1; n_1, n_2, g, beta_x),       (2.2)

and the same two identities hold for G_y with gamma_i in {0, pi} in place of
{pi/2, 3 pi/2}, sin in place of cos, and beta_y in place of beta_x. The
difference does not depend on d_W, p_x, p_y. Every guard of both traces
is positive at these states on the whole prior box.

Proof. Take (2.1). At cos gamma_1 = 0 the prism of rotor 1 is, for the x
axis, a plate of index n_1 (D, Lemma 2.1; its face data are (0, 1, 0)
whatever the secondary component). Write a_0 = sin beta_x, t_0 = tan beta_x,
P_0 = p_x + 6 t_0 for the ray on entry face 1, and let theta_out, M, alpha
be the quantities of the prism of rotor 2 (index n_2, tilt sine s = A_2 cos
gamma_2) at incidence beta_x. The plate transfer is P -> P + 3 tan alpha' +
G t with sin alpha' = sin(theta)/n_1 (D, Lemma 2.2(c)); in the notation of W,
3 tan alpha' + g t = W(sin theta) when G = g.

True order (plate, gap g, prism, distance d_W). The ray reaches entry face
2 with direction beta_x and position P_0 + W(a_0). By (1.1),

    G_x = M (P_0 + W(a_0) + 3 tan alpha) + d_W tan theta_out.

Swapped order (prism, gap g, plate, distance d_W). The prism of rotor 2 now
receives the same ray (direction beta_x at entry face 1), so theta_out,
M and alpha are the same numbers. By (1.1) and the plate transfer,

    G^s_x = M (P_0 + 3 tan alpha) + g tan theta_out + 3 tan alpha'(theta_out) + d_W tan theta_out
          = M (P_0 + 3 tan alpha) + W(sin theta_out) + d_W tan theta_out.

Subtracting gives G_x - G^s_x = M W(a_0) - W(sin theta_out) = -E. For
(2.2) the roles are exchanged: in the true order the active prism (rotor
1) comes first and the plate (rotor 2, index n_2) second, which is the
swapped configuration of the previous computation with the labels
exchanged, so the sign flips. The y axis is identical with D, Theorem
2(y). The composed traces are checked symbolically, with the prism
described by its internal tangent, exit tangent and face slope and the two
propagation steps of `_trace_axis` for each element (check G3); d_W and
P_0 cancel (G3). Guards: the plate has positive guards for every direction
|theta| < pi/2 (D, Lemma 2.2); the active prism is a one-prism problem at
incidence |beta| <= 25 deg with |ax| <= 18 deg and n <= 1.8, whose guards
are bounded below on the whole prior box by (0.111, 0.608, 0.888) (D,
Proposition 2.4); the plate that follows it in the swapped order receives
a direction |theta_out| <= 52.50 deg (same proposition). QED.

Remark. At s = 0 both orders are two plates and E = 0: two plates commute.
If A_1 = A_2 = 0 the two orders give the same torus function; this is an
exact ambiguity of the order and is part of the zero-wedge exceptional set.

### Lemma 3 (sign and size of E)

Let beta >= 0, 0 < s < 1 on the branch, and write theta_s = theta_out(s),
M_s = M(s), a_0 = sin beta. Then

    E(s) = [W(sin theta_s) - W(a_0)] + (1 - M_s) W(a_0),                      (3.1)

both brackets are nonnegative, and

    E(s) >= W'(a_0) (sin theta_s - a_0) >= (g + 3/n') (n - 1) arcsin(s) cos theta_s > 0.   (3.2)

For beta < 0, E(-s; beta) = -E(s; -beta).

Proof. (3.1) is a rearrangement. By (1.3), theta_out is strictly increasing
in phi with slope at least n - 1 and equals beta at phi = 0 (the flat
state), so theta_s - beta >= (n - 1) arcsin s > 0. Hence 0 <= alpha <= beta
< theta_s < pi/2 and sin(alpha - theta_s) < 0, so by (1.2) with sin phi > 0,
cos b > 0, cos theta_s > 0, M_s < 1. With W(a_0) >= 0 (a_0 >= 0), the second
bracket is nonnegative. W is convex and increasing on [0, 1): W'(u) =
g (1 - u^2)^(-3/2) + 3 n'^2 (n'^2 - u^2)^(-3/2) and W''(u) = 3 u [g (1 -
u^2)^(-5/2) + 3 n'^2 (n'^2 - u^2)^(-5/2)] >= 0 for u >= 0 (check G5). So
W(sin theta_s) - W(a_0) >= W'(a_0)(sin theta_s - a_0) >= W'(0)(sin theta_s -
a_0), and W'(0) = g + 3/n'. Concavity of sin on [0, pi/2] gives sin theta_s
- sin beta >= (theta_s - beta) cos theta_s (check G6), and theta_s - beta
>= (n - 1) arcsin s. The reflection identity holds because theta_out and
tan alpha are odd and M is even under (s, beta) -> (-s, -beta), and W is odd
(G5). QED.

## 3. Definition of the margin

For an active prism with wedge ax (so arcsin |A| = |ax| in radians), index
n, a plate of index n', gap g and incidence of modulus |beta|, put

    phi_+ = |ax|,  alpha = arcsin(sin|beta| / n),  c_+ = arcsin(n sin(alpha + phi_+)),
    theta_+ = c_+ - phi_+,  M_+ = cos c_+ cos alpha / (cos(alpha + phi_+) cos theta_+),
    E_plus(ax, n; n', g, |beta|) = W_{n', g}(sin theta_+) - M_+ W_{n', g}(sin |beta|),

and

    m_same(theta) = max{ E_plus(ax_2, n_2; n_1, g, |beta_x|), E_plus(ax_2, n_2; n_1, g, |beta_y|),
                         E_plus(ax_1, n_1; n_2, g, |beta_x|), E_plus(ax_1, n_1; n_2, g, |beta_y|) }.

By D, Proposition 2.4, n sin(alpha + phi_+) <= 0.9427 < 1 on the prior box,
so every E_plus is defined.

## 4. The same-shape swap

### Theorem 1 (torus separation of the swapped order, same shape)

For every theta in the prior box there are a point gamma* of T^2, at which
both G and G^s are defined, and an axis w in {x, y} such that

    |G_w(gamma*) - G^s_w(gamma*)| = m_same(theta).

Explicitly, if the maximum in m_same is the first entry, w = x and gamma* = (pi/2,
gamma_2*) with gamma_2* in {0, pi} chosen so that A_2 cos gamma_2* =
sgn(beta_x) |A_2| (sgn 0 = 1); the other three entries use gamma* = (gamma_1*,
pi/2) for the x axis and gamma_1 or gamma_2 in {0, pi}, the other phase at
pi/2 or 3 pi/2, for the y axis. Moreover m_same(theta) > 0 if and only if
(A_1, A_2) != (0, 0), and

    m_same(theta) >= max over the four slices of (g + 3/n') (n - 1) |ax| cos theta_+.   (4.1)

In particular sup over T^2 of the two-axis distance between G and G^s is at
least m_same(theta). No regime condition beyond the prior box is used.

Proof. At gamma* the difference is -E(sgn(beta_x)|A_2|; n_2, n_1, g,
beta_x) by (2.1), whose modulus is E(|A_2|; n_2, n_1, g, |beta_x|) by the
reflection identity of Lemma 3, and that value is E_plus by definition. The
other three slices use (2.2) and the y versions in the same way. Positivity
and (4.1) are (3.2) with s = |A| and arcsin |A| = |ax|; E_plus = 0 when the
active wedge is zero. Definedness is the last sentence of Lemma 2. QED.

### Corollary 2 (uniform margin on the prior box)

For every theta in the prior box,

    m_same(theta) >= 0.6696 max(|ax_1|, |ax_2|)   (wedges in radians)
                   = 0.01168 max(|ax_1|, |ax_2|)   (wedges in degrees).

Proof. In (4.1) take the slice whose active wedge is the larger one. Use
g >= 2, n' <= 1.8, n >= 1.3, and theta_+ <= 52.50 deg on the prior box (the
exit direction bound of D, Proposition 2.4, which is the maximum of the
one-prism exit direction over |beta| <= 25 deg, |phi| <= 18 deg, n <= 1.8),
so cos theta_+ >= cos(52.50 deg) = 0.60876. Then (2 + 3/1.8)(0.3)(0.60876) =
0.66964. QED.

### Values and the 0.3 observation

Values of E_plus from the closed form (`G_margin_values.py`; E_plus in
pattern units, the two brackets of (3.1) in parentheses):

| ax (deg) | n | n' | g | beta (deg) | E_plus | brackets of (3.1) | bound (4.1) |
|---|---|---|---|---|---|---|---|
| 10 | 1.5 | 1.5 | 2 | 0 | 0.357 | (0.357, 0) | 0.348 |
| 10 | 1.5 | 1.5 | 2 | 25 | 0.659 | (0.550, 0.110) | 0.297 |
| 10 | 1.3 | 1.8 | 2 | 0 | 0.195 | (0.195, 0) | 0.192 |
| 10 | 1.5 | 1.5 | 15 | 0 | 1.516 | (1.516, 0) | 1.478 |
| 10 | 1.5 | 1.5 | 15 | 25 | 3.015 | (2.538, 0.477) | 1.261 |
| 17 | 1.5 | 1.5 | 2 | 0 | 0.632 | (0.632, 0) | 0.586 |
| 17 | 1.3 | 1.8 | 2 | 0 | 0.342 | (0.342, 0) | 0.325 |
| 17 | 1.5 | 1.5 | 15 | 0 | 2.694 | (2.694, 0) | 2.491 |
| 17 | 1.8 | 1.3 | 15 | 25 | 14.01 | (11.57, 2.441) | 2.679 |
| 5 | 1.3 | 1.8 | 2 | 0 | 0.096 | (0.096, 0) | 0.096 |

E_plus is increasing in g (dE/dg = tan theta_+ - M_+ tan|beta| >= 0
because theta_+ > |beta| and M_+ < 1) and decreasing in n' (dE/dn' =
-3 n' [b/(n'^2 - b^2)^(3/2) - M_+ a_0/(n'^2 - a_0^2)^(3/2)] <= 0 with b =
sin theta_+ > a_0 = sin|beta| >= 0, since u/(n'^2 - u^2)^(3/2) is
increasing and M_+ < 1), so the smallest values in the table occur at g =
2, n' = 1.8. In the normal-incidence rows of the full output of
`G_margin_values.py` (wedges 5 to 18 deg), the bound (4.1) is within 15
percent of E_plus; at 25 deg incidence it loses up to a factor 6.4, because it
drops the convexity gain W'(a_0) - W'(0) and the second bracket.

Comparison with the observation of 2026-09-28 (swapped order sits in its
own least-squares basin with scan RMS about 0.3 at 10 to 17 degree wedges).
At those wedges the slice value E_plus is between 0.19 and 14 in the table,
and between 0.36 and 0.63 for n = n' = 1.5, g = 2, beta = 0; m_same is the
largest of four such values. The two numbers measure different things.
The observed fit moves the shape. For the fitted swapped system theta',
the RMS of 0.3 is at most its sup distance on the samples, which is at
most its sup distance on the torus, and m_free(theta) (section 6) is at
most the latter. So the observation says nothing about m_same, and for
m_free it is an indication from above, not a bound from below. Section 6
shows why m_free is smaller than m_same: a free swapped competitor can
absorb the order through second order in the wedges, and the first-order
difference that m_same measures is gone.

## 5. From the torus to the record

### Proposition 3 (order decision from the record, through D)

Assume the hypotheses of D, Theorem 1 for theta (exact rotor, B's
sigma_min for the lattice set Lambda with L <= K, C's constants (sigma, M))
and assume that C's bound |zeta_m| <= M exp(-sigma_1 |m_1| - sigma_2 |m_2|)
also holds for the competitor considered. Let eps_G(eta) = sqrt(L K)
(sqrt(2) eta + tau)/sigma_min + tau with tau = tau(Kmax) of D, Proposition
1.2.

(a) If theta and theta^s are both compatible with the record (every sample
within eta on each axis), then sup over T^2 of |G_x - G^s_x| and of |G_y -
G^s_y| are at most 2 eps_G(eta). Hence theta^s is excluded by the record
whenever 2 eps_G(eta) < m_same(theta), that is, whenever

    eta < eta_order := sigma_min [ m_same(theta)/2 - tau (1 + sqrt(L K)/sigma_min) ] / sqrt(2 L K).

(b) The same holds for a free swapped competitor theta' with m_free(theta)
in place of m_same(theta).

(c) With the rotor known only within (dN, dphi), the same statements hold
with eps_G^rot of D, Proposition 1.4.

Proof. The estimate Z_hat of D, Theorem 1 is computed from the samples and
the rotor alone. The record model of D (z_k = Z(ay + omega t_k) + e_k, each
component of e_k at most eta) holds for theta and, by compatibility, for
theta^s (or theta'), with the same z_k. D, Theorem 1 applied to each gives
|Z_hat - Z_theta| <= eps_G and |Z_hat - Z_theta^s| <= eps_G at every gamma,
so the torus functions differ by at most 2 eps_G on each axis, which
contradicts Theorem 1 when 2 eps_G < m_same. Solving 2 eps_G < m for eta
gives eta_order. (c) is the same argument with D, Proposition 1.4. QED.

What is not proved here. A lower bound on the distance over the 200 samples
themselves (max over k of |F_k(theta) - F_k(theta^s)|) without the
reconstruction. The point gamma* is in general not visited by the samples
(D, Remark (i)), and transferring Theorem 1 to a nearby sample needs an
explicit bound on the phase derivative of G - G^s over the torus, which is
not derived here. For this reason step 0 of J_assembly.md should read "for
2 eps_G(eta) < m_order", with m_order the torus margin of Theorem 1, and not
"sup_k |F_k(theta') - F_k(theta)| >= m_order".

## 6. Free swapped competitors

### Proposition 4 (qualitative positivity)

Fix margins d = (d_tir, d_fwd, d_graze) > 0 and let theta be a system of
the prior box with (A_1, A_2) != (0, 0) whose guards are at least d on the
whole torus. Let S_d(theta) be the set of swapped-order shapes theta' of
the prior box, with the rotor phases of theta, whose guards are at least d
on the whole torus. Then

    m_free(theta) := inf over theta' in S_d(theta) of sup over T^2 of max(|G_x - G'_x|, |G_y - G'_y|) > 0.

The proof gives no value for the constant.

Proof. Suppose A_2 != 0 (otherwise exchange the roles of the two slices
below). At gamma_1 = pi/2 the x response of theta, as a function of u =
cos gamma_2, is the single-rotor slice of rotor 2 at the last position with
no plate downstream (D, Theorem 2); for theta' it is the slice of rotor 2
at the first position with the plate of index n_1' downstream (Lemma 2 with
the shape of theta'). By CHAIN_POSITION_ALGEBRAIC_2026_09_22.md, sections
1 to 4, the primitive minimal polynomial of such a slice over R(v), v =
u^2, has degree 2^(s+2) in X, s the number of distinct downstream indices:
4 for theta, 8 for theta' when A_2' != 0. Its hypotheses hold on the prior
box: the air distances after the active prism are d_W >= 50 and g' + d_W'
>= 52 > 3/1.3, and n^2 >= 1.69 > sin 25 deg + 2 sin^2 25 deg = 0.780. If
A_2' = 0 the slice of theta' is constant (degree 1). Two functions of u
that agree on [-1, 1] are the same algebraic function and have the same
degree; so the slices differ and sup |G_x - G'_x| > 0 for every theta' in
S_d(theta). The set S_d(theta) is closed and bounded in R^10 (the guards
are continuous in (theta', gamma) and the torus is compact), and theta' ->
G_theta' is continuous into the sup norm on S_d(theta), because on the set
where all guards are at least d every step of the trace is a continuous
function of (theta', gamma), uniformly on the compact set S_d(theta) x T^2.
A positive continuous function on a compact set has a positive minimum.
If S_d(theta) is empty the statement is vacuous. QED.

### Proposition 5 (Taylor data of the P = 2 torus function)

At normal incidence (beta = 0) and beam offset p on one axis, with u_i the
torus cosines (x axis; sines for y) and s_i = A_i u_i, the expansion of the
true-order response at u = 0 through total order 3 is

    [1]        p
    [u_1]      A_1 (n_1 - 1) (g + d_W + 3/n_2)
    [u_2]      A_2 (n_2 - 1) d_W
    [u_1^2]    -A_1^2 (n_1 - 1) p
    [u_2^2]    -A_2^2 (n_2 - 1) p
    [u_1 u_2]  -A_1 A_2 (n_1 - 1)(n_2 - 1) p / n_2
    [u_1^3]    A_1^3 [ (g + d_W) c_3(n_1) + (n_1 - 1)(n_1^2 + n_1 + 1)/(2 n_2) + (3 - n_2^2)(n_1 - 1)^3/(2 n_2^3) ]
    [u_2^3]    A_2^3 d_W c_3(n_2),        c_3(n) = (n - 1)(n^2 - n + 1)/2
    [u_1^2 u_2]  A_1^2 A_2 (n_1 - 1)^2 (n_2 - 1) [ d_W n_2 (3 n_2 + 1) - 2 (g n_2 + 3) ] / (2 n_2^2)
    [u_1 u_2^2]  A_1 A_2^2 (n_1 - 1)(n_2 - 1) [ d_W n_2 (3 n_2 - 1) - 2 (g n_2 + 3) ] / (2 n_2)

The swapped order has the same expansion with the labels (A_1, n_1, u_1)
and (A_2, n_2, u_2) exchanged. For the same-shape swap the difference G -
G^s has [u_1] = A_1 (n_1 - 1)(g + 3/n_2), [u_2] = -A_2 (n_2 - 1)(g + 3/n_1),
[u_1 u_2] = -A_1 A_2 p (n_1 - 1)(n_2 - 1)(n_1 - n_2)/(n_1 n_2), and zero
constant and square terms.

Proof. Exact truncated power series of the chain of Lemma 1 (check
G_taylor_p2.py, T1, T2, T3). The first eight lines are the formulas of
IDENTIFIABILITY_THEORY_2026_09_18.md section 2.4 specialised to P = 2
(D_1 = g + d_W, D_2 = d_W; the note's h_ii and h_iii are second and third
derivatives, hence 2 and 6 times the coefficients above). The two mixed
cubes are new. QED.

The theory note (section 2.4) says that h_ijj carries the factor (n_j^2 -
1) D_j and h_iij the factor (n_j^2 - 1)/n_j. The exact P = 2 forms above
contain (n_2 - 1) but are not divisible by n_2 + 1, so that description
refers to one contribution to each coefficient, not to a factor.

The first-order terms of the same-shape difference are the leading terms
of the two slice margins: E_plus = (g + 3/n')(n - 1)|A| + O(|A|^3) at beta
= 0. The d_W terms cancel at first order, which is why m_same does not
involve d_W.

### Proposition 6 (the order is invisible through second order to free shapes)

(a) Let theta have beta_x = beta_y = 0 and let r > 0. Put r_2 = (1 + (n_1 -
1) r^2)/(n_2 r) and define the swapped-order shape theta'(r) by

    A_1' = A_1 / r,   n_1' = 1 + (n_1 - 1) r^2,   A_2' = A_2 / r_2,   n_2' = 1 + (n_2 - 1) r_2^2,
    d_W' = (g + d_W + 3/n_2) / r,   g' = d_W / r_2 - d_W' - 3/n_1',
    beta' = 0,   p_x' = p_x,   p_y' = p_y.

Then every Taylor coefficient of total order 0, 1, 2 of G_theta'(r) at u = 0
equals that of G_theta, on both axes.

(b) Example inside the prior box: A_1 = 1/6 (ax_1 = 9.59 deg), A_2 = 2/7
(ax_2 = 16.60 deg), n_1 = n_2 = 3/2, g = 5, d_W = 100, any |p| <= 5, r =
11/10. Then A_1' = 5/33, n_1' = 321/200 = 1.605, A_2' = 220/749 = 0.2937 <
sin 18 deg, n_2' = 35649/24200 = 1.4731, d_W' = 1070/11 = 97.27, g' =
4310/1177 = 3.662. The cubic part of G_theta - G_theta'(r) has
coefficients ([u_1^3], [u_1^2 u_2], [u_1 u_2^2], [u_2^3]) = (0.01467,
-0.17019, 0.26562, -0.02378) and its maximum modulus over [-1, 1]^2 is
0.4742. For the same theta, E_plus is 1.079 (prism 2 active) and 0.598
(prism 1 active), so m_same = 1.079.

(c) Scale the wedges of the example: theta_lambda has A_i replaced by lambda
A_i and everything else fixed, and theta'_lambda = theta'(r) built from
theta_lambda. Then theta'_lambda is in the prior box and in S_d(theta_lambda)
for all small lambda > 0, and

    sup over T^2 |G_theta_lambda - G_theta'_lambda| <= C lambda^3,    m_same(theta_lambda) >= c lambda,

with C depending on the example and c = 0.6696 max|A_i| = 0.1913. So
m_free(theta_lambda) <= C lambda^3: no lower bound for m_free that is
linear in the wedges can hold.

Proof. (a) Use Proposition 5 for theta and, with labels exchanged, for
theta'(r). The two order-one equations are A_1'(n_1' - 1) d_W' = A_1 (n_1 -
1)(g + d_W + 3/n_2) and A_2'(n_2' - 1)(g' + d_W' + 3/n_1') = A_2 (n_2 - 1)
d_W; the squares give A_i'^2 (n_i' - 1) = A_i^2 (n_i - 1); the product
gives A_1' A_2' (n_1' - 1)(n_2' - 1)/n_1' = A_1 A_2 (n_1 - 1)(n_2 - 1)/n_2,
which is the defining relation n_1' = n_2 r r_2. Substitution verifies all
six (G_taylor_p2.py, T4). The constant terms are p' = p. The y axis has the
same coefficients with p_y, which is matched. (b) Exact rational
arithmetic (T4); the cubic form is homogeneous, so its maximum modulus on
the square is on the boundary, found from the real roots of the edge
derivatives. E_plus from G_margin_values.py. (c) The competitor's indices,
g' and d_W' do not depend on lambda and lie in the prior box by (b); its
wedges are lambda A_i' and its beam is at normal incidence. As lambda -> 0
every guard of theta_lambda and of theta'_lambda tends to 1 uniformly on
the torus (flat faces at normal incidence), so both lie in the regime for
small lambda (d < 1 componentwise). Scaling the wedges by lambda multiplies
each Taylor coefficient of order k by lambda^k. Fix u in [-1, 1]^2 and set
Delta(lambda) = G_theta_lambda(u) - G_theta'_lambda(u), a function of
lambda. Every step of both traces is analytic where the guards are
positive, and at the flat state they equal 1, so there is R > 0 such that
Delta extends analytically to |lambda| < 2R, uniformly in u, with |Delta|
<= B on |lambda| = R. By (a) Delta vanishes to order 3 at lambda = 0, so
the Schwarz lemma applied to Delta(lambda)/lambda^3 gives |Delta(lambda)|
<= B (lambda/R)^3 for 0 < lambda <= R, which is the claim with C = B/R^3.
The bound for m_same is Corollary 2 with arcsin(lambda |A_i|) >= lambda
|A_i|. QED.

The number 0.474 in (b) is the cubic part only, at one unoptimized value of
r, for a sup over the torus; it is not a bound on m_free. It is of the same
size as the observed RMS of 0.3, and less than half of m_same = 1.079 for
the same system.

## 7. Open: an explicit m_free

The statement the assembly needs is an explicit lower bound for m_free(theta)
on a declared regime. It is open. By Proposition 6 such a bound must be at
most cubic in the wedges along some curves, so it has to come from order 3
or higher. What is needed:

1. Exact order-3 data at general incidence. Proposition 5 is at beta = 0.
   With beta' free, the competitor has two more parameters and the matched
   family at order <= 2 has larger dimension; the order-3 coefficients at
   general incidence are needed in closed form (they follow from Lemma 1 by
   the same series computation).
2. An explicit lower bound, over the swapped-order shape box, of the
   mismatch of the order-3 coefficients on the set where the order <= 2
   coefficients agree within a tolerance. This is a finite-dimensional
   polynomial inequality in at most 10 variables. It can be attempted by
   elimination (the order <= 2 equations are rational and, at beta = 0,
   solved by the family of Proposition 6) or by a validated interval
   enclosure over the box (computer-assisted).
3. A link from coefficients to the sup norm that needs no Taylor extraction
   from the data: for any finite set of lattice vectors m, sup over T^2 of
   |G - G'| >= max_m |zeta_m(G) - zeta_m(G')|. The Fourier coefficient
   zeta_m mixes the Taylor coefficients of order >= |m|_1 through the
   Chebyshev expansion; the higher orders are controlled by C's strip width
   sigma. So step 2 should be stated for the torus Fourier coefficients of
   orders <= 3 with C's tail as an error term, not for Taylor coefficients.

Alternatively, the plate-count mechanism of Theorem 1 can be kept if the
competitor's shape is first confined by the other targets. Under the wrong
order hypothesis, E and F produce a candidate shape; if their moduli
(computed with the wrong order) confine it within a known box, m_free need
only be bounded over that box. This needs E and F to be proved for the
wrong order as well, which they are not.

## 8. Labels and checks

Lemmas 1, 2, 3, Theorem 1, Corollary 2, Proposition 3, Propositions 4, 5,
6: proved above (Proposition 3 conditional on the constants of B and C
exactly as stated in D). Open: an explicit m_free (section 7); a
record-sample margin without reconstruction (section 5). Nothing in this
note is conjectural.

Checks:

- `G_order_identities.py`: G1a, G1b (angle form of M and H, agreement with
  RAY_STATE_INVERSE.md), G2 (M - 1), G3 and G3' (plate-slice identity from
  the propagation steps of `_trace_axis`, tangent and sine forms; d_W and
  P_0 cancel), G4 (d theta_out/d phi and K), G5 (W odd, W', W'', W'(0)), G6
  (concavity inequality for sin).
- `G_taylor_p2.py`: T1 (theory-note coefficients for P = 2), T2 (mixed
  cubes), T3 (same-shape difference), T4 (swapped formulas; the family of
  Proposition 6 matches orders <= 2; the example of Proposition 6(b)).
- `G_margin_values.py`: evaluation of E_plus, of the brackets of (3.1), of
  the bound (4.1) and of the constant of Corollary 2.
