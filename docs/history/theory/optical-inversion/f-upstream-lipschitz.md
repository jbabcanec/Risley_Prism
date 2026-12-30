> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/F_upstream_lipschitz.md)

# F. Upstream prism with explicit Lipschitz constants (P = 2)

2026-09-29. Target F of BRIEF.md. Every statement below is proved in this
note, under the input hypothesis H_E of section 1.3. Every identity used is
checked symbolically in `experiments/p2_theory_2026_09_28/F_identities.py`
(sympy, 36 checks, all pass). The numerical constants are evaluated, with
rounding in the safe direction, in `F_constants.py`. No solver is run, no
parameter is fitted, and no case battery is used.

## 0. Results in brief

The ray entering prism 2 is read at five frozen states of prism 1 per axis.
From it, prism 1 and the beam follow by closed-form or monotone formulas
with explicit Lipschitz constants.

1. Lemma 1. Take two states of prism 1 with opposite tilt sines +A u and
   -A u. The exact Snell relations of the two exit rays combine into two
   identities: one contains the incidence and one does not. They are the
   face-from-two-rays relation of `RAY_STATE_INVERSE.md` section 1, applied
   to two faces of opposite tilt. They involve no Taylor coefficients and are
   exact for every finite pair, so the finite differences in them have no
   truncation error and the largest pair (u = 1) can be used. The formulas
   F = 2 c_1^2 T / (2 c_2 - c_1^2 T), A = c_1/F of the theory note section
   2.6 are their limit as u -> 0 (Proposition 0).
2. Theorem F1 (incidence route, sin beta = a != 0). The wedge, the index
   and the beam angle are closed-form functions of three exit angles. The
   Lipschitz constant is of order 1/(|a| (n - 1) phi) for the wedge and
   1/(|a| (n - 1) phi^2) for the index.
3. Theorem F2 (incidence-free route, every incidence including T = 0). Two
   symmetric pairs give one scalar equation in A_1. It is strictly monotone
   at every incidence and has a unique root. The Lipschitz constant is of
   order 1/(n (n - 1) A_1^2) for A_1.
4. Theorem F3 (positions). The gap and the beam offset come from a
   two-by-two linear solve whose determinant has modulus at least
   2 (n_1 - 1) |ax_1|.
5. Theorem F4. The two axes are assembled into explicit bounds on
   (A_1, ax_1, n_1, beta_x, beta_y, p_x, p_y, g).

The constants are large. At a 10 degree wedge and index 1.3 the error of the
entering ray is multiplied by about 250 to 760 for A_1, 1700 to 5600 for
n_1, and 10^3 to 2 x 10^5 for the gap (section 7). They are worst-case and a
priori. An a posteriori form uses only computed quantities.

## 1. Setting and the interface to targets D and E

### 1.1 Notation

One axis at a time. The x axis is written out; the y axis is identical with
cos gamma_1 replaced by sin gamma_1. Angles are in radians. For prism 1 and
the beam on this axis:

    a = sin(beta)                 horizontal direction component of the beam,
    alpha = arcsin(a / n),        B = n cos(alpha) = sqrt(n^2 - a^2),
    tau_0 = tan(alpha) = a / B,   t_0 = tan(beta),
    phi = ax_1,  A = sin(phi),  w = tan(phi),  n = n_1.

(BRIEF.md uses the letter a for the internal angle in its first display and
for the horizontal component in its second. Here the internal angle is alpha
and a is the horizontal component, as in `RAY_STATE_INVERSE.md`.)

States of prism 1. On the x axis u = cos(gamma_1), and the exit face of
prism 1 has tilt sine A u and tilt angle psi_u = arcsin(A u) (D, Lemma 2.1).
The states used are

    u:                 0      1      -1      1/2      -1/2
    gamma_1 (x axis):  pi/2   0      pi      pi/3     2 pi/3
    gamma_1 (y axis):  0      pi/2   3 pi/2  pi/6     7 pi/6     (u = sin gamma_1)

These are eight distinct frozen states in all: gamma_1 in {0, pi/6, pi/3,
pi/2, 2 pi/3, pi, 7 pi/6, 3 pi/2}.

theta(u) is the angle to z, in the plane of the axis, of the ray entering
prism 2 at state u. It equals the exit angle of prism 1. y(u) is the lateral
coordinate of that ray on the entry face of prism 2. Two model facts are used,
both proved in D:

    (M1) sin(theta(u) + psi_u) = n sin(alpha + psi_u)          (D, Lemma 2.2(d)),
    (M2) y(u) = M_u Q_1 + g t_u,   t_u = tan theta(u),
         M_u = (1 - m_u t_u) / (1 - m_u tau_0),   m_u = tan psi_u,
         Q_1 = p + 6 t_0 + 3 tau_0                                 (D, Lemma 2.3, G = g).

At u = 0 the prism is a plate: theta(0) = beta and M_0 = 1 (D, Lemma 2.2(c)).
So y(0) = Q_1 + g t_0 is D's plate-state position y(beta, p).

Pair quantities, for u in (0, 1]:

    mu_u = (theta(u) + theta(-u)) / 2,     nu_u = (theta(u) - theta(-u)) / 2,
    e_u  = (sin theta(u) - sin theta(-u)) / 2 = cos mu_u sin nu_u,
    k_u  = (cos theta(u) + cos theta(-u)) / 2 = cos mu_u cos nu_u.

So e_u is the odd part of sin theta and k_u the even part of cos theta (checks
F2c, F2d). For u = 1 write mu, nu, e, k, and theta_+-, t_+- for theta(+-1),
t_{+-1}. Then psi_1 = phi.

### 1.2 Regime R_F

    (R1) prior box: |ax_1| <= 18 deg, n in [1.3, 1.8], |beta| <= 25 deg,
         |p| <= 5, g in [2, 15];
    (R2) sign convention of D section 3: A > 0 (the phase box fixes it);
    (R3) wedge floor phi >= phi_* > 0 where a uniform constant is wanted
         (a zero wedge is the exceptional set, theory note Theorem 3).

Consequences on the prior box. D Proposition 2.4 is a statement about one
prism at incidence of at most 25 deg, and it applies verbatim to prism 1.
For every state u:

    |theta(u)| <= Theta_1 := 52.50 deg,
    cos c >= sqrt(0.1114) where c = theta(u) + psi_u (exit angle to the face normal),
    1 - |m_u tau_0| >= G_0 := 0.8882,   |tau_0| <= 0.3438,   B >= B_min := 1.2293.

F itself needs no further regime condition.

### 1.3 Input specification (what F needs from E, through D)

Hypothesis H_E. On each axis there are numbers theta_hat(u) for u in
{0, +-1/2, +-1}, and y_hat(u) for u in {0, +-1}, with

    |theta_hat(u) - theta(u)| <= eps_theta,     |y_hat(u) - y(u)| <= eps_y.

How E supplies them. Fix gamma_1. The record as a function of gamma_2 is
then the one-prism response of prism 2 (D, Lemma 2.3) to the incoming ray
(theta(u), y(u)). This is the plate-state problem with incidence theta(u) in
place of beta. E's inverse is run at each of the eight frozen states, with
(A_2, n_2, d_W) known. It returns theta_in = theta(u) and Q = y + 3 tau_2,
where tau_2 = tan(arcsin(sin theta_in / n_2)).

At those states the reconstructed torus function is evaluated in true phase
coordinates, Z_hat(gamma) = sum_m zeta_hat_m e^{i m . (gamma - ay)}. The
fitted coefficients carry the phases (D Proposition 1.4 and its audit), and
the error is eps_G^rot.

Two requirements on E follow from this. The E box stated in D section 3
does not meet them:

    (E1) E's modulus must hold for incidence up to Theta_1 = 52.50 deg,
         not only 25 deg;
    (E2) prism 2's branch guards at these incidences are not automatic
         (D Proposition 2.4 covers |beta| <= 25 deg only), so they must be
         part of the declared regime at the eight states.

Proposition 1 (conversions). Suppose E returns theta_in with error
eps_theta, Q with error eps_Q and n_2 with error eps_n2, all inside
|theta| <= Theta_1 and n_2 in [1.3, 1.8]. Then

    eps_y <= eps_Q + 3 (L_theta eps_theta + L_n eps_n2),   L_theta = 1.5473,  L_n = 0.9443.

If E returns b = sin theta with error eps_b, then eps_theta <= eps_b /
sqrt(1 - (sin Theta_1 + eps_b)^2). If it returns tan theta with error
eps_t, then eps_theta <= eps_t.

Proof. The derivative dtau_2/dtheta = n^2 cos theta / (n^2 - sin^2
theta)^{3/2} is at most n^2 / (n^2 - sin^2 theta)^{3/2}. That bound
decreases in n and increases in sin^2 theta, so it is at most 1.69 / (1.69
- sin^2 Theta_1)^{3/2} = 1.5473 (checks F6a, F6c). Next, |dtau_2/dn| = n sin
theta / (n^2 - sin^2 theta)^{3/2} decreases in n and increases in sin theta.
It is at most 1.3 sin Theta_1 / (1.69 - sin^2 Theta_1)^{3/2} = 0.9443 (F6b,
F6d). The mean value theorem on the segment gives the first bound. If the
estimates leave the box, replace Theta_1 by Theta_1 + eps_theta and 1.3 by
1.3 - eps_n2 in the two constants. For the other two bounds, arcsin has
derivative 1/sqrt(1 - b^2) and arctan is 1-Lipschitz. QED.

### 1.4 Output specification (what F delivers to J)

F returns estimates of (A_1, ax_1, n_1, beta_x, beta_y, p_x, p_y, g) with
bounds e_A, e_phi, e_n, eps_theta, e_px, e_py, e_g. These are the explicit
functions of Theorems F1 to F4 of (eps_theta, eps_y) and of the true
(phi, n, beta_x, beta_y). Each is monotone in the true values, so floors
(phi >= phi_*, n >= 1.3, |sin beta| >= a_*) turn them into uniform
constants. The workpiece distance d_W and prism 2 come from E, not from F.

## 2. Exact identities for a symmetric pair of states

Lemma 1. Let the system be in (R1), let u be in (0, 1], and write psi =
psi_u, mu = mu_u, nu = nu_u. Then

    (I1)  sin(mu) cos(psi + nu) = a cos(psi),
    (I2)  cos(mu) sin(psi + nu) = B sin(psi),   equivalently   e_u cos psi + k_u sin psi = B sin psi.

Moreover:

- (i) nu has the sign of psi, and |nu| >= (n - 1) |psi|.
- (ii) |mu| + |nu| = max(|theta(u)|, |theta(-u)|) <= Theta_1, and
  |psi| <= |psi + nu| < pi/2.
- (iii) sin(mu) has the sign of a, and |sin mu| >= |a|.
- (iv) B - k_u = e_u cot(psi) > 0.

Proof. Let c_+- = theta(+-u) +- psi, the angle of the exit ray to the face
normal at tilt +-psi. By (M1), sin c_+- = n sin(alpha +- psi). Also mu =
(c_+ + c_-)/2 and psi + nu = (c_+ - c_-)/2 (checks F1e, F1f). So

    sin mu cos(psi + nu) = (sin c_+ + sin c_-)/2 = n (sin(alpha + psi) + sin(alpha - psi))/2
                         = n sin alpha cos psi = a cos psi,
    cos mu sin(psi + nu) = (sin c_+ - sin c_-)/2 = n cos alpha sin psi = B sin psi

(checks F1a to F1d). Expanding (I2) with e_u = cos mu sin nu and k_u = cos
mu cos nu gives its second form.

(i) At fixed incidence, the exit angle as a function of the face tilt psi'
has derivative Phi(alpha + psi') - 1, where Phi(chi) = n cos chi /
sqrt(1 - n^2 sin^2 chi). Here Phi^2 - 1 = (n^2 - 1)/(1 - n^2 sin^2 chi) >=
n^2 - 1 (check F3b). Also Phi > 0, because |alpha + psi'| <= 18.97 + 18 deg
< 90 deg. So the derivative is at least n - 1. Since nu is half the
integral of the derivative over [-psi, psi], (i) follows.

(ii) The first equality is elementary, and the bound is the regime
consequence of section 1.2. On the transmitted branch |c_+-| < pi/2, so
|psi + nu| < pi/2, and |psi + nu| >= |psi| by (i).

(iii) By (I1), sin mu = a cos psi / cos(psi + nu), and cos(psi + nu) <= cos
psi by (ii).

(iv) (I2) gives e_u cos psi = (B - k_u) sin psi. Also e_u = cos mu sin nu has
the sign of psi, by (i) and because |mu| <= Theta_1. QED.

Relation to the face-from-two-rays formulas. `RAY_STATE_INVERSE.md` section
1 gives the face slope from the incoming component a and the outgoing
component b as m = (b - a)/(B - v), with v = sqrt(1 - b^2). One state alone
therefore gives one relation between the face and the index, through B.
Take the two states +-u, whose faces have slopes +m and -m, and eliminate m:

    B (b_+ + b_- - 2a) = (b_+ - a) v_- + (b_- - a) v_+        (check F2f),

which is (I1) and (I2) combined. So these formulas do avoid Taylor
coefficients, as the brief asked me to check, but only after states of
opposite tilt are paired.

Proposition 0 (section 2.6 of the theory note as a limit). Let T = tan
beta != 0, and write theta(u) = beta + c_1 u + c_2 u^2 + O(u^3). Then (I1)
and (I2) for the pair +-u tend, as u -> 0, to

    F = 2 c_1^2 T / (2 c_2 - c_1^2 T),   A = c_1 / F,   n^2 = ((F + 1)^2 + T^2)/(1 + T^2).

Proof. mu = beta + c_2 u^2 + O(u^4) and nu = c_1 u + O(u^3). Dividing (I1)
by cos psi sin mu sin nu gives

    tan psi_u = (sin mu cos nu - a)/(sin mu sin nu)
              = u (c_2 cos beta - c_1^2 sin beta / 2)/(c_1 sin beta) + O(u^3).

The left side is A u + O(u^3), so A = c_2/(c_1 T) - c_1/2. With c_1 = A F
(theory note, section 2.6) this is the stated F. Similarly (I2) gives B =
cos mu (cos nu + sin nu cot psi) -> cos beta (1 + c_1/A) = cos beta (1 +
F), and n^2 = a^2 + B^2 is the stated formula. QED.

Consequence. If c_1 and c_2 are replaced by finite differences over states
at distance u, the formula of section 2.6 has a truncation error of order u
and a noise amplification of order 1/u^2. Lemma 1 has no truncation error at
any u, so the pair u = 1 is used. This is the sense in which finite
differences replace derivatives here.

## 3. Monotonicity in the tilt

Let s be in [0, A], and let theta_+-(s) be the exit angles at tilt sines +-s
(tilt angles +-arcsin s). Write

    v_e(s) = (cos theta_+ + cos theta_-)/2,     b_o(s) = (sin theta_+ - sin theta_-)/2,

so that k_u = v_e(A u) and e_u = b_o(A u).

Lemma 2. Let |a| <= sin 25 deg and n be in [1.3, 1.8]. Then:

- (a) -v_e'(s) >= (n - 1) b_o(s) > 0 for s > 0, so v_e is strictly
  decreasing.
- (b) b_o(s)/s = (B - v_e(s)) / sqrt(1 - s^2). This is strictly increasing,
  and b_o(s)/s >= B - cos beta >= n - 1.
- (c) -v_e'(s) >= (n - 1)^2 s.
- (d) For 0 < u_2 < 1, e_1 - e_2/u_2 >= n (n - 1) A^3 (1 - u_2^2) / 2.

Proof. Let a dot denote d/ds. Then theta_dot(+-s) = (Phi(alpha +- psi) -
1)/cos psi >= n - 1, by the proof of Lemma 1(i) and cos psi <= 1.

(a) -2 v_e'(s) = sin theta_+ theta_dot_+ - sin theta_- theta_dot_-. Take a
>= 0. The case a < 0 follows from the mirror symmetry theta(psi; -a) =
-theta(-psi; a), which leaves v_e and b_o unchanged. Then theta_+ > beta >=
0. If sin theta_- < 0, the expression equals sin theta_+ theta_dot_+ +
|sin theta_-| theta_dot_-, which is at least (sin theta_+ - sin theta_-)(n -
1). If sin theta_- >= 0, then theta_dot_+ >= theta_dot_-. This is because
Phi is even and increasing in |chi| (check F3a: dPhi/dchi has the sign of
chi) and |alpha + psi| >= |alpha - psi|. So the expression is at least (sin
theta_+ - sin theta_-) theta_dot_- >= (sin theta_+ - sin theta_-)(n - 1).
In both cases -v_e' >= (n - 1) b_o(s), and b_o(s) > 0 because theta_+ >
theta_-.

(b) The identity is (I2) divided by s cos psi, using B - k = e cot psi. The
factor B - v_e is positive and increasing by (a); the factor (1 -
s^2)^{-1/2} is increasing and at least 1. So the product is increasing. At s
= 0 its value is B - cos beta = (n^2 - 1)/(B + cos beta) >= (n^2 - 1)/(n + 1)
= n - 1 (check F3c).

(c) Combine (a) and (b).

(d) Let f(s) = B - v_e(s) and g(s) = (1 - s^2)^{-1/2}. Then

    e_1 - e_2/u_2 = A [ f(A) g(A) - f(A u_2) g(A u_2) ]
                  = A [ f(A u_2) (g(A) - g(A u_2)) + g(A) (f(A) - f(A u_2)) ].

In the first term f(A u_2) >= n - 1 by (b), and g(A) - g(A u_2) >= A^2 (1 -
u_2^2)/2, because the derivative of (1 - t)^{-1/2} in t = s^2 is at least
1/2 (check F4b). In the second term g >= 1, and f(A) - f(A u_2) is the
integral of -v_e', which is at least (n - 1)^2 A^2 (1 - u_2^2)/2 by (c). The
sum is A^3 (1 - u_2^2)(n - 1)(1 + (n - 1))/2. QED.

At a = 0 the bound (d) is the exact leading term. There, sin theta_+(s) =
(n - 1) s + n (n - 1) s^3 / 2 + O(s^5), so e_1 - e_2/u_2 = n (n - 1) A^3 (1 -
u_2^2)/2 + O(A^5).

## 4. Directions: the incidence route

Lemma 3 (perturbation of a ratio). Suppose |N_hat - N| <= d_N and |D_hat -
D| <= d_D < |D|. Then

    |N_hat/D_hat - N/D| <= (d_N + |N/D| d_D) / (|D| - d_D).

Proof. N_hat/D_hat - N/D = ((N_hat - N) D - N (D_hat - D)) / (D D_hat), and
|D_hat| >= |D| - d_D. QED.

Lemma 3' (errors of the pair quantities). Suppose |theta_hat(+-u) -
theta(+-u)| <= eps_theta. Then the error vector (dmu, dnu) of the pair
angles has Euclidean norm at most eps_theta. Each of sin mu cos nu, sin mu
sin nu, cos mu cos nu and cos mu sin nu (in particular e_u and k_u) has error
at most eps_theta.

Proof. (dmu, dnu) = ((d_+ + d_-)/2, (d_+ - d_-)/2), so its squared norm is
(d_+^2 + d_-^2)/2 <= eps_theta^2. Each of the four products has a gradient
of Euclidean norm at most 1. For example, |grad(sin mu cos nu)|^2 =
cos^2 mu cos^2 nu + sin^2 mu sin^2 nu = 1 - (cos^2 mu sin^2 nu + sin^2 mu
cos^2 nu) (check F2e). Apply the mean value theorem on the segment. QED.

Theorem F1 (incidence route). On one axis, from theta_hat(0) and
theta_hat(+-1), put

    a_hat = sin theta_hat(0),   beta_hat = theta_hat(0),
    w_hat = (sin mu_hat cos nu_hat - a_hat) / (sin mu_hat sin nu_hat),
    phi_hat = arctan w_hat,   A_hat = sin phi_hat,
    B_hat = cos mu_hat cos nu_hat + cos mu_hat sin nu_hat / w_hat,   n_hat = sqrt(a_hat^2 + B_hat^2).

With exact data these return (beta, phi, A, n) exactly: divide (I1) by cos
phi, and (I2) by sin phi (checks F2a, F2b). Let

    D_0 := |a| sin((n - 1) phi),    C_B := 1.8 - cos Theta_1 = 1.1913.

If eps_theta < D_0, then

    |w_hat - w| <= e_w := (2 + tan 18 deg) eps_theta / (D_0 - eps_theta),
    |phi_hat - phi| <= e_w,   |A_hat - A| <= e_w,   |beta_hat - beta| <= eps_theta.

If moreover e_w < w, then

    |B_hat - B| <= e_B := eps_theta + (eps_theta + C_B e_w) / (w - e_w),
    |n_hat - n| <= sqrt(eps_theta^2 + e_B^2).

A posteriori form: the same bounds hold with D_0 replaced by |sin mu_hat sin
nu_hat| - eps_theta, and w by |w_hat| - e_w. Both are computable.

Proof. By Lemma 1(iii), (i) and (ii), |sin mu sin nu| >= |a| sin((n - 1)
phi), because (n - 1) phi <= |nu| <= Theta_1 < pi/2 and sin is increasing
there. The numerator sin mu cos nu - a has error at most 2 eps_theta (Lemma
3' and |d sin theta(0)| <= eps_theta). The denominator has error at most
eps_theta. The exact ratio is w, with |w| <= tan 18 deg. Lemma 3 then gives
e_w. Both arctan and w -> w/sqrt(1 + w^2) are 1-Lipschitz (check F6e).

For B, write B = P_1 + P_2/w with P_1 = cos mu cos nu and P_2 = cos mu sin
nu. Each of P_1, P_2 has error at most eps_theta (Lemma 3'). Also |P_2/w| = B
- k <= n - cos(|mu| + |nu|) <= 1.8 - cos Theta_1, since cos mu cos nu >=
cos(|mu| + |nu|) and by Lemma 1(ii), (iv). Apply Lemma 3 with |w_hat| >= w -
e_w. Finally, n = |(a, B)|_2 is 1-Lipschitz in the Euclidean norm. QED.

Orders. e_w is about 2.33 eps_theta / (|a| (n - 1) phi), and e_B is about
1.2 e_w / phi. The factor 1/|a| makes this route useless at normal
incidence, where (I1) is 0 = 0.

## 5. Directions: the incidence-free route (covers T = 0)

At a = 0 every pair has mu_u = 0 by odd symmetry, so (I1) is empty and
Theorem F1 gives nothing. But (I2) does not contain a. Use it for two pairs,
u = 1 and u = u_2 in (0, 1); the value u_2 = 1/2 is used below. By Lemma
1(iv), B = k_u + e_u cot psi_u for both pairs, so the true A is a root of

    h(A') := k_1 - k_2 + e_1 C_1(A') - e_2 C_2(A'),   C_u(A') := sqrt(1 - A'^2 u^2)/(A' u) = cot(arcsin(A' u)).

Lemma 4. h is strictly decreasing on (0, 1). As a function of rho' = 1/A'
it is increasing, with slope at least

    c := e_1 - e_2/u_2 >= c_* := n (n - 1) A^3 (1 - u_2^2) / 2 > 0.

Hence the root A is unique, and |h(A')| >= c |1/A' - 1/A| for every A' in
(0, 1).

Proof. dC_u/dA' = -1/(A'^2 u sqrt(1 - A'^2 u^2)) (check F4a), so

    -A'^2 h'(A') = e_1/sqrt(1 - A'^2) - e_2/(u_2 sqrt(1 - A'^2 u_2^2))
                 >= (e_1 - e_2/u_2)/sqrt(1 - A'^2 u_2^2) >= c.

This uses e_1 > 0, 1/sqrt(1 - A'^2) >= 1/sqrt(1 - A'^2 u_2^2) >= 1, and c >
0 (Lemma 2(d)). Then dh/drho' = -A'^2 h'(A') >= c. QED.

Theorem F2 (incidence-free route). On one axis, from theta_hat(0),
theta_hat(+-1) and theta_hat(+-u_2), form e_hat_u and k_hat_u and h_hat
(h with hats). Let A_max = sin 18 deg, and define

    A_hat := a root of h_hat in (0, A_max]   if h_hat(A_max) <= 0,   else A_hat := A_max;
    phi_hat = arcsin A_hat,   B_hat = k_hat_1 + e_hat_1 C_1(A_hat),   n_hat = sqrt(a_hat^2 + B_hat^2).

If e_hat_1 > 0 and e_hat_1 - e_hat_2/u_2 > 0, which can be checked from the
data, then h_hat is strictly decreasing (same proof as Lemma 4). The root is
then unique and bisection finds it.

Suppose eps_theta (1 + 1/u_2) < c_*. Then the estimator is well defined (a
root exists when h_hat(A_max) <= 0), and

    |1/A_hat - 1/A| <= r := eps_theta [2 + (1 + 1/u_2)/A] / (c_* - eps_theta (1 + 1/u_2)),
    |A_hat - A| <= A^2 r / (1 - A r)                  (when A r < 1),
    |phi_hat - phi| <= |A_hat - A| / cos 18 deg,      |w_hat - w| <= |A_hat - A| / cos^3 18 deg,
    |B_hat - B| <= e_B := eps_theta (1 + 1/A + r) + C_B tan(phi) r / cos 18 deg,
    |n_hat - n| <= sqrt(eps_theta^2 + e_B^2).

This holds at every incidence |beta| <= 25 deg, in particular at T = 0, and
at T = 0 it is the explicit alternative the brief asks for. At a = 0 with
exact data the root also has a closed form. For both pairs e_u^2/u^2 = A^2
(n^2 + 1 - 2 n k_u) (check F4c), which is linear in (A^2 (n^2 + 1), 2 A^2
n) and gives n + 1/n and A^2. The theorem uses the root of h_hat instead,
which does not need a = 0.

Proof. Existence. Since |dk_u| and |de_u| are at most eps_theta (Lemma 3'),
0 < C_1 <= 1/A' and 0 < C_2 <= 1/(A' u_2), we have

    |h_hat(A') - h(A')| <= delta(A') := 2 eps_theta + eps_theta (1 + 1/u_2)/A'.

By Lemma 4, h(A') >= c (1/A' - 1/A), so h_hat(A') >= (c - eps_theta (1 +
1/u_2))/A' - c/A - 2 eps_theta. This tends to +infinity as A' -> 0+. If
h_hat(A_max) <= 0, the intermediate value theorem gives a root.

Bound. If h_hat(A_hat) = 0, then |h(A_hat)| <= delta(A_hat). In the clamped
case h_hat(A_max) > 0 >= h(A_max), since h is decreasing and A <= A_max; so
again |h(A_hat)| <= delta(A_hat). By Lemma 4, with rho = 1/A,

    c |rho_hat - rho| <= 2 eps_theta + eps_theta (1 + 1/u_2) (rho + |rho_hat - rho|),

which rearranges to the bound r, using c >= c_*. Then A_hat = A/(1 + A r')
with |r'| <= r. On [0, A_max], arcsin has derivative at most 1/cos 18 deg,
and A -> A/sqrt(1 - A^2) has derivative (1 - A^2)^{-3/2} <= 1/cos^3 18 deg
(check F6f).

For B, write B_hat - B = dk_1 + de_1 C_1(A_hat) + e_1 (C_1(A_hat) -
C_1(A)). Here C_1(A_hat) <= 1/A_hat <= 1/A + r. Next, C_1 = sqrt(rho'^2 -
1) has derivative rho'/sqrt(rho'^2 - 1) = 1/cos psi', which is at most 1/cos
18 deg for rho' >= 1/A_max (check F6g). Finally e_1 = (B - k_1) tan phi <=
C_B tan phi, by Lemma 1(iv) and the bound on B - k in the proof of Theorem
F1. QED.

Orders. With u_2 = 1/2, c_* = 3 n (n - 1) A^3 / 8, and |A_hat - A| is about
8 (3 + 2A) eps_theta / (3 n (n - 1) A^2). The factor (1 + 1/u_2)/(1 - u_2^2)
= 1/(u_2 (1 - u_2)) in the leading term is smallest at u_2 = 1/2. Compared
with Theorem F1, the cost of not using the incidence is one more power of
1/A. This matches the structure of Lemma C: the index is read from the cubic
term when the quadratic term, which is proportional to T, is absent.
