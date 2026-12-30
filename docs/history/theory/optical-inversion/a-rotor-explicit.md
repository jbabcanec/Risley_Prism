> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/A_rotor_explicit.md)

# A. Rotor step with explicit finite-record constants (P = 2, P = 3)

2026-09-28. Target A of BRIEF.md. Everything labelled Lemma, Theorem,
Corollary or Proposition is proved here. The only inputs taken as given are
the tilt-derivative floor of the class T (theory note section 1, Theorem T)
as a declared regime constant, and upper bounds for four coefficient sums,
which target C supplies (D_plate_state_reduction.md Proposition 1.2 turns
C's constants into such bounds). Exact checks and the validated evaluation
of every window constant quoted below are in
`experiments/p2_theory_2026_09_28/A_window_checks.py` (sympy, exact
rationals, mpmath interval arithmetic; all checks pass).

## 0. Results

- Lemma 1 (Lemma D with explicit constants, reproved): the generator line of
  rotor i has amplitude a_i >= |A_i| (g_i^x + g_i^y)/2, and every other line
  that involves rotor i is smaller by at least mu_i = |A_i| min(kappa (g_i^x +
  g_i^y), g_i^x, g_i^y), kappa = 1/2 - 1/pi = 0.18169.
- Lemmas 2, 3 (the window): exact transform, exact moments, explicit bounds
  for the transform and its derivative away from the main lobe and inside it.
- Lemmas 4, 5, 6 (leakage): the windowed transform of the record with the
  mean line removed, and explicit bounds for everything other than one line,
  globally (constant l_A) and near a generator (constants l_i, l'_i).
- Theorem A (finite-window rotor rule, any P): under explicit inequalities
  (A0) to (A5), the rule "largest peak of the windowed spectrum, then the
  largest peak outside the neighbourhoods of the lattice generated so far"
  selects the P signed generators, and
  |N_hat_s - N_(i_s)| <= r^(2)_(i_s),   the phase at the window centre to
  within arcsin(l/(a W_lo)), the phase at t = 0 to within that plus
  2 pi t_c r^(2), the sign of the wedge, and the generator amplitude to
  explicit relative error. All radii are explicit functions of eta, K, f_s,
  the window, the separations delta_A, delta_g and the class constants.
- Corollary A (confinement): every system of a class satisfying (A0) to
  (A5) with class constants and compatible with the record has its signed
  speeds in explicit intervals and its phases in explicit arcs around the
  computed values; any two such systems agree to the sum of their radii.
- Proposition A2 (computable form): approximate maximizers with approximate
  stationarity, both checkable by a finite computation, give the same
  conclusions with explicit extra terms.
- Section 7: values for K = 200 and K = 1600. The speed accuracy delivered is,
  to leading order,

      r^(2) ~ [ c_eta eta + c_tau tau_g + (Omega_bar_1(delta_g)/beta) S_g ] / a_min,

  with c_eta = 0.127, c_tau = 0.089 for the window p = 4, M = 50 at
  K = 200 (0.151, 0.107 for p = 6, M = 34), and c_eta = 0.020 at K = 1600.
  Answer to B Proposition 4: the 1e-4 Hz level is delivered at K = 200 only
  when eta, the tail tau_g beyond order K_g, and the window leakage are all
  below about 4e-4 to 6e-4 of the weakest generator amplitude (section 7.3).
- Open (section 9): an explicit formula for the tilt-derivative floor over
  the prior; removing the leakage floor Omega_bar_1(delta_g) S_g by a joint
  lattice fit (needs a lower bound on the smallest singular value of the
  confluent matrix [E, (t - t_c) E], not proved here).

The theorem is stated for general P. Nothing in it depends on P except the
number of lattice lines; section 8 gives the P = 3 form.

## 1. Setting

Record. Samples t_k = k/f_s, k = 0, ..., K - 1 (standard: f_s = 20 Hz,
K = 200). The data are complex numbers y_k = x^obs_k + i y^obs_k. A system
theta is compatible with the record at allowance eta if |Re(y_k -
z_k(theta))| <= eta and |Im(y_k - z_k(theta))| <= eta for all k, where
z_k(theta) is the complex model scan. Then e_k := y_k - z_k(theta) satisfies
|e_k| <= sqrt(2) eta.

Lines. As in the theory note (section 2.3) and D (section 0): Z = G_x + i G_y
is the complex torus function, gamma in T^P, with Fourier coefficients
zeta_m, m in Z^P. For an admissible system (no total internal reflection on
its torus) Z is real analytic on T^P, so sum_m |zeta_m| < infinity. The scan
is

    z_k(theta) = Z(ay + omega t_k) = sum_m c_m exp(2 pi i f_m t_k),
    f_m = m . N (Hz),   c_m = zeta_m exp(i m . ay),   |c_m| = |zeta_m|.

The generator of rotor i is the line m = e_i, at frequency f_(e_i) = N_i.
dist(u) denotes the circular distance of a frequency u to f_s Z, a number in
[0, f_s/2]. Speeds satisfy |N_i| <= N_max = 3.5 Hz (prior box).

Regime constants of a system theta (all explicit, all used below):

- (C1) theta is admissible, so the expansion above holds.
- (C2) Tilt-derivative floor. With H_x, H_y as in the theory note section 1
  (position as a function of the tilt sines s = (A_j cos gamma_j) and
  c = (A_j sin gamma_j)), dH_x/ds_i >= g_i^x > 0 and dH_y/dc_i >= g_i^y > 0 on
  the tilt box prod_j [-|A_j|, |A_j|]. This is the class T of Theorem T with a
  positive margin; g is declared, not derived (section 9).
- (C3) A_i != 0 for all i.
- (C4) Separation and isolation. Two lattice sets Lambda_A = {m : |m|_1 <=
  K_A} and Lambda_g = {m : |m|_1 <= K_g}, 1 <= K_A <= K_g. Separation:
  dist(f_m - f_m') >= delta_A for all m != m' in Lambda_A (m = 0 included).
  By B Proposition 2 this is: dist(d . N) >= delta_A for every d with
  0 < |d|_1 <= 2 K_A. Isolation: dist(f_m - N_i) >= delta_g for every i and
  every m in Lambda_g \ {0, e_i}.
- (C5) Coefficient sums: S_A = sum over Lambda_A \ {0} of |zeta_m|, tau_A =
  sum over m not in Lambda_A of |zeta_m|, and S_g, tau_g the same for
  Lambda_g. Every statement below remains true with any upper bounds in place
  of these four numbers, and all radii increase with them.

Derived: a_i = |zeta_(e_i)|, mu_i as in Lemma 1, a_min = min_i a_i,
a_max = max_i a_i, mu_min = min_i mu_i.

## 2. Lemma 1 (Lemma D with explicit constants)

**Lemma 1.** Let theta satisfy (C1) to (C3) and put kappa = 1/2 - 1/pi and
mu_i = |A_i| min(kappa (g_i^x + g_i^y), g_i^x, g_i^y). Then for every i:

(a) zeta_(e_i) is real, has the sign of A_i, and a_i = |zeta_(e_i)| >=
|A_i| (g_i^x + g_i^y)/2;

(b) every m in Z^P with m_i != 0 and m != e_i satisfies |zeta_m| <= a_i - mu_i.

Consequently every m != 0 that is not one of e_1, ..., e_P satisfies
|zeta_m| <= a_j - mu_j for every j with m_j != 0, and |zeta_m| <= a_max for
every m != 0.

Proof. Expansions. H_x depends on gamma only through cos gamma_j, so G_x is
even in each gamma_j and G_x = sum over n in N^P of alpha_n prod_j cos(n_j
gamma_j), with alpha_n = 2^(q(n)) < G_x prod_j cos(n_j gamma_j) >, where <.>
is the torus average and q(n) the number of nonzero n_j. Expanding each
cosine into two exponentials, the coefficient of exp(i m . gamma) in G_x is
zeta^x_m = 2^(-q(m)) alpha_|m|, with |m| = (|m_1|, ..., |m_P|). For the y axis,
G_y(gamma) = H_y(A_1 sin gamma_1, ...) = G~(gamma - (pi/2)(1, ..., 1)) with
G~(gamma) = H_y(A_1 cos gamma_1, ...) = sum_n b_n prod_j cos(n_j gamma_j), so
zeta^y_m = 2^(-q(m)) b_|m| exp(-i (pi/2) sum_j m_j). Hence zeta_m = zeta^x_m +
i zeta^y_m satisfies

    |zeta_m| <= 2^(-q(m)) (|alpha_|m|| + |b_|m||),
    zeta_(e_i) = (alpha_(e_i) + b_(e_i))/2,   zeta_(-e_i) = (alpha_(e_i) - b_(e_i))/2.

Integration by parts. Let n in N^P with n_i >= 1. Write h(gamma) =
dH_x/ds_i evaluated at s = (A_j cos gamma_j), so that dG_x/dgamma_i = -A_i
h sin gamma_i. Integrating by parts in gamma_i over one period (no boundary
term),

    int G_x cos(n_i gamma_i) dgamma_i = (A_i/n_i) int h sin(gamma_i) sin(n_i gamma_i) dgamma_i,

so alpha_n = 2^q (A_i/n_i) < h sin(gamma_i) sin(n_i gamma_i) prod_(j != i)
cos(n_j gamma_j) >. The same holds for b_n with h~ = dH_y/dc_i evaluated at
c = (A_j cos gamma_j) (the y axis in the shifted coordinates of G~), and
h >= g_i^x, h~ >= g_i^y by (C2).

(a) For n = e_i: alpha_(e_i) = 2 A_i < h sin^2 gamma_i >, which has the sign
of A_i and modulus at least 2 |A_i| g_i^x <sin^2 gamma_i> = |A_i| g_i^x;
likewise b_(e_i). So zeta_(e_i) = (alpha_(e_i) + b_(e_i))/2 is real with the
sign of A_i and a_i = |A_i| (< h sin^2 gamma_i > + < h~ sin^2 gamma_i >) >=
|A_i| (g_i^x + g_i^y)/2.

(b) Put, for n = |m|,

    phi_n(gamma) = |sin gamma_i| |sin(n_i gamma_i)| / n_i * prod_(j != i) |cos(n_j gamma_j)|.

Then |alpha_n| <= 2^q |A_i| < h phi_n > and |b_n| <= 2^q |A_i| < h~ phi_n >,
so |zeta_m| <= |A_i| (< h phi_n > + < h~ phi_n >). Since |sin(k x)| <= k |sin x|
for integers k >= 1 (induction on k with sin((k+1)x) = sin(kx) cos x +
cos(kx) sin x), 0 <= phi_n <= sin^2 gamma_i pointwise. Therefore

    a_i - |zeta_m| >= |A_i| < (h + h~)(sin^2 gamma_i - phi_n) >
                   >= |A_i| (g_i^x + g_i^y) (1/2 - < phi_n >).

The average factorizes: < phi_n > = (< |sin g| |sin(n_i g)| >/n_i) (2/pi)^(q-1),
using < |cos(k g)| > = 2/pi for k >= 1. If n_i = 1 and q >= 2 (m != +-e_i
with m_i = +-1), < phi_n > = (1/2)(2/pi)^(q-1) <= 1/pi. If n_i >= 2, by
Cauchy-Schwarz < |sin g| |sin(n_i g)| > <= 1/2, so < phi_n > <= 1/(2 n_i) <=
1/4 (exact values for n_i = 2..6 are 2/(3 pi), sqrt(3)/(4 pi), ..., all
below 1/4; script, part 1). In both cases 1/2 - < phi_n > >= 1/2 - 1/pi =
kappa, so a_i - |zeta_m| >= kappa |A_i| (g_i^x + g_i^y) >= mu_i.

The remaining vector is m = -e_i: a_i - |zeta_(-e_i)| = (|alpha_(e_i)| +
|b_(e_i)|)/2 - ||alpha_(e_i)| - |b_(e_i)||/2 = min(|alpha_(e_i)|, |b_(e_i)|) >=
|A_i| min(g_i^x, g_i^y) >= mu_i, using that alpha_(e_i) and b_(e_i) have the
same sign.

The consequences: if m != 0 is not a generator, pick any j with m_j != 0;
m != e_j, so (b) applies with i = j. Every m != 0 has some m_j != 0, so
|zeta_m| <= a_j <= a_max. QED.

Remarks. (i) This is Lemma D of the theory note, section 2.3, with the
margin stated for all lines including -e_i. The one-line summary in BRIEF.md
section 2 ("explicit margin 0.1817 |A_i| (g_x + g_y)") omits the case
m = -e_i, whose margin is |A_i| min(g_x, g_y); it is smaller than 0.1817
|A_i| (g_x + g_y) when min(g_x, g_y) < 0.222 max(g_x, g_y). The theory note
itself states both. (ii) Class form: if |A_i| >= A_min and g_i^x, g_i^y >=
g_min, then a_i >= A_min g_min and mu_i >= (1 - 2/pi) A_min g_min =
0.3634 A_min g_min, because min(2 kappa g, g) = 2 kappa g.

## 3. The window

Parameters: integers p >= 1, M >= 2, k_0 >= 0 with k_0 + p (M - 1) <= K - 1.
The window w is the p-fold convolution of the normalized box (1/M, ..., 1/M)
of length M, placed on the samples k_0, ..., k_0 + p (M - 1). It satisfies
w_k >= 0, sum_k w_k = 1, and it is symmetric about k_c = k_0 + p (M - 1)/2.
Put t_c = k_c/f_s and

    W(nu) = sum_k w_k exp(2 pi i nu (t_k - t_c)),
    mu_j = sum_k w_k |t_k - t_c|^j   (seconds^j).

For K = 200 the choices p = 2, 3, 4, 6, 8 with M = 100, 67, 50, 34, 25 and
k_0 = 0, 0, 1, 0, 3 all have k_c = 99, t_c = 4.95 s.

**Lemma 2.** (a) W(nu) = D_M(nu)^p with D_M(nu) = sin(pi M nu/f_s)/(M sin(pi
nu/f_s)) (value +-1 on f_s Z by continuity). W is real and even, |W| <= 1,
and |W(nu)|, |W'(nu)| depend only on dist(nu).
(b) mu_2 = p (M^2 - 1)/(12 f_s^2), mu_4 = [3 p^2 (M^2 - 1)^2/144 - p (M^4 -
1)/120]/f_s^4, and mu_1 <= mu_2^(1/2).
(c) For all real nu: |W'(nu)| <= 2 pi mu_1 and W(nu) >= 1 - 2 pi^2 nu^2 mu_2.
For nu >= 0: -W'(nu) >= 4 pi^2 nu (mu_2 - (2 pi^2 nu^2/3) mu_4), and W' is
odd.

Proof. (a) The box centred at (M - 1)/2 has transform (1/M) sum_(j=0)^(M-1)
exp(2 pi i nu (j - (M-1)/2)/f_s) = D_M(nu) (geometric sum). Convolution of
sequences multiplies transforms and adds centres, so the centred transform of
w is D_M^p (identity checked as rational functions of z = exp(i pi nu/f_s)
for small p, M in the script). D_M is real and even and |D_M| <= 1 by the
triangle inequality. From sin(x + pi M) = (-1)^M sin x and sin(x + pi) =
-sin x, D_M(nu + f_s) = (-1)^(M+1) D_M(nu), so |W| and |W'| are f_s-periodic
and even. (b) Under the weights w, (t_k - t_c) f_s is the sum of p
independent variables uniform on {-(M-1)/2, ..., (M-1)/2}, each with
variance (M^2 - 1)/12 and fourth cumulant -(M^4 - 1)/120. Cumulants add, so
the variance is p (M^2 - 1)/12 and the fourth central moment is 3 (variance)^2
+ p (-(M^4 - 1)/120). The closed forms are also checked by exact rational
convolution for nine (p, M), including all windows used here. mu_1 <=
mu_2^(1/2) is Cauchy-Schwarz with sum w = 1. (c) Write s_k = t_k - t_c. By
symmetry W(nu) = sum w_k cos(2 pi nu s_k) >= sum w_k (1 - 2 pi^2 nu^2 s_k^2).
W'(nu) = -2 pi sum w_k s_k sin(2 pi nu s_k), so |W'| <= 2 pi mu_1, W' is odd,
and for nu >= 0, s sin(2 pi nu s) = |s| sin(2 pi nu |s|) >= |s| (2 pi nu |s| -
(2 pi nu |s|)^3/6) because sin x >= x - x^3/6 for x >= 0. Summing gives the
bound. QED.

Define, for 0 < d <= f_s/2, x_d = pi d/f_s and u_d = 1/(M sin x_d), and

    Omega_bar(d)   = max(D_M(d), 1/(M sin(pi/M)))^p     if d <= f_s/M,
                   = u_d^p                              if d >= f_s/M,
    Omega_bar_1(d) = min( 2 pi mu_1, (p pi M/f_s) min(1, u_d)^(p-1) u_d (1 + u_d) ).

**Lemma 3.** sup over dist(nu) >= d of |W(nu)| is at most Omega_bar(d), and
sup over dist(nu) >= d of |W'(nu)| is at most Omega_bar_1(d). Both bounds are
nonincreasing in d.

Proof. Let x = pi dist(nu)/f_s in (0, pi/2], so |D_M(nu)| = |sin(Mx)|/(M sin
x) <= 1/(M sin x). With g(x) = M cos(Mx) sin x - sin(Mx) cos x one has
dD_M/dx = g(x)/(M sin^2 x) and g'(x) = (1 - M^2) sin(Mx) sin x (both checked
symbolically). On [0, pi/M], g(0) = 0 and g' <= 0, so D_M is positive and
decreasing in x there. If d <= f_s/M: for x in [x_d, pi/M], |D_M| <= D_M(d);
for x >= pi/M, |D_M| <= 1/(M sin x) <= 1/(M sin(pi/M)). If d >= f_s/M:
|D_M| <= 1/(M sin x) <= u_d. Raising to the power p gives the first claim.
For the derivative, |g(x)| <= M sin x + 1, so |dD_M/dnu| = (pi/f_s)|g|/(M
sin^2 x) <= (pi M/f_s)(u + u^2) with u = 1/(M sin x) <= u_d, and |D_M| <=
min(1, u); hence |W'| = p |D_M|^(p-1) |dD_M/dnu| <= (p pi M/f_s) min(1,
u_d)^(p-1) u_d (1 + u_d). The bound 2 pi mu_1 is Lemma 2(c). Monotonicity:
D_M(d) decreases on (0, f_s/M], u_d decreases on (0, f_s/2], and the two
branches of Omega_bar agree at d = f_s/M (D_M(f_s/M) = 0 and u = 1/(M
sin(pi/M)) there). QED.

## 4. The windowed transform of the record and its leakage

From the data alone define, for real f,

    Y(f) = sum_k w_k y_k exp(-2 pi i f (t_k - t_c)),     Y~(f) = Y(f) - Y(0) W(f).

Subtracting Y(0) W(f) removes the mean line exactly (Lemma 4); this matters
because the mean position can be much larger than every generator.

**Lemma 4 (representation).** Let theta be compatible with the record and
e_k = y_k - z_k(theta). Then

    Y~(f) = sum_(m != 0) c~_m [ W(f_m - f) - W(f_m) W(f) ] + E(f) - E(0) W(f),

with c~_m = c_m exp(2 pi i f_m t_c), |c~_m| = |zeta_m|, E(f) = sum_k w_k e_k
exp(-2 pi i f (t_k - t_c)), |E(f)| <= sqrt(2) eta and |E'(f)| <= 2 pi mu_1
sqrt(2) eta. The series and its termwise derivative converge uniformly in f.

Proof. exp(2 pi i f_m t_k) exp(-2 pi i f (t_k - t_c)) = exp(2 pi i f_m t_c)
exp(2 pi i (f_m - f)(t_k - t_c)). Summing against w_k (the sum over m is
absolutely convergent because sum |zeta_m| < infinity and |W|, |W'| are
bounded) gives Y(f) = sum_m c~_m W(f_m - f) + E(f) and Y(0) = sum_m c~_m
W(f_m) + E(0). The term m = 0 of Y~ is c~_0 (W(-f) - W(0) W(f)) = 0 because
W is even and W(0) = 1. The bounds on E follow from sum w_k = 1, |e_k| <=
sqrt(2) eta and sum w_k 2 pi |t_k - t_c| = 2 pi mu_1. QED.

**Lemma 5 (global leakage).** Let theta satisfy (C4), (C5) and be compatible
with the record. Let d_0 > 0 and let f satisfy dist(f) >= d_0. Let m* be a
vector of Lambda_A \ {0} that minimizes dist(f_m - f) over Lambda_A \ {0}.
Then

    | Y~(f) - c~_(m*) W(f_(m*) - f) | <= l_A(d_0) :=
        Omega_bar(delta_A/2) S_A + tau_A + Omega_bar(d_0) (Omega_bar(delta_A) S_A + tau_A)
        + sqrt(2) eta (1 + Omega_bar(d_0)).

Proof. Subtract the term c~_(m*) W(f_(m*) - f) from the representation of
Lemma 4 and bound the rest in four groups. (i) m in Lambda_A \ {0, m*}: if
dist(f_m - f) < delta_A/2 then dist(f_(m*) - f) <= dist(f_m - f) < delta_A/2
and dist(f_m - f_(m*)) < delta_A, contradicting (C4); so |W(f_m - f)| <=
Omega_bar(delta_A/2) (Lemma 3) and the group is at most Omega_bar(delta_A/2)
S_A. (ii) m not in Lambda_A: |W| <= 1, total at most tau_A. (iii) The
products c~_m W(f_m) W(f) for all m != 0 (including m*): |W(f)| <=
Omega_bar(d_0); for m in Lambda_A \ {0}, dist(f_m) = dist(f_m - f_0) >=
delta_A, so |W(f_m)| <= Omega_bar(delta_A); for m outside Lambda_A, |W(f_m)|
<= 1. (iv) The noise terms, by Lemma 4. QED.

**Lemma 6 (local leakage near a generator).** Let theta satisfy (C4), (C5)
and be compatible with the record. Let 0 < rho < min(delta_A, delta_g) and
|f - N_i| <= rho. Write Y~(f) = c~_(e_i) W(N_i - f) + R_i(f). Then |R_i(f)|
<= l_i(rho) and |R_i'(f)| <= l'_i(rho), where

    l_i(rho)  = Omega_bar(delta_g - rho) S_g + tau_g + Omega_bar(delta_A - rho) (Omega_bar(delta_A) S_A + tau_A)
                + sqrt(2) eta (1 + Omega_bar(delta_A - rho)),
    l'_i(rho) = Omega_bar_1(delta_g - rho) S_g + 2 pi mu_1 tau_g
                + Omega_bar_1(delta_A - rho) (Omega_bar(delta_A) S_A + tau_A)
                + sqrt(2) eta (2 pi mu_1 + Omega_bar_1(delta_A - rho)).

Both are nondecreasing in rho. (The index i enters only through the rotor
whose generator is removed; with class constants the bounds are the same for
all i.)

Proof. R_i(f) = sum over Lambda_g \ {0, e_i} of c~_m W(f_m - f) + sum over
m not in Lambda_g of c~_m W(f_m - f) - W(f) sum_(m != 0) c~_m W(f_m) + E(f) -
E(0) W(f). For m in Lambda_g \ {0, e_i}, dist(f_m - f) >= dist(f_m - N_i) -
|f - N_i| >= delta_g - rho, so |W(f_m - f)| <= Omega_bar(delta_g - rho) and
|W'(f_m - f)| <= Omega_bar_1(delta_g - rho). Lines outside Lambda_g: |W| <=
1, |W'| <= 2 pi mu_1. dist(N_i) >= delta_A because e_i and 0 are both in
Lambda_A, so dist(f) >= delta_A - rho, |W(f)| <= Omega_bar(delta_A - rho),
|W'(f)| <= Omega_bar_1(delta_A - rho). The sum sum_(m != 0) |zeta_m| |W(f_m)|
is at most Omega_bar(delta_A) S_A + tau_A as in Lemma 5. The noise terms are
bounded by Lemma 4. Differentiating termwise (Lemma 4, uniform convergence)
and using d/df W(f_m - f) = -W'(f_m - f) gives the bound on R_i'. Monotonicity
in rho follows from Lemma 3. QED.

## 5. Theorem A (finite-window rotor rule)

The rule. It uses only the data, the window, an exclusion radius rho_x > 0
and the order K_A. For s = 1, ..., P:

    S_s = { f in [-f_s/2, f_s/2) : dist(f - sum_(t<s) k_t f_hat_t) >= rho_x
            for every integer vector (k_1, ..., k_(s-1)) with sum_t |k_t| <= K_A },
    f_hat_s = any maximizer of |Y~| over S_s,
    N_hat_s = f_hat_s,   psi_hat_s = arg Y~(f_hat_s),
    phi_hat_s = psi_hat_s - 2 pi f_hat_s t_c (mod 2 pi),   a_hat_s = |Y~(f_hat_s)|.

For s = 1 the only centre is 0, so S_1 = {dist(f) >= rho_x} removes a
neighbourhood of the mean line. S_s is closed and |Y~| is continuous, so a
maximizer exists when S_s is not empty (it contains N_j below). This is the
finite-window form of Proposition 2.4 of the theory note: largest line, then
largest line outside the lattice generated so far, with the lattice cut at
order K_A and each of its points replaced by a neighbourhood of radius rho_x.

Radii. For rho' > 0 put W_lo(rho') = 1 - 2 pi^2 rho'^2 mu_2, beta(rho') =
4 pi^2 (mu_2 - (2 pi^2 rho'^2/3) mu_4), and

    r_i(rho') = l'_i(rho') (a_i W_lo(rho') + l_i(rho')) / ( beta(rho') a_i (a_i W_lo(rho') - l_i(rho')) ).

For a coarse radius rho put r_i^(1) = r_i(rho), rho_2,i = min(rho, r_i^(1)),
r_i^(2) = r_i(rho_2,i), r_max = max_i r_i^(1), and

    e_i^c = arcsin( l_i(rho_2,i) / (a_i W_lo(rho_2,i)) ),     e_i^0 = e_i^c + 2 pi t_c r_i^(2).

Hypotheses on theta (every quantity is a regime constant or a choice).

- (A0) theta satisfies (C1) to (C5), and N_max + rho < f_s/2.
- (A1) The window lies in the record: k_0 + p (M - 1) <= K - 1.
- (A2) 0 < rho < min(delta_A, delta_g), beta(rho) > 0, W_lo(rho) > 0, and
  l_i(rho) < a_i W_lo(rho) for every i.
- (A3) 2 l_A(rho_x) < mu_min.
- (A4) 2 l_A(rho_x) < a_min (1 - Omega_bar(rho)).
- (A5) rho_x + rho <= delta_A; and for P >= 2 also rho_x > K_A r_max,
  K_A r_max + rho_x + rho <= delta_A, and
  a_max Omega_bar(rho_x - K_A r_max) + 2 l_A(rho_x) < a_min.

**Theorem A.** Let theta satisfy (A0) to (A5) and be compatible with the
record at allowance eta. Then for every choice of maximizers there is a
bijection s -> i_s of {1, ..., P} such that for every s:

1. (signed speed) |N_hat_s - N_(i_s)| <= r^(2)_(i_s) <= r^(1)_(i_s) < rho;
2. (phase at the window centre) psi_hat_s is within e^c_(i_s) of
   ay_(i_s) + 2 pi N_(i_s) t_c + pi [A_(i_s) < 0], modulo 2 pi;
3. (phase at t = 0) phi_hat_s is within e^0_(i_s) of ay_(i_s) + pi [A_(i_s) < 0],
   modulo 2 pi. If moreover |ay_i| <= ay_max for all i with ay_max + e^0_i <
   pi/2, then A_(i_s) > 0 exactly when phi_hat_s is within ay_max + e^0_(i_s)
   of 0, and ay_(i_s) lies in the arc of half-width e^0_(i_s) around phi_hat_s
   (if A_(i_s) > 0) or around phi_hat_s - pi (if A_(i_s) < 0);
4. (amplitude) with rho_2 = rho_2,(i_s):
   a_hat_s - l_(i_s)(rho_2) <= a_(i_s) <= (a_hat_s + l_(i_s)(rho_2)) / W_lo(rho_2).

The prior box |ay| <= 18 degrees gives ay_max = pi/10.

Proof. Induction on s. Suppose f_hat_t, t < s, satisfy |f_hat_t - N_(i_t)| <=
r^(1)_(i_t) <= r_max with distinct i_t. Let U be the set of rotors not among
i_1, ..., i_(s-1). For an integer vector k = (k_1, ..., k_(s-1)) with
sum |k_t| <= K_A put C_k = sum_t k_t f_hat_t and m(k) = sum_t k_t e_(i_t).
Then m(k) is in Lambda_A, f_(m(k)) = sum_t k_t N_(i_t), and
dist(C_k - f_(m(k))) <= sum_t |k_t| r_max <= K_A r_max.

Step 1 (the unpicked generators lie deep in S_s). Let j in U and let f
satisfy dist(f - N_j) <= rho. For every k, e_j and m(k) are distinct elements
of Lambda_A, so dist(f - C_k) >= dist(N_j - f_(m(k))) - K_A r_max - rho >=
delta_A - K_A r_max - rho >= rho_x by (A5). (For s = 1 the only centre is 0
and dist(f) >= dist(N_j) - rho >= delta_A - rho >= rho_x.) If dist(f - N_j) <
rho the inequalities are strict, so such f are interior points of S_s.

Step 2 (lower bound for the maximum). Let j* in U maximize a_j over U. By
Step 1, N_(j*) is in S_s and dist(N_(j*)) >= rho_x. In Lemma 5 at f = N_(j*)
with d_0 = rho_x, the nearest line of Lambda_A \ {0} is e_(j*) (distance 0,
unique by (C4)). Hence |Y~(N_(j*)) - c~_(e_(j*)) W(0)| <= l_A(rho_x), and
|Y~(f_hat_s)| >= |Y~(N_(j*))| >= a_(j*) - l_A(rho_x). Below l_A means
l_A(rho_x).

Step 3 (where the maximizer is). Let f = f_hat_s. It lies in S_s, so
dist(f) >= rho_x (centre k = 0), and Lemma 5 applies: with m* the nearest
line of Lambda_A \ {0},

    |Y~(f)| <= |zeta_(m*)| |W(f_(m*) - f)| + l_A.

Four cases exhaust the possibilities for m*.
(a) m* is supported on picked rotors. Then m* = m(k) with k its restriction
(|k|_1 = |m*|_1 <= K_A), and dist(f_(m*) - f) >= dist(C_k - f) - K_A r_max >=
rho_x - K_A r_max. So |Y~(f)| <= a_max Omega_bar(rho_x - K_A r_max) + l_A <
a_min - l_A <= a_(j*) - l_A, by Lemma 1 (|zeta_(m*)| <= a_max) and (A5). This
contradicts Step 2. (For s = 1 this case is empty.)
(b) m* = e_j with j in U and dist(f - N_j) >= rho. Then |Y~(f)| <= a_j
Omega_bar(rho) + l_A <= a_(j*) Omega_bar(rho) + l_A < a_(j*) - l_A, by (A4)
and a_(j*) >= a_min. Contradiction.
(c) m* is not supported on picked rotors and is not a generator of U. Then
m*_j != 0 for some j in U and m* != e_j, so Lemma 1 gives |zeta_(m*)| <= a_j -
mu_j and |Y~(f)| <= a_(j*) - mu_min + l_A < a_(j*) - l_A by (A3).
Contradiction.
(d) m* = e_j with j in U and dist(f - N_j) < rho. This is the only case left.
Put i_s = j. It is new, so after P stages s -> i_s is a bijection.

Step 4 (fine radius). By Step 1, f_hat_s is an interior point of S_s. As a
real number f_hat_s is in [-f_s/2, f_s/2), N_j is in [-N_max, N_max], their
circular distance is below rho and N_max + rho < f_s/2 (A0), so nu := N_j -
f_hat_s is real with |nu| < rho. By Step 2 and (A3), |Y~(f_hat_s)| > 0, so
|Y~|^2 is differentiable at f_hat_s and, at an interior maximum, its derivative
vanishes: Re(conj(Y~) Y~') = 0 at f_hat_s. By Lemma 6, Y~ = u W(nu) + R and
Y~' = -u W'(nu) + R', with u = c~_(e_j), |u| = a_j, |R| <= l_j(rho),
|R'| <= l'_j(rho), and W, W' real. Expanding the vanishing real part,

    a_j^2 W W' + W' Re(conj(R) u) = W Re(conj(u) R') + Re(conj(R) R'),

so |W'(nu)| a_j (a_j W(nu) - |R|) <= |R'| (a_j W(nu) + |R|). By Lemma 2(c)
W(nu) >= W_lo(rho), and by (A2) a_j W_lo(rho) > l_j(rho) >= |R|. The function
(x + y)/(x - y) decreases in x > y and increases in y, so

    |W'(nu)| <= l'_j(rho) (a_j W_lo(rho) + l_j(rho)) / ( a_j (a_j W_lo(rho) - l_j(rho)) ).

By Lemma 2(c) and |nu| <= rho, |W'(nu)| >= 4 pi^2 |nu| (mu_2 - (2 pi^2 rho^2/3)
mu_4) = beta(rho) |nu|, with beta(rho) > 0 by (A2). Hence |nu| <= r_j(rho) =
r_j^(1). Now |nu| <= rho_2 = min(rho, r_j^(1)). Since l_j, l'_j are
nondecreasing and W_lo, beta nonincreasing in the radius, (A2) holds at rho_2,
and the same argument gives |nu| <= r_j(rho_2) = r_j^(2). This is claim 1 and
completes the induction.

Step 5 (phases). At f_hat_s, Y~ = u W(nu) + R with W(nu) >= W_lo(rho_2) > 0 and
|R| <= l_j(rho_2) < a_j W_lo(rho_2) (Lemma 6 at radius rho_2 >= |nu|), and
u = c~_(e_j) = zeta_(e_j) exp(i (ay_j + 2 pi N_j t_c)) with zeta_(e_j) =
sgn(A_j) a_j (Lemma 1(a)). For complex U != 0 and |R| < |U|, the angle between
U + R and U is at most arcsin(|R|/|U|), because U + R lies in the disc of
radius |R| about U. Hence psi_hat_s = ay_j + 2 pi N_j t_c + pi [A_j < 0] + psi
with |psi| <= e^c_j: claim 2. Then phi_hat_s = psi_hat_s - 2 pi f_hat_s t_c =
ay_j + pi [A_j < 0] + 2 pi nu t_c + psi, and |2 pi nu t_c| <= 2 pi t_c r_j^(2):
the first part of claim 3. If A_j > 0, phi_hat_s is within ay_max + e^0_j of
0; if A_j < 0 it is within ay_max + e^0_j of pi, hence at distance at least
pi - ay_max - e^0_j > ay_max + e^0_j from 0, because ay_max + e^0_j < pi/2.
This reads the sign, and the arc for ay_j follows.

Step 6 (amplitude). |Y~(f_hat_s)| lies between a_j W(nu) - l_j(rho_2) and
a_j + l_j(rho_2), with W(nu) >= W_lo(rho_2). Solve for a_j. QED.

Remarks. (i) Claim 2 has no speed-error term: the window measures the phase
at its centre t_c. A downstream step that parametrizes the rotor by (N_i,
psi_i = ay_i + 2 pi N_i t_c), that is with time origin t_c, uses the phase
error e^c and the lever arm max_k |t_k - t_c| = 5.0 s (K = 200) instead of
e^0 and T_K = 9.95 s; see section 7.4. (ii) The theorem says nothing about
which prism of the chain carries which rotor; that is the chain-position step
(theory note section 2.4, target G). (iii) Every maximizer satisfies the
conclusions, so the result does not depend on how ties are broken.

## 6. Confinement of all compatible systems of a class

Class constants. Let C be a set of systems, and suppose there are numbers,
valid for every member of C: A_min > 0 and g_min > 0 with |A_i| >= A_min and
g_i^x, g_i^y >= g_min; an upper bound a^* >= max_i a_i (a^* = S_A-bar is
always valid, since a_i <= S_A); upper bounds S_A-bar, tau_A-bar, S_g-bar,
tau_g-bar for the four sums of (C5); separations delta_A, delta_g for which
(C4) holds; and |N_i| <= N_max. Put a_* = A_min g_min and mu_* = (1 - 2/pi)
A_min g_min (Lemma 1, remark (ii)), and define l_A-bar, l-bar(rho'),
l'-bar(rho') by the formulas of Lemmas 5 and 6 with the barred sums, and

    r-bar(rho') = l'-bar(rho') (a_* W_lo(rho') + l-bar(rho')) / ( beta(rho') a_* (a_* W_lo(rho') - l-bar(rho')) ),

r-bar^(1) = r-bar(rho), rho_2-bar = min(rho, r-bar^(1)), r-bar^(2) =
r-bar(rho_2-bar), e-bar^c = arcsin(l-bar(rho_2-bar)/(a_* W_lo(rho_2-bar))),
e-bar^0 = e-bar^c + 2 pi t_c r-bar^(2).

**Corollary A.** Suppose (A0) to (A5) hold with a_min, mu_min, a_max, r_max,
l_A, l_i, l'_i replaced by a_*, mu_*, a^*, r-bar^(1), l_A-bar, l-bar, l'-bar.
Then every theta in C that is compatible with the record satisfies the four
conclusions of Theorem A with the radii r-bar^(2), e-bar^c, e-bar^0 and
amplitude bounds in terms of l-bar. In particular, if theta and theta' in C
are both compatible with the same record, and s -> i_s, s -> i'_s are their
stage bijections, then for every s

    |N_(i_s) - N'_(i'_s)| <= 2 r-bar^(2),   sgn A_(i_s) = sgn A'_(i'_s),
    |ay_(i_s) - ay'_(i'_s)| <= 2 e-bar^0,
    |(ay_(i_s) + 2 pi N_(i_s) t_c) - (ay'_(i'_s) + 2 pi N'_(i'_s) t_c)| <= 2 e-bar^c (mod 2 pi),

(the last two under the phase-box hypothesis of claim 3), and the computed
values N_hat_s, phi_hat_s, psi_hat_s lie within r-bar^(2), e-bar^0, e-bar^c of
the corresponding rotor of every such system.

Proof. For theta in C: a_i >= a_*, mu_i >= mu_*, a_max <= a^*, and the sums of
(C5) are below the barred ones, so l_A <= l_A-bar, l_i <= l-bar, l'_i <=
l'-bar at every radius (all three are increasing in the sums). r_i(rho') is
increasing in l_i and l'_i and decreasing in a_i (each factor of
l' (a W + l)/(beta a (a W - l)) is), so r_i^(1) <= r-bar^(1), r_i^(2) <=
r-bar^(2) (using also that r_i is nondecreasing in the radius), and e_i^c <=
e-bar^c, e_i^0 <= e-bar^0. Omega_bar is nonincreasing, so a_max Omega_bar(rho_x -
K_A r_max) <= a^* Omega_bar(rho_x - K_A r-bar^(1)). Hence the barred
hypotheses imply (A0) to (A5) for theta, and Theorem A applies. The
statements about two systems follow from the triangle inequality through
the common computed values; the stage index s refers to the same computed
f_hat_s for both. QED.

The corollary is the rotor part of confinement: the rotors of all compatible
systems of the class are in the computed intervals and arcs, and any two
compatible systems are paired rotor by rotor. It does not cover competitors
outside C (for example with a speed pair violating (C4), or a wedge below
A_min); see section 9.

**Proposition A2 (computable form).** Let xi, xi' >= 0. In the rule replace
"f_hat_s maximizes |Y~| over S_s" by: f_hat_s is in S_s,
|Y~(f_hat_s)| >= sup over S_s of |Y~| - xi, and |d|Y~|/df (f_hat_s)| <= xi'.
Then Theorem A and Corollary A hold with 2 l_A replaced by 2 l_A + xi in (A3),
(A4), (A5), and r_i(rho') replaced by

    r_i^xi(rho') = [ l'_i (a_i W_lo + l_i) + xi' (a_i + l_i) ] / ( beta a_i (a_i W_lo - l_i) )   (all at rho').

Both conditions are decided by a finite computation: Y~ and Y~' at a point are
finite trigonometric sums of the data (evaluated in interval arithmetic), and
for a grid of S_s (a finite union of closed intervals) with spacing h that
contains the endpoints, sup over S_s of |Y~| <= max over the grid of |Y~| +
2 pi mu_1 h max_k |y_k|, because |Y~'| <= |Y'| + |Y(0)| |W'| <= 4 pi mu_1
max_k |y_k|.

Proof. Step 2 of Theorem A now gives |Y~(f_hat_s)| >= a_(j*) - l_A - xi; the
contradictions in Step 3 need 2 l_A + xi in place of 2 l_A. In Step 4 the
interior-maximum condition is replaced by Re(conj(Y~) Y~') = |Y~| d|Y~|/df,
whose modulus is at most (a_j + l_j) xi'; carrying this term through the
displayed identity gives |W'(nu)| a_j (a_j W - |R|) <= |R'| (a_j W + |R|) +
(a_j + l_j) xi', hence the stated radius. Step 1 is not used for interiority
any more (the derivative of |Y~| exists at f_hat_s because Y~(f_hat_s) != 0).
The Lipschitz bound: |Y'(f)| <= 2 pi mu_1 max |y_k| and |W'| <= 2 pi mu_1,
|Y(0)| <= max |y_k|. QED.

**Proposition A3 (scale of the allowance term, one-line model).** Let t_m =
(K - 1)/(2 f_s) be the middle of the record, a > 0, f real, and 0 < delta <=
2 f_s eta / (pi a (K - 1)). Then the two one-line records a exp(2 pi i (f +-
delta/2)(t_k - t_m)) are both compatible, at allowance eta per axis, with
their average. At K = 200, f_s = 20 this is delta <= 0.0640 eta/a.

Proof. The two records differ at sample k by 2 a |sin(pi delta (t_k - t_m))|
<= 2 pi a delta |t_k - t_m| <= pi a delta (K - 1)/f_s, and each is within half
of that of the average, on each axis. QED.

So in a model with one line no rule confines the frequency to a radius below
0.032 eta/a at K = 200. The allowance coefficient of Theorem A (0.127 for
p = 4, 0.151 for p = 6; section 7) is within a factor 4 to 5 of this. This is
a statement about the one-line model; it is not proved here that such records
belong to the Risley class, so it is not a lower bound for the Risley problem.

## 7. Values of the constants

All numbers in this section are evaluations of the closed forms above by
`A_window_checks.py` (parts 2, 3, 3b) in interval arithmetic; each printed
bound is the upper end of an enclosure (lower end for W_lo and beta). They are
properties of the window and the record only. The class constants a_min,
mu_min, S, tau, eta enter linearly and are left as symbols.

### 7.1 Window constants

K = 200, f_s = 20 Hz, t_c = 4.95 s, beta evaluated at rho_2 = 0.01 Hz.
c_eta = sqrt(2) 2 pi mu_1/beta and c_tau = 2 pi mu_1/beta are the leading
coefficients of eta and tau_g in l'_i/beta.

| p | M | k_0 | mu_1 (s) | mu_2 (s^2) | beta (s^2) | c_eta | c_tau |
|---|---|---|---|---|---|---|---|
| 2 | 100 | 0 | 1.6665 | 4.16625 | 163.39 | 0.0907 | 0.0641 |
| 3 | 67 | 0 | 1.3607 | 2.80500 | 110.20 | 0.1098 | 0.0776 |
| 4 | 50 | 1 | 1.1664 | 2.08250 | 81.91 | 0.1266 | 0.0895 |
| 6 | 34 | 0 | 0.9669 | 1.44375 | 56.84 | 0.1512 | 0.1069 |
| 8 | 25 | 3 | 0.8188 | 1.04000 | 40.97 | 0.1776 | 0.1256 |

Leakage of a line at circular distance at least d (Omega_bar) and of its
derivative, divided by beta (Omega_bar_1/beta, the coefficient of S_g in the
speed radius when d = delta_g):

| p, M | Omega_bar(0.5) | Omega_bar(1) | Omega_bar(1.5) | O_1/beta (0.5) | O_1/beta (1) | O_1/beta (1.5) | O_1/beta (2) |
|---|---|---|---|---|---|---|---|
| 2, 100 | 1.62e-2 | 4.09e-3 | 1.84e-3 | 3.52e-3 | 8.36e-4 | 3.68e-4 | 2.08e-4 |
| 3, 67 | 6.88e-3 | 8.69e-4 | 2.61e-4 | 2.35e-3 | 2.73e-4 | 7.97e-5 | 3.38e-5 |
| 4, 50 | 4.22e-3 | 2.67e-4 | 5.39e-5 | 2.03e-3 | 1.16e-4 | 2.24e-5 | 7.17e-6 |
| 6, 34 | 1.05e-3 | 4.42e-5 | 4.00e-6 | 2.15e-3 | 2.96e-5 | 2.54e-6 | 4.59e-7 |
| 8, 25 | 2.42e-3 | 1.83e-5 | 7.43e-7 | 5.28e-3 | 1.76e-5 | 6.67e-7 | 6.83e-8 |

A steeper window (larger p) lowers the leakage floor and raises the
allowance coefficient; the choice is a trade-off decided by delta_g and
S_g/a_min.

K = 1600 (80 s), t_c = 39.95 s, beta at rho_2 = 0.00125 Hz, mu_1 bounded by
mu_2^(1/2):

| p, M | c_eta | c_tau | Omega_bar(0.25) | Omega_bar(0.5) | O_1/beta (0.25) | O_1/beta (0.5) |
|---|---|---|---|---|---|---|
| 4, 400 | 0.0196 | 0.0138 | 1.64e-5 | 1.03e-6 | 8.38e-7 | 5.10e-8 |
| 6, 267 | 0.0239 | 0.0169 | 7.54e-7 | 1.18e-8 | 5.92e-8 | 8.89e-10 |
| 8, 200 | 0.0276 | 0.0195 | 6.92e-8 | 2.72e-10 | 7.47e-9 | 2.77e-11 |

### 7.2 The rule conditions at K = 200

Choice: p = 4, M = 50, rho = 0.1 Hz, rho_x = 0.3 Hz, K_A = 2, delta_A =
delta_g = 1 Hz (13 lines of Lambda_A pairwise 1 Hz apart; this fits on the
20 Hz circle, 13 x 1 < 20). Then Omega_bar(rho) <= 0.6571, W_lo(rho) >= 0.5889,
beta(rho) >= 51.80, and

    l_A(rho_x) <= 4.225e-3 S_A + 1.0103 tau_A + 1.4288 eta.

(A3) and (A4) read

    8.45e-3 S_A + 2.021 tau_A + 2.858 eta < min( mu_min, 0.3429 a_min ),

and, if the first-pass radius r_max is at most 0.01 Hz (which (A2) and the
next formula make checkable), (A5) reads

    0.01834 a_max + 8.45e-3 S_A + 2.021 tau_A + 2.858 eta < a_min.

The first-pass radius at rho = 0.1 is r_i^(1) <= (l'_i/beta)(rho) (a_i W_lo +
l_i)/(a_i (a_i W_lo - l_i)) with

    l'_i(0.1)/beta(0.1) <= 2.812e-4 S_g + 0.1415 tau_g + 2.812e-4 tau_A + 0.2005 eta (+ 7.6e-8 S_A),
    l_i(0.1) <= 4.06e-4 S_g + tau_g + 4.06e-4 tau_A + 1.4148 eta (+ 1.1e-7 S_A).

With the steeper window p = 6, M = 34 and rho_x = 0.5 Hz: l_A(0.5) <= 1.049e-3
S_A + 1.0010 tau_A + 1.4157 eta, Omega_bar(0.1) <= 0.7500, and the exclusion
leakage Omega_bar(rho_x - K_A r_max) <= 1.049e-3 for r_max <= 0.01.

For p = 6 the conditions (A3), (A4) read 2.10e-3 S_A + 2.002 tau_A + 2.832
eta < min(mu_min, 0.25 a_min), and (A5) reads 1.05e-3 a_max + 2.10e-3 S_A +
2.002 tau_A + 2.832 eta < a_min.

In words: the rule selects the generators when twice the tail beyond order
K_A, about three times the allowance, and 0.2 to 0.9 percent of the
coefficient mass of Lambda_A together stay below the weakest dominance margin
mu_min (and below a quarter to a third of a_min). With the class form
mu_* = 0.3634 A_min g_min (Lemma 1) this is an explicit condition on the wedge
floor, the tilt-derivative floor, the tail tau_A (target C) and eta. The
weak-wedge class of the theory note section 3.1 is where it fails: there
mu_min is of the order of the tail.

### 7.3 Speed accuracy delivered, and B Proposition 4

After the second pass (rho_2 <= 0.01 Hz), with p = 6, M = 34, delta_A =
delta_g = 1 Hz:

    r^(2) <= F (3.15e-5 S_g + 0.1069 tau_g + 3.15e-5 tau_A + 0.1512 eta + 1.4e-9 S_A) / a,
    F = (a W_lo + l)/(a W_lo - l),   W_lo >= 0.99715,
    l <= 4.7e-5 S_g + tau_g + 4.7e-5 tau_A + 1.4143 eta,

with a = a_i (or a_* for the class). With delta_g = 1.5 Hz the coefficient of
S_g drops to 2.64e-6 (in l to 4.2e-6). With p = 4, M = 50 and delta_g = 1 Hz
the coefficients are 1.20e-4 S_g, 0.0895 tau_g, 0.1267 eta.

B Proposition 4 asks |N' - N|_2 <= 1/(512 sqrt(Q_P(Kmax))) to lose at most one
unit of sigma_min: 2.71e-4 Hz for P = 2, Kmax = 3, that is r^(2) <= 1.9e-4 Hz
per rotor. With p = 6, delta_g = 1 Hz a sufficient condition is

    3.15e-5 (S_g/a) + 0.1069 (tau_g/a) + 3.15e-5 (tau_A/a) + 0.1512 (eta/a) <= 1.89e-4 / F.

For instance S_g <= 3 a, tau_g <= 2e-4 a, tau_A <= 1e-2 a and eta <= 3e-4 a give
1.62e-4 and F <= 1.002, which meets it. With delta_g = 1.5 Hz, S_g <= 10 a,
tau_g <= 3e-4 a and eta <= 7e-4 a meet it. With p = 4 and delta_g = 1 Hz the
leakage term alone is 1.20e-4 S_g/a >= 2.4e-4 (since S_g >= 2 a for P = 2),
so that window cannot meet it. These are evaluations of the formula at stated
values of the constants, not statements about any system.

So the answer to B Proposition 4: at K = 200 the rotor step delivers the
speeds to r^(2), linear in eta and tau_g with coefficients about 0.15 and
0.11 per unit of the weakest generator amplitude, plus a window-leakage term.
The 1e-4 Hz level holds under (A0) to (A5) exactly when this formula is below
1.9e-4 Hz, which requires eta and tau_g below a few 1e-4 of a_min and
generator isolation delta_g of 1 Hz or more with a window of order p >= 6.
At K = 1600 (p = 6, M = 267, delta_A = delta_g = 0.5 Hz, rho = 0.0125,
rho_x = 0.1): r^(2) <= F (0.0239 eta + 0.0169 tau_g + 9e-10 S_g + 9e-10 tau_A)/a,
so eta <= 4e-3 a_min and tau_g <= 4e-3 a_min suffice (1.63e-4, F <= 1.02).

### 7.4 Interface with D Proposition 1.4 and J

D Proposition 1.4 takes (dN, dphi) with phases at t = 0: dN = r^(2) and
dphi = e^0 = e^c + 2 pi t_c r^(2) = e^c + 31.10 r^(2) at K = 200, with e^c =
arcsin(l/(a W_lo)), which to first order is (tau_g + 1.414 eta + 4.7e-5 S_g)/a
for p = 6, delta_g = 1 Hz. If D is run with time origin t_c (phases psi_i =
ay_i + 2 pi N_i t_c, Remark (i) of section 5), the proof of Proposition 1.4
goes through with t_k - t_c in place of t_k: its rotor term becomes 2 pi
max_k |t_k - t_c| dN S_1 = 2 pi (5.0 s) dN S_1 instead of 2 pi (9.95 s) dN S_1,
and dphi = e^c, without the 31.10 r^(2) term. For J step 1: Lambda_N(eta) =
r-bar^(2) and Lambda_phase(eta) = e-bar^0 (or e-bar^c at the window centre),
with the hypotheses (A0) to (A5) in class form (Corollary A), valid for eta
below the threshold that (A2) to (A5) impose.

## 8. P = 3

Theorem A, Corollary A and Propositions A2, A3 are stated and proved for any
P, so they hold for P = 3 as written. Lemma 1 has the same constant kappa for
every P (the bound < phi_n > <= 1/pi does not depend on the number of other
rotors). What changes with P is counting.

- Lines. Lambda_A has L_3(K_A) = (4 K_A^3 + 6 K_A^2 + 8 K_A + 3)/3 lines: 7,
  25, 63 for K_A = 1, 2, 3. Pairwise separation delta_A on the 20 Hz circle
  requires L delta_A <= f_s, so delta_A <= 2.86, 0.80, 0.32 Hz. K_A = 1 puts
  every second harmonic and every pair line into tau_A, which (A3) then asks
  to be below mu_min/2; K_A = 2 with delta_A <= 0.8 Hz is the usable case at
  K = 200.
- Exclusion at stage 3: centres k_1 f_hat_1 + k_2 f_hat_2 with |k_1| + |k_2| <=
  K_A, that is 2 K_A^2 + 2 K_A + 1 centres (13 for K_A = 2).
- Leakage at delta_A = 0.8 Hz (validated, part 3c): Omega_bar(0.4) <=
  1.34e-2, 1.03e-2, 3.83e-3, 2.71e-2 and Omega_bar(0.8) <= 1.69e-3, 6.48e-4,
  1.67e-4, 1.08e-4 for (p, M) = (3, 67), (4, 50), (6, 34), (8, 25). So the
  coefficient of S_A in 2 l_A is about 7.7e-3 for p = 6, against 2.1e-3 for
  P = 2 at delta_A = 1 Hz.
- Requirement of B Proposition 4 for P = 3: 1/(512 sqrt(Q_3(Kmax))) is
  2.13e-4 Hz for Kmax = 3 and 1.18e-4 Hz for Kmax = 4 in the 2-norm over three
  rotors, that is r^(2) <= 1.23e-4 and 6.8e-5 Hz per rotor. By the formula of
  section 7.3 this needs eta and tau_g roughly half of what P = 2 needs at the
  same window.

No new argument is needed for P = 3; the constants are worse only through
the line count, the tighter separation, and the larger coefficient mass.

## 9. What is not proved here

- Open: an explicit formula for the tilt-derivative floor g_min over a
  declared regime of the prior box. Theorem T gives the exact derivative and
  sufficient positivity conditions, not a quantitative floor; here g_min is a
  declared regime constant.
- Taken from target C: upper bounds for S_A, tau_A, S_g, tau_g. Every radius
  is increasing in them, so any valid bound can be inserted.
- Open: removing the leakage floor Omega_bar_1(delta_g) S_g/(beta a) of the
  speed radius. The single-line estimator of Theorem A treats the other lines
  of Lambda_g as leakage. A joint fit of all lines of Lambda with N free
  would leave only the tail and the allowance, with a radius of the form
  (|e|_2 + |r|_2)/(2 pi sigma_c a); this needs an explicit lower bound for
  sigma_c, the smallest singular value of the confluent matrix [E(N),
  diag(t_k - t_c) E(N)], from the separation, together with a second-order
  remainder bound in N. A Schur-test bound with the unweighted kernels does
  not suffice at K = 200 (the row sums of the kernels 1/||x|| exceed K for
  delta below about 1 Hz); a Montgomery-Vaughan type inequality for the
  confluent kernel, or weighted kernels, would be needed. Not attempted
  further.
- Not covered: competitors outside the class, in particular speed pairs that
  violate (C4) (near resonances; measure is target I), wedges below A_min,
  and systems outside the class T. For them the rule can select a
  combination line; Theorem A says nothing about them.
- Not covered: the assignment of rotors to chain positions (target G, theory
  note section 2.4).
- The separation hypotheses are conditions on the unknown N. From the
  computed N_hat and r-bar^(2) one can check that the separation computed at
  N_hat exceeds delta_A + 2 K_A r-bar^(2), but this is a consistency check,
  not a proof of (C4), because Theorem A assumes (C4) to obtain the radius.

## 10. Remarks on existing notes

- BRIEF.md section 2 summarizes Lemma D's margin as 0.1817 |A_i| (g_x + g_y)
  for all lines. For the line -e_i the margin is |A_i| min(g_x, g_y), which
  is smaller when the two axes are unbalanced (min < 0.222 max). The theory
  note states both; Lemma 1 here uses the minimum of the two.
- Theory note section 3.1 describes the rotor part at finite records as
  numerical diagnostics without a proved leakage bound. Theorem A supplies
  proved finite-window constants under the hypotheses (A0) to (A5). It does
  not remove the need for the separation and wedge-floor hypotheses, which
  the theory note already identified as the failure class.
- D Proposition 1.4 is correct as stated. Measuring phases at the window
  centre (section 7.4) halves its rotor lever arm and removes the speed term
  from its phase error.
- Nothing else was found wrong.

## 11. Labels

Proved in this note: Lemma 1 (Lemma D with explicit constants), Lemma 2,
Lemma 3 (window), Lemmas 4, 5, 6 (leakage), Theorem A, Corollary A,
Propositions A2, A3. Computer-assisted parts: the exact identities and moment
formulas checked by sympy and rational arithmetic, and the validated
evaluation of the window constants of section 7 (mpmath interval arithmetic);
the proofs do not depend on any other computation. No conjectures. Open: the
items of section 9.
