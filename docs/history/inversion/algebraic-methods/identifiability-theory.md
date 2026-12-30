> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/IDENTIFIABILITY_THEORY_2026_09_18.md)

# Identifiability theory for the three-prism Risley scan

September 22 update. The finite last-prism inverse is now proved separately
in [LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md):
33 frozen-state values determine a 25-coefficient exact implicit curve in
the stated regime; explicit readouts and one monotone scalar equation recover
its parameters. [Targeted finite-scan readout](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md)
gives deterministic conditional bounds for acquiring those values. T5 remains
open. The earlier finite-rotor certification and universal function-space
floor claims were too strong and are corrected in sections 3.1--3.3a below.

September 18, 2026; extended September 20, 2026 (Lemma D, chain position,
Theorem 2, two-axis exact certificate). This note states the unified theory
as a theorem with two layers, proves the Risley-specific lemmas the first layer rests on,
records the one assumption that still needs a proof, and states precisely
what the second layer requires. It contains no search procedure. It does
not close T5 (paper/FINISH_LINE.md): the first layer is the ideal
(infinite, continuous, noiseless) identifiability theorem, and the second
layer, finite records with an allowance, is stated with its ingredients
but its constants are not derived.

## 0. Status in one paragraph

Universal unique recovery is false: zero wedges, flat-plate compensation
and sampling aliasing are exact ambiguities. So the theory can only be a
uniqueness theorem with an explicit exceptional set. Layer 1 below says:
outside an explicit exceptional set, the continuous infinite record
determines all eighteen parameters, and the proof reduces to four
Risley-specific lemmas (polarization structure of the lattice lines,
positive first harmonic of every prism with a nonzero wedge, dominance of
each generator over every line that involves its rotor, and the shape from
the torus function by analytic continuation) plus one classical theorem
(Bohr uniqueness for almost periodic functions). Since September 20 the
exceptional set is only: a zero wedge, or a rational relation among the
speeds. The earlier visibility condition is removed by Lemma D, and the
assignment of rotors to chain positions, which the first version left
implicit, is proved in section 2.4. Theorem 2 (section 3.0) is the
finite-record statement in qualitative form: for a fixed non-exceptional
system and a long enough record, every compatible system of the class is
confined, with Lipschitz dependence on the allowance. Its constants are
not explicit, so it does not meet the T5 criterion at 200 samples. Theorem T
now gives an exact scalar criterion for tilt monotonicity; membership has
also been certified at all 28 admissible battery truths. For finite records,
the rotor calculations are numerical leakage diagnostics, not certified
all-competitor confinement. The tested coefficientwise function-space
bounds are too loose, but they do not prove that all such arguments fail.
The measured polynomial-projection decomposition wins a local derivative
comparison by factors 30 to 3600; it is not the Taylor-coefficient map
used in the separate elimination. Exact root counting for the truncated
last-prism map is available on two rational instances. The September 22
full-response implicit inverse now supplies an all-data algebraic theorem
for a stated last-prism regime, plus conditional finite-data readout bounds.
The actual 200-sample full-prior confinement constants remain open.

## 1. Model

Per axis the exact model is a chain of three prism deviations
a = arcsin(sin(theta_in)/n), c = arcsin(n sin(a + phi)), theta_out = c - phi,
followed by affine position transfer. The tilt seen by the x axis of prism i
at time t is sin(phi_i) = A_i cos(gamma_i(t)), by the y axis A_i sin(gamma_i(t)),
with A_i = sin(ax_i) and gamma_i(t) = ay_i + 2 pi N_i t. Write s_i = A_i cos
gamma_i, c_i = A_i sin gamma_i, and

    x(t) = H_x(s_1, s_2, s_3),   y(t) = H_y(c_1, c_2, c_3),

where H_x depends on (theta_0x, n_1, n_2, n_3, g, d_W, p_x) and H_y on the same
with the y beam angle and offset. Both H are analytic on the admissible
domain and, by the monotonicity lemma of 09-17, the exit direction is
increasing in every tilt. The scan is G_theta(gamma(t)) with G_theta the
torus function (G_x, G_y) on T^3 and gamma(t) = ay + omega t the linear flow,
omega_i = 2 pi N_i.

Assumption T (position increasing in every tilt sine). Checked at 313,000
admissible prior points including adversarial corners (minimum derivative
15.3, never negative; analytic form dx/dm_3 = D_3 t_6' - p_5 (t_6 - t_5)/(1 -
m_3 t_5)). Used in Lemmas B and D; both hold unconditionally for the exit
direction. The theorem needs it only at the true system over its own
torus, and there it is a per-instance certificate, not an assumption:
experiments/certify_tilt_monotone.py covers the phase torus by 48^3 cells,
encloses the derivative of the position with respect to each tilt sine on
every cell with the exact-range Jacobian (a valid enclosure), and refines
cells whose lower bound is not positive. All 28 admissible battery truths
are certified (lower bounds between 17 and 88 pattern units per unit tilt
sine, one to four seconds each); the two truths whose torus reaches TIR
(cases 9 and 29) are refused, as they must be. This is a fixed-parameter
verification, not a parameter search.

**Theorem T (exact form of the assumption, September 20).** Number the
prisms j = 1, 2, 3 and write, along one ray of one axis: m_j the tilt slope,
phi_j = arctan m_j, a_j the internal angle, b_j = a_j + phi_j the incidence
on the exit face, sin c_j = n_j sin b_j, theta_j = c_j - phi_j the exit
direction, p_j the lateral position of the ray on the exit face, tau_j = tan
a_j, lambda_j = (1 - m_j tan theta_j)/(1 - m_j tau_j) > 0, D_1 = D_2 = g, D_3 =
d_W, tau_j' = d tan a_j / d tan theta_in,j = n_j^2 / (n_j^2 + (n_j^2 - 1)
tan^2 theta_in,j)^{3/2}, and T_j' = d tan theta_j / d tan theta_in,j > 0.
Define the effective lever arms backwards from the workpiece,

    E_4 = 0,   E_j = tau_j' (3 + m_j p_j) + (D_j - m_j p_j + E_{j+1}) T_j' / lambda_j,

and the effective remaining distance of prism i, l_i = D_i - m_i p_i +
E_{i+1}. Then, exactly,

    dX/dm_i = Lambda_{i+1} (cos phi_i sin(c_i - b_i) / cos theta_i)
              [ l_i cos phi_i / (sin b_i cos c_i cos theta_i) - p_i / cos b_i ],

with Lambda_{i+1} the product of the lambda_j downstream of i. Since
sin(c - b)/sin b > 0, the position is increasing in tilt i if and only if

    l_i cos phi_i > p_i tan b_i cos c_i cos theta_i.                    (T_i)

Proof. The ray leaving prism i is the line with slope t = tan theta_i and
intercept y_0 = p_i (1 - m_i t) on the reference plane of that exit face,
and the downstream prisms act on (y_0, t): the direction map is independent
of the position because the faces are planes, and the position map is
y -> lambda_j (y + 3 tau_j) followed by free propagation. Hence dX/dm_i =
Lambda_{i+1} [dy_0/dm_i + (D_i + E_{i+1}) dt/dm_i], and the recursion for E_j
is the chain rule through prism j, in which the derivative of lambda_j
recombines with the other terms into the glass path 3 + m_j p_j and the
air path D_j - m_j p_j. With dy_0/dm = p (tau - t)/(1 - m tau) - m p t',
t' = cos^2 phi sin(c - b)/(cos^2 theta sin b cos c) (from n cos b - cos c =
sin(c - b)/sin b) and (tau - t)/(1 - m tau) = -sin(c - b) cos phi/(cos theta
cos b), the formula follows. QED. It agrees with central finite
differences of the exact transfer to 2e-7 for all three prisms on 60,000
random admissible states, and the sign of the derivative equals the sign
of the margin of (T_i) on all of them (experiments/tilt_monotone_exact.py).

Corollaries. (a) The maximum of |tan b| cos c over the admissible
incidences is n - sqrt(n^2 - 1), at most 0.4693 on the index prior, so (T_i)
holds whenever l_i cos phi_i > (n_i - sqrt(n_i^2 - 1)) |p_i|. (b) Every
ingredient of E_j is positive when the glass path and the air path of
prism j are positive, and T_j'/lambda_j = (cos b_j/cos c_j)^2 (cos
theta_in,j/cos a_j)^2 cos theta_in,j/cos theta_j >= cos^3 theta_in,j. Hence,
for a system whose rays have positive glass and air paths, exit positions
|p_j| <= P and directions |theta_in,j| <= Theta at prisms 2 and 3,
Assumption T holds whenever (d_W - 0.325 P) cos^6(Theta) > 0.4934 P; for
the last prism alone d_W > 0.82 P suffices. These are regime conditions,
not instance certificates. (c) On the 28 admissible battery truths the
margin of (T_i) is at least 48.4 and the sufficient condition (a) holds
with margin at least 47.3 on a 24^3 phase grid, all prisms and both axes
(some battery rays have slightly negative glass path, down to -0.41,
because the model has no aperture; the criterion holds regardless). The
class T of Theorems 1 and 2 is therefore the set of systems satisfying the
explicit scalar inequality (T_i) over their own torus, and it contains
every system in the regime (b).

## 2. Layer 1: ideal identifiability

**Theorem 1 (ideal record).** Let theta, theta' be admissible systems of
the class T (positions nondecreasing in every tilt sine over the system's
own tilt box, Assumption T), with every A_i != 0 and rationally independent
speeds. If G_theta(gamma(t)) = G_theta'(gamma'(t)) for all real t, then
theta = theta'. No visibility condition is needed (Lemma D), and the
assignment of the three rotors to the three chain positions is part of the
conclusion (section 2.4).

Proof structure. (i) Bohr: two almost periodic functions equal on the line
have the same Fourier-Bohr spectrum, hence the same set of frequencies with
the same complex amplitudes. (ii) Lemma A gives every present frequency a
polarization determined by its lattice vector; with Lemmas B and D the
signed generators omega_i and phases ay_i are read from the spectrum by a
rule that does not mention the system (Proposition 2.4). (iii) Rational independence makes the orbit
dense, so G_theta = G_theta' as functions on T^3, i.e. H_x(A u) = H'_x(A' u)
and H_y(A u) = H'_y(A' u) on the cube. (iv) Lemma C: the Taylor coefficients
of these functions at u = 0 determine (A, n, theta_0x, theta_0y, g, d_W, p_x,
p_y). Steps (i) and (iii) are classical; (ii) and (iv) are below.

### 2.1 Lemma A (polarization of lattice lines)

G_x is even in each gamma_i separately, so G_x = sum_{m in N^3} a_m prod_i
cos(m_i gamma_i). G_y(gamma) = H_y(A cos(gamma - pi/2)) =: tilde G(gamma -
pi/2) with tilde G = sum b_m prod cos(m_i gamma_i). Along the flow,
prod cos(m_i gamma_i(t)) = 2^{-r} sum over sign patterns sigma of
cos(sum_i sigma_i m_i (ay_i + omega_i t)), r = number of nonzero m_i minus one.
Hence the line at frequency f = sum_i sigma_i m_i omega_i carries, in x, the
amplitude a_m 2^{-r} with phase Phi = sum sigma_i m_i ay_i, and in y the
amplitude b_m 2^{-r} with phase Phi - k pi/2, k = sum_i sigma_i m_i. Therefore
the complex scan z = x + i y has at that line the component
2^{-r}[a_m cos Phi + i b_m cos(Phi - k pi/2)]:

- k = 0 or 2 (mod 4): both cos Phi, so the line is linear: equal amplitudes
  at +f and -f exactly, whatever a_m and b_m are.
- k = 1 (mod 4): a_m cos Phi + i b_m sin Phi, an ellipse traversed with the
  handedness of sign(a_m b_m); the amplitude at +f is |a_m + b_m|/2^{r+1} and
  at -f is |a_m - b_m|/2^{r+1}.
- k = 3 (mod 4): the opposite handedness.

In particular every second harmonic 2 omega_i, every sum or difference
omega_i +/- omega_j, and every line with an even coefficient sum is exactly
linear; the generators (k = 1) and the lines 2 omega_i - omega_j, omega_i +
omega_j - omega_k (k = 1) are elliptical; triple sums and third harmonics
(k = 3) have reversed handedness. Verified on a 400 s synthetic record of
battery case 3: generators 84398 : 1639, 47181 : 961, 5094 : 110 at +f : -f;
2 omega_1 4408.2 : 4408.2; omega_1 + omega_2 3550.1 : 3550.1; omega_1 -
omega_2 3366.9 : 3366.9; 2 omega_1 - omega_2 1977 : 209; omega_1 + omega_2 +
omega_3 30 : 284; 3 omega_1 249 : 3385.

### 2.2 Lemma B (sign of the first harmonic)

For a function h increasing on [-A, A] and f(gamma) = h(A cos gamma), the
first cosine coefficient is (1/pi) int_0^{2pi} h(A cos gamma) cos gamma dgamma
= (2/pi) int_0^{pi/2} [h(A cos gamma) - h(-A cos gamma)] cos gamma dgamma > 0.
Applying this in the variable gamma_i with the other phases fixed, and
integrating over them, a_{e_i} = (1/(2 pi^3)) int G_x cos gamma_i dgamma has
the sign of A_i, and b_{e_i} likewise, so a_{e_i} b_{e_i} > 0 whenever A_i != 0:
every visible prism's generator line is present with positive handedness.
This uses Assumption T for positions; for the exit direction it is the
09-17 monotonicity lemma, unconditionally.

### 2.3 Lemma D (generator dominance) and Proposition 2.4

Write zeta_m, m in Z^3, for the torus Fourier coefficients of the complex
scan Z = G_x + i G_y, so that the line at frequency m . omega has amplitude
|zeta_m|. With q the number of nonzero entries of m and k their sum, the
expansions of Lemma A give zeta_m = 2^{-q} (a_|m| + i b_|m| e^{-i k pi/2}),
hence |zeta_m| <= 2^{-q} (|a_|m|| + |b_|m||), and zeta_{e_i} = (a_{e_i} +
b_{e_i})/2 with |zeta_{e_i}| = (|a_{e_i}| + |b_{e_i}|)/2 because the two have
the sign of A_i (Lemma B).

**Lemma D.** Let theta be in the class T with A_i != 0. Then for every
lattice vector m with m_i != 0 and m != e_i,

    |zeta_m| < |zeta_{e_i}|.

Proof. Let m be in N^3 with m_i >= 1. With c_0 = 1 and c_k = 2 for k >= 1,
a_m = (prod_j c_{m_j}) <G_x prod_j cos(m_j gamma_j)>, the bracket being the
torus average. Integrate by parts in gamma_i, using d G_x / d gamma_i =
-(dH_x/ds_i) A_i sin gamma_i:

    <G_x cos(m_i gamma_i) ...> = <(dH_x/ds_i) A_i sin(gamma_i) sin(m_i gamma_i)/m_i ...>.

For m = e_i this is a_{e_i} = 2 <(dH_x/ds_i) A_i sin^2 gamma_i>. In general,
|sin(m_i gamma)| <= m_i |sin gamma|, |cos| <= 1 and dH_x/ds_i >= 0 give
|a_m| <= 2^q <(dH_x/ds_i) |A_i| sin^2 gamma_i> = 2^{q-1} |a_{e_i}|, with
equality only if |sin(m_i gamma)| = m_i |sin gamma| and |cos(m_j gamma_j)| =
1 almost everywhere, that is only for m = e_i. The same holds for b_m with
H_y. Hence for |m| != e_i, |zeta_m| <= 2^{-q}(|a_m| + |b_m|) < (|a_{e_i}| +
|b_{e_i}|)/2 = |zeta_{e_i}|. For m = -e_i, |zeta_{-e_i}| = ||a_{e_i}| -
|b_{e_i}||/2, which is smaller because both are nonzero. QED.

Explicit margin. If g_x, g_y are lower bounds of dH_x/ds_i, dH_y/ds_i over
the tilt box (the certified numbers of experiments/certify_tilt_monotone.py,
17 to 88 on the battery), the same computation gives, for every line that
involves rotor i other than +-e_i,

    |zeta_{e_i}| - |zeta_m| >= kappa |A_i| (g_x + g_y),   kappa = (1 - 2/pi)/2 = 0.1817,

(the two cases are m_i >= 2, where Cauchy-Schwarz gives 1/2 - 1/(2 m_i) >=
1/4, and m_i = 1 with another rotor present, where <sin^2 gamma_i (1 -
|cos m_j gamma_j|)> = (1 - 2/pi)/2), and |zeta_{e_i}| - |zeta_{-e_i}| >=
|A_i| min(g_x, g_y).

**Proposition 2.4 (generator identification).** Let theta be in T with all
A_i != 0 and rationally independent speeds, so that distinct lattice
vectors have distinct frequencies and the spectrum is {(m . omega, zeta_m)}.
Define from the spectrum alone: f_1 the frequency of the largest nonzero-frequency line; f_2
the frequency of the largest line not in Z f_1; f_3 the frequency of the
largest line not in Z f_1 + Z f_2. Then {f_1, f_2, f_3} = {omega_1, omega_2,
omega_3} as signed frequencies, and the complex amplitudes there are
(a_{e_i} + b_{e_i}) e^{i ay_i}/2, which give ay_i modulo the exact symmetry
(A_i, ay_i) -> (-A_i, ay_i + pi) that the phase box removes.

Proof. The largest line has some lattice vector m != 0; take i with m_i !=
0. If m != e_i, Lemma D gives a larger line, so m = e_i for some i = i_1. A
line outside Z f_1 has a lattice vector outside Z e_{i_1} (rational
independence), hence some j != i_1 with m_j != 0; if m != e_j then e_j, which
is also outside Z e_{i_1}, is larger. So the second pick is a generator, and
the third likewise. QED.

The rule mentions only the spectrum, so two systems with the same record
select the same three signed frequencies and phases. The earlier version
of this proposition assumed that the three largest lines are the
generators (a visibility condition). That assumption is false on battery
cases 12, 16, 18 and 27, where a combination line of two strong rotors
exceeds the generator of a weak wedge, and it is not needed: the rule
above returns the generators on all 28 admissible battery truths, dominance
holds on all of them with largest ratio 0.26, and the explicit margins are
respected (experiments/identifiability_lemmas.py, mode dominance).

Non-coincidence. Rational independence is what makes lines distinct;
without it lines add and the argument fails. The in-sync families of
T5_ROTOR_ORDERING_VERDICT_2026_09_18.md and the flat-plate compensation of
FAILURE_THEORY.md are exactly the rational relation omega_i = omega_j.

### 2.4 Lemma C (shape from the flat-configuration Taylor coefficients)

From step (iii) the functions h_x(u) = H_x(A_1 u_1, A_2 u_2, A_3 u_3) and
h_y(u) are known on the cube, hence all their Taylor coefficients at u = 0.
Write L_i for the lever arm of prism i at the flat configuration and D_i for
the air distance from its exit face to the workpiece: D_3 = d_W, D_2 = g +
d_W, D_1 = 2 g + d_W.

Normal incidence (theta_0 = 0), derived by hand from the stage derivatives
and verified against the model to 1e-9 (orders one and two) and 1e-5
(order three, finite-difference limited) at random admissible shapes:

    h_0      = p,
    h_i      = A_i (n_i - 1) L_i,            L_i = D_i + 3 sum_{j > i} 1/n_j,
    h_ii     = -2 A_i^2 (n_i - 1) p,
    h_ij     = -A_i A_j (n_i - 1)(n_j - 1) p / n_j          (i < j),
    h_iii    = 6 A_i^3 [ D_i c_3(n_i) + sum_{j > i} 3 ( (n_i - 1)(n_i^2 + n_i + 1)/(6 n_j)
                        + (3 - n_j^2)(n_i - 1)^3/(6 n_j^3) ) ],
    c_3(n)   = (n - 1)(n^2 - n + 1)/2.

Dilation ambiguity is the only way two different (A, n) could give the same
single-prism response, since X(lambda s; n) = X(s; n') would require
(n' - 1) = lambda (n - 1) and c_3(n') = lambda^3 c_3(n), i.e. equal values of
r(n) = c_3(n)/(n - 1)^3 = (n^2 - n + 1)/(2 (n - 1)^2); and r'(n) has the
sign of -(n + 1) < 0, so r is strictly decreasing on (1, infinity) and the
first and third coefficients determine (A_i, n_i) once the lever arms are
known. For prism 3 the lever arm is d_W alone, so h_3 and h_333 give one
relation between n_3 and d_W; the mixed third-order coefficients h_ijj
(prism i once, prism j twice) carry the factor (n_j^2 - 1) D_j through the
second derivative of the exit deviation, d^2 theta_out/d phi^2 = n sin(b)
(n^2 - 1)/cos^3(c), and h_iij carries (n_j^2 - 1)/n_j; together with h_i and
h_j they determine n_j and the lever arms recursively from prism 3 upward,
then A_i, then g and d_W from L_2 - L_3 = g + 3/n_3 and L_3 = d_W, and p_x,
p_y from h_0 of each axis.

General incidence, proved by analytic continuation. Fix the axis and let
f_3(u) = h(u e_3) be the response to the last prism alone, u in [-1, 1]. With
s = A_3 u, phi = arcsin s, m = tan phi, alpha = arcsin(sin theta_0 / n_3),
tau = tan alpha, beta = arcsin(1/n_3), c = arcsin(n_3 sin(alpha + phi)),
t_6 = tan(c - phi) and Q the lateral exit position at zero tilt,

    X_3(s) = d_W t_6(s) + Q (1 - m t_6(s)) / (1 - m tau),   f_3(u) = X_3(A_3 u).

The three radii, with proofs (rigor pass of September 21). Assume beta +
|alpha| < pi/2, alpha != 0 and Q != 0. The first condition holds at the flat
upstream configuration of every system of the prior (|theta_0| <= 25
degrees gives |alpha| <= 19 degrees and beta <= 50.3 degrees) and fails
only for incidence above 56 degrees at indices below sqrt 2; the other two
hold on an open dense set of upstream states by section 2.6, step 4. Put
q(s) = n_3 sin(alpha + arcsin s), s_+ = sin(beta - alpha), s_- = -sin(beta +
alpha).

(a) X_3 is real-analytic on (s_-, s_+). There |q| < 1, so c = arcsin q is
analytic; 1 - m tau = cos b/(cos phi cos a) > 0 because |b| < beta < pi/2;
and theta_out = c - phi stays inside (-pi/2, pi/2) because it is increasing
in phi and tends to pi/2 - (beta - alpha) < pi/2 at s_+ and to -pi/2 + (beta
+ alpha) > -pi/2 at s_-. So tan theta_out is finite and every factor is
analytic.

(b) s_+ and s_- are genuine half-integer branch points, so (s_-, s_+) is the maximal
real interval of analyticity about 0. At s_+, q = 1 and dq/ds = n_3 cos b
/ cos phi > 0, so c = arcsin q = pi/2 - sqrt(2 (1 - q)) (1 + O(1 - q)) has a
square-root branch point in s, and so has t_6 = tan(c - phi), whose
derivative in c is sec^2(theta_out) != 0. Writing X_3 = (d_W - m p_e) t_6 +
p_e with p_e = Q/(1 - m tau) analytic at s_+, its coefficient
L(s)=d_W-m p_e is analytic and is not identically zero, since L(0)=d_W>0.
Thus even if L vanishes to a finite integer order at the continued TIR
endpoint, a half-integer term remains. Positivity of L on the physical
tilt box does not by itself establish positivity at this external endpoint.
The same argument applies at s_-. The numerical exponent 0.500 on the
tested draws is consistent with a nonzero endpoint coefficient, not a
proof that every endpoint has that leading exponent.

(c) Continuation past the nearer branch point, along the upper side of
the real axis, meets a simple pole at s_p = sign(alpha) cos alpha and
nothing before it. Take alpha > 0; the nearer branch point is then s_+.
For s = x + i 0 with x in (s_+, 1), q is real and larger than one and,
on (s_+,cos alpha), dq/ds > 0, so it is approached from the upper half plane, where arcsin is
analytic: c = pi/2 + i w with w = arccosh q > 0. Then c - phi has nonzero
imaginary part, and the tangent is finite off the real axis, so t_6 is
analytic along the upper side of (s_+, 1). The equation q = -1 or a second
solution of q = 1 would need alpha + phi = pi - beta, excluded by beta +
alpha < pi/2 and phi < pi/2. The lateral factor 1/(1 - m tau) is a
single-valued function of s whose only zero of the denominator on (0, 1)
is m = cot alpha, that is s = cos alpha, a simple zero with derivative
-tau (1 - s^2)^{-3/2}; and cos alpha > sin(beta - alpha) because beta < pi/2.
The residue of X_3 there is Q (1 - m t_6) / (-tau (1 - s_p^2)^{-3/2}), and
1 - m t_6 = cos c / (cos phi cos(c - phi)) with cos c = -i sinh w != 0, so the
pole is present. On the lower side the values are the complex conjugates.
(The residue formula agrees with direct evaluation to 1e-9, and no other
singularity appears between the branch point and the pole, on 200 random
draws at 30 digits.)

Hence the germ of f_3(u) = X_3(A_3 u) at u = 0 determines three numbers
intrinsically: the endpoints -r_-, r_+ of its maximal real interval of
analyticity, r_+ = sin(beta - alpha)/|A_3| and r_- = sin(beta + alpha)/|A_3|
on the sides fixed by the sign of A_3 (known from the rotor step), and the
first singularity r_p = cos alpha/|A_3| of its continuation past the nearer
endpoint along the upper side of the real axis.
These three radii are intrinsic to f_3 and give, with
S = (r_+ + r_-)/2 = sin beta cos alpha / A_3 and C = (r_- - r_+)/2 =
cos beta sin alpha / A_3,

    sin beta = S / r_p,   tan alpha = C / (r_p cos beta),   A_3 = cos alpha / r_p,

hence n_3 = 1/sin beta and sin theta_0 = n_3 sin alpha, all explicit
(verified on 20,000 random admissible draws to 1e-15). Then d_W and Q follow
from the two lowest regular coefficients, c_0 = d_W tan theta_0 + Q and
c_1 = A_3 [d_W sec^2(theta_0) F_3 + Q (tau - tan theta_0)], whose determinant
tan theta_0 (tau - tan theta_0) - sec^2(theta_0) F_3 is negative on the
admissible domain (tau < tan theta_0 in modulus and F_3 > 0).

The response to prism 2 alone passes the flat prism 3, whose entry face
never reflects totally (sin theta / n_3 < 1) and whose exit reproduces the
entry angle, so its nearest singularities are prism 2's own TIR points and
lateral pole; the same three radii give (A_2, n_2) and a second
determination of theta_0. Its regular coefficients are linear in (g + d_W)
and Q_2, so g follows. Prism 1 likewise gives (A_1, n_1) and Q_1 = p + 6 tan
theta_0 + 3 tan alpha_1, hence p. The y axis repeats the argument with
theta_0y and p_y and returns the same (A, n, g, d_W). This proves Lemma C at
general incidence with the exceptional set A_i = 0 (prism i contributes
nothing and n_i is undetermined).

Chain position of each rotor. Proposition 2.4 returns the three rotors as
a set, labelled by frequency, so the step from the torus function to the
shape must also say which rotor sits at which position of the chain; the
paraxial model is symmetric under permutation and cannot. The exact model
decides it. For the rotor at chain position i, with the other two prisms
flat, the exact transfer gives

    X_i(s) = Q_i (1 - m t(s)) / (1 - m tau_i) + D_i t(s) + 3 sum_{j > i} P_j(t(s)),
    P_j(t) = t / sqrt(n_j^2 + (n_j^2 - 1) t^2),

where t(s) is the tangent of the exit direction of that prism, the flat
downstream prisms preserve the direction and add the plate shifts P_j, and
D_3 = d_W, D_2 = g + d_W, D_1 = 2 g + d_W. The three radii of the previous
paragraphs do not depend on the position, so (A, n, theta_0) of each
frequency label are known first, and with them the functions t(s), m(s),
tau of that label. The lateral factor has a pole that no other term has;
t itself has no singularity in t; and the P_j have branch points at t^2 =
-n_j^2/(n_j^2 - 1), different for different indices. So the decomposition
of the known function X into these terms is unique, and the number of
plate terms it contains (0, 1 or 2, counted with multiplicity when two
indices coincide) is the number of prisms downstream of that label. That
number is the chain position. Hence two systems with the same torus
function, up to a permutation of the frequency labels, have the same
assignment of labels to positions, and the permutation is the identity.
This closes a gap of the first version, which assumed the labels matched.

A stable companion, needed in Layer 2 because singularity radii are not
Lipschitz in the sup norm: the angular response theta_out(phi) - theta_0 =
D_0(alpha + phi) - D_0(alpha) with D_0(psi) = arcsin(n sin psi) - psi has
first and second coefficients F = n cos alpha / cos theta_0 - 1 and
Theta_2 = F (F + 2) tan theta_0 (identity verified to 1e-6 by finite differences), so
tan theta_0 = Theta_2 / (F (F + 2)) and n^2 = ((F + 1)^2 + tan^2 theta_0) /
(1 + tan^2 theta_0): the index and beam angle are explicit Lipschitz
functions of the two lowest angular coefficients wherever F > 0, which is
always (F >= n - 1). The position coefficients mix these with the lateral
term through Q; the A-free, scale-free invariants J_k = c_k c_0^{k-1} /
c_1^k depend only on (n, theta_0, Q/d_W), and the injectivity of that
three-variable map with an explicit modulus is the one remaining algebraic
step for the stable form of Lemma C.

### 2.5 The exceptional set of Theorem 1

Some A_i = 0; a rational relation among the signed speeds (in-sync rotors,
flat-plate compensation, and all lattice-relation families); and nothing
further, within the class T. Every exact ambiguity found in this project
lies in this set. A weak wedge is not exceptional for the ideal record
(Lemma D); it is a quantitative difficulty of finite records only, through
the margin kappa |A_i| (g_x + g_y).

### 2.6 Constructive form: layer stripping (September 21)

Theorem 1 is constructive. The ideal record is inverted by a fixed sequence
of steps, none of which is a search, and only one of which is unstable.

1. Rotor. The spectrum of z gives the three signed speeds and phases by
   the rule of Proposition 2.4. This is the rank-extending largest-line
   rule that risley_lattice/lattice.py (fundamentals) has used since July;
   Lemma D is the proof that the rule is correct.
2. Torus function. G(gamma) = sum_m zeta_m e^{i m . gamma}, with zeta_m the
   Bohr coefficient of the line m . omega, referred to the phases of step 1.
3. Chain positions, by the plate count of section 2.4.
4. Last prism reads the incoming ray. Fix any upstream state (gamma_1,
   gamma_2). The function of the last tilt alone is

       X(s) = d_W t(s) + Q (1 - m t(s)) / (1 - m tau),

   the function of Lemma C with the beam angle replaced by the direction
   theta_in of the ray entering prism 3 and Q = y + 3 tau, y the position of
   that ray on the entry face. The three radii give (A_3, n_3) and theta_in,
   and c_0, c_1 give (d_W, Q). So the record determines (A_3, n_3, d_W) and,
   for every upstream state, the complete ray entering prism 3: direction
   and position on both axes. The pole used for the third radius has
   residue proportional to Q, which is a nonconstant analytic function of
   the upstream state and so is nonzero on an open dense set of states;
   the first version of Lemma C used the flat configuration only, where Q
   can vanish on a set of codimension one, and this removes that gap.
5. Prism 2, explicitly. With gamma_1 fixed, the direction of the ray
   entering prism 3 is the exit direction of prism 2 as a function of u_2
   (tilt sine A_2 u_2). At u_2 = 0 the prism is a plate and preserves the
   direction, so the direction entering prism 2 is the value at u_2 = 0,
   and T = tan(theta_in,2) is known. The first two coefficients in u_2 are
   c_1 = A_2 F_2 and c_2 = A_2^2 F_2 (F_2 + 2) T / 2 (the arcsine expansion
   of the tilt enters at third order), hence, at any state with T != 0,

       F_2 = 2 c_1^2 T / (2 c_2 - c_1^2 T),   A_2 = c_1 / F_2,
       n_2^2 = ((F_2 + 1)^2 + T^2) / (1 + T^2),

   explicit and with no continuation (exact to 1e-40 in 40-digit
   arithmetic on 300 random prisms). The position of the same ray is
   Q_2 (1 - m t)/(1 - m tau_2) + g t with known functions, which gives
   (Q_2, g) by a two by two linear solve.
6. Prism 1 and the beam, the same way: the ray entering prism 2 is now
   known as a function of gamma_1; its direction gives (n_1, theta_0, A_1)
   explicitly, its position gives Q_1, and p = Q_1 - 6 tan theta_0 - 3 tau_1.

Both axes are processed and must return the same (A, n, g, d_W). The only
unstable step is 4, the continuation to the radii of the last prism; its
stable replacement is the truncated two-axis coefficient system of section
3.3a. Once the ray entering the last prism is known, everything upstream
is explicit.

### 2.7 Theorem 3: what is determined when one prism is inert

Call a prism inert if its wedge is zero, or if it is the first prism and
does not rotate. Let Z be the class of systems in T with exactly one inert
prism and two rotating prisms with nonzero wedges and rationally
independent speeds.

**Theorem 3.** Let theta, theta' be in Z with the same ideal record. Then
the inert prism is at the same chain position in both, and:

- zero wedge at position 3: theta' = theta except for (N_3, ay_3), which
  are free;
- zero wedge at position 2: theta' = theta except for (N_2, ay_2), which
  are free;
- inert first prism (zero wedge with any speed and phase, or stationary
  with any wedge and phase): everything downstream of prism 1 is equal,
  and the blocks (N_1, A_1, ay_1, n_1, beam) of the two systems send the
  same constant ray into prism 2. For a zero wedge this is the plate gauge
  of FAILURE_THEORY.md (n_1 against the two beam offsets, with N_1, ay_1
  free, three dimensions); for a stationary wedge it is the
  three-dimensional family of ATTACK_EXACT_AMBIGUITY_2026_09_17.md. The
  two families are one fiber.

In particular the index of a flat plate in position 2 or 3 is determined
by the ideal record, which settles the remark in FAILURE_THEORY.md that the
first-plate argument does not extend to a later prism: it does not.

Proof. The spectrum has rank two and Lemma D and Proposition 2.4 hold on
the two-torus of the rotating prisms, so both systems have the same two
signed speeds and phases and the same function on the two-torus. Plate
counts of the two rotating prisms at the flat configuration are (1, 0),
(2, 0) and (2, 1) for the inert prism at positions 1, 2 and 3, so the
position is determined. Position 3: the last rotating prism is 2, and with
gamma_1 fixed X(s) = Q (1 - m t)/(1 - m tau) + (g + d_W) t + 3 P_{n_3}(t). The
plate term has no real singularity, so the radii of prism 2 are read as
in step 4, and the unique decomposition into the pole term, the term
linear in t and the plate term (branch points t^2 = -n_3^2/(n_3^2 - 1),
coefficient 3) gives Q, g + d_W and n_3. Steps 5 and 6 then give prism 1,
the beam and g, hence d_W. Position 2: step 4 applies to prism 3 and gives
the ray entering it as a function of gamma_1; its direction is the exit
direction of prism 1 and its position is Q_1 (1 - m t)/(1 - m tau_1) + 2 g t
+ 3 P_{n_2}(t), whose unique decomposition gives Q_1, g and n_2. Position 1:
steps 4 and 5 give everything downstream and the constant ray entering
prism 2, four numbers, and the record depends on the first block only
through them. QED.

Scope. The competitor is taken in Z. A rank-two record can also come from
a stationary tilted prism at position 2 or 3, or from three rotating
prisms with one rational relation; those competitors are not excluded
here. Local evidence (one fixed system per stratum, singular values of the
record map over a 74 s dense record, finite-difference floor 1e-12;
experiments/identifiability_lemmas.py, mode strata):

| stratum | exact null directions | weak directions (below 1e-7) |
|---|---|---|
| generic | 0 | 0 |
| zero wedge, prism 1 | 3 (N_1, ay_1, plate gauge) | 0 |
| zero wedge, prism 2 | 2 (N_2, ay_2) | 1 (n_2, at 6e-10) |
| zero wedge, prism 3 | 2 (N_3, ay_3) | 1 (n_3, at 3e-10) |
| stationary prism 1 | 3 | 0 |
| stationary prism 2 | 0 | 2 (3e-8, 9e-8) |
| stationary prism 3 | 0 | 1 (4e-8) |
| N_2 = N_1, N_3 = N_2, N_2 = -N_1, N_2 = 2 N_1 | 0 | 0 |

The counts agree with Theorem 3. The index of a later flat plate is
determined but only through the cubic part of the plate shift, which is
why it appears as a weak direction ten thousand times below the weakest
regular one. The rational-relation strata are locally regular: the
hypothesis of rational independence in Theorem 1 is used by the proof, and
no local ambiguity is attached to it.

## 3. Layer 2: finite records with an allowance

Two admissible systems theta, theta' whose K-sample scans agree within
epsilon. The finite-record theorem has a rotor part and a shape part, and
they behave completely differently.

### 3.0 Theorem 2 (finite records, qualitative form)

Sampling at rate f_s, the record is z_k = G_theta(ay + Omega k), Omega = 2 pi
N / f_s. Let T_c be a compact set of systems inside the prior box, all
admissible with a fixed margin and all in the class T (both are closed
conditions). Let theta* be in T_c with every A*_i != 0 and (N*_1, N*_2,
N*_3, f_s) rationally independent.

**Theorem 2.** (a) For every delta > 0 there are K_0 and epsilon_0 > 0 such
that every theta' in T_c with |z'_k - z*_k| <= epsilon_0 for all k < K_0
satisfies |theta' - theta*| < delta. (b) If the Jacobian of the K-sample map
at theta* has rank 18 for some K, there are K_1, epsilon_1 and C such that
every theta' in T_c whose first K_1 samples agree with those of theta*
within epsilon <= epsilon_1 satisfies |theta' - theta*| <= C epsilon.

Proof. Step 1: no other system of T_c has the same infinite sampled record.
Let theta' in T_c have z'_k = z*_k for all k >= 0. Both sequences are almost
periodic, and the Bohr means over k >= 0 give their Fourier-Bohr
coefficients, so they have the same spectrum on the circle. The spectrum of
theta* consists of the lines m . Omega* mod 2 pi, distinct for distinct m by
the four-term independence, and contains the three generators with nonzero
amplitude (Lemma B), so the group it generates together with 2 pi has rank
four. If theta' had a zero wedge, or a rational relation among (N', f_s),
the corresponding group would have rank at most three. Hence theta' has
nonzero wedges and four-term independent speeds. Proposition 2.4, read
modulo 2 pi (its rule becomes: largest line not in Z f_1 + 2 pi Z, and so
on), then selects the same three frequencies and phases for both systems,
and |N| <= 3.5 < f_s/2 fixes the representatives. The sampled orbit is dense
in the torus (Kronecker), so the torus functions agree up to the labelling,
and Lemma C with the chain-position argument gives theta' = theta*.

Step 2: compactness. Let d_K(theta') = max over k < K of |z'_k - z*_k|. Each
d_K is continuous on T_c, d_K increases with K, and its limit is positive
for theta' != theta* by step 1. Fix delta and let C_delta be the compact set
of theta' in T_c with |theta' - theta*| >= delta. Every point of C_delta has
some K and a neighbourhood on which d_K exceeds half its value at the
point. Finitely many neighbourhoods cover C_delta. With K_0 the largest of
their K and epsilon_0 half the smallest of their values, d_{K_0} > epsilon_0
on C_delta, which is (a).

Step 3. If the K-sample Jacobian at theta* has rank 18 with smallest
singular value sigma, there is delta_1 such that the 2K real samples move
by at least (sigma/2) |theta' - theta*| in the Euclidean norm for |theta' -
theta*| < delta_1, hence by at least sigma |theta' - theta*| / (2 sqrt(2K))
in the maximum norm. Adding samples does not lower sigma. Take K_1 = max(K,
K_0(delta_1)), epsilon_1 = epsilon_0(delta_1) and C = 2 sqrt(2 K_1) / sigma.
QED.

What Theorem 2 is and is not. It is the complete qualitative statement:
for a fixed non-exceptional system and a long enough record the inverse
problem on the class is unique and Lipschitz stable, and the exceptional
set is the one of Theorem 1 together with relations with the sampling
rate. The rank condition of (b) is certified per instance by the existing
second-order certificates. But K_0, epsilon_0 come from a compactness
argument and no bound on them is known, and the statement is per system,
not uniform over the class (near-rational speeds make K_0 large). The T5
criterion asks for K = 200 with explicit numbers. Theorem 2 does not
provide them, so T5 stays open. The remaining subsections measure what
explicit constants at K = 200 would require.

### 3.0a Continuous records of any duration

The sampled record (200 samples at 20 Hz) is a choice of the data pipeline
and of the T5 criterion. It is not forced by the mathematics, and for the
continuous time-stamped trace the finite-record statements are stronger
and simpler.

**Theorem 1' (any time window).** Let theta, theta' be as in Theorem 1 and
let I be any time interval of positive length. If the continuous records
agree on I, then theta = theta'.

Proof. An admissible system has no total internal reflection on its
torus, which is compact, so G_theta is real-analytic on the torus and z(t)
= G_theta(ay + omega t) is real-analytic on the whole line. Two
real-analytic functions that agree on an interval agree everywhere.
Theorem 1 applies. QED.

**Theorem 2' (stability for any window).** Let theta* be in the compact
class T_c with nonzero wedges and rationally independent speeds, and let
T > 0. For every delta > 0 there is epsilon_0 > 0 such that every theta' in
T_c with |z'(t) - z*(t)| <= epsilon_0 on [0, T] satisfies |theta' - theta*| <
delta. If the record map into the continuous functions on [0, T] has an
injective derivative at theta*, the dependence is Lipschitz for small
allowances.

Proof. The distance d_T(theta') = max over [0, T] of |z' - z*| is continuous
on T_c. If it vanishes, the two records agree on the line by analyticity;
the rank argument of Theorem 2 then excludes a competitor with a zero
wedge or a rational relation, and Theorem 1 gives theta' = theta*. A
continuous function that is positive on the compact set of theta' with
|theta' - theta*| >= delta has a positive minimum there. The Lipschitz part
is as in Theorem 2. QED.

What this removes: the clause "long enough record", the condition linking
the speeds to a sampling rate, and aliasing. They belong to sampling, not
to the inverse problem. What it does not remove: epsilon_0 still comes from
compactness, and continuation from a short window is badly conditioned,
so explicit constants are open in this formulation as well. The record
here is the time-stamped trace. If only the drawn curve were observed,
without time, a common rescaling of the three speeds would be
unobservable.

### 3.1 Rotor part: numerical leakage diagnostics, not global confinement

The infinite-record generator rule is proved by Lemma D. Transferring it
to a finite record requires a certified leakage and spectral-tail bound
for every competing system, including unresolved near relations. The
following calculation instead evaluates a 32^3 FFT at the known battery
truth, fits a shell decay rate, and sums represented-mode leakage. It has
no rigorous alias-tail enclosure and does not exclude competing rotors.
It is a diagnostic (experiments/identifiability_layer2.py, mode rotor;
Hann window, K = 200, leakage normalized by the window's gain):

| case | shell maxima |m|_1 = 1, 2, 3, 4 (pattern units) | decay per shell | generator leakage ratios | nearest lattice relation |
|---|---|---|---|---|---|
| 0 | 22.6, 0.74, 0.30, 0.029 | exp(-1.56) | 0.008, 0.007, 0.003 | (1,3,3): 0.0011 rad/sample |
| 3 | 21.7, 1.24, 0.93, 0.13 | exp(-1.09) | 0.006, 0.021, 0.34 | (2,-3,4): 0.0008 |
| 7 | 26.2, 0.55, 0.65, 0.033 | exp(-1.45) | 0.001, 0.023, 0.000 | (0,1,6): 0.0027 |

The one large ratio is case 3's 3 degree wedge, whose generator (amplitude
1.28) has a combination line 0.6 resolution units away: the weak-wedge
class. The other ratios are small at the tested truths. This suggests
favorable local spectral readout, but does not prove finite-record
confinement of all competing signed speeds and phases at ten seconds.

### 3.2 Shape part: a particular coefficientwise upper bound has a floor

The natural continuation is: from the samples, bound the difference
Delta = G_theta - G_theta' of the two torus functions, then apply the
stable form of Lemma C. Each lattice coefficient of Delta obeys
|Delta_hat_m| <= epsilon_1 / W(0) + sum_{m' != m} |Delta_hat_m'| |W(f_m' - f_m)| / W(0),
and iterating this downward from the class profile |Delta_hat_m| <= 2 |zeta_m|
gives the best bound these inequalities allow; the sup of Delta on the
torus is at most the sum of the line bounds plus the tail. Computed with
epsilon_1 = 1e-5 of the pattern scale (mode torus):

| case | lines above 1e-7 | K = 200 | 400 | 800 | 1600 | 3200 |
|---|---|---|---|---|---|---|
| 0 | 724 | 7.0e-2 | 2.3e-2 | 1.4e-2 | 1.3e-2 | 9.7e-3 |
| 3 | 1502 | 1.3e-1 | 4.5e-2 | 1.6e-2 | 9.9e-3 | 9.7e-3 |
| 7 | 558 | 1.8e-2 | 6.6e-3 | 4.5e-3 | 4.4e-3 | 4.1e-3 |

(entries: diagnostic upper bounds divided by the pattern scale.) The
coefficientwise relaxation pays the allowance independently for hundreds
of modes before summing them. Its numerical floor is not a minimax lower
bound or an obstruction to every function-space argument. Moreover the
profile 2|zeta_m| comes from the truth, not an established class envelope.
For a common-rotor Lipschitz class, nearest-sample interpolation already
gives sup|Delta| <= epsilon + (L+L') rho_K, where rho_K is a certified
covering radius. This tends to epsilon as an irrational sampled orbit
becomes dense. The universal floor previously asserted here was false.
At ten seconds, adequate reconstruction remains unproved; the targeted
functional bounds in the September 22 note preserve cancellations and
do not require resolving each mode separately.

### 3.3 What the shape part of Layer 2 is, exactly

With the rotor known, the samples are the values of h(u) = H(A u) at 200
known points of the cube, and the shape enters only through the twelve
parameters (A, n, theta_0x, theta_0y, g, d_W, p_x, p_y). The finite-record
global statement for the shape is therefore the injectivity modulus of
this twelve-parameter family of analytic functions sampled at those 200
points: an explicit lower bound on the sampled distance between any two
admissible shapes in terms of their parameter distance. A function-space
bound can serve as a sufficient intermediate step if it retains enough
information and covers all competitors; the previous diagnostics did
not rule that out. A usable full-prior modulus remains missing. Two
structural facts point at a possible
explicit modulus: the position is increasing in every tilt and in each
own index, and along the dominant compensation valley (fixed first-order
amplitude (n - 1) A) the third-order response is r(n) times a^3 with r
strictly decreasing, so the sampled vector moves monotonically along the
valley. A proof that turns these monotonicities into a global modulus for
the twelve-parameter sampled family is the open problem.

### 3.3a The decomposition F = E C + R, measured

With the rotor known the sample tilt points u(k) are known, so the sampled
shape map can be decomposed as F(theta) = E C_d(theta) + R_d(theta).
Correction, September 22: the implementation below defines C_d by a
polynomial least-squares projection on a 14^3 Chebyshev grid, expressed in
monomials. It does not compute the center Taylor coefficients. E evaluates
those monomials at the 200 sample points, and R_d is the residual of that
projection. The measured derivative comparison is valid for this map but
cannot be transferred to the algebraic Taylor map used in the subsequent
five-coefficient elimination without another proof. Per instance (case 0,
rotor at truth, parameters scaled by their prior ranges):

| degree | monomials | sigma_min(E) x,y | sup R at samples | sigma_min(J_C) | weakest direction: E J_C v | J_R v | ratio |
|---|---|---|---|---|---|---|---|
| 4 | 35 | 0.77, 0.76 | 1.1e-1 | 0.125 | 0.715 | 2.4e-2 | 30 |
| 5 | 56 | 0.30, 0.30 | 3.4e-2 | 0.121 | 0.715 | 7.8e-3 | 91 |
| 6 | 84 | 0.11, 0.12 | 7.9e-3 | 0.116 | 0.715 | 2.2e-3 | 320 |
| 7 | 120 | 0.007, 0.041 | 1.6e-3 | 0.114 | 0.715 | 6.3e-4 | 1130 |
| 8 | 165 | 0.002, 0.007 | 4.0e-4 | 0.114 | 0.715 | 2.0e-4 | 3610 |

The weakest direction is gap (0.86) against the second and third index
(0.22, 0.32), the y offset (0.29) and d_W (0.11); its sampled signal, 0.715
pattern units per full prior range, equals the smallest singular value of
the full sampled shape Jacobian (0.7149), so the polynomial part carries
the whole weak-direction information at every degree, and the remainder's
sensitivity there is 30 to 3600 times smaller. Locally the contest is won
in every direction. A global modulus needs two explicit global inputs:
(i) the global injectivity modulus of the algebraic map C_d, that is the
stable form of Lemma C. For the last prism all five coefficients
c_0, ..., c_4 of one axis are in closed form in (A, F, tan theta_0, d_W, Q)
(fourth order: D''''(0) = F(F+2)T[(F+1)^2(9+15T^2) - (1+3T^2)] with the
tangent and lateral expansions, verified to 1e-6). The algebraic system of
one axis can have a second real solution with positive d_W: for the data of
a system with A = 0.2403, n = 1.7758, theta_0 = 1.73 degrees, d_W = 166.77,
Q = -10.31, the exact elimination finds that system and a second one at
the same beam angle, both with residual 1e-15 (near normal incidence the
even coefficients carry only the lateral term and the odd ones only the
angular term, and the inverse condition number of the one-axis map is 1e-5
to 1e-9 over the prior). Correction of September 20: the second solution
has index 1.825 (exact certificate: A = 0.23408, n = 1.82469, d_W = 161.03,
Q = -10.137), which is outside the index prior [1.3, 1.8]. The September
18 text called the one-axis map two-to-one "in the box"; the box used then
bounded F and not n. With the index prior enforced that example has one
solution per axis. The pair moves with the truth (truth 1.73 pairs with
1.917, 1.75 with 1.875, 1.7758 with 1.825: a fold near 1.80 for those
values of the other parameters), and in a scan of 300 random truths the two
second solutions found were both outside the prior. Whether a second
solution can fall inside the prior is not known. Every one-axis system also
has the mirror solution (A, T, d_W) -> (-A, -T, -d_W), removed by d_W > 0.
The statement that does not depend on any of this is the joint one: the
ten-coefficient map
(A, n, theta_0x, theta_0y, d_W, Q_x, Q_y) to (c_0..c_4)_x, (c_0..c_4)_y
returned the truth from 2,400 exact fits in 60 trials with zero spurious
solutions and zero deviation. So the stable Lemma C for the last prism is
a statement about the two axes jointly; its proof is an elimination in
seven variables.

Exact elimination per instance is feasible (experiments/lemma_c_elimination.py):
with the data rationalized, d and Q are eliminated linearly from c_0, c_1;
the three remaining equations are of degrees 2, 3, 4 in A; their two
resultants in A have total degree 75 and 93 in (F, T) and a common factor
of degree 7; after removing it the resultant in T is a univariate
polynomial of degree 284 in F, whose real roots in the admissible interval
are counted exactly by Sturm sequences and back-substituted. For the
case-0 last prism this gives exactly one solution in the box, the truth,
in 48 s of exact rational arithmetic: a per-instance proof that those
five coefficients determine the last prism. This is finite algebra on the
fixed data, not a search; a symbolic proof for all data would need the
same computation with the data as parameters, which is out of reach at
these degrees. The full twelve-parameter map has far higher degrees; its
per-instance root counting has not been attempted.

Two-axis exact certificate (September 20, experiments/lemma_c_two_axis.py).
The instance is made exactly rational (n, A, d_W, Q rational and (F + 1, T)
a rational point of the conic (F + 1)^2 = n^2 + (n^2 - 1) T^2, which has
the rational parametrization T = 2 n mu / (n^2 - 1 - mu^2), F + 1 = n + mu
T), so the ten coefficients are exact rationals and the truth is an exact
solution. Per axis: (d_W, Q) are eliminated linearly, with determinant A
den and den = -F (F T^2 + F + 2 T^2 + 1)/(F + 1), which has no zero in the
box; the three remaining equations have degrees 2, 3, 4 in A; every factor
dropped from the two A-resultants is one of F, F + 1, T^2 + 1, F T^2 + F +
2 T^2 + 1, none of which vanishes in the box (this is the degree-7 common
factor reported above, now identified); the two remaining factors have
degrees (11, 10) and (16, 14) in (F, T); their eliminants have degree 284
in F and 290 in T. Real roots of both eliminants in the box are isolated
in rational intervals of width 1e-120, so every solution of the axis lies
over a finite grid of (F, T) pairs (22 to 44 pairs). Exact rational
interval arithmetic then discards grid pairs on which either factor has no
zero, encloses the real roots in A of the quadratic, discards those on
which the cubic or the quartic has no zero, encloses (d_W, Q, n^2) and
applies the prior. Each step only discards points that are certainly not
solutions, so the survivors are an upper bound. A two-axis solution is an
x survivor and a y survivor with the same (A, n^2, d_W). Results:

| instance | algebraic solutions x, y | inside the prior x, y | two-axis solutions | time |
|---|---|---|---|---|
| A = 0.18, n = 1.76, theta = (16.50, -7.67) deg, d_W = 145.4, Q = (-8, 5) | 2, 2 | 1, 1 | 1 (the truth) | 304 s |
| A = 0.24026, n = 1.7758, theta = (1.729, 10.34) deg, d_W = 166.77, Q = (-10.31, 7) | 4, 2 | 1, 1 | 1 (the truth) | 502 s |

The extra algebraic solutions are the mirror solutions and, on the x axis
of the second instance, the index-1.825 solution and its mirror. No
floating point enters the certificate. This is a per-instance proof that
the ten coefficients of the last prism determine its seven parameters
inside the prior; it says nothing yet about perturbed coefficients, for
which a modulus and not only uniqueness is needed.

Scope of the decomposition. The expansion converges in the tilt like
rho^d, rho = A_i / sin(beta_i - alpha_i), the ratio of the tilt range to the
distance of the TIR branch point. At the truth of case 0 this is small,
which is why the remainder is small there. Over the class it is not: at n =
1.8, theta_0 = 25 degrees and an 18 degree wedge the first prism already
has rho = 0.896, and downstream prisms see larger incidence, so admissible
shapes have rho arbitrarily close to one and a degree-8 remainder of the
order of the scale. The decomposition is therefore a tool for a
neighbourhood of a given system, where rho is bounded away from one. It
cannot exclude distant shapes, so item (ii) below is a local task.
Excluding the distant shapes at K = 200 with explicit numbers is the part
of T5 for which no route other than exhaustive computation is known;
Theorem 2 excludes them for long records without numbers.

The remaining piece for a per-instance local modulus of the finite-record
shape map is the direction-dependent bound on the remainder: along the
weak direction, J_R v = (J_F - E J_C) v is a difference of two sampled
Jacobians, both enclosable over a parameter box by the exact-range
Jacobian, so a chain of certified enclosures (strong directions pinned
first by the crude bound, then the weak direction on the resulting narrow
box) is a finite fixed-instance computation. Not built.
(ii) a direction-dependent global Lipschitz bound for R_d over the box: a
crude bound by twice its supremum fails (it exceeds the weak-direction
signal across the whole prior), so the remainder must be bounded along
weak directions separately, which is a Cauchy-type estimate on the
high-order coefficient functions of the shape parameters.
These are finite, explicit tasks. They are not done.

### 3.4 Summary of Layer 2

Qualitative form: proved (Theorem 2), constants not explicit. Rotor
coordinates: finite-record identification with explicit per-instance
constants, failure classes weak wedge (through the margin of Lemma D) and
near-rational relation. Shape coordinates: reduced to the injectivity
modulus of a twelve-parameter sampled analytic family; function-space
routes provably too weak by two to three orders of magnitude; the last
prism's truncated two-axis coefficient map has an exact per-instance
uniqueness certificate; the explicit modulus at K = 200 is open.

## 4. What this changes

Speeds stored in a computer are rational numbers, so no stored system
satisfies the hypothesis of rational independence literally. The stability
theorem covers them: by Theorem 2' and the triangle inequality, for every
non-exceptional theta* and delta there are a neighbourhood U of theta* and
an allowance epsilon_0 such that, for every system theta** in U, rational
or not, every system of the class whose trace is within epsilon_0 of that
of theta** on the window lies within 2 delta of theta**. This neighborhood
statement does not replace rational independence by an unquantified
low-order nonresonance test: explicit constants for such a replacement
have not been proved.

Every failure class in the archive and in the batteries is now a
hypothesis of Theorem 1 or a constant of Theorem 2, not an empirical label.
After September 20 the hypotheses are two (nonzero wedges, no rational
relation) plus membership in the class T, which is certified per instance.
The exceptional set is explicit and matches the constructed ambiguities.
The three lemmas are the structural content that the spectral solver has
used implicitly since July; Lemma A also explains why the lattice method
must use the complex scan (handedness separates generators from
harmonics). Nothing here recovers an archive case or changes a count; the
global finite-record statement (T5) remains a stability theorem to be
proved, and its cost is analysis, not computation.

## 5. Evidence

- experiments/identifiability_lemmas.py: normal-incidence Taylor
  coefficients against the model (mode taylor) and the polarization
  signature on a long synthetic record (mode polarization); results under
  experiments/results/identifiability_2026_09_18/.
- The tilt-monotonicity and gain surveys of experiments/t5_rotor_ordering.py.
- experiments/identifiability_lemmas.py, mode continuation: the three
  claims of the rigor pass of Lemma C (square-root exponent, no
  intervening singularity on the upper side, residue formula) at 30 digits
  (continuation.json).
- experiments/identifiability_lemmas.py, mode strata: exact and weak null
  directions of the record map on each exceptional stratum (strata.json).
- experiments/tilt_monotone_exact.py: Theorem T against finite differences
  (tilt_exact_verify.json) and its margins on the battery
  (tilt_exact_battery.json).
- experiments/identifiability_lemmas.py, mode dominance: Lemma D, its
  explicit margins and the identification rule of Proposition 2.4 on the 28
  admissible battery truths (dominance.json).
- experiments/lemma_c_two_axis.py: exact two-axis uniqueness certificate of
  the last prism's truncated coefficient map (lemma_c_two_axis.json).
- The single-rotor response formula of the chain-position argument agrees
  with the exact model to 1e-13 on 2,400 responses (all three positions,
  both axes, 400 random admissible shapes).

## 6. Final statement (September 20)

Proved. Theorem T: the position is increasing in tilt i exactly when the
scalar inequality (T_i) holds, with explicit regime conditions. Lemmas A,
B, D and C with the chain-position argument, and the constructive layer
stripping of section 2.6, in which only the last prism needs an unstable
step. Theorem 3: with one inert prism, the record determines everything
except the speed and phase of a zero wedge and, for an inert first prism,
the explicit three-dimensional fiber through the ray entering prism 2.
Theorem 1: within the class
T, a system with nonzero wedges and rationally independent speeds is
determined by its ideal record; the exceptional set is a zero wedge or a
rational relation, and every exact ambiguity known to the project lies in
it. Theorems 1' and 2': the same from the continuous trace on any time
window, however short, by analyticity in time, with stability on a compact
class. Theorem 2: the sampled version, which needs a long enough record
and speeds independent of the sampling rate; those two clauses are
artifacts of sampling.

Certified per instance, by finite computations on fixed data: membership
in the class T (28 of 28 admissible battery truths); rank and local
second-order bounds (the existing certificates); uniqueness of the last
prism's truncated two-axis coefficient system inside the prior (two exact
instances).

Not proved. Explicit confinement constants for the given 200-sample
record, which is what T5 asks for. The slow tilt expansion near TIR and
the measured failures of the tested box methods remain relevant
obstacles. They do not establish that exhaustive computation is necessary,
and the earlier universal function-space floor claim was incorrect.
The September 22 implicit inverse, algebraic chain ordering and targeted
readout give a new finite compositional route. Its numerical conditioning
and full-prior finite-scan premises must still be supplied. Rational
independence retains its literal meaning in these theorems; replacing it
with a finite nonresonance check needs a separate quantitative theorem.
T5 remains open under its fixed criterion.
