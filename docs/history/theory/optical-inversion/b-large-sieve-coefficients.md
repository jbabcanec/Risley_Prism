> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/B_large_sieve_coefficients.md)

# B. Coefficient recovery with explicit constants

September 28, 2026. Target B of `BRIEF.md`. This note proves an explicit
lower bound on the smallest singular value of the lattice sampling matrix
E in terms of the record length K and the minimum circular separation
delta of the lattice lines, and derives from it the coefficient-recovery
theorem for the least-squares estimate with all constants explicit. One
classical inequality is used, the uniform-separation generalized Hilbert
inequality of Montgomery and Vaughan (1974),
together with Euler's partial fraction expansion of pi cot(pi a). Every
other step is proved here. The algebraic identities and the integer
constants are checked exactly in `experiments/p2_theory_2026_09_28/B_*.py`
(sympy rational-function arithmetic and exact rationals; no floating
point). Section 7 evaluates the hypothesis for the standard record.

Labels follow the brief. Theorem and Lemma: proved here. Proposition:
proved, routine. Remark: not used in any proof. Nothing in this note is
conjectural; what is open is listed in section 8.

## 0. Results

Notation is fixed in section 1. Frequencies are in Hz; f_s is the sampling
rate; K the number of samples; Lambda = {m in Z^P : |m|_1 <= Kmax} the
lattice set, L = #Lambda; delta the minimum circular separation modulo f_s
of the lattice line frequencies m . N, m in Lambda.

- Lemma 1 (cosecant form of the generalized Hilbert inequality).
- Lemma 2 (two-sided bound for equally spaced samples): for reduced
  frequencies pairwise at circular distance >= delta',
  (N - 1/delta') sum |b_r|^2 <= sum over N consecutive integers n of
  |sum_r b_r e(n x_r)|^2 <= (N + 1/delta') sum |b_r|^2.
- Theorem 1 (singular values of E): if delta > f_s/K then
  K - f_s/delta <= sigma_min(E)^2 <= sigma_max(E)^2 <= K + f_s/delta.
- Proposition 1 (counting): the hypothesis forces L <= f_s/delta < K;
  closed forms of L(P, Kmax); the caps Kmax <= 9 (P = 2) and Kmax <= 4
  (P = 3) at K = 200.
- Proposition 2 (nonresonance form): delta = min over 0 < |d|_1 <= 2 Kmax
  of dist(d . N, f_s Z).
- Theorem 2 (coefficient recovery): |c_hat - c|_2 <= (sqrt(2K) eta +
  |r|_2)/sigma_min <= (sqrt(2K) eta + sqrt(K) tau_inf)/sigma_min for the
  least-squares estimate from both axes; per-axis form; and the
  estimator-free form for any two compatible coefficient vectors.
- Corollary 1 (sup norm on the torus): the truncated torus function is
  known to sqrt(L) |c_hat - c|_2 + tau_inf uniformly.
- Proposition 3 (tail transfer refinement), Proposition 4 (rotor
  perturbation, what an error in N costs), Proposition 5 (the ridge
  estimator of `risley_lattice/lattice.py`).
- Section 7: for K = 200, f_s = 20 the hypothesis is delta > 0.1 Hz over
  all L lines; explicit tables.

## 1. Setting

Samples t_k = k/f_s, k = 0, ..., K - 1 (standard record f_s = 20 Hz,
K = 200, T = K/f_s = 10 s). Write e(u) = exp(2 pi i u). For a real u,
||u|| = dist(u, Z) is the circular distance on R/Z, and for a frequency f
in Hz, dist(f, f_s Z) = f_s ||f/f_s|| is the circular distance modulo the
sampling rate (aliasing distance).

Speeds N in R^P. Lattice set Lambda = {m in Z^P : |m|_1 <= Kmax}, L = #Lambda.
Line frequencies f_m = m . N (Hz) and reduced frequencies x_m = f_m/f_s
(cycles per sample). Separation

    delta = min over m != m' in Lambda of dist(f_m - f_m', f_s Z)  (Hz),
    delta' = delta/f_s  (cycles per sample).

Sampling matrix E in C^{K x L}, E_{k,m} = exp(2 pi i f_m t_k) = e(k x_m).
It depends on N only through the x_m modulo 1, so aliasing is built in.
E is a Vandermonde matrix with nodes e(x_m) on the unit circle.

Record. For an admissible system the torus functions G_x, G_y are real
analytic on T^P (no total internal reflection on the compact torus; theory
note section 3.0a), so their Fourier series converge absolutely:

    G_x(gamma) = sum_{m in Z^P} zeta^x_m exp(i m . gamma),  sum_m |zeta^x_m| < inf,

and likewise for y. The explicit decay rate is target C. The record is
x(t_k) = G_x(ay + omega t_k), omega = 2 pi N, hence

    x(t_k) = sum_m c^x_m e(k x_m),   c^x_m = zeta^x_m exp(i m . ay),

and the same for y. The phases ay enter only as the unimodular factors
exp(i m . ay); |c^x_m| = |zeta^x_m|. The complex record is

    z_k = x(t_k) + i y(t_k) = sum_m c_m e(k x_m),   c_m = c^x_m + i c^y_m.

Observation: x^obs_k, y^obs_k are the observed positions on the two axes,
w^obs_k = x^obs_k + i y^obs_k = z_k + e_k with |Re e_k| <= eta and
|Im e_k| <= eta (the per-axis allowance of the brief), so |e_k| <= sqrt(2) eta
and |e|_2 <= sqrt(2K) eta.

Truncation. c_Lambda = (c_m)_{m in Lambda} in C^L, and

    r_k = sum_{m not in Lambda} c_m e(k x_m),
    tau_inf = sum_{m not in Lambda} |c_m| >= sup_k |r_k|,   |r|_2 <= sqrt(K) tau_inf.

Per axis tau^x_inf = sum_{m not in Lambda} |c^x_m|, and since
|c_m| <= |c^x_m| + |c^y_m|, tau_inf <= tau^x_inf + tau^y_inf. With this

    w^obs = E c_Lambda + r + e.                                          (1.1)

Hypotheses used below: (H1) N is known (Proposition 4 covers an estimate of
N); (H2) delta > f_s/K; (H3) the tail sum tau_inf is finite (it is, by
analyticity; its size is target C's); (H4) the allowance eta. The matrix
statements need no optical monotonicity or wedge/glass condition beyond
the supplied representation and bounds. The physical
expansion (1.1) nevertheless requires the torus function to be defined
on the whole torus and its coefficients to be absolutely summable;
sample-only admissibility does not supply these hypotheses. Explicit
whole-torus envelopes are now given in C_analyticity_tail.md.

## 2. The classical input

**Theorem MV (Montgomery and Vaughan 1974, Theorem 1).** Let lambda_1, ...,
lambda_R be distinct real numbers with |lambda_r - lambda_s| >= Delta for
r != s, and a_1, ..., a_R complex. Then

    | sum_{r != s} a_r conj(a_s) / (lambda_r - lambda_s) | <= (pi/Delta) sum_r |a_r|^2.

Reference: [MV74], Theorem 1. The constant pi is best possible (same paper).
This is the only external inequality used. Versions of Lemmas 1 and 2 below
are stated in [MV74], [MV73] and the survey [M78]; they are proved here from
Theorem MV so that the note carries its own proofs and the constants can be
checked.

**Euler's expansion (classical).** For a not in Z,

    pi cot(pi a) = lim_{J -> inf} sum_{|j| <= J} 1/(a + j).

Reference: [A79], Chapter 5, Section 2.1.

**Corollary E.** For a not in Z, with symmetric partial sums,

    pi / sin(pi a) = lim_{J -> inf} s_J(a),   s_J(a) = sum_{|j| <= J} (-1)^j/(a + j).

Proof. cot(u/2) - cot(u) = csc(u) (as an identity of rational functions in
w = exp(i u/2); exact check (3) in `B_identities_check.py`). With u = pi a,
pi/sin(pi a) = pi cot(pi a/2) - pi cot(pi a). By Euler's expansion,
sum_{|j| <= J} 1/(a/2 + j) = sum_{|i| <= 2J, i even} 2/(a + i), so

    sum_{|j| <= J} 1/(a/2 + j) - sum_{|i| <= 2J} 1/(a + i)
      = sum_{|i| <= 2J} (2 [i even] - 1)/(a + i) = s_{2J}(a),

and the left side tends to pi cot(pi a/2) - pi cot(pi a) = pi/sin(pi a) as
J -> inf. Also s_{2J+1}(a) - s_{2J}(a) = -(1/(a + 2J + 1) + 1/(a - 2J - 1))
tends to 0. Hence s_J(a) -> pi/sin(pi a). QED

## 3. Lemma 1: the cosecant form

**Lemma 1.** Let x_1, ..., x_R be real, R >= 2, with ||x_r - x_s|| >= delta'
> 0 for r != s (so delta' <= 1/2). For complex a_1, ..., a_R,

    | sum_{r != s} a_r conj(a_s) cosec(pi (x_r - x_s)) | <= (1/delta') sum_r |a_r|^2.

Proof. Fix an integer Q >= 1 and consider the RQ real numbers
lambda_{r,q} = x_r + q, 1 <= r <= R, 1 <= q <= Q, with coefficients
a_{r,q} = (-1)^q a_r. They are distinct, and their minimum separation is at
least delta': for r = s, q != q' it is |q - q'| >= 1 >= delta'; for r != s it
is |x_r - x_s + (q - q')| >= ||x_r - x_s|| >= delta'. Theorem MV gives

    | S_Q | <= (pi/delta') sum_{r,q} |a_{r,q}|^2 = (pi/delta') Q sum_r |a_r|^2,   (3.1)

    S_Q = sum_{(r,q) != (s,q')} a_{r,q} conj(a_{s,q'}) / (lambda_{r,q} - lambda_{s,q'}).

Split S_Q. The terms with r = s and q != q' give
|a_r|^2 sum_{q != q'} (-1)^{q+q'}/(q - q') = 0, since the summand changes sign
under q <-> q'. The terms with r != s give, with (-1)^{q+q'} = (-1)^{q-q'}
and j = q - q' (the number of pairs (q, q') in [1, Q]^2 with q - q' = j is
Q - |j|),

    sum_{r != s} a_r conj(a_s) sum_{|j| <= Q-1} (Q - |j|) (-1)^j / (x_r - x_s + j)
      = Q sum_{r != s} a_r conj(a_s) sigma_Q(x_r - x_s),

    sigma_Q(a) = sum_{|j| <= Q-1} (1 - |j|/Q) (-1)^j/(a + j) = (1/Q) sum_{J=0}^{Q-1} s_J(a),

the last equality because the index j appears in exactly Q - |j| of the
partial sums s_0, ..., s_{Q-1}. So sigma_Q(a) is the Cesaro mean of
s_0(a), ..., s_{Q-1}(a), and by Corollary E it converges to pi/sin(pi a)
for every a not in Z. Dividing (3.1) by Q,

    | sum_{r != s} a_r conj(a_s) sigma_Q(x_r - x_s) | <= (pi/delta') sum_r |a_r|^2

for every Q. The differences x_r - x_s are not integers (their circular
distance is >= delta' > 0), the sum over (r, s) is finite, so letting Q -> inf
gives | sum_{r != s} a_r conj(a_s) pi cosec(pi (x_r - x_s)) | <=
(pi/delta') sum |a_r|^2. Divide by pi. QED

## 4. Lemma 2: the two-sided bound for equally spaced samples

**Lemma 2.** Let x_1, ..., x_R be real with ||x_r - x_s|| >= delta' > 0 for
r != s, let M be an integer, N >= 1 an integer, and b in C^R. Then

    (N - 1/delta') sum_r |b_r|^2 <= sum_{n=M+1}^{M+N} | sum_r b_r e(n x_r) |^2
                                 <= (N + 1/delta') sum_r |b_r|^2.

Proof. For R = 1 the middle term equals N |b_1|^2 and both bounds hold.
Let R >= 2. Expanding the square,

    sum_{n=M+1}^{M+N} | sum_r b_r e(n x_r) |^2
      = N sum_r |b_r|^2 + sum_{r != s} b_r conj(b_s) sum_{n=M+1}^{M+N} e(n (x_r - x_s)).

For a not in Z the geometric sum is

    sum_{n=M+1}^{M+N} e(n a) = e((M + (N+1)/2) a) sin(pi N a)/sin(pi a)        (4.1)

(identity of rational functions in z = exp(i pi a), w = e(M a); exact check
(1) for N = 1..12; the general case is the geometric series
e((M+1)a)(e(Na) - 1)/(e(a) - 1) with e(Na) - 1 = e(Na/2) 2i sin(pi N a) and
e(a) - 1 = e(a/2) 2i sin(pi a)). Write sin(pi N a) = (e(Na/2) - e(-Na/2))/(2i)
and put

    u_r = b_r e((M + N + 1/2) x_r),   v_r = b_r e((M + 1/2) x_r),

so that b_r conj(b_s) e((M + (N+1)/2 + N/2)(x_r - x_s)) = u_r conj(u_s) and
b_r conj(b_s) e((M + (N+1)/2 - N/2)(x_r - x_s)) = v_r conj(v_s). The cross
term becomes

    (1/(2i)) [ sum_{r != s} u_r conj(u_s) cosec(pi (x_r - x_s))
             - sum_{r != s} v_r conj(v_s) cosec(pi (x_r - x_s)) ]           (4.2)

(exact check (2): identity in z_r = exp(i pi x_r), b_r = p_r + i q_r for
R = 2, 3, N = 1..4, M in {-1, 0, 2}). Since |u_r| = |v_r| = |b_r|, Lemma 1
bounds each of the two sums in (4.2) by (1/delta') sum |b_r|^2, so the cross
term has modulus at most (1/2)(2/delta') sum |b_r|^2 = (1/delta') sum |b_r|^2.
QED

Remark 4.1 (sharpness of the constant, within one unit). For x = (0, 1/2),
delta' = 1/2, and N odd, the sum over n = 0..N-1 of |b_1 + (-1)^n b_2|^2
equals N(|b_1|^2 + |b_2|^2) + 2 Re(b_1 conj(b_2)), whose minimum over unit
vectors is N - 1. Lemma 2 gives N - 2. So the lower constant of Lemma 2 is
within one unit of the exact minimum in this example, and no bound of the
form N - C/delta' holds in general with C < 1/2.

Remark 4.2 (Selberg's variant; not used). The Beurling-Selberg extremal
functions ([V85]) give, by Poisson summation against a majorant or minorant
of an interval whose integer points are exactly M+1, ..., M+N and whose
Fourier transform is supported in [-delta', delta'], the upper bound
N - 1 + 1/delta' (Selberg's form of the large sieve, closed interval of
length N - 1) and, with the minorant of an interval of length N + 1
(endpoints approached from inside), the lower bound N + 1 - 1/delta'. This
would improve Theorem 1 by one unit in sigma_min^2. It is not used, so that
the note depends on Theorem MV alone; all arithmetic below uses
K - f_s/delta.

Remark 4.3 (Ingham). Ingham's inequality [I36] is the continuous-time
analogue (integral over a window longer than the reciprocal gap). For
equally spaced samples Lemma 2 is already discrete and its constant is
sharper than what a discretization of Ingham's inequality gives, so it is
the form used.

## 5. Theorem 1: singular values of E

**Theorem 1.** Let N in R^P, Lambda = {m : |m|_1 <= Kmax}, L = #Lambda, and
suppose the line frequencies f_m = m . N, m in Lambda, satisfy

    dist(f_m - f_m', f_s Z) >= delta  for all m != m' in Lambda,   delta > f_s/K.   (H2)

Then E in C^{K x L} has full column rank, L <= f_s/delta < K, and

    K - f_s/delta <= sigma_min(E)^2 <= sigma_max(E)^2 <= K + f_s/delta,

    ||E^+||_2 = 1/sigma_min(E) <= (K - f_s/delta)^{-1/2},
    kappa(E) = sigma_max/sigma_min <= ((K + f_s/delta)/(K - f_s/delta))^{1/2}.

Proof. In cycles per sample the hypothesis reads ||x_m - x_m'|| >= delta' =
delta/f_s > 1/K for m != m'. For b in C^L with |b|_2 = 1,

    |E b|_2^2 = sum_{k=0}^{K-1} | sum_{m in Lambda} b_m e(k x_m) |^2,

which is the middle term of Lemma 2 with M = -1, N = K, R = L. Hence
K - 1/delta' <= |E b|_2^2 <= K + 1/delta', and since sigma_min(E)^2 =
min_{|b|=1} |E b|^2 and sigma_max(E)^2 = max_{|b|=1} |E b|^2 (K >= L is shown
next), the bounds follow. Counting: L points on the circle R/Z with pairwise
circular distance >= delta' have L consecutive gaps summing to 1, each
>= delta', so L delta' <= 1, that is L <= f_s/delta < K. As K - 1/delta' > 0,
sigma_min > 0 and E has full column rank. QED

Consistency: sum_i sigma_i^2 = ||E||_F^2 = KL, so the mean of the sigma_i^2 is
K and the two bounds bracket it; the lower bound is at most K - L.

**Proposition 1 (counting).** (a) L(P, Kmax) = sum_{j=0}^{min(P, Kmax)}
2^j C(P, j) C(Kmax, j). In particular

    L(2, B) = 2 B^2 + 2 B + 1,   L(3, B) = (4 B^3 + 6 B^2 + 8 B + 3)/3,

    P = 2, B = 1..10:  5, 13, 25, 41, 61, 85, 113, 145, 181, 221,
    P = 3, B = 1..7:   7, 25, 63, 129, 231, 377, 575.

(b) Hypothesis (H2) implies L(P, Kmax) <= K - 1. At K = 200 this allows
Kmax <= 9 for P = 2 (181 lines; Kmax = 10 has 221) and Kmax <= 4 for P = 3
(129 lines; Kmax = 5 has 231). At K = 1600 (the 80 s archive record) it
allows Kmax <= 27 for P = 2 (1513 lines) and Kmax <= 10 for P = 3 (1561
lines).

Proof. (a) A lattice point with exactly j nonzero coordinates is fixed by
the choice of those coordinates (C(P, j)), their signs (2^j) and their
magnitudes, positive integers with sum <= Kmax (C(Kmax, j) choices). The
closed forms follow by summing; they are verified against direct
enumeration for Kmax = 0..12 in `B_lattice_counts.py` (a). (b) is Theorem
1's inequality L <= f_s/delta < K with integers; the caps are read off the
table (`B_lattice_counts.py` (b)). QED

**Proposition 2 (nonresonance form of the separation).** For every Kmax >= 1,

    {m - m' : m, m' in Lambda} = {d in Z^P : |d|_1 <= 2 Kmax},

hence

    delta = min over d in Z^P, 0 < |d|_1 <= 2 Kmax, of dist(d . N, f_s Z),

and (H2) is the finite set of (L(P, 2 Kmax) - 1)/2 inequalities (d up to
sign) dist(d . N, f_s Z) > f_s/K. Their number is 4 Kmax^2 + 2 Kmax for
P = 2 (20, 42, 72, 110 at Kmax = 2, 3, 4, 5) and 12, 64, 188, 416 for P = 3
at Kmax = 1, 2, 3, 4.

Proof. If m, m' in Lambda then |m - m'|_1 <= 2 Kmax. Conversely let
|d|_1 <= 2 Kmax. Choose m with 0 <= m_i sgn(d_i) <= |d_i| for each i and
|m|_1 = ceil(|d|_1/2) (raising coordinates one unit at a time from 0 to
|d_i| realizes every value of |m|_1 between 0 and |d|_1). Then m' = m - d
has |m'_i| = |d_i| - |m_i|, so |m'|_1 = floor(|d|_1/2) <= Kmax and
|m|_1 = ceil(|d|_1/2) <= Kmax. The separation of the pair (m, m') is
dist(d . N, f_s Z), which gives the formula for delta. Exact enumeration for
P = 2, 3, Kmax = 1..6 in `B_lattice_counts.py` (c). QED

Two consequences. The conditions d = m and d = 2m are included, so (H2)
requires every lattice line to stay at least delta from DC (0 mod f_s) and
every pair (m, -m) to stay at least delta apart, that is every line at
least delta/2 from the Nyquist frequency f_s/2 = 10 Hz and from DC. For
the real signal of one axis this is not an artifact: at exactly 10 Hz the
sampled sine sin(pi k) vanishes identically, so the phase of that line is
unobservable. And since |d . N| <= 3.5 |d|_1 <= 7 Kmax on the prior, only
|j| <= (7 Kmax + delta)/20 matter in dist(d . N, 20 j); for Kmax <= 2 only
j = 0 does, and (H2) is then the real-line condition |d . N| >= delta for
0 < |d|_1 <= 2 Kmax, with no aliasing involved.

## 6. Theorem 2: coefficient recovery

**Theorem 2.** Assume (H1)-(H4) of section 1, so that (1.1) holds and
Theorem 1 applies. Let c_hat = E^+ w^obs be the least-squares estimate
from the complex record, and c_hat^x = E^+ x^obs, c_hat^y = E^+ y^obs the
estimates from each real axis separately (c_hat = c_hat^x + i c_hat^y by
linearity).

(a) Least squares, both axes:

    |c_hat - c_Lambda|_2 <= (|e|_2 + |r|_2)/sigma_min(E)
                         <= (sqrt(2K) eta + sqrt(K) tau_inf) / (K - f_s/delta)^{1/2}.

(b) Least squares, one axis (x; likewise y):

    |c_hat^x - c^x_Lambda|_2 <= (sqrt(K) eta + sqrt(K) tau^x_inf) / (K - f_s/delta)^{1/2}.

(c) Estimator-free form. Let a second system have the same speeds N,
coefficients c'_m and tail tau'_inf, and let both systems' records lie
within eta per axis of the same observation. Then

    |c_Lambda - c'_Lambda|_2 <= (2 sqrt(2K) eta + sqrt(K)(tau_inf + tau'_inf)) / (K - f_s/delta)^{1/2}.

Proof. (a) By Theorem 1, E has full column rank, E^+ = (E^* E)^{-1} E^*,
E^+ E = I and ||E^+||_2 = 1/sigma_min(E). From (1.1),
c_hat - c_Lambda = E^+ (r + e), so |c_hat - c_Lambda|_2 <= (|r|_2 + |e|_2)/
sigma_min. Insert |e|_2 <= sqrt(2K) eta, |r|_2 <= sqrt(K) tau_inf and
Theorem 1. (b) The same with the real record x^obs = E c^x_Lambda + r^x +
e^x, |e^x|_2 <= sqrt(K) eta, |r^x|_2 <= sqrt(K) tau^x_inf. (c) The two
records differ by at most 2 eta per axis at every sample, so
|z - z'|_2 <= 2 sqrt(2K) eta, and E (c_Lambda - c'_Lambda) = (z - r) -
(z' - r') = (z - z') - (r - r'); divide by sigma_min. QED

Remarks. (i) The identity |c_hat - c_Lambda|_2^2 = |c_hat^x - c^x_Lambda|_2^2 +
|c_hat^y - c^y_Lambda|_2^2 holds: E^+ applied to a real vector on the
symmetric set Lambda returns a conjugate-symmetric vector (conjugation
together with m -> -m maps the least-squares problem to itself and the
minimizer is unique), and for conjugate-symmetric u, v on a symmetric set
the cross term sum_m Im(conj(u_m) v_m) cancels in pairs (m, -m). So (a) is
the joint bound and (b) the per-axis bound of the same estimate. (ii) The
estimate recovers c_m = zeta_m exp(i m . ay); the moduli |zeta_m| are
recovered directly and the phases up to the rotor phases ay, which come
from target A. (iii) If two lattice lines coincide modulo f_s (a rational
relation between the speeds and f_s), E has two equal columns, sigma_min = 0,
and only c_m + c_m' is determined; (H2) is the quantitative exclusion of
this exact ambiguity of Theorem 1 of the theory note. (iv) Lines closer
than delta but not coinciding are not covered: the theorem gives nothing
for them, and `lattice.py` merges lines closer than 0.012 Hz at 10 s as a
heuristic; between 0.012 Hz and f_s/K = 0.1 Hz the code fits but nothing
is certified.

**Corollary 1 (uniform error of the reconstructed torus function).** Let
C_hat(gamma) = sum_{m in Lambda} c_hat_m exp(i m . gamma) and
Z(gamma) = G_x(ay + gamma) + i G_y(ay + gamma) = sum_{m in Z^P} c_m exp(i m . gamma).
Then for every gamma in T^P

    |C_hat(gamma) - Z(gamma)| <= sqrt(L) |c_hat - c_Lambda|_2 + tau_inf
       <= sqrt(L) (sqrt(2K) eta + sqrt(K) tau_inf)/(K - f_s/delta)^{1/2} + tau_inf,

and Re C_hat, Im C_hat approximate G_x(ay + .), G_y(ay + .) within the same
bound (|Re w| <= |w|).

Proof. |sum_{m in Lambda} (c_hat_m - c_m) e^{i m . gamma}| <= sum |c_hat_m - c_m|
<= sqrt(L) |c_hat - c_Lambda|_2 (Cauchy-Schwarz), and the omitted part of
the series is bounded by tau_inf. QED

This is the input to target D: the torus function in the record's phase
origin, with an explicit uniform error eps_G(eta, K, Kmax, delta, tau_inf)
= sqrt(L) (sqrt(2K) eta + sqrt(K) tau_inf)/(K - f_s/delta)^{1/2} + tau_inf.

**Proposition 3 (tail transfer refinement).** For a real a not in Z,
|sum_{k=0}^{K-1} e(k a)| = |sin(pi K a)/sin(pi a)| <= min(K, 1/(2 ||a||)),
because sin(pi u) >= 2u on [0, 1/2]. Hence, splitting the tail into the
lines m' not in Lambda with dist(f_m' - f_m, f_s Z) >= delta_t for every
m in Lambda (coefficient sum tau_1) and the rest (coefficient sum tau_2),

    |E^+ r|_2 <= sqrt(L) (f_s/(2 delta_t)) tau_1 / sigma_min^2 + sqrt(K) tau_2 / sigma_min.

Proof. E^+ r = (E^* E)^{-1} E^* r and ||(E^* E)^{-1}||_2 = 1/sigma_min^2. For
the first group, |(E^* r_1)_m| <= sum_{m'} |c_m'| /(2 ||x_m' - x_m||) <=
tau_1 f_s/(2 delta_t), so |E^* r_1|_2 <= sqrt(L) tau_1 f_s/(2 delta_t). For the
second group use the crude bound of Theorem 2. QED

The refinement helps only when delta_t is large compared with f_s/K; at
the standard record with L = 25, sigma_min^2 = 100, delta_t = 2 Hz the first
term is 0.25 tau_1 against the crude 1.41 tau_1. It is recorded for target D
and is not needed for Theorem 2.

**Proposition 4 (rotor perturbation).** Let N' be an estimate of N and
E' = E(N'). With S_2 = sum_{k=0}^{K-1} t_k^2 = (K-1)K(2K-1)/(6 f_s^2) and
Q_P(Kmax) = sum_{m in Lambda} m_1^2 (so that sum_{m in Lambda} m_i m_j =
Q_P delta_ij by the reflection and permutation symmetries of Lambda),

    ||E' - E||_2 <= ||E' - E||_F <= 2 pi sqrt(S_2 Q_P(Kmax)) |N' - N|_2
                                 <= 2 pi sqrt(S_2 L) Kmax |N' - N|_inf,

    sigma_min(E') >= sigma_min(E) - ||E' - E||_2   (Weyl),

Assume in addition sigma_min(E')>0, for example as certified by
||E'-E||_2<sigma_min(E), or directly by Theorem 1 at the estimated lines.
Then the least-squares estimate at the wrong rotor, c_hat' = E'^+ w^obs,
satisfies

    |c_hat' - c_Lambda|_2 <= ( ||E' - E||_2 |c_{Lambda minus {0}}|_2 + |r|_2 + |e|_2 ) / sigma_min(E').

The DC column of E'-E is zero, which justifies omitting it from the
coefficient norm. The perturbation term is present at every nonzero
speed error, not only when the singular-value bound deteriorates.

Values: Q_2(B) = B(B+1)(B^2+B+1)/3, so Q_2 = 2, 14, 52, 140, 310, 602 for
B = 1..6; Q_3 = 2, 18, 84, 276, 726, 1638 for B = 1..6. At K = 200,
f_s = 20: S_2 = 26467/4, 2 pi sqrt(S_2) < 512, so

    ||E' - E||_2 < 512 sqrt(Q_P(Kmax)) |N' - N|_2:
    P = 2: < 3700 |N'-N|_2 (Kmax = 3), < 6060 |N'-N|_2 (Kmax = 4);
    P = 3: < 4700 |N'-N|_2 (Kmax = 3), < 8510 |N'-N|_2 (Kmax = 4).

Proof. |E'_{k,m} - E_{k,m}| = |exp(2 pi i (m . (N'-N)) t_k) - 1| =
2 |sin(pi (m . (N'-N)) t_k)| <= 2 pi |m . (N'-N)| t_k. Summing the squares over
k and m, ||E'-E||_F^2 <= (2 pi)^2 S_2 sum_m (m . (N'-N))^2 = (2 pi)^2 S_2 Q_P
|N'-N|_2^2, using sum_m (m . v)^2 = v^T (sum_m m m^T) v = Q_P |v|_2^2. The
cruder form uses |m . v| <= |m|_1 |v|_inf <= Kmax |v|_inf. Weyl's inequality
for singular values gives the second line. For the third,
w^obs = E' c_Lambda + (E - E') c_Lambda + r + e, so c_hat' - c_Lambda =
E'^+ ((E - E') c_Lambda + r + e). Q_2 in closed form: sum_{a=1}^{B} 2 a^2
(2(B-a)+1) = B(B+1)(B^2+B+1)/3; both Q tables and the vanishing of the
mixed moments are checked by enumeration in `B_lattice_counts.py` (f). QED

What this asks of target A: to lose at most one unit of sigma_min (from
sigma_min >= 10 at delta = 0.2 Hz, say), the speeds must be confined to
|N' - N|_2 <= 1/3700 = 2.7e-4 Hz for P = 2, Kmax = 3, and to about 1.2e-4 Hz
for P = 3, Kmax = 4. This only preserves conditioning. To keep the
numerator's rotor contribution below sqrt(2K) eta also requires, for
P=2 and Kmax=3,

    |N'-N|_2 <= 20 eta/[3700 |c_{Lambda minus {0}}|_2].

The coefficient norm is the root mean square of the mean-subtracted
truncated pattern over the torus. A usable theorem must bound it, for
example from C, and charge this error even below 2.7e-4 Hz.

**Proposition 5 (the ridge estimator of `lattice.py`).** For lambda >= 0
let c_hat_lambda = (E^* E + lambda I)^{-1} E^* w^obs. Then

    |c_hat_lambda - c_Lambda|_2 <= (|r|_2 + |e|_2)/sigma_min + lambda |c_Lambda|_2/(sigma_min^2 + lambda).

Proof. c_hat_lambda - c_Lambda = (E^*E + lambda I)^{-1} E^* (r + e) -
lambda (E^*E + lambda I)^{-1} c_Lambda. The first operator has singular
values sigma_i/(sigma_i^2 + lambda) <= 1/sigma_i <= 1/sigma_min; the second
has norm lambda/(sigma_min^2 + lambda). QED

`lattice_fit` uses lambda = 1e-9 K in `sharp` mode (bias <= 2e-7 |c|_2/
sigma_min^2 at K = 200, negligible against eta) and lambda = 0.0025 K = 0.5
by default (bias up to 0.5 |c|_2/sigma_min^2, about 0.005 |c|_2 at
sigma_min^2 = 100, which is not negligible for a guarantee). The certified
estimator is plain least-squares (lambda = 0), or a ridge estimate with
the displayed bias explicitly included. The
merging of near-coincident lines in the default mode lies outside the
theorem (remark (iv) above). The guard `len(K0) <= 0.75 len(zm)` in
`lattice_fit` is a heuristic form of Proposition 1(b), L < K.

Masked records need a separate bound. If r rows are removed from the
original K consecutive samples, each removed row has squared norm L.
Therefore the retained Gram matrix has

    sigma_min(E_retained)^2 >= K-f_s/delta-r L,

whenever the right side is positive. Indeed subtracting the removed
row outer products changes the Gram matrix in operator norm by at most
r L. Noise and pointwise tails then have vector bounds with sqrt(K-r).
Replacing K by the retained count in the consecutive-sample theorem
without this argument is not valid. Any ridge bias must also be charged
explicitly; a mode name such as 'sharp' is not an error guarantee.

## 7. Evaluation for the standard record

K = 200, f_s = 20 Hz, T = 10 s (`B_lattice_counts.py` (d), (e)).

Separation demanded. (H2) is delta > f_s/K = 0.1 Hz = 1/T: every pair of
lattice lines m . N, m in Lambda, must be more than one Fourier bin apart
modulo 20 Hz. Equivalently (Proposition 2): dist(d . N, 20 Z) > 0.1 Hz for
every d != 0 with |d|_1 <= 2 Kmax.

Bound as a function of delta (exact rationals; the prefactors are the
constants of Theorem 2(a) and (b)):

    delta [Hz]   sigma_min^2 >=   sqrt(2K)/sigma_min <=   sqrt(K)/sigma_min <=
      0.125          40              3.163                 2.237
      0.2           100              2.000                 1.415
      0.25          120              1.826                 1.291
      0.4           150              1.633                 1.155
      0.5           160              1.582                 1.119
      1             180              1.491                 1.055
      2             190              1.451                 1.026

So at delta = 0.2 Hz: |c_hat - c_Lambda|_2 <= 2 eta + 1.415 tau_inf; at
delta = 0.5 Hz: <= 1.582 eta + 1.119 tau_inf; at delta = 1 Hz: <= 1.491 eta +
1.055 tau_inf. In general sigma_min^2 >= K/2 requires K >= 2 f_s/delta, that is
a record of T >= 2/delta seconds; the 10 s record reaches this at delta =
0.2 Hz.

How many lines. P = 2: the L = 2 Kmax^2 + 2 Kmax + 1 lines must be pairwise
> 0.1 Hz apart modulo 20 Hz: 13 lines at Kmax = 2, 25 at 3, 41 at 4, 61 at
5, 85 at 6, 113 at 7, 145 at 8, 181 at 9. Kmax >= 10 is impossible at
K = 200: 221 lines at mutual distance > 0.1 Hz do not fit on a circle of
length 20 Hz (221 x 0.1 > 20). As conditions on N: 20, 42, 72, 110
inequalities (up to sign) at Kmax = 2, 3, 4, 5. P = 3: 7, 25, 63, 129 lines
at Kmax = 1, 2, 3, 4 (12, 64, 188, 416 conditions); Kmax >= 5 is impossible
(231 x 0.1 > 20). The orders used by `lattice.py` (B_FIT = 3, B_REFINE = 4,
P = 3: 63 and 129 lines) sit inside the cap.

P = 1 (explicit). In general
delta=min_{1<=j<=2 Kmax} dist(jN,20 Z). Only when 2 Kmax |N|<20
does this reduce to min(|N|,20-2 Kmax |N|). On that restricted branch,
(H2) is equivalent to |N|>0.1 and Kmax |N|<9.95. For Kmax<=2 that
branch covers the native speed prior. For Kmax=3 the full allowed set
in |N|<=7/2 is instead

    |N| in (1/10,199/60) union (67/20,7/2].

This follows by checking j=1,...,6 in the general minimum; the omitted
second interval is the correction established in AUDIT_B.md.

An explicit instance (an illustration of the hypothesis, not evidence).
N = (2.3, -1.7) Hz, P = 2. For Kmax = 3 the 25 lines are 0, +-0.6, +-1.1,
+-1.7, +-2.3, +-2.9, +-3.4, +-4.0, +-4.6, +-5.1, +-5.7, +-6.3, +-6.9 Hz,
delta = 0.5 Hz (wrap gap 6.2 Hz), sigma_min^2 >= 160, and the bound is
|c_hat - c_Lambda|_2 <= 1.582 eta + 1.119 tau_inf. For Kmax = 4 the lines
(3, 1) . N = 5.2 Hz and (0, -3) . N = 5.1 Hz are exactly 0.1 Hz apart
(d = (3, 4), d . N = 0.1), delta = 0.1 Hz, and (H2) fails: the theorem
certifies nothing at Kmax = 4 for this N at 10 s, while at K = 1600 the
same N gives sigma_min^2 >= 1600 - 200 = 1400 at Kmax = 4.

Longer record. K = 1600 (80 s): (H2) is delta > 0.0125 Hz; the caps are
Kmax <= 27 (P = 2) and Kmax <= 10 (P = 3).

Consequence for targets C and D. At K = 200 the truncation order is capped
at Kmax = 9 (P = 2) and Kmax = 4 (P = 3) by Proposition 1 independently of
how well separated the lines are, and (H2) at those orders is a condition on
N that a given N may fail (the instance above fails at Kmax = 4). So the
tail tau_inf of target C must be evaluated at these small orders, and in
Theorem 2 the tail term sqrt(K) tau_inf/sigma_min, not the allowance term
sqrt(2K) eta/sigma_min, is the one that decides whether the coefficient
error is at the level of eta. The corresponding measure of speed pairs
violating (H2) is target I.

## 8. What is not covered here

- Open: the size of delta over the prior box as a function of N (target I
  gives the measure of the violating set); the theorem takes delta as given
  by Proposition 2.
- Open: the tail tau_inf (target C).
- Not covered: the confinement of N and ay from the record (target A);
  Proposition 4 states what precision of N Theorem 2 needs.
- The theorem is about the plain least-squares estimate at the given
  lattice set. It does not certify the merged or default-ridge fits of
  `lattice.py`, and it says nothing when two lattice lines are closer than
  f_s/K.

Nothing was found wrong in the existing notes. One clarification: the
mode-by-mode window-leakage bound of section 3.2 of the theory note pays
the allowance once per mode; the joint least-squares bound of Theorem 2
does not (it pays sqrt(2K) eta/sigma_min once, about 2 eta at delta = 0.2
Hz). The obstruction it identified reappears here in another place: the
number of lines that can be resolved at K = 200 is capped (Proposition 1),
so all lines beyond |m|_1 = 9 (P = 2) or 4 (P = 3) are tail.

## 9. Exact checks

`experiments/p2_theory_2026_09_28/B_identities_check.py` (sympy, rational
functions, `cancel`): (1) the geometric sum (4.1) for N = 1..12 as an
identity in z = exp(i pi a), w = e(M a); (2) the decomposition (4.2) of the
cross term for R = 2, 3, N = 1..4, M in {-1, 0, 2}, 24 cases, as an identity
in z_r = exp(i pi x_r) and b_r = p_r + i q_r; (3) cot(u/2) - cot(u) =
csc(u) and the parity bookkeeping 2 [j even] - 1 = (-1)^j.

`experiments/p2_theory_2026_09_28/B_lattice_counts.py` (exact integers and
rationals): (a) L(P, Kmax) formulas against enumeration, Kmax = 0..12; (b)
the caps at K = 200 and 1600; (c) the difference-set identity of
Proposition 2 for Kmax = 1..6 and the condition counts; (d) the table of
section 7, S_2 = 26467/4, thresholds 1/10 Hz and 1/80 Hz; (e) the instance
N = (23/10, -17/10); (f) the moments Q_P and the vanishing mixed moments.

`experiments/p2_theory_2026_09_28/B_two_sided_exact_instance.py` (sympy
over Q(zeta_4), Q(zeta_6)): for seven small instances (K = 6..13, three or
four frequencies in (1/4) Z or (1/6) Z) the Gram matrix E^* E is formed
exactly, its characteristic polynomial has rational coefficients, and Sturm
root counting with multiplicities (square-free decomposition) confirms that
all eigenvalues lie in [K - 1/delta', K + 1/delta']. This checks the
conclusion of Lemma 2 on instances; it is not part of the proof.

## References

[MV74] H. L. Montgomery and R. C. Vaughan, Hilbert's inequality, J. London
Math. Soc. (2) 8 (1974), 73-82.

[MV73] H. L. Montgomery and R. C. Vaughan, The large sieve, Mathematika 20
(1973), 119-134.

[M78] H. L. Montgomery, The analytic principle of the large sieve, Bull.
Amer. Math. Soc. 84 (1978), 547-567.

[A79] L. V. Ahlfors, Complex Analysis, 3rd edition, McGraw-Hill, 1979,
Chapter 5, Section 2.1 (the partial fraction expansion of pi cot(pi z)).

[V85] J. D. Vaaler, Some extremal functions in Fourier analysis, Bull.
Amer. Math. Soc. 12 (1985), 183-216 (Beurling-Selberg functions; used only
in Remark 4.2).

[I36] A. E. Ingham, Some trigonometrical inequalities with applications to
the theory of series, Math. Z. 41 (1936), 367-379 (used only in Remark 4.3).
