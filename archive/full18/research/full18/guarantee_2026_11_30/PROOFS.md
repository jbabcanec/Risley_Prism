# Certified decision for three-wedge scans: statements and proofs

November 30, 2026. Sections 1 to 9: clearly different speeds. Section 10, added later the same
day: close speeds. Section 14: the arithmetic of sections 2 to 6 made part of the proof.
Section 15: measured scans. Section 16: the arithmetic of sections 10 and 12 made part of the proof.
Section 17 (December 1): the lengths and the offset of the full stock range.
Coupled vector-Snell stock model (the model of `yes_guarantee_2026_11_18`).
Lengths in millimetres. This note states exactly what is proved, proves it, and lists what is not
proved. The code that implements each statement is named next to it.

## 1. Statement in plain words

A workpiece is a list of exposure times, the spot position at each time, and a tolerance per
coordinate. A setting is a full set of the scanner parameters. A fit is a setting whose spots are
within the tolerance of every reading.

For workpieces whose spectrum shows three strong tones at clearly different frequencies, the
procedure `certified.decide` returns one of three answers.

- **YES** with a setting. The caller replays it with the exact verifier, so a YES is a fit.
- **NO.** Then no setting of the bench class fits. This is proved for each run by inequalities
  that hold for every setting of the class.
- **UNDECIDED** with two numbers `error_lower < error_upper`. Then every setting of the class
  misses some reading by at least `error_lower`, and a setting with error `error_upper` was found.
  The tolerance lies between them.

If the spectrum does not show three clearly separated strong tones the procedure answers **OUT**
and claims nothing.

A second procedure, `joint.decide`, added later the same day, takes over in that case (section 10). It
gives the same three answers with the same meaning and does not need the tones to be separated.
It still answers OUT when two speeds are so close that the data fix only the sum of their tones;
in the runs of section 8 that happened only when two of the three speeds and zero were within
about a quarter of a turn of each other over the whole record, and mostly below a tenth.

A third procedure, `airtight.decide` (section 14), makes the decision of `certified.decide` with
every number that a NO depends on enclosed between two doubles, so that a NO no longer rests on an
assumption about rounding errors. `airtight_joint.decide` (section 16) does the same for
`joint.decide`, except for its pair boxes.

Section 15 describes the first runs on measured scans, the class used for them, and the command
`solve_scan.py` that takes a scan file and returns one of the answers above or brackets the best
possible match.

What is not proved: a bound, valid for all workpieces at once, on how far apart `error_lower` and
`error_upper` can be. In the 30 runs that measured it they were within 0.05 µm of each other when the
tolerance was near the best possible error (section 8).

## 2. Model, class and coordinates

**Model.** Three elements in a row. Each has a flat entry face normal to the axis, a tilted exit
face, axial thickness 3 and index n = 1.51509. The source is 6 before the first face, the gap from
an exit vertex to the next entry face is g, the screen is d behind the last exit vertex. Element j
turns at f_j Hz. In complex notation a transverse vector (x, y) is x + iy. The tilt of exit face j
at time t is the complex number

    u_j(t) = r_j exp(i (2 pi f_j t + p_j)),          r_j = tangent of the wedge angle.

A ray is a transverse position x and a transverse momentum q (the transverse part of n times the
unit direction; it does not change at a face normal to the axis). With <u, v> = Re(conj(u) v), one
element with exit tilt u and following distance G acts by

    h   = sqrt(n^2 - |q|^2)
    I   = h - <u, q>
    k   = (n^2 - 1) / (I + sqrt(I^2 - (1 + |u|^2)(n^2 - 1)))        the Snell kick
    x'  = x + (3 + <u, x>) q / I                                     through the glass
    q'  = q + k u
    x'' = x' + (G - <u, x'>) q' / (h - k)                            to the next plane

The launch has slopes t = (t_x, t_y), momentum q_0 = t / sqrt(1 + |t|^2), and starts at b + 6 t
on the first face (b = source offset). The screen position is the x after three elements with
G = g, g, d. This is the trace of `practical_2026_11_18/timed_trace.trace_rays`; `model.py` and
`chart.py` agree with `blind_fit.forward_batch` to 2e-13.

**Bench class C.** Wedge slopes r_j in [tan(3°52'30''), tan(3°53'30'')] (PS810 with its ±30''
tolerance), |f_j| <= 2 Hz, any rotor angles, launch slopes |t_x|, |t_y| <= tan(0.35°), source
offset |b_x|, |b_y| <= 0.7, gap 6 <= g <= 11, distance 100 <= d <= 150. This is the range of the
November 24 bench tiers. It is a sub-box of the stock range.

**Clock.** For sample times t_1 < ... < t_N put t_c = (t_1 + t_N)/2, H = (t_N - t_1)/2 and
tau_j = (t_j - t_c)/H in [-1, 1]. Rotor speed is measured as W_j = 2 pi f_j H, the rotor angle
gained over half the record. One full turn over the whole record is W = pi.

**Chart.** With the levers L = (d + 2g + 6/n, d + g + 3/n, d) and k_0 = n - 1, the working
coordinates of a setting are

    W_j                                   rotor speeds
    a_j = k_0 r_j L_j exp(i p_j(t_c))     paraxial tones (complex)
    c   = b + q_0 ((6 + 2g + d)/zeta_0 + 9/h_0)      zeta_0 = sqrt(1 - |q_0|^2), h_0 = sqrt(n^2 - |q_0|^2)
    q_0, g, d

c is the screen position of the ray when all wedges are flat. The map from (f, p, r, t, b, g, d)
to (W, a, c, q_0, g, d) is one to one on the class (`chart.to_native`, `chart.from_native`).
At fixed (W, a/L, q_0) the screen position is exactly affine in (c, g, d), because positions never
enter the momentum recursion.

## 3. Exact expansion of the ray trace

Write v_j = conj(u_j), w = conj(q_0). Each of u_j, v_j, q_0, w is given degree one.

**Proposition 1 (expansion).** On the class, and on the larger domain of Lemma 2, the screen
position is the sum of an absolutely convergent series

    z = c + sum_j k_0 L_j u_j + sum over monomials of degree >= 2,

each monomial being a rational number times a product of powers of u_j, v_j, q_0, w, times one of
1, c, conj(c), g, d (possibly a product of one geometric factor; the series is affine in
(c, conj(c), g, d)). The coefficients through degree 9 are computed exactly (11,758 terms,
`series.py`, exact rationals, sympy ring series with truncation in a grading variable).

*Proof.* Every quantity in the stage map is obtained from u, v, q_0, w and the geometry by sums,
products, reciprocals of series with non-zero constant term (I has constant term n, I + sqrt(.)
has n + 1, h - k has 1) and square roots of series with constant term 1 (after factoring n^2 out
of h). These operations preserve convergent power series, and Lemma 2 shows the radius of
convergence covers the domain. The degree-one part is read off: only the kick k = n - 1 + ...
contributes, and wedge j is followed by the levers stated. Affinity in the geometry holds because
the momentum recursion does not involve x. ∎

The first-order sum is `sum_j a_j exp(i W_j tau)` in chart coordinates, since
u_j = a_j exp(i W_j tau) / (k_0 L_j).

**Lemma 2 (tail).** Let |u_j| <= 1/10, |q_0| <= 1/80, |c| <= 4, g <= 12, d <= 155. Then the sum
of the absolute values of all monomials of degree > 9 is at most T = 6.34e-6 mm.

*Proof.* For a series f, let N_m(f) be the sum of |coefficient| times the stated radii to the
powers of the monomial, over monomials of degree m, and let f^(s) = sum_m N_m(f) s^m. Then
(f + g)^ <= f^ + g^ and (f g)^ <= f^ g^ coefficientwise. If f = f_0 - f_1 with f_0 > 0 a number
and f_1 without constant term, then (1/f)^ <= 1/(f_0 - f_1^). If y has no constant term,
(1 - sqrt(1 - y))^ <= 1 - sqrt(1 - y^) and ((1 - y)^(-1/2))^ <= (1 - y^)^(-1/2), because the
Taylor coefficients of 1 - sqrt(1 - y) and of (1 - y)^(-1/2) are non-negative. Run the stage
recursion with these rules (`bounds._majorant`): with q^ and x^ the majorants of the current
momentum and position, and R the radius of u,

    n - h      <=  n (1 - sqrt(1 - q^2/n^2))                  =: h+
    n - I      <=  h+ + R s q^                                =: I+
    1 - disc   <=  2 n I+ + I+^2 + (n^2 - 1) R^2 s^2          (disc = I^2 - (1 + |u|^2)(n^2 - 1))
    1 - sqrt(disc) <= 1 - sqrt(1 - (bound above))             =: S+
    k          <=  (n^2 - 1) / (n + 1 - I+ - S+)
    1 - (h - k) <= h+ + (k^ - (n - 1))
    x'         <=  x^ + (3 + R s x^) q^ / (n - I+)
    q'         <=  q^ + k^ R s
    x''        <=  x'^ + (G + R s x'^) q'^ / (1 - (h+ + k^ - n + 1))

The result z^(s) is a power series with non-negative coefficients that dominates N_m(z) for every
m. Its value at s = 1 is finite: evaluating the same recursion at s = 1 in interval arithmetic at
60 digits never meets a non-positive denominator or radicand. Hence the series converges
absolutely on the domain and sum_{m > 9} N_m(z) <= z^(1) - sum_{m <= 9} z^_m, where the z^_m are
the first ten coefficients of the majorant, computed in exact rationals. The number is
6.34e-6. ∎

The majorant is compared with the exact weighted sizes degree by degree in `bounds.py` (run it):
it dominates at every degree and is within a factor 3.

**Modes.** A monomial with exponents alpha_j of u_j and beta_j of v_j rotates as
exp(i k . phi) with k = alpha - beta and phi_j the rotor angles. Group the monomials of degree
>= 2 into: constant (k = 0), line j (k = e_j), and tone (all other k). For a setting X write

    z_X(tau) = c_tot + sum_j alpha_j exp(i W_j tau) + T(tau),

c_tot = c + constant group, alpha_j = a_j + line group j (the total tone of rotor j), T = tone group.

**Class constants** (`certified.class_constants`, from the exact coefficients at the corner of the
class plus the tail). For every setting of C:

    |T(tau)| <= rho = 119.65 µm
    |alpha_j - a_j| <= gamma = (39.56, 34.01, 28.51) µm
    |c_tot - c| <= 24.62 µm
    4.006 <= |alpha_1| <= 6.205,   3.733 <= |alpha_2| <= 5.745,   3.460 <= |alpha_3| <= 5.285  (mm)

*Proof.* Each bound is a sum of |coefficient| times class radii (|u_j| <= r_hi, |q_0| <= sqrt 2
tan 0.35°, |c| <= sqrt 2 * 0.7 + |q_0| * reach, g <= 11, d <= 150) plus T, and |a_j| = k_0 r_j L_j.
∎ An independent check that does not use the expansion (Fourier analysis of the exact trace on a
12^3 grid of rotor angles, 600 settings including the corners of the class, `test_decomposition.py`)
finds no violation; the largest values seen are 92.2 µm, (37.0, 32.6, 27.2) µm and 13.2 µm.

## 4. What the spectrum forces on every fit

Fix weights w_j >= 0 with sum 1 (a cosine or Hann taper times the local sample spacing; any
weights would do). For p = 0, 1, 2 let

    K_p(x) = sum_j w_j tau_j^p exp(i x tau_j),     m_p = sum_j w_j |tau_j|^p,     mu_1 = K_1(0),

and for the data y_j (complex) with weighted mean ybar = sum_j w_j y_j

    S_p(nu) = sum_j w_j tau_j^p (y_j - ybar) exp(-i nu tau_j).

`certified.Window` tabulates upper bounds for sup{|K_p(x)| : |x| >= x_0} on a grid of step 0.02
with the Lipschitz allowance m_{p+1} * 0.02 added, so the tabulated values are true upper bounds.

**Lemma 3 (identity).** Let X be a fit in C at tolerance eps. Then for all nu

    S_p(nu) = sum_l alpha_l [K_p(W_l - nu) - K_0(W_l) K_p(-nu)] + N_p(nu),
    |N_p(nu)| <= (m_p + |K_p(-nu)|) eta,       eta = rho + sqrt(2) eps.

*Proof.* y_j = c_tot + sum_l alpha_l exp(i W_l tau_j) + n_j with n_j = T(tau_j) + e_j,
|n_j| <= rho + sqrt(2) eps. The constant cancels against the mean. A tone gives the bracket.
The rest is sum_j w_j tau_j^p n_j exp(-i nu tau_j) - (sum_j w_j n_j) K_p(-nu). ∎

Let A_hi = 6.205 and A_lo = 3.460 be the extreme tone sizes of the class.

**Lemma 4 (one rotor per peak).** Let nu_1, nu_2, nu_3 be frequencies, D the smallest distance
among 0, nu_1, nu_2, nu_3, and suppose that for one window

    3 A_hi (sup_{|x| >= D/2} |K_0(x)| + |K_0(nu_i)|) + (1 + |K_0(nu_i)|) eta < |S_0(nu_i)|,   i = 1, 2, 3.

Then every fit in C has exactly one rotor speed within D/2 of each nu_i.

*Proof.* If no rotor of a fit were within D/2 of nu_i, Lemma 3 with p = 0 and |K_0(W_l)| <= 1 would
bound |S_0(nu_i)| by the left side. So each of the three open intervals of radius D/2 holds a
rotor. They are disjoint and there are three rotors. ∎

This is the scope condition. It is a property of the data. The frequencies nu_i are the three
largest separated peaks of |S_0|; how they were found does not matter for the proof.

From here on a fit in C has rotor i (the one near nu_i) with W_i in a known interval
[lo_i, hi_i], and a bound a_i^ub >= |alpha_i| (initially A_hi). For a frequency nu let

    E_p(nu; i) = sum_{m != i} a_m^ub sup{|K_p(x)| : |x| >= dist(nu, [lo_m, hi_m])}
               + (sum_l a_l^ub) sup{|K_0(x)| : |x| >= Z} sup{|K_p(x)| : |x| >= |nu|}
               + (m_p + sup{|K_p(x)| : |x| >= |nu|}) eta,

Z being the distance from 0 to the nearest interval. By Lemma 3, for every fit in C,

    S_p(nu) = alpha_i K_p(W_i - nu) + e,   |e| <= E_p(nu; i).                                  (*)

**Lemma 5 (shrinking an interval, bounding a tone).** For every fit in C:
(a) |K_0(W_i - nu_i)| >= (|S_0(nu_i)| - E_0(nu_i; i)) / a_i^ub. So W_i lies within x* of nu_i, where
x* is any number such that |K_0(x)| is below that level for x* < |x| <= current radius.
(b) |alpha_i| <= max over nu in [lo_i, hi_i] of (|S_0(nu)| + E_0(nu; i)).

*Proof.* (a) is (*) at nu = nu_i with |alpha_i| <= a_i^ub. (b) is (*) at nu = W_i, where
K_0(0) = 1. ∎ In the code the maximum in (b) is taken on a grid with the Lipschitz constant of
S_0 (at most sum_j w_j |tau_j| |y_j - ybar|) times half the grid step added.

**Lemma 6 (two-moment test).** For every fit in C the speed W = W_i satisfies

    A_lo - E_0(W; i) <= |S_0(W)| <= a_i^ub + E_0(W; i),
    |S_1(W) - mu_1 S_0(W)| <= E_1(W; i) + |mu_1| E_0(W; i).

*Proof.* (*) at nu = W for p = 0, 1 with K_0(0) = 1, K_1(0) = mu_1; eliminate alpha_i. ∎

The code evaluates both sides on a grid of step h, adds the Lipschitz allowances for a cell of
width h, and keeps the hull of the cells that pass. A speed not in the hull fails the test.
If no cell passes, no setting of C fits (answer NO).

**Corollary (tone disk).** With mid and hw the centre and half width of the final interval and
dev = |mu_1| hw + m_2 hw^2 / 2 < 1,

    |alpha_i - S_0(mid)| <= (E_0(mid; i) + |S_0(mid)| dev) / (1 - dev).

*Proof.* (*) at nu = mid, and |K_0(x) - 1| <= |mu_1| |x| + m_2 x^2 / 2. ∎

Since alpha_i = a_i + line group and c_tot = c + constant group, the chart coordinates of every
fit lie in a box: W_i in its interval, a_i within the tone disk enlarged by gamma_i, c within
eta + 24.62 µm + leakage of the weighted mean of the data, q_0 in the class square, (g, d) in the
class rectangle. Which tone belongs to which slot is not known, so there is one box per
assignment (six at most; an assignment is dropped when its tone sizes contradict the class).
This is `certified.spectral_stage` and `certified.initial_regions`.

## 5. Boxes

Let B be a box in chart coordinates with centre X^ and let Phi(X) in R^{2N} be the exact screen
coordinates at the sample times.

**Lemma 7 (linearization error).** For every X in B and every sample,

    |Phi(X) - Phi(X^) - DPhi(X^)(X - X^)| <= s(B),

s(B) = sum_j [ |a^_j| (e^{rw_j} - 1 - rw_j) + ra_j (e^{rw_j} - 1) ]
     + sum over monomials M of degree 2..9 of ( M^(1) - M^(0) - M^'(0) ) + 2 T,

where rw_j, ra_j are the radii of W_j and a_j in B, and for a monomial
C prod_j (a_j/ell_j)^{alpha_j} (conj a_j/ell_j)^{beta_j} exp(i k.W tau) q^.. w^.. c^.. conj(c)^.. g^.. d^..
(ell_j = k_0 L_j(g, d)), M^(t) is |C| times the product of

    (|a^_j| + t ra_j)^{alpha_j + beta_j},   (ell^_j - t rell_j)^{-(alpha_j + beta_j)},   exp(t sum_j |k_j| rw_j),
    (|q^| + t rq)^.., (|c^| + t rc)^.., (g^ + t rg)^.., (d^ + t rd)^.. .

*Proof.* Expand each factor of a monomial in the deviations X - X^. Its Taylor coefficients are
dominated in absolute value by those of the listed one-variable function of t evaluated at the
radii (binomial series for powers, 1/(1 - y) type series for the inverse lever powers, the
exponential series for the phase, |tau| <= 1). The product of dominating series dominates the
product. The linearization removes the terms of order 0 and 1, which leaves at most
M^(1) - M^(0) - M^'(0). The first-order terms a_j exp(i W_j tau) are treated exactly: their
remainder is exp(i W^ tau) [a^ (e^{i dW tau} - 1 - i dW tau) + da (e^{i dW tau} - 1)]. Terms of
degree > 9 contribute at most T at X and at X^. ∎ (`bounds.Expansion.bounds`; the function refuses
boxes that leave the domain of Lemma 2.) Test: 380 random boxes, no violation, bound over sampled
worst case between 1.07 and 9.1, median 1.36 (`test_bounds.py`).

**Lemma 8 (class rows).** For a box B with centre tones a^_s, let
proj_s(X) = Re(a_s conj(a^_s)/|a^_s|) and cos psi_s = sqrt(1 - (ra_s/|a^_s|)^2). Every setting of C
in B satisfies the linear inequalities

    cos psi_s * r_lo * ell_s(g, d) <= proj_s(X) <= r_hi * ell_s(g, d),
    | c - q_0 (6 + 2 g^ + d^ + 9/n) | <= 0.7 + beta      (each coordinate),

beta = Q (2 rg + rd) + Q [ (6 + 2 g_max + d_max)(1/sqrt(1 - Q^2) - 1) + 9 (1/sqrt(n^2 - Q^2) - 1/n) ],
Q the largest |q_0| in B. Conversely a point of B with r_lo ell_s <= proj_s <= cos psi_s r_hi ell_s
and the offset inequality with -beta has r_s in the tolerance band and |b| <= 0.7.

*Proof.* |a_s| = r_s ell_s and proj_s <= |a_s| <= proj_s / cos psi_s on the box. For the offset,
b = c - q_0 D(g, d, q_0) and |D - (6 + 2 g^ + d^ + 9/n)| <= 2 rg + rd + the bracket. ∎
(The lower inequality needs ra_s < |a^_s|; see the correction in section 14.)

**Lemma 9 (bounds from any multipliers).** Let P = {x : A x <= b, l <= x <= u}. For every
lambda >= 0 and every cost c,

    max_P c.x <= lambda.b + sum_i max(d_i l_i, d_i u_i),   d = c - A^T lambda,
    min_P c.x >= -lambda.b + sum_i min(d_i l_i, d_i u_i),  d = c + A^T lambda.

*Proof.* On P, lambda.(A x - b) <= 0. Add or subtract it and bound the linear function of x that
remains on the box. ∎ The multipliers come from a floating point solver. The bound is valid
whatever they are. `certified._safe_upper` and `certified.lower_bound` add a relative allowance of
1e-10 for the rounding of these sums.

**Lemma 10 (tightening).** Let B contain all fits of some family F in C. Let P be the set of x in
B with |y - Phi(X^) - DPhi(X^)(x - X^)| <= eps + s(B) in every coordinate and with the outer class
rows of Lemma 8. Then F is contained in P. So F is contained in the box B' whose faces are the
bounds of Lemma 9 for the 2 * 15 coordinate programs. (`certified.tighten`)

*Proof.* A fit X in B has |y - Phi(X)| <= eps, and Lemma 7 moves Phi(X) to its linearization at a
cost of s(B). Lemma 8 gives the class rows. ∎

**Lemma 11 (lower bound).** Let v* be the minimum of v over (x, v) with x in B,
|y - Phi(X^) - DPhi(X^)(x - X^)| <= v in every coordinate and the outer class rows relaxed by
0.01 v. Then every setting of C in B has largest coordinate error at least v* - s(B). The bound of
Lemma 9 for this program is a valid lower value for v*. (`certified.lower_bound`)

*Proof.* A setting X of C in B with largest error e gives the feasible point (X, e + s(B)): the
data rows hold by Lemma 7, the class rows hold without relaxation. So v* <= e + s(B). ∎

`certified.propagate` cuts the (g, d) rectangle with |a_s| = r_s ell_s(g, d) by interval
arithmetic before each round. It only removes points that are not in C.

## 6. The procedure and its guarantee

`certified.decide`:

1. Spectral stage (Lemmas 3 to 6): three intervals and three tone disks, or OUT, or NO.
2. One box per assignment of tones to slots.
3. Up to twelve rounds of tightening per box (Lemma 10), each preceded by Lemma 11: a box whose
   lower bound exceeds eps is discarded.
4. Cells. The surviving boxes are examined one at a time. Lemma 11 gives a lower bound; if it
   exceeds eps the cell is discarded. Otherwise a point is proposed by the same program with the
   inner class rows of Lemma 8 and a few more programs in a shrinking box around it; if its
   error, computed with the exact model, is at most eps and it is in C, the answer is YES. Otherwise
   the cell is halved in the speed or launch coordinate that reduces s the most.
5. NO if every box and cell was discarded. UNDECIDED if the budget of cells ran out; then
   `error_lower` is the smallest lower bound of the open cells.

**Theorem 1 (soundness).** Assume the arithmetic allowance of section 7.
(a) If the answer is NO, no setting of C fits the workpiece at tolerance eps.
(b) If the answer is UNDECIDED or YES, every setting of C has largest coordinate error at least
`error_lower`.
(c) A YES that passes the exact replay is a fit, in the stock range and in C.

*Proof.* Under the scope condition, Lemma 4 puts one rotor of every fit near each peak, Lemmas 5
and 6 and the corollary put every fit in one of the boxes of step 2 for some assignment. A dropped
assignment contradicts the class constants. Lemma 10 keeps every fit of a box inside the tightened
box. Lemma 11 discards only boxes and cells without fits. Halving a cell covers it. So if nothing
is left, there is no fit, which is (a) (a NO issued by the spectral stage is Lemma 6). For (b),
every setting of C that fits at tolerance error_lower would be a fit at eps or below, hence lie in
an examined cell, whose lower bound it would violate; for settings with error above eps the claim
is trivial when error_lower <= eps, which holds for these two answers. (c) is the exact verifier. ∎

**Theorem 2 (when the answer is YES).** Suppose the scope condition holds and a setting X* of C
fits with every error at most eps - m, and X* satisfies the inner class rows of the cell that
contains it. If that cell has 2 s(cell) <= m, the program of step 4 on that cell returns a point
with error at most eps.

*Proof.* X* is feasible for the inner program with v <= eps - m + s. The minimizer has
linearized error at most that, hence true error at most eps - m + 2 s <= eps. ∎

So the margin that guarantees a YES is twice the linearization error of the last cell, a number
the run computes. It is not bounded here uniformly over all workpieces (section 9).

**Cost.** Up to twelve rounds of 31 small linear programs for the surviving assignment, a few
programs for each wrong assignment, and 5 per cell. In the runs of section 8 a YES used about 400
programs (median 395, most 575), one to six cells and 2.2 to 2.4 seconds (slowest 4.6 s); a NO for
a moved spot used about 300 programs and 1.4 seconds.

## 7. Arithmetic

The proofs are for exact arithmetic. The implementation uses double precision in three places.
(i) The model and its Jacobian at box centres: an allowance S_NUM = 1e-9 mm is added to every
s(B). (ii) The kernel tables: the Lipschitz allowance (about 0.006) is far above rounding.
(iii) The sums in Lemmas 7 and 9: relative allowance 1e-10 and absolute 1e-12 mm. (iv) Each linear
program has a 2 second limit and a second solver method; a program that fails gives no bound and no
proposal, which can cost an answer but cannot make one wrong. The exact
expansion and the tail bound use no floating point. The assumption is that double precision
evaluation of the ray trace and of its complex-step Jacobian is accurate to 1e-9 mm on the class;
the trace agrees with the outward-rounded exact tracer on every replayed YES.

Section 14 removes this assumption for `certified.decide`: `airtight.decide` encloses the ray
trace, its Jacobian, the kernels, the class constants and the sums of Lemmas 7 and 9 between
doubles, and the allowance for the ray trace drops from 1e-9 mm to about 2e-12 mm, now computed
instead of assumed. Section 16 does the same for the joint stage and the two-wedge class
(`airtight_joint.decide`). `joint.decide` itself, and the pair boxes of section 11 in either mode,
still work with the allowances of this section.

## 8. Evidence

See README.md for the tables. In short, over 330 simulated scans and the 60 three-wedge scans of
November 24: the true setting was inside every box the solver claimed to contain all fits; all 264
YES answers passed the exact replay; a moved spot was proved impossible in 30 of 30 scans; no NO was
issued at a tolerance that a known setting meets; and near the best possible error the certified
bracket was 0.016 to 0.047 µm wide.

`joint.decide` (section 10), first pass without the retry rule. Run A2, the 200 scans
of run A again: 196 YES and 4 OUT (before: 122 and 78). Run D, 150 scans with one gap forced
between 0 and 2.2 turns: 140 YES, 10 OUT. Run F, 60 such scans with 0.5 µm to spare: 57 YES,
3 OUT. The 60 three-wedge scans of November 24: 60 YES (before: 42). All 453 YES answers passed
the exact replay, and in runs A2, D and F the generating setting was inside the claimed boxes in
all 393 answered scans. Every scan whose closest pair among the three speeds and zero is a quarter
turn or more apart was answered (353 of 353). Run E, 40 scans with one gap forced: a moved spot
was proved impossible in 35, among them all 33 with a gap of a quarter turn or more; no NO was
issued at a tolerance that a known setting meets; in 10 of the 11 bisections that reached a NO the
bracket was 0.026 to 0.046 µm wide, and in one the search for the best fit stopped 3.2 µm above
the proof. With the retry rule: 5 of the 17 scans left OUT became YES (exact replay passed), 16
answered scans rerun gave identical results, and in run G (100 new scans as in D, seed fixed
beforehand) 96 were YES and 4 OUT, the four with gaps of 0.06 turn or less.

Two checks of section 10 that do not go through the solver. `test_modes.py`: the bounds of
Lemma 12 against a Fourier analysis of the exact trace, 300 settings, no violation.
`test_cells.py`: for 40 settings with close speeds and errors of exactly ±eps on every coordinate,
with signs chosen at random and then three times against the test, the cell of the generating
setting passed Lemma 14 at all six cell sizes in both forms (1,920 tests, largest value of the
left side minus the right side of (*): -5.3e-5), and its tone disks contained the true tones.

Pair cells (section 11), `joint.decide` with all stages. Run H, 80 scans with one gap forced
between 0 and 0.25 turns: 80 YES. Run P, gap exactly zero: 20 of 20 YES with one rotor at rest and
18 of 20 with two rotors at the same speed. Third pass over the 16 scans still OUT in runs A2, D,
F and G: 15 YES. All 133 YES answers passed the exact replay, and the generating setting was
inside the kept boxes in every answered scan. With all stages, 589 of the 590 scans of runs A2, D,
F, G and H are answered. Run M, one spot moved by 30 µm in scans with a gap below a quarter turn or
exactly zero: NO in 16 of 21 scans when the close pair is one rotor and zero, and in 9 of 29 when it is two
rotors; no YES, the rest OUT or UNDECIDED.

Airtight mode (section 14): `airtight.decide` next to `certified.decide` on the same scans, rules
fixed in `evidence_airtight.py` before running. K1, the 30 moved-spot scans of run C: NO in 30 of
30 (ordinary solver: 30), with the same number of linear programs in every run, median 8.0 s
against 1.5 s. K2, the same scans unmoved: 30 YES, all replayed exactly, the generating setting
inside the kept boxes in all 30. K3, the first 12 scans at a tolerance 0.0002 µm below the largest
tolerance with a stored NO and at 0.05 percent above the best error found (the two tolerances
differ by 0.024 to 0.045 µm): NO in 12 and YES in 12, each YES replayed exactly at its tolerance.
K4, the first 40 scans of run A: the answer of the ordinary solver in all 40 (28 YES, replayed
exactly, and 12 OUT). No answer changed direction. `test_rigor.py`: every enclosure contained the
50-digit value (4,665 arguments of cosine and sine, 2,003 of the exponential, the model and its
Jacobian at 12 settings and 6 times each, where the enclosure of a screen coordinate had radius
1e-12 mm). `test_airtight.py`: no failure. The 13 class constants were on the safe side and within
1.2e-12 relative. In 40 boxes with a class setting inside, the left side of Lemma 22 reached at
most 0.224 s', every row of Lemma 8' held, the (g, d) cut and one round of tightening kept the
setting, and the lower bound of Lemma 11 was below the true error by 3e-4 to 3e-2 mm. The bounds
of Lemma 9' on 40 random programs were on the safe side of the exact fractions and within 4.3e-14
relative.

Two-wedge scans (section 12), `joint.decide` with the class C_2. Run Q, 200 scans with both
speeds anywhere in the motor range: 198 YES, 2 OUT. Run R, 60 scans with 0.5 µm to spare: 60 YES.
The 60 two-wedge scans of November 24: 59 YES. Every YES passed the exact replay with the pair
profile, and in runs Q and R the generating setting was inside the kept boxes in every answered
scan. Run S, one spot moved by 30 µm in 40 scans: NO in 38, no YES.

## 9. What is not proved

1. **A uniform bound on the bracket.** (A first attempt at such a bound for given exposure times
   is described in section 13; it did not succeed.) Theorem 2 gives a YES when the margin is
   twice the last linearization error. That error is computed in each run and was below 1 µm at 10 µm tolerance
   and below 0.05 µm near the best possible error, but no bound valid for all workpieces in scope
   is proved. Such a bound would follow from an explicit lower bound on how fast the screen
   pattern changes with the speeds and tones (window functionals as explicit multipliers in
   Lemma 9). Not done.
2. **Outside the scope.** Two speeds closer than about 2.5 turns over the record, or a rotor that
   makes fewer than about 2.5 turns: the answer of `certified.decide` is OUT. Lemma 4 fails there
   and the tones are not separately bounded. Section 10 removes this condition down to speeds
   about a tenth of a turn apart, and section 11 below that for finding a fit. What is left: a
   proof of NO when two rotors are within about a quarter turn of each other. The boxes of
   section 11 are sound but too many and too wide for it. A treatment in coordinates adapted to
   a pair of tones (their sum and its first moments), in which the model would be nearly linear
   over a whole pair cell, is not done.
2a. **No bound on the work of the joint stage.** The number of cells it tests is limited by caps,
   not by a proved bound; reaching a cap gives OUT.
3. **Two-wedge scans.** Done on November 30, section 12.
4. **Wider ranges.** Done on December 1 for the lengths and the offset of the full stock range
   (gap 2 to 15, distance 50 to 200, offset 5 mm), section 17. Not done: a launch beyond 0.35°.
   The expansion would carry a launch of about 4° per axis (section 17 has the numbers), but no
   such class was set up or tested, and the 25° of the stock range is beyond this expansion.
5. **Bench data.** Sections 1 to 14 are against simulated scans from the same model. Section 15
   has the measured scans that exist: four two-wedge scans from one published bench, without a
   recorded clock. Their results are proved for every clock with equal steps (Lemma 27). No scan
   with recorded times and no measured three-wedge scan can be obtained.
6. **Arithmetic of the later stages.** Sections 14 and 16 make the arithmetic part of the proof
   for `certified.decide`, for the joint stage and for the two-wedge classes. The pair boxes of
   section 11 still rely on the allowances of section 7. The lemmas themselves are proved on paper
   and are not checked by machine.

Item 2 was taken up later the same day; see section 10.

## 10. Close speeds: the three speeds located together (November 30, 2026, afternoon)

`joint.py`. When the spectral stage of section 4 answers OUT, this stage takes its place. It
assumes nothing about how far apart the speeds are. Its result is again a list of boxes that
together contain every fit, so sections 5 and 7 apply to it unchanged.

Notation. There are N samples. For vectors r, y in C^N put <r, y> = (1/N) sum_j conj(r_j) y_j and
|r|_1 = (1/N) sum_j |r_j|. e_W is the vector with entries exp(i W tau_j). From section 3,
A_hi = 6.2053 and A_lo = 3.4604 are the largest and smallest possible |alpha_l| over the three
rotors, and |c_tot| <= C_hi = 2.5791 + 0.0247 = 2.6037.

**Lemma 12 (combination tones).** Let M be the set of the 24 modes

    -e_i,   e_i + e_j (i <= j),   e_i - e_j (i != j),   2 e_i - e_j (i != j),   e_i + e_j - e_l (i, j, l distinct).

For every setting of C the tone group is

    T(tau) = sum_{k in M} c_k exp(i (k . W) tau) + T_0(tau),      |c_k| <= rho_k,     |T_0(tau)| <= rho_0 = 0.711 µm.

The rho_k are between 0.595 and 10.745 µm (`python -B joint.py` prints them). Their largest values
over each kind of mode are 0.652, 7.675 (i = j) and 3.987, 3.363, 10.745, 9.145 µm in the order
of the list above.

*Proof.* Group the monomials of the tone group by mode. The bound of a mode is the sum of
|coefficient| times class radii over its monomials through degree nine, as for the class constants.
The modes outside M and the tail of Lemma 2 make up T_0. ∎ (`joint.mode_constants`. Independent
check without the expansion, `test_modes.py`: 300 settings including corners of the class, no
violation; the largest value seen for T_0 is 0.536 µm, and the bound of mode (-1, 2, 0), 9.906 µm,
is reached to within 0.01 µm.)

This stage does not know which tone belongs to which rotor. M is invariant under permutations of
the rotors. For three speeds listed in any order write rho^_k for the largest rho over the
permutations of k. Then sum_{k in M} rho^_k |k|_1 = 387.99 µm.

**Cells.** A cell is three intervals [w_i - h, w_i + h], w_1 <= w_2 <= w_3. A setting lies in the
cell if its three speeds in increasing order W_(1) <= W_(2) <= W_(3) satisfy |W_(i) - w_i| <= h.

**Lemma 13 (a fit in a cell).** Let X in C be a fit at tolerance eps that lies in the cell (w, h).
Then the data vector is

    y = sum_k x_k b_k + v,       |x_k| <= X_k,

with the columns b_k and bounds X_k

    the constant vector                         X = C_hi
    e_{w_i}                                     X = A_hi          (i = 1, 2, 3)
    i tau e_{w_i}                               X = A_hi h
    - tau^2 e_{w_i} / 2                         X = A_hi h^2
    e_{k . w} for k in M (sharp form only)      X = rho^_k

and every entry of v bounded by

    N_sharp = rho_0 + sqrt(2) eps + A_hi h^3 / 2 + 387.99 µm * h        (sharp form)
    N_crude = rho   + sqrt(2) eps + A_hi h^3 / 2                        (crude form, no combination columns).

*Proof.* y_j = c_tot + sum_l alpha_l exp(i W_l tau_j) + T(tau_j) + e_j with |e_j| <= sqrt(2) eps.
Write W_(i) = w_i + delta_i, |delta_i| <= h. Since |exp(ix) - 1 - ix + x^2/2| <= |x|^3/6 and
|tau_j| <= 1,

    alpha exp(i (w + delta) tau) = alpha e_w + (alpha delta)(i tau e_w) + (alpha delta^2)(- tau^2 e_w / 2) + R,
    |R| <= A_hi h^3 / 6,

and there are three rotors. In the crude form T is put into v. In the sharp form Lemma 12 is used,
and exp(i (k . W) tau) differs from exp(i (k . w) tau) by at most |k . delta| <= |k|_1 h. ∎

**Lemma 14 (dropping a cell).** In the situation of Lemma 13, with N the bound on v, every vector
r in C^N satisfies

    |<r, y>|  <=  sum_k X_k |<r, b_k>|  +  N |r|_1.                                   (*)

So if some r violates (*), no fit of C lies in the cell.

*Proof.* <r, y> = sum_k x_k <r, b_k> + <r, v>. ∎

`Joint.excess` evaluates (*) for five vectors r, the residuals of five regularized least squares
problems. They are only candidates: the lemma holds for every r, so the solves are not trusted.
(If r is taken as the part of the residual beyond N of the best bounded approximation, (*) fails
exactly when the cell is impossible for these columns. The five candidates are weaker and cheaper.)

**Lemma 15 (a rotor that must be near).** Let X in C be a fit. Suppose m of its rotors,
0 <= m <= 2, have their speeds in given intervals [w_i - h, w_i + h], and let Q be the set of the
other 3 - m rotors. Let b_k, X_k be the constant column and the columns of Lemma 13 for the m
intervals (crude form), and N = rho + sqrt(2) eps + m A_hi h^3 / 6. Then for every vector g

    sum_{l in Q} |alpha_l| |<g, e_{W_l}>|  >=  R(g) := |<g, y>| - sum_k X_k |<g, b_k>| - N |g|_1.

If R(g) > 0, some rotor l in Q has |<g, e_{W_l}>| >= R(g) / ((3 - m) A_hi). The function
W -> <g, e_W> has Lipschitz constant (1/N) sum_j |g_j| |tau_j|.

*Proof.* As Lemma 14, with the tones of the rotors in Q kept on the left. ∎

For a vector g with R(g) > 0, let S(g) be the set of coarse intervals (half width 0.25) on which
|<g, e_W>| can reach R(g) / ((3 - m) A_hi); the supremum over an interval is bounded by the largest
of five values plus 0.05 times the Lipschitz constant. Then:

(i) at least one rotor of Q has its speed in an interval of S(g);
(ii) if S(g_1), ..., S(g_p) are pairwise disjoint and p > 3 - m, no fit is consistent with the m
intervals (each set needs its own rotor);
(iii) if one rotor is left, its speed lies in every S(g).

**Lemma 16 (tone disks).** In the situation of Lemma 13, for every row vector l in C^N and every
column index m

    |x_m - l y|  <=  sum_k X_k |l b_k - delta_km|  +  N sum_j |l_j|.

*Proof.* l y = sum_k x_k (l b_k) + l v; subtract x_m. ∎

`Joint.disks` takes for l the rows of least squares left inverses of two sets of columns and keeps
the smaller disk. The disks of the columns e_{w_i} contain the total tones alpha of the three
rotors in order of speed; the disk of the constant column contains c_tot. A cell is dropped if a
tone disk misses A_lo <= |alpha| <= A_hi or the constant disk misses |c_tot| <= C_hi.

**The stage** (`Joint.locate`, `Joint.regions`).

1. Coarse intervals of half width 0.25 cover the motor range |W| <= 4 pi H. Starting with no rotor
   placed, `explain` returns a set of intervals that must contain a rotor not yet placed
   (Lemma 15 (i)); each interval of the set gives a new partial placement. A placement is dropped
   if (ii) applies. When two rotors are placed the third interval is taken from the intersection
   (iii), or from all intervals if no g has R(g) > 0. The result is a list of coarse cells.
2. Each cell is tested with Lemma 14 in the crude form and then in the sharp form, each time
   followed by the disk test of Lemma 16.
3. Each surviving cell is cut into eight (each interval halved) and step 2 is repeated. This is
   done five times, down to half width 1/128.
4. The surviving cells are collected in blocks of four per speed. For each block and each
   assignment of its three tones, in order of speed, to the three rotor slots that the class allows
   (the tone disk must meet the range [a_lo, a_hi] of the slot), one chart box is formed: the speed
   intervals of the cells, squares around the tone disks widened by gamma of the slot, a square
   around the constant disk widened by 24.62 µm, and the class ranges for launch, gap and distance.

5. Retry. If the box stage then ends with OUT, the boxes are formed again from the same cells
   with another block size (larger blocks when there were more than 150 boxes, blocks of two and
   then one cell when a box left the domain of Lemma 2) and the box stage is repeated. Any block
   size is valid, because the blocks cover the cells. A retry stops after 6000 linear programs;
   boxes not examined by then are counted like boxes outside the domain, so the answer cannot be
   NO. The retry runs only after an OUT, so it cannot change an answer.

The stage answers OUT if, with two or three rotors still to place, no g has R(g) > 0 (the data
force nothing), or if a count limit is exceeded. It answers NO if no cell survives.

**Proposition 17 (the joint stage loses no fit).** If the stage does not answer OUT, every fit X
in C lies in a surviving final cell, its total tones lie in the disks of that cell, and X lies in
one of the boxes of step 4. In particular NO means that there is no fit.

*Proof.* Let X be a fit. A partial placement is called consistent with X if distinct rotors of X
have their speeds in its intervals. The empty placement is consistent. If a placement of m < 3
intervals is consistent with X it is not dropped, by (ii), and by (i) the set returned contains
the interval of a further rotor of X (trivially so when all intervals are returned). So after
three steps the list contains three intervals holding the three speeds of X. The intervals have
equal width and lie on one grid, so after sorting the i-th interval holds the i-th smallest speed:
X lies in a coarse cell of the list. Step 2 keeps that cell by Lemmas 14 and 16 and the class
constants. One of its eight parts contains X, so by induction X lies in a final cell, with its
tones in the disks. In step 4 the assignment of X passes the slot test, because its tone lies both
in the disk and in the range of its slot. The box contains the speeds of X by construction, the
paraxial tones because |alpha - a| <= gamma, c because |c_tot - c| <= 24.62 µm, and the other
coordinates by the class. ∎

**Theorem 3 (soundness without the separation condition).** Assume the arithmetic allowance of
section 7, with the allowance 1e-9 mm added to N in Lemmas 14 to 16. For `joint.decide`:
(a) if the answer is NO, no setting of C fits the workpiece at tolerance eps;
(b) if the answer is UNDECIDED, every setting of C has largest coordinate error at least
`error_lower`;
(c) a YES that passes the exact replay is a fit, in the stock range and in C.

*Proof.* As Theorem 1, with Proposition 17 in place of Lemmas 4 to 6. The boxes are examined in
order of a lower bound, and a YES is returned as soon as one box yields a fit; this changes no
exclusion. ∎

**What the data must show.** The answer is OUT in three situations, all detected by the solver:
the data force fewer than two rotors anywhere (for example two wedges that turn together and
cancel); a count limit is reached; a box leaves the domain of Lemma 2, which happens when two
tones are so close that only their sum is determined and the squares around the tone disks grow
to several millimetres. Section 8 and README.md give the measured boundary: scans whose closest
pair of speeds (zero counted as a speed) is at least about a tenth of a turn apart over the record
were answered.

**Cost.** The first stage tests a few hundred to a few thousand cells; each test is a handful of
small least squares solves. No bound on the number of cells is proved; it is limited by the caps
in `joint.py`, and reaching a cap gives OUT.

## 11. Very close speeds and a wedge that barely turns: pair cells (November 30, 2026)

`Joint.split_regions`. When two speeds are closer than about a tenth of a turn, or a rotor makes
less than that, the two disks of Lemma 16 for the two tones (or for the tone and the constant) are
millimetres wide: the data fix one combination of the two coefficients and not each of them. The
boxes of step 4 of section 10 are then too large for section 5. This section replaces them by
small boxes. What makes that possible is the class: the size of each tone is known from the levers.

**Lemma 18 (a combination of two coefficients).** In the situation of Lemma 13, for every row
vector l and two column indices p != q

    |(l b_p) x_p + (l b_q) x_q - l y|  <=  sum_{k != p, q} X_k |l b_k|  +  N sum_j |l_j|.

*Proof.* l y = sum_k x_k (l b_k) + l v. ∎

Write the statement as |K_p x_p + K_q x_q - sigma| <= rho. `Joint.combination` takes for l the
least squares row of column p when column q is left out of the solve. Then rho stays of the size
of the noise even when the two columns are nearly equal, which is exactly when the two disks of
Lemma 16 are wide.

**Lemma 19 (size of a tone from the class).** Let X in C have gap in [g0, g1] and distance in
[d0, d1], and let k = (2, 1, 0). The total tone of the rotor in slot s satisfies

    k_0 r_lo (d0 + k_s (g0 + 3/n)) - gamma_s  <=  |alpha_s|  <=  k_0 r_hi (d1 + k_s (g1 + 3/n)) + gamma_s.

If moreover the total tone of the rotor in slot t lies in a disk with centre z and radius R, then
the lever L_s = d + k_s (g + 3/n) also satisfies

    (|z| - R - gamma_t) / (k_0 r_hi) + min over g of (k_s - k_t)(g + 3/n)  <=  L_s
        <=  (|z| + R + gamma_t) / (k_0 r_lo) + max over g of (k_s - k_t)(g + 3/n),

and the first line holds with these bounds on the lever as well. Finally
|Re c_tot|, |Im c_tot| <= 0.7 + tan(0.35°) R_max + 0.0246, where R_max = 183.95 bounds the factor
of q_0 in c.

*Proof.* |a_s| = k_0 r_s L_s with r_lo <= r_s <= r_hi and |alpha_s - a_s| <= gamma_s. For the
second form, L_s - L_t = (k_s - k_t)(g + 3/n) exactly, and L_t = |a_t| / (k_0 r_t). For c:
c = b + q_0 ((6 + 2g + d)/zeta_0 + 9/h_0), |Re b| <= 0.7, |Re q_0| <= |t_x| <= tan 0.35°, and
|c_tot - c| <= 24.62 µm. ∎

**Pair cells.** A final cell of section 10 is a pair cell if exactly two of its four disks
(constant and three tones) have radius above 0.3 mm. Let p be one of the two tones and q the
other column: a second tone (two rotors with nearly equal speeds) or the constant (a rotor that
barely turns).

**Construction.** For a pair cell, for each assignment of its three tones to the rotor slots
under which the tones with narrow disks fit their slots, and, when q is a tone, for each of two
halves of the gap range:

1. The gap and distance ranges are cut with the narrow disks (`certified.propagate`, which is the
   first line of Lemma 19 read backwards). If nothing is left the case is dropped.
2. The plane of alpha_p is covered by squares of side 0.3 mm, each cut into nine parts. A part
   with centre a and half diagonal e passes if
   (i) |a| - e <= m+ and |a| + e >= m-, with [m-, m+] the range of Lemma 19 for the slot of p;
   (ii) |a - z_p| <= R_p + e, with (z_p, R_p) the disk of Lemma 16 for p;
   (iii) with mate = (sigma - K_p a) / K_q and r = (rho + |K_p| e) / |K_q|: |mate - z_q| <= R_q + r,
   and, if q is a tone, |mate| - r <= n+ and |mate| + r >= n- for the range of the slot of q, or,
   if q is the constant, |Re mate| - r and |Im mate| - r at most the bound of Lemma 19.
   A square is kept if one of its parts passes.
3. A kept square gives a box: the speed intervals of the cell; for the tone p the square widened
   by gamma; for q the smallest rectangle around the squares (mate, r) of the passing parts,
   widened by gamma or by 24.62 µm; the narrow disks as in step 4 of section 10; the gap and
   distance of step 1; the class range for the launch. Boxes with the same assignment, gap half,
   square and block of two cells per speed are merged into the smallest box containing them.

Cells that are not pair cells go through step 4 of section 10 with blocks of two cells.

**Proposition 20.** Every fit X in C that lies in a pair cell lies in one of the boxes built from
that cell.

*Proof.* Take the assignment of X and the gap half that contains its gap. Its tones with narrow
disks lie in those disks (Lemma 16), so they fit their slots and the cut of step 1 keeps the gap
and distance of X. Its tone alpha_p lies in some square of the grid and in one of its nine parts,
at distance at most e from the centre a. That part passes (i) by Lemma 19, since
|a| - e <= |alpha_p| <= m+ and |a| + e >= |alpha_p| >= m-, and (ii) by Lemma 16. By Lemma 18
the coefficient x_q of X is (s - K_p alpha_p) / K_q with |s - sigma| <= rho, so
|x_q - mate| <= r. Hence (iii) holds: x_q lies in its disk by Lemma 16 and has the modulus, or
the real and imaginary parts, allowed by Lemma 19. So the square is kept. The box contains the
speeds of X by the cell, a_p because |alpha_p - a_p| <= gamma, the paraxial tone or c belonging
to q because x_q is within r of the mate of a passing part, and the remaining coordinates as in
Proposition 17. Merging boxes only enlarges them. ∎

**Use** (`joint.pair_stage`). `joint.decide` builds these boxes only when its answer after
section 10 is still OUT. There are many of them (a few hundred for a rotor that barely turns, one
to three thousand for two rotors with nearly equal speeds), so they are not all given the full box
stage:

0. Direct search. From the centres of 48 boxes spread over the list, a few least squares steps on
   the exact model, with the wedge slopes held in the middle of their band, and then the programs
   of step 4 of section 6. This proves nothing by itself; a point it finds is a YES like any other
   and is replayed exactly.
1. One linear program per box (Lemma 11). A box whose lower bound exceeds eps is dropped.
2. The eight boxes with the smallest linearized error get the full box stage.
3. If at most 150 boxes are left, branch and bound: a box is dropped by Lemma 11, or the speed
   interval that dominates its linearization error is halved, or, when none dominates, it is
   tightened once (Lemma 10). With more than 150 boxes left the answer is OUT.

NO is given only if every box was dropped. Theorem 3 holds for the extended procedure, with
Proposition 20 added to Proposition 17. Cells with one wide disk, or with more than two, are not
pair cells; their boxes are formed as in section 10 and may still leave the domain of Lemma 2,
which gives OUT. That covers three speeds within a tenth of a turn of each other, and two rotors
that both barely turn.

**What fixes the split.** Inside a pair box the data fix the split of the pair only weakly. In a
trial, least squares with the wedge slopes left free reached an error of 6 µm at a setting whose
two slopes were 5 percent off, far outside the class. It is the class that fixes the split: each
tone must have the size its lever gives it (Lemma 19), and the tolerance band of the slopes is
0.4 percent wide. The remaining freedom along the gap range is small and is left to the box stage.

**Cost and what is not reached.** The linearization error of a pair box is about 40 µm when it is
formed, four times the tolerance, because the launch direction and the distance are not yet
known and each tone is known to 0.2 mm only. A fit is still found, by step 0 or step 2. A proof of
NO needs every box tightened. That is affordable for a rotor that barely turns (hundreds of
boxes) and too slow for two rotors with nearly equal speeds (hundreds of boxes still open after
step 1), where the answer is OUT. Section 8 has the measurements.

## 12. Two-wedge scans (November 30, 2026)

**Class C_2.** In the stock model a two-wedge workpiece comes from the same three elements, with
exactly one of them flat: its exit face is normal to the axis (u = 0) and it does not turn. Which
of the three is flat is not known to the solver. The two wedges have slopes in the PS810 band
and speeds |f| <= 5/72 Hz (the slow motor profile). Launch, offset, gap and distance are as in C.
In chart coordinates the flat element has a = 0 and W = 0. `certified.PAIR`.

**What carries over.** Proposition 1 and Lemma 2 hold at u = 0. A monomial that contains the flat
element vanishes and the others are unchanged, so every class constant of C bounds the same
quantity on C_2. `certified.class_constants` uses sharper values for C_2: for each group, the
largest of the three sums obtained by setting one slope to zero,

    rho = 39.64 µm,    gamma = (26.09, 24.70, 19.53) µm,    |c_tot - c| <= 16.78 µm.

Of the 24 modes of Lemma 12 the nine with a zero entry remain. Written for the two wedges in
either order they are (-1, 0), (0, -1), (2, 0), (0, 2), (1, 1), (1, -1), (-1, 1), (2, -1), (-1, 2),
with the bounds of Lemma 12 and rho_0 = 0.711 µm as before.

Lemmas 13 to 16 and 18 hold with two tones in place of three: a cell is two intervals, the
remainder of the tones is A_hi h^3 / 3, and in Lemma 15 there are 2 - m rotors left. In
Proposition 17 the assignments are the six ways to give the two tones to two of the three slots;
the slot left out is the flat element, and its coordinates a = 0 and W = 0 have width zero in the
box. Lemma 19 and Proposition 20 are used as stated. The box stage of sections 5 and 6 treats a
coordinate of width zero as a constant. The spectral stage of section 4 is not used for C_2.

**Theorem 4.** Theorem 3 holds for `joint.decide` with the class C_2: a NO means that no setting
of C_2 fits, and a YES is replayed by the stock verifier with its pair profile.

*Proof.* As Theorem 3, with the statements above. ∎

A pair cell of section 11 in which the close pair is the two wedges themselves has no third tone
to fix the gap and the distance, so the squares of Lemma 19 cover a wide ring and the number of
boxes usually exceeds the cap; the answer is then OUT.

## 13. A promise for given exposure times: attempted, not obtained (November 30, 2026)

`promise.py`. The aim was a statement of this form for a fixed list of exposure times: if some
setting of C whose three speeds and zero are at least G apart fits with every error at most
eps - m, then the solver answers YES. The plan was a path through the problem with fixed numbers
of rounds (`promise.decide`: Lemmas 4, 5 and 6, the tone disks, then the same scan on the data
minus the higher-order part of the model at the box centre, then one program per launch cell as
in Theorem 2), and the worst case of each of its steps computed for the given times
(`promise.Promise.chain`). Each step is sound by lemmas already proved, so the path is harmless.
The chain of worst cases does not close. For a record of 302 spots over 18.8 s and eps = 10 µm:

What the last step needs. Let s(B) be the linearization error of Lemma 7, maximized over all boxes
with given half widths around settings of C (`Promise.corner`; the maximum is at a corner of the
class because every Taylor coefficient of the majorant is monotone). Theorem 2 needs 2 s <= m.

    tones ±0.1 mm,   speeds ±0.02,  launch square in 16 cells:   s = 28.7 µm
    tones ±0.03 mm,  speeds ±0.008, launch square in 16 cells:   s = 4.6 µm
    tones ±0.03 mm,  speeds ±0.008, launch square in 64 cells:   s = 3.8 µm
    tones ±0.015 mm, speeds ±0.004, launch square in 64 cells:   s = 1.4 µm

What the proved steps guarantee. With speeds 8 turns apart the worst case after Lemmas 4 to 6 is
speeds ±0.39 and tones ±0.30 mm; at 5 turns it is speeds ±2.3. (The runs themselves reach speeds
±0.10 to ±0.13 and tones ±0.20 to ±0.23 mm at this stage, the same order.) Two terms are
responsible: the tone group enters as unknown noise of size rho = 120 µm, and each neighbouring
rotor leaks through the window with its full size, A_hi sup |K_0| = 0.2 to 0.4 mm.

What closes the distance in the solver is the tightening by linear programs (Lemma 10), and for
that step there is no worst case here. An explicit version of it, with window functionals as
multipliers, does not contract in the worst case either: the model changes by 38 to 116 µm over
boxes of the sizes above (variation of the higher-order part, same computation), and without
further information all of that change must be assumed to fall on each functional.

What a proof would need: (i) the scan applied after subtracting the neighbours' tones at the box
centre, so that only their uncertainty leaks; (ii) the 24 combination tones handled one by one as
in Lemma 12, with a second condition on the speeds (no listed combination within some distance of
a speed or of zero), so that their change does not fall on the functionals; (iii) a bound, from
the same functionals, on which cells of section 10 can survive, to bound the work. A rough
count with (i) to (iii) gives a margin near 7 µm at eps = 10 µm. None of this is done.

## 14. Airtight arithmetic for the first solver (November 30, 2026)

`rigor.py`, `airtight.py`. Sections 2 to 6 are statements about real numbers. Section 7 lists
where `certified.decide` replaces real numbers by doubles and which allowance covers each place.
One of those allowances, 1e-9 mm for the floating point ray trace, is an assumption and not a
theorem. This section removes it for `certified.decide`. The procedure `airtight.decide` makes the
same decision, with every number that a NO depends on enclosed between two doubles.

**What is assumed about the machine.**

- (M1) The sum, difference, product, quotient and square root of doubles are the exact results
  rounded to the nearest double (IEEE 754), also inside numpy's element by element operations on
  arrays. `numpy.nextafter` returns the neighbouring double. Comparisons, absolute values and the
  remainder of whole numbers are exact.
- (M2) numpy's `sum` and matrix product on doubles obtain their result from the entries by such
  additions and multiplications (or multiply-adds with one rounding), in some order.
- (M3) Python integers and fractions are exact, and the conversion of a fraction to a double is
  correctly rounded.

Nothing is assumed about library cosines, sines, exponentials, powers or `hypot`, about the
floating point ray trace, or about the linear programming solver. Write u = 2^-53.

**Lemma R (rounded sums).** Under (M1) and (M2), let x_i, y_i (i = 1..n, n u <= 1/16) be doubles,
s~ and p~ the computed values of sum x_i and sum x_i y_i, and S~, P~ the computed values of
sum |x_i| and sum |x_i| |y_i|. Then

    |s~ - sum x_i| <= g_4 S~,      |p~ - sum x_i y_i| <= g_8 P~ + 1e-300,      g_c = n u (1 + c n u) / (1 - n u).

*Proof.* One operation returns (exact result)(1 + delta) with |delta| <= u, and a product can in
addition lose at most 2^-1074 by underflow. In any order of summation an entry passes through at
most n - 1 additions, or n operations when it is a product. So the computed sum is
sum x_i (1 + theta_i) with |theta_i| <= (1 + u)^n - 1 <= gamma := n u / (1 - n u). The same holds
for the sum of absolute values, which is therefore at least (1 - gamma) times the exact one. The
error is at most gamma / (1 - gamma) = n u / (1 - 2 n u) times the computed sum of absolute
values, and that factor is below g_4. The code rounds g and the product upward; the distance
between g_c and n u / (1 - 2 n u) covers those roundings. ∎

**Enclosures.** An interval is a pair of doubles lo <= hi. `rigor.Iv` computes with the end points
and then moves each end one double outward. By (M1) the result of an operation on any real
numbers of the input intervals lies in the output interval. Sums of many intervals use Lemma R on
the lower ends and on the upper ends.

Cosine and sine: theta = r + k pi/2 with a whole number k and |r| <= 0.9 (checked on the
enclosure of r; pi/2 is enclosed by two neighbouring doubles). cos r and sin r are their Taylor
polynomials of degree 18 and 19 in interval arithmetic. The omitted terms are below 5e-20 and
2.4e-21 |r|, less than one more outward step. Exponential on [0, 4.5]: degree 40, omitted part
below 2e-23 of the value.

**Proposition 21 (what is enclosed).** Under (M1) to (M3):

(a) For a chart point X given in doubles, `rigor.enclose` returns intervals that contain Phi(X)
and every entry of DPhi(X), for the model of section 2 with n = 151509/100000 at the exact sample
positions tau_j = (t_j - t_c)/H. Here t_j, t_c, H are the doubles held by the clock; the chart is
defined with these t_c and H.

(b) `rigor.remainder` is at least s(B) of Lemma 7 for the box X^ ± h. The condition |tau_j| <= 1
of Lemma 7 is replaced by |tau_j| <= 1 + 1e-12, which is checked, and the speed radii are enlarged
by that factor.

(c) `airtight.class_constants` returns numbers not below rho, gamma_j, the bound on c_tot - c and
the upper tone sizes of section 3, and not above the lower tone sizes.

(d) Let w_j >= 0 be doubles and hat w_j = w_j / sum_k w_k, so that the hat w_j sum to one exactly.
With these weights in section 4, `airtight.Window` holds upper bounds of m_p, an enclosure of
mu_1, an upper bound of |K_p| on every cell [x_k, x_{k+1}] of its grid, and it encloses S_p(nu),
the weighted mean and the Lipschitz sums for data given in doubles.

*Proof.* Each function repeats the formulas of the named section with interval operations; the
derivatives in (a) come from the rules of differentiation applied to enclosures. In (b) every
term of s(B) is non-decreasing in the centre sizes |a^_j|, |q^|, |c^| and in the radii and
non-increasing in the smallest lever, so upper bounds of the former and a lower bound of the
latter are used. In (d) the bound on a cell is the enclosed value at x_k plus
m_{p+1} (x_{k+1} - x_k). ∎

**First stage.** `airtight.spectral_stage` evaluates the inequalities of Lemmas 4, 5, 6 and of
the corollary with the quantities of Proposition 21 (d), each side rounded in the direction that
makes the inequality harder to pass. Three details differ from `certified.spectral_stage`.
The number D of Lemma 4 is a double below the true smallest distance. The half step of a grid is
replaced by a number h, computed from the grid points, such that every point of the interval is
within h of a grid point. The three intervals are cut to the motor range |W| <= 4 pi H at the
start; if one of them becomes empty, no setting of C fits. This cut keeps every kernel argument
inside the table. The peak positions are taken from the floating point stage; by Lemma 4 any
three numbers would be sound. `airtight.initial_regions` forms the boxes of section 4 with every
face rounded outward.

**Lemma 8' (class rows with rounded coefficients).** Let B be a box with centre X^ and half
widths h. For a slot s let a^ be the centre tone, ra an upper bound of the length of the half
diagonal of its square, k_s = 2, 1, 0 the multiple of g in the lever, and u^ any pair of doubles
with |u^| <= 1. Every setting of C in B satisfies

    u^.a_s <= P_d d + P_g g + P_0         for doubles P >= r_hi k_0 (1, k_s, 3 k_s / n)   (componentwise),

and, if ra < |a^| and kappa := [ (u^.a^) cos psi - |u^ x a^| sin psi ] / |a^| > 0 with
sin psi = ra / |a^|,

    u^.a_s >= Q_d d + Q_g g + Q_0         for doubles 0 <= Q <= kappa r_lo k_0 (1, k_s, 3 k_s / n).

For any double R and each coordinate,

    | c - R q_0 | <= 0.7 + (largest |q_0 coordinate| in B) * sup |D - R|,

the supremum taken over the interval value of D = (6 + 2g + d)/zeta_0 + 9/h_0 on B.

*Proof.* u^.a <= |a| = r_s ell_s <= r_hi k_0 (d + k_s g + 3 k_s / n), and g, d >= 0 in C. For the
second row: a is within ra of a^, so the angle between a and a^ is at most psi. With theta the
angle between u^ and a^, u^.a >= |u^| |a| cos(theta + psi) = |a| kappa, and |a| >= r_lo ell_s.
The last row is b = c - q_0 D with |b| <= 0.7 in each coordinate. ∎

In `airtight.class_rows`, u^ is the rounded unit vector of a^ shortened by 1e-12, |u^| <= 1 is
checked, and kappa, P, Q and the supremum are computed with intervals.

*Correction to Lemma 8.* Its lower inequality needs ra_s < |a^_s|. When the tone square reaches
around the origin, cos psi is zero and the inequality would read proj_s >= 0, which a setting on
the far side of the origin violates. `certified.class_rows` added that row in this case until
November 30; it now leaves the row out, as `airtight.class_rows` does. No stored NO depended on
that row: all 128 stored NO answers of the moved-spot runs C, E, M and S were replayed with the
corrected code and a counter (`check_class_rows.py`); the case occurred in none of the 11,674
evaluations of the class rows (largest ra/|a^| 0.84), and every answer and every count of linear
programs was reproduced.

**Lemma 22 (the linear model in doubles).** Let F~, J~ be the middles and rF, rJ the radii of the
enclosures of Phi(X^) and DPhi(X^). For the coordinates k of positive width let M_rk be the
double nearest to J~_rk h_k, and let R_r be the double nearest to y_r - F~_r. For X in B put
t_k = (X_k - X^_k)/h_k, so that |t_k| <= 1. Then for every X in B and every row r

    | (M t)_r - R_r - (Phi_r(X) - y_r) | <= s'(B),
    s'(B) = s(B) + max_r [ rF_r + sum_k (rJ_rk h_k + 2u |M_rk|) + 2u |R_r| ] + 1e-300.

A row G.X <= h of Lemma 8' becomes G^.t <= h^ with G^_k the double nearest to G_k h_k and any
double h^ >= h - G.X^ + 2u sum_k |G^_k| + 1e-300.

*Proof.* Lemma 7, the two enclosures, and one rounding in each product and difference: a rounded
result differs from the exact one by at most u times the exact one, hence by at most 2u times the
rounded one. ∎ (`airtight.system`; s' and h^ are computed with outward rounding. Over the 42 boxes
of three runs, s' exceeded the enclosed s(B) by 1.1e-12 to 1.8e-12 mm, and the enclosed s(B)
exceeded its floating point value by less than 6e-13 mm; section 7 allows 1e-9.)

**Lemma 9' (the bounds of Lemma 9 in doubles).** Let A, b, l, u, c and lambda >= 0 be given in
doubles. Let D be an enclosure of c - A^T lambda (for the maximum) or of c + A^T lambda (for the
minimum) and beta an enclosure of lambda.b, both by Lemma R. Then

    max_P c.x <= (upper end of beta) + sum_i (upper end of D_i * [l_i, u_i]),
    min_P c.x >= -(upper end of beta) + sum_i (lower end of D_i * [l_i, u_i]),

the sums over i again by Lemma R. (`airtight.dual_upper`, `airtight.dual_lower`)

*Proof.* Lemma 9 with the true d_i in D_i. ∎

Lemmas 10 and 11 are used with the system of Lemma 22: the programs are stated in t with
-1 <= t_k <= 1, the data rows are |(M t)_r - R_r| <= eps + s' (Lemma 10) or <= v (Lemma 11, where a
setting with largest error e gives the feasible point (t, e + s')), and the class rows are G^ t <= h^.
The variable v has an upper limit v_max in the program; the bound of Lemma 11 is taken as
min(bound, v_max) - s', which is valid whether or not e + s' <= v_max. `airtight.propagate` cuts
the (g, d) rectangle as before, with intervals.

**Theorem 5 (soundness in doubles).** Assume (M1), (M2), (M3). Let times, positions and eps be
given in doubles.
(a) If `airtight.decide` answers NO, no setting of C has every coordinate error at most
eps + pad at those times for those positions (pad = 1e-12 mm unless set otherwise).
(b) If it answers UNDECIDED or YES, every setting of C has largest coordinate error at least
`error_lower`.

*Proof.* The proof of Theorem 1 with tolerance eps + pad. Each inequality that it evaluates is
replaced by its enclosed form: Proposition 21 for the quantities of sections 3 to 5, Lemma 8' for
the class rows, Lemma 22 for the programs, Lemma 9' for the bounds. A program that fails, a
multiplier that is not a number, or a box outside the domain of Lemma 2 gives no exclusion. ∎

**The pad.** The theorem is about the doubles handed in. Positions written with three decimals
are not doubles: each differs from its double by less than 1e-12 mm (for positions below 4.5 m),
and 0.01 is not a double either. With the pad a NO also holds for the decimal positions and the
decimal tolerance. The times are taken as the doubles they are, as in the exact replay.

**What still uses floating point without enclosure.** Proposals only: the peak positions, the
window weights before normalization, the multipliers and candidate points of the linear programs,
the order in which boxes are examined. A YES is found in floating point and must be replayed by
the exact verifier as before; the report also carries an enclosed upper bound of the error of the
proposed point.

**What this section does not cover.**

1. The lemmas themselves are proved on paper, not checked by machine.
2. The coefficients of the expansion (exact rationals, sympy) and the tail constant T (interval
   arithmetic at 60 digits, mpmath) are computed by other software than (M1) to (M3) describe.
3. `joint.decide` (sections 10 to 12: close speeds, pair cells, two wedges) still uses the
   allowances of section 7. Section 16, written later the same night, encloses its first stage
   and its box stage in a procedure of its own, `airtight_joint.decide`; the pair cells of
   section 11 remain as they were.

**Checks.** `test_rigor.py`: the enclosures of pi/2, cosine, sine, exponential, sums, the model
and its Jacobian contain the values computed with 50 digits. `test_airtight.py`: the class
constants, kernel tables, moments, spectral sums, Lemma 22, Lemma 8', the (g, d) cut, the lower
bound and one round of tightening against 50-digit arithmetic for class settings placed inside
random boxes, and Lemma 9' against exact fractions. Section 8 has the numbers.

## 15. Measured scans: a class for a real bench, boxes outside the domain, the check of a YES (night of November 30 to December 1, 2026)

`certified.NOTE`, `certified.subdivide`, `airtight.replay`, `solve_scan.py`, `real_scans/`.

Until this section every scan was simulated. The scans in `real_scans/` are measurements; where
they come from and what had to be assumed about their clock is in the README of that folder.
Running the solver on them needed the additions below. None of them changes an earlier statement.

**Class C_N.** The bench of the measurements has two PS810-A wedges close together and a detector
a few centimetres behind them. C_N is the class C_2 of section 12 with other ranges for the two
lengths: gap 0.5 <= g <= 12 and distance 20 <= d <= 80. Wedge band, launch, offset and motor
limit are those of C_2. The stock model is not that bench. It has three elements, each 3 mm thick
with its flat face first, one of them flat. The bench has two wedges of 3.86 mm centre thickness
with their flat faces towards each other, so its first wedge is passed the other way round, and
no plate. C_N is a model class that the bench should be close to. How close is what the scans
measure.

**Lemma 2 with other radii.** The proof of Lemma 2 evaluates a majorant at given radii, and
`bounds.tail(9, radii)` does that for any radii at which the majorant stays inside its domain
(it stops otherwise). For

    |u_j| <= 3/20,   |q_0| <= 1/80,   |c| <= 4,   g <= 25/2,   d <= 85

the sum of all terms of degree above nine is at most T_N = 2.70e-4 mm. (For |u_j| <= 1/5 and the
same lengths it is 6.2e-3 mm, for |u_j| <= 1/4 it is 7.9e-2 mm; for the radii of Lemma 2 it is the
6.34e-6 mm stated there.) A class may name its own radii; `certified.expansion(cls)` then uses the
tail bound for those radii in Lemma 7 and in the class constants, and the domain of Lemma 7 is the
set those radii describe. C_N names the radii above. Its constants are

    rho = 24.8 µm,   gamma = (15.8, 14.3, 11.0) µm,   |c_tot - c| <= 11.3 µm,
    0.687 mm <= |alpha| <= 3.799 mm,   |c_tot| <= 2.003 mm,   rho_0 = 0.69 µm,   sum rho^_k |k|_1 = 73.1 µm.

Sections 3 to 12 hold for C_N with these numbers in place of those of C and C_2. Classes that
name no radii keep those of Lemma 2, and every earlier run is unchanged.

Why other radii. Lemma 7 holds on boxes that lie inside the domain of the tail bound. On the
measured scans the best possible error is 0.08 to 0.16 mm. At such tolerances the squares around
the tone disks have half diagonals of 0.2 to 0.35 mm around tones of 1.5 mm, and over such a box
|a| / ell reaches 0.068 (1.5 + 0.3) / (1.5 - 0.3) = 0.10, the radius of Lemma 2. With 3/20 a
half diagonal up to 0.37 |a| stays inside. The price is 0.27 µm in the tail.

**Lemma 23 (cutting a box).** Let B be a box. Apply, in any order and any number of times, the
steps: replace a box by its (g, d) cut (Lemma 8, `propagate`); drop a box whose cut is empty;
replace a box by its two halves along one coordinate. Every setting of the class in B lies in one
of the boxes that remain.

*Proof.* Each step keeps every class setting of the box it acts on. ∎

`certified.subdivide` applies these steps to a box on which the bounds of Lemma 7 do not exist,
until they exist on every part and on its cut (the two boxes that the box stage evaluates), or
until there are 64 parts. In the second case the box counts as not examined and the answer cannot
be NO. Where a box is halved is chosen by a heuristic. When the boxes are taken in order of their
first lower bound (the mode used by `joint.decide`), the parts join that order, and a part whose
first lower bound exceeds eps is dropped by Lemma 11. Until this lemma was used, a box outside the
domain ended a run with OUT.

A class asks for the cut with the key `cuts`. C_N does. C and C_2 do not: for them a box outside
the domain counts as not examined, as in sections 6 and 10, and their procedures are exactly
those of the stored runs. The reason is cost, not validity. With two speeds within a tenth of a
turn of each other the squares around the tone disks are millimetres wide, cutting them does not
bring a decision closer, and section 11 exists for that case; with the cut switched on for C the
solver spent minutes on such boxes before it reached the pair boxes.

**Proposition 24 (check of a YES in intervals).** Assume (M1) of section 14. Let times, data and
a chart point X be given in doubles and read as exact numbers. If `airtight.replay` reports ok,
then

(a) X is a setting of the class: |W_j| <= 2 pi f_cap H; the flat element, if the class has one, has
a = 0 and W = 0 exactly and the other elements are wedges; r_lo ell_s <= |a_s| <= r_hi ell_s for
each wedge; both launch slopes t = q_0 / zeta_0 are at most the limit in size; both coordinates of
b = c - q_0 D are at most the offset limit in size; gap and distance are in their ranges;

(b) at every exposure time and every element the two square roots of the refraction have positive
arguments, the ray leaves the element forwards, and its paths in glass and in air are positive; at
each of the six faces the ray is within 10.04 mm of the axis, the clear radius used by the stock
verifier of November 18;

(c) every coordinate of every spot is within eps of the data, and `error_upper` is an upper bound
of the largest coordinate error.

*Proof.* `rigor.replay` evaluates the formulas of `chart.trace` with `rigor.Iv` at the exact
sample positions, as in Proposition 21 (a), and returns lower bounds of the quantities in (b) and
an upper bound of the squared distance from the axis at the faces. `airtight.member` evaluates the
inequalities of (a) with intervals, each side rounded against the inequality. ∎

For C and C_2 a YES is also replayed by the stock verifier, as before. C_N lies outside the range
of that verifier, which asks for a distance of at least 50 mm, so for C_N Proposition 24 is the
check of a YES.

*Settings on the edge of the class.* The programs that propose a fit return vertices: a wedge
slope exactly at the end of its band, a launch slope exactly at its limit. Evaluated exactly such
a point can lie outside by one rounding, and (a) then fails. `airtight.interior` moves a proposal
a relative 1e-9 inside every range before the check. It is a proposal like any other; the check
decides.

**The command** (`solve_scan.py`). For a scan file, a class and a tolerance it reports YES with
the setting (after Proposition 24), NO (Theorem 4; with `--airtight` Theorem 6 of section 16),
UNDECIDED or OUT. With `--best` it brackets the smallest error that a setting of the class
reaches:

- hi is the checked error of a setting. The setting comes from a direct search started at the
  cells that the first stage keeps. That search is a heuristic and proves nothing; the setting it
  returns passes Proposition 24.
- lo is the largest of the tolerances at which the solver answered NO and of the values
  `error_lower` of its UNDECIDED answers (Theorem 3 (b)).

What is claimed: some setting of the class has every coordinate error at most hi, and no setting
of the class has every coordinate error at most lo. Nothing is claimed about the interval between
them. Two limits, a factor `effort` on the numbers of boxes and of linear programs of the retries
and a time limit for one run, only decide when the solver gives up with OUT.

**Measured scans.** Protocol and provenance are in `real_scans/README.md`; the rule was fixed in
`real_scans/run_real.py` before the first run of the certified solver on these scans. Four scans
of a bench with two PS810-A wedges, positions measured with a beam profiler, equal time steps
assumed, the first 16 rows left out, class C_N, effort 10, at most 240 s for one run of the
ordinary solver.

| Scan | Spots | At 10 µm | hi: checked error of the setting found | lo: proved, no setting within | NO at lo in airtight mode | Speed ratio found (bench) |
|---|---:|---|---:|---:|---|---|
| limaçon | 128 | NO, 0.1 s | 77.86 µm | 76.30 µm | yes, 53 s | 1.9957 (2) |
| trifolium | 128 | NO, 0.0 s | 102.58 µm | 98.48 µm | yes, 69 s | -1.9981 (-2) |
| rose, 1 and -10 | 704 | NO, 0.1 s | 163.95 µm | 137.71 µm | yes, 148 s | -10.041 (-10) |
| rose, 1 and 10 | 703 | NO, 0.1 s | 500.59 µm | 160.00 µm | yes, 2 s | 10.023 (10) |

The fourth scan has dropped samples, so equal time steps are wrong for it; its lo comes from the
first stage, and the four runs of the full solver between 340 and 498 µm ended at the time limit
with OUT. The residual of the setting found, split into the part along its path and the part
across it (root mean square, `real_scans/residuals.py`), is 33 and 37 µm for the limaçon, 48 and
47 µm for the trifolium, 79 and 54 µm for the rose with speeds 1 and -10, and 300 against 77 µm
for the fourth scan. (Corrected on December 1: this paragraph first gave 33 to 52 µm and 291
against 72 µm, values that were not computed from the stored settings.) The settings found have their launch direction at the limit of the class
and their wedge slopes at an end of the band, so the ranges of C_N are active in these fits.

**What these scans do not show.** The positions are measurements; the clock is not. The note
prints no times, so the spots were given equal time steps (how long a step is does not matter,
see Lemma 27 below). There is one bench, with two wedges;
no measured three-wedge scan was available. The scatter of the measurement, 33 to 79 µm root mean
square in these fits, sets the size of the best error here, not the optics of the model. So these scans say that
the solver works on real spots at a realistic tolerance; they say little about how well the stock
model describes a bench at the level of a few micrometres. And the question asked is existence:
the setting found reproduces the scan and is not claimed to be the bench (gap, distance and the
place of the flat element come out differently from scan to scan, while the two levers agree to
within 2 mm).

**The clock step taken out of the assumptions (December 1).** No recorded clock exists for the
measured scans, and none can be obtained. The runs above gave the rows equal time steps of 0.4 s.
The step itself can be removed from the assumptions.

**Lemma 27 (clocks on a lattice).** Let the exposure times be t_k = t_0 + m_k D with whole
numbers m_k and a step D > 0; for an even clock m_k = k. Let X be a setting with rotor speeds f_j,
any real numbers, and let n_1, n_2, n_3 be whole numbers. The setting X' that differs from X only
in the speeds, f_j - n_j / D, and in the rotor angles at the centre time, p_j - 2 pi n_j m_c with
m_c the mean of the first and the last m_k, has the same spot as X at every exposure time. Hence:

(a) the spots that the settings of a class produce on the clock t_0 + m_k D, with any speeds, are
the spots that its settings with speeds of at most half a turn per step produce on the clock m_k;

(b) if no setting with speeds of at most half a turn per step fits the data on the clock m_k
within eps, then no setting with any speeds fits the same data within eps on any clock
t_0 + m_k D, whatever t_0 and D.

*Proof.* The model depends on the time only through the rotor angles 2 pi f_j (t_k - t_c) + p_j.
The change of speed changes the angle of rotor j at time t_k by -2 pi n_j (m_k - m_c), which is
2 pi n_j m_c up to a multiple of 2 pi, and the change of p_j removes that. For (a) take n_j with
|f_j D - n_j| <= 1/2 and measure time in steps. A flat element has f = 0 and keeps it. No other
parameter changes, so X' is in the class with the speed limit replaced by half a turn per step. ∎

`real_scans/run_clock_checks.py`, part E, rule fixed before the run: the clock is the row number
and the class is C_N with the motor limit replaced by half a turn per row. By (b) its NO holds
for every clock with equal steps and for all speeds.

| Scan | Spots | hi: checked error of the setting found | lo: no setting within, for every even clock | NO at lo in airtight mode | Smallest step at which the setting found respects the motor limit |
|---|---:|---:|---:|---|---:|
| limaçon | 128 | 77.86 µm | 76.30 µm | yes | 0.353 s |
| trifolium | 128 | 102.58 µm | 98.48 µm | yes | 0.353 s |
| rose, 1 and -10 | 704 | 163.95 µm | 137.71 µm | yes | 0.358 s |
| rose, 1 and 10 | 703 | 500.59 µm | 160.00 µm | yes | 0.369 s |

These are the numbers of the run with the 0.4 s clock: the wider speed range admitted no other
cell of speeds. The criterion fixed before the run, an airtight NO at nine tenths or more of the
earlier tolerance for each of the three scans without dropped samples, is met with the same
tolerances. The last column says that, if the mounts stayed within their rated 25° per second,
a row took at least 0.35 to 0.37 s, the same in all four scans.

Part M of the same script reads a step between consecutive spots that is longer than 2.2 times
the median step of its scan as one missed row, so that the clock index jumps by two there; such a
clock is still on a lattice and Lemma 27 applies. The rule changes only the fourth scan: two long steps, after rows 255 and 261. With those two rows counted as missed, the best setting found is 420.5 µm off at its worst spot, against 500.6 µm before, and the proof still reaches 160.0 µm (repeated in airtight mode). Two missed rows therefore do not explain that record. It has other timing faults, and it remains the one scan that no setting reproduces well under any clock tried.

What remains assumed about the clock is that the rows were taken at equal steps, or at equal
steps with whole rows missing. Nothing in these scans can check more than that.

## 16. Airtight arithmetic for the joint stage (night of November 30 to December 1, 2026)

`airtight_joint.py`. Section 14 removed the assumed rounding allowance for `certified.decide`.
This section removes it for the joint stage of section 10 with the two-wedge class of section 12,
and with that for the class C_N of section 15. The pair boxes of section 11 are not included:
where `joint.decide` would form them, `airtight_joint.decide` answers OUT. The assumptions are
(M1), (M2), (M3) of section 14, and u = 2^-53.

**Columns as a middle and a radius.** Let tau_j be the exact sample positions, enclosed as in
Proposition 21, with middles tau~_j and radii at most r_tau. For doubles w_1, ..., w_m,
`phase_table` returns doubles c_kj, s_kj and one double rho with

    | exp(i w_k tau_j) - (c_kj + i s_kj) | <= rho        for all k, j:

c and s are the middles of the enclosures of `rigor.cis`, and rho bounds the length of the pair
of their radii.

**Lemma 25 (columns).** Let e = exp(i w tau_j), and let the doubles c, s satisfy |e - (c + i s)| <= rho
with rho <= 1e-6. In the following every product and difference of doubles is rounded once (M1).

(a) i tau_j e lies within rho_d := (rho + 3 r_tau)(1 + 1e-5) + 2e-15 of (-tau~_j s) + i (tau~_j c),
and -tau_j^2 e / 2 lies within rho_d of (-t2 c) + i (-t2 s), where t2 is half the rounded square
of tau~_j.

(b) If z, z' are complex numbers of modulus at most 1 + 1e-6 within r, r' <= 1e-6 of the pairs of
doubles m = (m_1, m_2), m' = (m'_1, m'_2), then z z' lies within (r + r')(1 + 1e-5) + 1e-15 of the
pair (m_1 m'_1 - m_2 m'_2, m_1 m'_2 + m_2 m'_1).

(c) For a mode k with entries in {-1, 0, 1, 2}, exp(i (k . w) tau_j) lies within the radius that
(b) gives of the product of the middles of exp(i w_i tau_j)^{k_i}, where the power -1 is the
conjugate and the power 2 the square by (b).

*Proof.* (a) tau e - tau~ m = tau (e - m) + (tau - tau~) m, of size at most (1 + 1e-12) rho +
r_tau (1 + rho). The two rounded products add at most sqrt(2) u (1 + 1e-6). For the second column,
|tau^2 - tau~^2| <= 2.1 r_tau, the rounded square adds u, and the products add at most u.
(b) z z' - m m' = z (z' - m') + (z - m) m', of size at most (r + r')(1 + 2e-6). Each coordinate of
the rounded product is off by at most 2u (1 + u)(|m_1 m'_1| + |m_2 m'_2|) <= 2.3e-16. (c) By (b),
repeatedly; a conjugate is exact. ∎

**Lemma 26 (inner products).** Let b be a column with middle m and radius rho_b, and let r_1, ...,
r_N be complex doubles. Then

    | sum_j conj(r_j) b_j |  <=  U( sum_j conj(r_j) m_j )  +  rho_b * S,

where U is the upper end of the modulus of the enclosure of the sum by Lemma R (four real sums of
products) and S an upper bound of sum_j |r_j|. A lower bound of |sum_j conj(r_j) y_j| for the data
y is the lower end of the modulus of its enclosure. The same holds without conjugation.

*Proof.* sum conj(r_j) b_j = sum conj(r_j) m_j + sum conj(r_j)(b_j - m_j). ∎

**Lemmas 13 to 16 in doubles.** `airtight_joint.AirJoint` uses the columns of Lemma 13 at the
exact sample positions, as middles and radii by Lemma 25, and the bounds X_k and N computed from
the constants of Proposition 21 (c) with every step rounded up. Because |tau_j| <= 1 + 1e-12
instead of 1 (checked), the two terms of N that contain h are multiplied by 1 + 1e-11. The mode
bounds rho^_k and rho_0 of Lemma 12 are sums of interval products rounded up
(`airtight_joint.mode_constants`).

- Lemma 14. A cell is dropped only if, for one vector r of doubles,
  L(sum conj(r_j) y_j) > sum_k X_k U_k + N S, with L the lower bound and U_k, S the upper bounds of
  Lemma 26. This is inequality (*) multiplied by the number of samples, with each side rounded
  against the conclusion. The vector r comes from floating point least squares; the lemma holds
  for every r.
- Lemma 15. For a vector g of doubles, R(g) is bounded below in the same way. The level
  R(g) / ((m' ) A_hi), with m' the number of rotors not yet placed, is rounded down. On a coarse
  interval the supremum of |sum_j conj(g_j) exp(i W tau_j)| is at most the largest upper bound at
  its five grid points (Lemma 26 with the phase table of those points) plus
  delta * sum_j |g_j| |tau_j|, where every W of the interval is within delta of a grid point;
  delta = 0.05 (1 + 1e-9) + 1e-12 covers the rounding of the grid points. An interval is left
  out of S(g) only if this bound is below the level. The coarse intervals cover
  |W| <= 2 pi f_cap H with the right side rounded up.
- Lemma 16. For rows l of doubles (floating point least squares rows), the scaled coefficient
  x_m / X_m lies in the disk with centre the middle of the enclosure of l y and radius
  sum_k U(X_k (l b_k) - delta_km) + N sum_j |l_j| plus the radius of that enclosure, every term by
  Lemma 26 and rounded up. A cell is dropped only if such a disk misses the unit disk, or, for a
  tone, lies inside |x| < A_lo; both tests use bounds of the modulus rounded against the drop.
  The disks handed on are X_m times these, with the rounding of that product added to the radius.

**Step 4 in doubles.** `AirJoint.regions` forms the boxes of step 4 of section 10 with every face
rounded outward and the slot test rounded against the exclusion. The box stage behind it
(`airtight_joint.box_stage`) is that of `certified.box_stage` with the programs of Lemma 22 and
the bounds of Lemma 9', the cut of Lemma 23 with the interval version of the (g, d) cut and of
the domain test, and Lemma 11 for the parts.

**Theorem 6 (soundness in doubles, any speeds, three wedges or two).** Assume (M1), (M2), (M3).
Let times, positions and eps be given in doubles, and let the class be C, C_2 or C_N.
(a) If `airtight_joint.decide` answers NO, no setting of the class has every coordinate error at
most eps + pad at those times for those positions (pad = 1e-12 mm unless set otherwise).
(b) If it answers YES, the setting it returns satisfies Proposition 24 at eps.

*Proof.* (a) For C the procedure first runs `airtight.decide` (Theorem 5). Otherwise, and when
that answers OUT, the proof of Proposition 17 applies with Lemmas 14 to 16 in the forms above:
every interval or cell that is left out is left out by an inequality that holds in exact
arithmetic for every setting of the class at tolerance eps + pad. The boxes contain every fit, and
the box stage excludes a box only by Lemmas 10, 11 and 23 in the forms of section 14. (b) The
check is part of the answer. ∎

**A mistake found on the way.** The interval version of the (g, d) cut, `airtight.propagate`,
decided whether an element is flat from an enclosure of the size of its tone. For a tone that is
exactly zero that enclosure is [0, 2.2e-162], and its positive upper end was read as a tone of
that size. The cut then asked for a lever of about 1e-160 mm and returned the empty box, for
every box of a two-wedge class. A NO in airtight mode for a two-wedge scan would have been
worthless. It was found before any airtight two-wedge result was recorded, because a proof of NO
on a measured scan came back in 0.6 s where the ordinary solver needed 9 s. The cut now tests the
doubles themselves (centre and half width equal to zero). `airtight.decide` is not affected: the
class C has no flat element, and section 14 and its runs stand as they are. `test_airtight_joint.py`
now checks two-wedge boxes against 50-digit arithmetic (item 7 there). Run on the cut as it was
before the correction, that check fails on every box: of 36 boxes of C_2 and 36 of C_N, each
holding a class setting, the old cut emptied all 72, and the corrected one none.

**What this section does not cover.** The pair boxes of section 11 (Lemmas 18 and 19), so scans
that need them, with two speeds within about a tenth of a turn or a wedge that barely turns, are
OUT in airtight mode. The remarks at the end of section 14 about the lemmas, the coefficients of
the expansion and the tail constants apply here as well; the tail constant T_N of section 15 comes
from the same 60-digit interval calculation as T.

**Checks.** `test_airtight_joint.py`, against 50-digit arithmetic: phase tables; sampled entries
of all columns; the bounds of Lemma 26 for random vectors; the disks of Lemma 16 for the rows the
code uses; the mode constants; two-wedge boxes for C_2 and C_N. And against settings of C and C_2
with errors of the full size eps on every coordinate: the cell of the setting is kept at every
level, its disks contain the true total tones, and a box contains the setting. No failure in any of them (144 cell tests, 72 two-wedge boxes).

`evidence_airtight_joint.py`, rule fixed before running: the scans of the earlier runs S, Q, E and D, drawn again from
their seeds, 150 in all, went to `joint.decide` and to `airtight_joint.decide`. The two gave the same answer on all 150:
73 NO, 69 YES, 3 UNDECIDED, 5 OUT, and no answer changed direction. Every YES passed Proposition 24 and the stock
verifier. A NO took 3.8 s (median) for two wedges and 9.3 s for three wedges with close speeds, against 0.5 and 1.8 s
for the ordinary solver on those runs. On the measured scans of section 15 the four proofs of NO were repeated with it.

After the changes of sections 15 and 16 the ordinary solver was compared with its stored results: on the 150 scans
above the stored answer on 150 and the stored count of linear programs on 150 (`compare_stored.py`); every stored NO of
runs C, E, M and S, 128 of 128 identical in answer and count (`check_class_rows.py`); `test_rigor.py` and
`test_airtight.py` without failure.

## 17. Wider ranges: the lengths and the offset of the full stock family (December 1, 2026)

`certified.WIDE`, `certified.WIDE_PAIR`, `evidence_wide.py`.

**Classes C_W and C_W2.** As C and C_2, with gap 2 <= g <= 15, distance 50 <= d <= 200 and source
offset |b_x|, |b_y| <= 5: the lengths and the offset of the range that the stock verifier of
November 18 accepts. The launch slopes stay within tan 0.35°; wedge band and motor limits are
unchanged. The radii of the tail bound are |u_j| <= 1/10, |q_0| <= 1/80, |c| <= 14, g <= 16,
d <= 210, for which the sum of all terms of degree above nine is at most 9.65e-6 mm. Constants:

    C_W:   rho = 196.1 µm,  gamma = (53.3, 45.9, 38.6) µm,  |c_tot - c| <= 53.3 µm,
           1.706 mm <= |alpha| <= 8.251 mm,  rho_0 = 1.16 µm,  sum rho^_k |k|_1 = 601.9 µm
    C_W2:  rho = 72.4 µm,   gamma = (35.3, 33.5, 26.6) µm,  |c_tot - c| <= 36.0 µm,
           rho_0 = 1.16 µm,  sum rho^_k |k|_1 = 199.6 µm

Every statement of sections 3 to 16 uses the class only through such constants and its ranges,
and holds for C_W and C_W2 with these.

**Which first stage.** The stage of section 4 treats the whole tone group as unknown, 196 µm here
against 120 µm for C, and takes the largest possible tone, 8.25 mm, as the size of every
neighbour. On C_W its tone disks come out with radii near 0.3 mm and its speed intervals with
half widths near 0.2, the boxes start with a linearization error of several hundred µm, and a
proof of NO usually ends UNDECIDED (3 of 4 moved-spot scans in a trial). The joint stage of
section 10 keeps the 24 largest combination tones as columns and has only rho_0 = 1.16 µm of
unknown. For C_W the procedure therefore starts with the joint stage (`joint_first`), as it
always did for two wedges, and boxes outside the domain are cut (Lemma 23, `cuts`).

**How far the launch could go.** The tail bound for wider launch ranges, with |u_j| <= 1/10,
gap up to 15, distance up to 200 and offset 5 mm:

| Launch per axis up to | 0.5° | 1.0° | 2.0° | 4.1° | 8.2° | 10.2° | 16.4° |
|---|---|---|---|---|---|---|---|
| Tail bound (µm) | 0.009 | 0.019 | 0.069 | 0.60 | 15.7 | 59 | 1670 |

So the ninth-order expansion reaches a launch of about 4° per axis with less than a micrometre of
truncation error, and for 0.7° and 1.4° with the bench lengths the unknown part rho_0 of the
joint stage is 1.2 and 2.5 µm. No class with a wider launch was set up or tested: the launch box
then needs to be cut into many parts, and that was not measured. The 25° of the stock range is
beyond this expansion.

**Evidence** (`evidence_wide.py`, rule fixed before running). One test is described at the top of that file.

| Test | Result |
|---|---|
| W1: 100 three-wedge scans of the wide class, any speeds, error up to 5 µm | YES in 99, each replayed by the exact verifier and in bracketed arithmetic; OUT in 1 (gap 0.18); 0 wrong. Median 3.0 s, slowest 26 s |
| W2: 40 three-wedge scans, gap at least 2.6, one coordinate of one spot moved by 30 µm | NO in 40 of 40. Median 2.0 s, slowest 7 s |
| W3: 60 two-wedge scans of the wide class, any speeds in the motor range | YES in 57, each replayed both ways; OUT in 3 (gaps 0.04, 0.15, 0.23); 0 wrong. Median 0.8 s |
| W4: 30 two-wedge scans, one coordinate of one spot moved by 30 µm | NO in 27 of 30; UNDECIDED in 2, OUT in 1 (gaps 0.06, 0.11, 0.17). Median 0.8 s |
| W5: the first 10 scans of each run once more with the airtight solver | the same answer on 40 of 40 (20 YES, 18 NO, 1 UNDECIDED, 1 OUT); no answer changed direction |

The rule asked for at least 85 of 100, 32 of 40, 51 of 60, 24 of 30 and 36 of 40, and for nothing wrong. Reached: 99, 40, 57, 27 and 40; the setting each scan of W1 and W3 was made from lay inside the kept region in every answered scan.

The scans without an answer are those in which two speeds, or one speed and zero, are within a
quarter of a turn of each other over the record, as for the bench class (sections 8 and 11).
