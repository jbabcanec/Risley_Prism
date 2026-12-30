> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/AUDIT_B.md)

# Audit of note B (coefficient recovery, large sieve constants)

September 29, 2026. Audited: `paper/P2_THEORY_2026_09_28/B_large_sieve_coefficients.md`
(the note) and `experiments/p2_theory_2026_09_28/B_identities_check.py`,
`B_lattice_counts.py`, `B_two_sided_exact_instance.py` (the author's scripts;
all three run and pass). Independent checks written for this audit:

- `experiments/p2_theory_2026_09_28/AUDIT_B_identities.py`: sympy, exact
  rational functions only (`cancel`, `together`); no nsimplify, no floats.
- `experiments/p2_theory_2026_09_28/AUDIT_B_arithmetic.py`: Python Fractions;
  exact arithmetic in Q(i, sqrt 3) implemented by hand; positive
  semidefiniteness decided by the signs of all principal minors, each sign
  decided exactly.
- `experiments/p2_theory_2026_09_28/AUDIT_B_cap_witness.py`: exact integer
  search for one rational witness at the caps of Proposition 1, then
  re-verified with Fractions. It reports witnesses only, no counts.

Labels: VERIFIED, VERIFIED WITH CORRECTION (the correction is given), NOT
VERIFIED (the gap is given). No solver was run.

## 1. Findings in brief

1. Section 7, P = 1 paragraph: false as stated for Kmax >= 3. (H2) holds at
   N = 17/5 Hz with Kmax = 3 (delta = 2/5 Hz), although the note says (H2)
   "reads |N| < 3.3167 Hz". The corrected set is below.
2. Proposition 4, the paragraph "What this asks of target A": the rotor term
   ||E' - E||_2 |c_Lambda|_2 is always in the numerator. It is not only
   present "otherwise". Confining N to 2.7e-4 Hz keeps sigma_min, but it does
   not bring the error to the level of eta. Proposition 4 also omits the
   hypothesis ||E' - E||_2 < sigma_min(E), which is needed for E'^+ E' = I.
3. Section 1 and (H3): "No regime condition ... enters" is inaccurate. The
   representation (1.1) and tau_inf < inf need the torus functions defined
   and analytic on the whole torus T^P. That is a whole-torus regime
   condition (theory note 3.0a), not a condition at the K samples.
4. Proposition 5 and remark (iv) about the code: `lattice_fit` fits on
   masked samples (`deglitch_mask`). When samples are removed, the rows are
   no longer consecutive integers and Lemma 2 does not apply. Correction
   below. The code merges lines on unreduced frequencies, not modulo f_s.
5. Citation: the content of Theorem MV (uniform gap, constant pi/Delta) is in
   [MV74]. That it is numbered "Theorem 1" there could not be confirmed.
   [MV74] also contains the weighted version (constant 3 pi/2).
6. Author's scripts: `B_two_sided_exact_instance.py` uses `sp.nsimplify`,
   which identifies closed forms numerically, so its "No floating point is
   used" claim is false. Its conclusions are reproduced exactly in
   `AUDIT_B_arithmetic.py` (C). `B_lattice_counts.py` cites wrong
   proposition numbers (4 and 6 for 2 and 4) and does not check the rounding
   of the section 7 table or the constant 512. Both are checked here.
7. Minor wording: Proposition 2's proof, Corollary 1's summary line, and the
   "requires" sentence in section 7.
8. Addition, not an error: the caps of Proposition 1 are attained. Exact
   witnesses: N = (21/10, 11/100) for P = 2, Kmax = 9, and
   N = (7/2, 107/50, 3/25) for P = 3, Kmax = 4. Both have small
   sigma_min^2 lower bounds (200/11 and 100/3).

Everything else checked is correct, including every constant in Lemma 1,
Lemma 2, Theorem 1, Theorem 2 (the sqrt(2K) and sqrt(K) factors) and
Corollary 1.

## 2. Line-by-line

### Section 1 (setting)

- Sampling matrix, E_{k,m} = e(k x_m) with x_m = m . N / f_s and k = 0..K-1.
  This matches the brief's record t_k = k/20, k = 0..199. The claims "depends
  on N only through x_m mod 1" and "Vandermonde with nodes e(x_m)":
  VERIFIED.
- x(t_k) = sum_m c^x_m e(k x_m), with c^x_m = zeta^x_m exp(i m . ay) and
  |c^x_m| = |zeta^x_m|. Real G_x gives c^x_{-m} = conj(c^x_m): VERIFIED.
- Noise: |Re e_k|, |Im e_k| <= eta, so |e_k| <= sqrt(2) eta and
  |e|_2 <= sqrt(2K) eta. Tail: sup_k |r_k| <= tau_inf, |r|_2 <= sqrt(K)
  tau_inf, tau_inf <= tau^x_inf + tau^y_inf. All VERIFIED.
- "For an admissible system the torus functions ... are real analytic on
  T^P ... so their Fourier series converge absolutely": VERIFIED WITH
  CORRECTION. The implication is right (analytic on a compact torus gives
  exponentially decaying coefficients). But "admissible" must mean
  admissible on the whole torus, as in theory note section 3.0a ("no total
  internal reflection on its torus"). The brief asks each note to say
  whether a regime holds at the samples or on the whole torus. Here it must
  be the whole torus: (1.1) needs G defined on all of T^P, and so does
  tau_inf < inf. So the sentence "No regime condition, no monotonicity, no
  condition on wedges or glasses enters" should read: "no condition beyond
  whole-torus admissibility, which (H3) presupposes". The explicit size of
  tau_inf (target C) needs a declared whole-torus regime with margins.

### Theorem MV (the classical input)

- Statement: for distinct reals with |lambda_r - lambda_s| >= Delta,
  |sum_{r != s} a_r conj(a_s)/(lambda_r - lambda_s)| <= (pi/Delta) sum |a_r|^2.
  VERIFIED as a result of [MV74]. The uniform-gap form with constant pi/Delta
  is attributed to [MV74] by W. Yangjit, Proc. AMS Ser. B 10 (2023), eq.
  (1.2), and by the Wikipedia article "Hilbert's inequality". Both sources
  also attribute the weighted form, with constant 3 pi/2 and delta_r, to
  [MV74]. The theorem number "Theorem 1" is NOT VERIFIED; the paper itself
  was not accessible here. Recommendation: quote the statement with page
  number, or cite it as "the uniform-gap generalized Hilbert inequality of
  [MV74]". The constant pi is optimal (integer case, Schur): VERIFIED.
- Use of the theorem: only the uniform-gap form is used, and only with
  distinct reals at pairwise distance >= delta'. No misuse.

### Corollary E (pi/sin(pi a) = lim of the symmetric alternating partial sums)

VERIFIED. The identity cot(u/2) - cot(u) = csc(u) was checked two ways:
the author's w-substitution, and sympy's exp rewrite (AUDIT_B_identities
E2). The bookkeeping sum_{|j|<=J} 1/(a/2+j) - sum_{|i|<=2J} 1/(a+i) =
s_{2J}(a) was checked as rational functions for J = 0..12, and the
odd-index difference s_{2J+1} - s_{2J} exactly (E1). The convergence
argument (even subsequence, plus odd steps tending to 0) is complete. It
uses a/2 not in Z, which follows from a not in Z.

### Lemma 1 (cosecant form)

VERIFIED. Line by line:
- lambda_{r,q} = x_r + q with coefficients (-1)^q a_r. These are distinct.
  The pairwise gap is at least delta', using |q - q'| >= 1 >= delta' (which
  holds because delta' <= 1/2 when R >= 2) and ||x_r - x_s|| >= delta'.
  The hypotheses of Theorem MV hold.
- The r = s part vanishes, since sum_{q != q'} (-1)^{q+q'}/(q - q') = 0
  (exact, Q = 1..30; L1a).
- The r != s part gives multiplicity Q - |j| for j = q - q', and includes
  q = q' (exact, Q = 1..12; L1b).
- sigma_Q is the Cesaro mean of s_0..s_{Q-1} (exact, Q = 1..15; L1c).
- The whole split S_Q = Q sum_{r != s} a_r conj(a_s) sigma_Q(x_r - x_s) was
  checked symbolically for R = 2, 3 and Q = 1..4 (L1d).
- The limit Q -> inf is over a finite sum with non-integer arguments:
  correct.

The conclusion was also checked exactly on five instances in (1/6)Z
(AUDIT_B_arithmetic D, in Q(i, sqrt 3)). In all five the bound held with
1/delta' and also with 1/delta' - 1, so the lemma is not tight there. This
is consistent with the lemma, which gives an upper bound.

### Lemma 2 (two-sided bound at equally spaced samples)

VERIFIED. It covers exactly the needed setting: complex exponentials
e(n x_r) at N consecutive integers n = M+1..M+N, frequencies x_r in cycles
per sample, separation measured circularly (||.|| on R/Z). Checks:
- The expansion into N sum |b_r|^2 plus the cross term: correct.
- (4.1): correct for all integers M and N >= 1. AUDIT_B_identities L2a
  proves the per-pair identity sum_{n=M+1}^{M+N} z^{2n} =
  (z^{2M+2N+1} - z^{2M+1})/(z - 1/z) = (1/(2i)) [e((M+N+1/2)a) -
  e((M+1/2)a)] csc(pi a) by induction on N, with z^{2M+1} and z^{2N} as free
  symbols. Summing over pairs gives (4.2) for every R, N, M. The author's
  24-case check is therefore only a spot check. The proof in the text is
  general and correct. An extra exact spot check at R = 4, N = 5, M = 3
  passes (L2b).
- The phases: u_r = b_r e((M+N+1/2) x_r) and v_r = b_r e((M+1/2) x_r) are
  unimodular multiples of b_r. So |u_r| = |v_r| = |b_r|, and Lemma 1 applies
  to each sum.
- The constant: |cross| <= (1/2)(1/delta' + 1/delta') sum |b|^2 =
  (1/delta') sum |b|^2. Correct.
- No condition delta' > 1/N is needed. The lower bound is simply vacuous
  otherwise.

### Remarks 4.1 to 4.3

- 4.1: VERIFIED. The Gram matrix of x = (0, 1/2) is [[N, 1], [1, N]] for odd
  N, with eigenvalues N -+ 1 (exact, N = 1..15; R41). The deduction "no bound
  N - C/delta' with C < 1/2" is correct.
- 4.2: VERIFIED in outline; not used. The Selberg majorant of a closed
  interval of length N - 1 gives N - 1 + 1/delta'. For the lower bound,
  take the minorant of [M + eps, M + N + 1 - eps]. It is <= 0 at the
  excluded integers and <= 1 at the included ones, and its transform
  vanishes at +-delta' by continuity. Poisson summation then gives
  N + 1 - 2 eps - 1/delta'; let eps -> 0. On the example of Remark 4.1 this
  gives the exact values N - 1 and N + 1.
- 4.3: the comparative claim about a discretized Ingham inequality is NOT
  VERIFIED (no proof given). It is not used.

### Theorem 1 (singular values of E)

VERIFIED. The hypothesis (H2) in Hz becomes delta' = delta/f_s > 1/K in
cycles per sample. Lemma 2 applies with M = -1, N = K, R = L: the columns
are distinct modulo 1 because delta > 0. The pigeonhole step is correct:
consecutive arcs are at least the circular distance, so L delta' <= 1 and
L <= f_s/delta < K. From K >= L it follows that sigma_min^2 = min |Eb|^2
over unit b. The formulas for ||E^+||_2 and kappa follow. The consistency
remark (sum sigma_i^2 = KL, and the lower bound is <= K - L) is correct.
Implicit: Kmax >= 1, so that delta is defined.

Independent exact check of the conclusion: 15 instances with x in
(1/12)Z. These are the author's seven plus eight new ones, including
delta' = 1/12 with K = 13, 14, 25 and one case at delta' = 1/K exactly.
In every case G - (K - 1/delta') I and (K + 1/delta') I - G are positive
semidefinite, decided exactly in Q(i, sqrt 3) (AUDIT_B_arithmetic C).

### Proposition 1 (counting)

- (a): VERIFIED. The general formula sum_j 2^j C(P,j) C(Kmax,j) matches
  enumeration for P = 1..5. The closed forms for P = 2, 3 hold for
  B = 0..39. The two value lists are correct.
- (b): VERIFIED. The caps at K = 200 are Kmax <= 9 (181 lines) for P = 2 and
  Kmax <= 4 (129 lines) for P = 3. At K = 1600 they are 27 (1513) and 10
  (1561). The caps are necessary conditions, and the note only says
  "allows", which is correct. Addition: they are attained.
  AUDIT_B_cap_witness finds N = (21/10, 11/100) Hz, which has delta = 11/100
  at Kmax = 9, and N = (7/2, 107/50, 3/25) Hz, which has delta = 3/25 at
  Kmax = 4, both verified exactly. The resulting guarantees are weak:
  sigma_min^2 >= 200/11 and 100/3.

### Proposition 2 (delta as a minimum over the difference set)

VERIFIED WITH A WORDING CORRECTION. The set identity was checked by
enumeration for P = 1..4. The counts are 4 Kmax^2 + 2 Kmax for P = 2 (20,
42, 72, 110) and 12, 64, 188, 416 for P = 3: all correct. In the proof, the
condition "0 <= m_i sgn(d_i) <= |d_i|" does not force m_i = 0 when d_i = 0,
since sgn(0) = 0 makes it vacuous. It should read "m_i between 0 and d_i
inclusive". With that reading, |m'_i| = |d_i| - |m_i| and the construction
is correct.

Consequences paragraph: VERIFIED. d = m and d = 2m give distance >= delta
from DC and >= delta/2 from 10 Hz. The Nyquist argument (sin(pi k) = 0) is
correct. On the prior, only |j| <= (7 Kmax + delta)/20 matters, and for
Kmax <= 2 (any P) only j = 0 matters, because 20 - 14 = 6 > 0.1.

### Theorem 2 (coefficient recovery)

- (a): VERIFIED. c_hat - c_Lambda = E^+(r + e), with ||E^+|| = 1/sigma_min,
  |e|_2 <= sqrt(2K) eta and |r|_2 <= sqrt(K) tau_inf. The sqrt(2K) factor
  is the complex record with a per-axis allowance eta. The sqrt(K) factor
  is the sup bound tau_inf over K samples. Both are correct and match the
  brief's form (sqrt(2K) eta + tail)/sigma_min, with tail = |r|_2.
- (b): VERIFIED. The per-axis form has sqrt(K) eta and sqrt(K) tau^x_inf.
- (c): VERIFIED. |z - z'|_2 <= 2 sqrt(2K) eta, and the tails enter
  additively. The same speeds N (the same E) are a hypothesis and are
  stated.
- Remark (i): VERIFIED. The two-axis analytic-signal construction is sound.
  x_{-m} = -x_m exactly, so E_{k,-m} = conj(E_{k,m}). For a real record,
  conjugation together with m -> -m maps the least-squares problem to
  itself, and uniqueness gives a conjugate-symmetric estimate. The cross
  term 2 sum_m Im(u_m conj(v_m)) cancels in pairs (m, -m) and vanishes at
  m = 0. Checked exactly on an instance (T2i). Hence
  |c_hat - c|^2 = |c_hat^x - c^x|^2 + |c_hat^y - c^y|^2.
- Remarks (ii) and (iii): VERIFIED.
- Remark (iv): VERIFIED WITH CORRECTION. The merge threshold is
  MERGE_C/(t_199 - t_0) = 0.12/9.95 = 0.01206 Hz. The code merges on the
  unreduced frequencies `K0 @ gv`, not modulo f_s, so aliased coincidences
  are not merged.

### Corollary 1 (uniform torus error)

VERIFIED. The bound is Cauchy-Schwarz on L terms plus the omitted series.
Re C_hat equals the axis-x reconstruction because c_hat^x is
conjugate-symmetric. One wording fix: the section 0 summary says the
"truncated torus function is known to ...". The bound in Corollary 1 is for
the full torus function Z; the truncated one is within sqrt(L)
|c_hat - c_Lambda|_2 alone. A sharper per-axis version follows from
Theorem 2(b): sqrt(L) |c_hat^x - c^x|_2 + tau^x_inf.

### Proposition 3 (tail transfer)

VERIFIED. The geometric bound min(K, 1/(2||a||)) uses sin(pi u) >= 2u on
[0, 1/2] (concavity). The Gram step ||(E^*E)^{-1}|| = 1/sigma_min^2 and the
group bounds are correct. The numbers 0.25 and 1.41 are exact (1/4 and
sqrt 2; AUDIT_B_arithmetic G).

Caveat, not an error: a group-1 line must lie at distance >= delta_t from
all L lines modulo f_s, which needs a gap longer than 2 delta_t in the line
set. With L = 25 and delta_t = 2 Hz this happens only when the lines
cluster, as in the instance's 6.2 Hz wrap gap.

### Proposition 4 (rotor perturbation)

- The entry bound 2|sin(pi m.v t_k)| <= 2 pi |m.v| t_k, the Frobenius sum,
  S_2 = (K-1)K(2K-1)/(6 f_s^2) = 26467/4, the moments Q_P delta_ij, the
  cruder form, Weyl, and the decomposition w^obs = E' c + (E - E') c + r + e:
  VERIFIED.
- The tables Q_2 = 2, 14, 52, 140, 310, 602 and Q_3 = 2, 18, 84, 276, 726,
  1638 are VERIFIED, and so is the closed form for Q_2. Q_3 was also checked
  against sum_a 2 a^2 L(2, B - a).
- 2 pi sqrt(S_2) < 512: VERIFIED exactly from pi < 22/7. The author's script
  does not check this. The constants 3700, 6060, 4700, 8510 are VERIFIED
  as exact upper bounds via squares (6060 is tight: 512 sqrt(140) = 6058.0).
- VERIFIED WITH CORRECTION (missing hypothesis). The error bound divides by
  sigma_min(E') and uses E'^+ E' = I. Add the hypothesis
  ||E' - E||_2 < sigma_min(E), which gives sigma_min(E') > 0 by Weyl.
- Improvement: column m = 0 of E' - E is zero. So |c_Lambda|_2 can be
  replaced by |c_{Lambda \ {0}}|_2, the RMS of the pattern about its mean.
  This matters when the mean position is large compared with the
  oscillation.
- The paragraph "What this asks of target A": VERIFIED WITH CORRECTION.
  The 2.7e-4 Hz (P = 2, Kmax = 3) and 1.2e-4 Hz (P = 3, Kmax = 4) figures
  only keep sigma_min(E') >= sigma_min(E) - 1. The numerator term
  ||E' - E||_2 |c_{Lambda \ {0}}|_2 is present at every precision; it is not
  only present "otherwise". For it not to exceed the allowance term
  sqrt(2K) eta = 20 eta at K = 200 (P = 2, Kmax = 3), it suffices that
  |N' - N|_2 <= 20 eta / (3700 |c_{Lambda \ {0}}|_2), about
  5.4e-3 eta / |c_{Lambda \ {0}}|_2 Hz. For P = 3, Kmax = 4, replace 3700
  by 8510. With pattern-scale amplitudes and eta well below the pattern
  scale, this demand on target A is far stricter than 2.7e-4 Hz.

### Proposition 5 (ridge)

- The error identity was checked exactly (P5). The operator norms
  sigma/(sigma^2 + lam) <= 1/sigma_min and lam/(sigma_min^2 + lam) are
  correct. The numbers are correct: sharp lam = 2e-7, default
  lam = 0.05^2 * 200 = 1/2, and 1/2 / (100 + 1/2) = 1/201 < 0.005. VERIFIED.
- The code remark "The certified estimator is the plain least-squares ... or
  the sharp mode": VERIFIED WITH CORRECTION. It holds only when all K
  consecutive samples are used. `lattice_fit` runs on `z[mask]` with the
  `deglitch_mask` of `spectral.py`. If n_rem samples are removed, Lemma 2
  does not apply to the remaining rows. A valid replacement: each removed
  row contributes at most L |b|^2 (Cauchy-Schwarz), so
  sigma_min(E_mask)^2 >= K - f_s/delta - n_rem L. If the kept samples form
  one consecutive block of length K', use K' in place of K.
- The guard `len(K0) <= 0.75 len(zm)` as a heuristic form of L < K:
  VERIFIED as a description of the code.

### Section 7 (evaluation)

- delta > f_s/K = 0.1 Hz = 1/T: VERIFIED.
- The table: all 14 printed prefactors are exact upper bounds and are the
  round-up to 3 decimals. The lower bounds sigma_min^2 >= 40, 100, 120, 150,
  160, 180, 190 are exact (AUDIT_B_arithmetic E). VERIFIED.
- "sigma_min^2 >= K/2 requires K >= 2 f_s/delta": VERIFIED WITH WORDING
  CORRECTION. The bound certifies sigma_min^2 >= K/2 exactly when
  K >= 2 f_s/delta. The true sigma_min can exceed K/2 without that.
- Line counts, the impossibility of Kmax >= 10 (P = 2) and Kmax >= 5 (P = 3)
  at K = 200, and the condition counts: VERIFIED.
- P = 1 paragraph: VERIFIED WITH CORRECTION; the stated claim is false for
  Kmax >= 3. The formula delta = min(|N|, 20 - 2 Kmax |N|) is valid only
  when 2 Kmax |N| < 20. So "(H2) holds iff |N| > 0.1 and Kmax |N| < 9.95" is
  wrong once Kmax |N| >= 10, which the prior allows for Kmax >= 3.
  Counterexample: N = 17/5, Kmax = 3. The lines are 0, +-17/5, +-34/5,
  +-49/5 (mod 20), delta = 2/5 Hz > 0.1, and (H2) holds, although
  3 |N| = 10.2.
  Corrected statement, derived by Proposition 2 and checked exactly
  (AUDIT_B_arithmetic I). On 0 < |N| <= 7/2, (H2) holds iff:
    - |N| > 1/10, for Kmax = 1 and 2;
    - |N| in (1/10, 199/60) or (67/20, 7/2], for Kmax = 3;
    - |N| in (1/10, 199/80), (201/80, 199/70), (201/70, 199/60) or
      (67/20, 7/2], for Kmax = 4.
- Instance N = (2.3, -1.7): VERIFIED by two independent routes (sorted
  gaps, and the minimum over d of Proposition 2). The 25 lines listed are
  correct. delta = 1/2 at Kmax = 3, the wrap gap is 31/5, sigma_min^2 >= 160,
  and the prefactors are 1.582 and 1.119. At Kmax = 4:
  (3,1).N = 5.2, (0,-3).N = 5.1 and d = (3,4) with d.N = 0.1 are exact.
  delta = 0.1 exactly, so (H2) fails. At K = 1600: 1600 - 200 = 1400.
  (Also delta = 3/5 at Kmax = 2.)
- K = 1600 threshold 0.0125 Hz and caps: VERIFIED.
- "Consequence for targets C and D": a correct reading of Proposition 1.

### Section 8

VERIFIED. The comparison with theory note section 3.2 is consistent: that
note itself says the coefficientwise relaxation pays the allowance once per
mode. The list of what is not covered is accurate. It should also include
masked or non-consecutive records (finding 4).

### Author's scripts

- `B_identities_check.py`: exact, and passes. Check (2) is a finite spot
  check. The general case is proved in the text and by AUDIT L2a.
- `B_lattice_counts.py`: exact integer and rational arithmetic, and passes.
  The docstrings cite "Proposition 4" for the difference set (it is
  Proposition 2) and "Proposition 6" for S_2 and Q_P (it is Proposition 4).
  The module docstring says "section 5" for the evaluation (it is section 7).
  Part (d) prints floats for display and does not verify the 3-decimal
  round-ups. It prints sqrt(S_2) < 82, not the 512 bound used in the note.
  Both are verified in AUDIT_B_arithmetic (E, F).
- `B_two_sided_exact_instance.py`: passes, but it is not exact as claimed.
  `sp.nsimplify(..., rational=False)` evaluates numerically and matches a
  closed form. With sympy 1.14, it maps sqrt(2) + 10^-30 to sqrt(2).
  The script applies it to the Gram entries and to the characteristic
  polynomial coefficients. So "No floating point is used" and "exact over
  QQ" are false for the Q(zeta_6) instances. The conclusions are correct:
  all seven instances are reproduced by exact arithmetic in Q(i, sqrt 3)
  in AUDIT_B_arithmetic (C). The script is labelled "not part of the
  proof", so no proof depends on it.

## 3. What the audit scripts establish

- `AUDIT_B_identities.py`: E1, E2 (Corollary E); L1a to L1d (Lemma 1 split,
  pair counts, Cesaro identity); L2a (per-pair identity of Lemma 2 for all
  M and N >= 1, by induction); L2b (4.2 at R = 4); R41 (Remark 4.1); T2i
  (remark (i) of Theorem 2 on an instance); P5 (Proposition 5 identity).
- `AUDIT_B_arithmetic.py`: A (Proposition 1); B (Proposition 2); C
  (Theorem 1 conclusion on 15 instances, exact); D (Lemma 1 conclusion on 5
  instances, exact); E (section 7 table); F (Proposition 4 constants); G
  (Propositions 3 and 5 numbers, merge tolerance); H (the instance); I (the
  P = 1 correction).
- `AUDIT_B_cap_witness.py`: the caps of Proposition 1(b) are attained
  (exact witnesses).
