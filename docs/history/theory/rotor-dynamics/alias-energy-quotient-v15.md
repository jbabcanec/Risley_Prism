> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ALIAS_ENERGY_QUOTIENT_V15_2026_09_27.md)

# Generator-conditioned energy on sampled alias classes

September 27, 2026. New v15 work. Frozen v1–v14 and the living logs are
unchanged. Only free symbolic identities and exact generic controls are
used; no optical data, states, matrices, expressions or derivatives are
numerically instantiated or evaluated.

This replaces the v14 all-label separation premise for one necessary
constraint, rather than recovering frequencies from merged peaks. It
projects the **generator-conditioned** coefficient energy onto signed
complex alias sums, then tests that projected constraint on the original
200-point grid. It supplies a finite sign-sector candidate cover and a
same-sign noncancellation bound. Mixed signs, DC and absent statistics
remain explicit branches. No blind full18 inverse theorem results.

## 1. Prior results and the new projection

TARGETED_FINITE_SCAN_READOUT_2026_09_22, Sections 3–4a, already proves
finite functional matching, rank-deficient target readout and the shifted
Parseval ellipsoid/kernel. Reapplying Cauchy–Schwarz to a Fourier series
would not be a new contribution. The v14 partial-catalog note already
allows selective residual functionals and warns that a merged coefficient
cannot bound an aliased generator individually.

The input newly available from SEVEN_DEGREE_TAIL_BOUNDS_V14 is

\[
 \sum_{\ell\ne e_j}\ell_j^2|z_\ell|^2\le V_j,
 \qquad V_j=(g_j-m a_j)(L_j a_j-g_j),\qquad
 g_j=|z_{e_j}|,\quad a_j=|\sin ax_j|,
\]

where `m=3d/400`, `L_j=d U_j`, `U=(49,44,56)`, and native phases have
already been absorbed into the complex coefficients `z_l`. The three
generators contribute zero to the other two derivative budgets. Thus for
strictly positive weights `lambda_j`, finite retained labels `Lambda`
containing `0,e1,e2,e3`, and `T=Lambda\{0,e1,e2,e3}`,

\[
 Q_\ell=\sum_j\lambda_j\ell_j^2>0\quad(\ell\in T),\qquad
 \sum_{\ell\in T}Q_\ell|z_\ell|^2\le
 B:=\sum_j\lambda_jV_j.                                      \tag{1}
\]

Using only finitely many terms preserves this bound. It does not declare
the omitted terms zero or convert a torus norm into a record norm. The
three `g_j`, wedges, distance and all other hardware remain unknown. A
whole-cell numerical use must either retain their coupled formulas or
prove an upper bound for `B`; the generic kernel accepts such an upper
bound as an unverified source premise.

## 2. Exact alias sums and their sharp relaxed constraint

On `t_k=k/20`, two integer labels have the same sampled character when

\[
                    (\ell-r)\cdot N\in20\mathbb Z.            \tag{2}
\]

Partition retained labels into classes whose members satisfy (2). The
partition need not find **every** equality: additional aliases between
classes are harmless for the necessary inequalities below. Let

\[
 S_C=\sum_{\ell\in C}z_\ell,\qquad
 h_C=S_C-\sum_{j:e_j\in C}z_{e_j}
              -\mathbf1_{0\in C}z_0,\qquad
 H_C=\sum_{\ell\in C\cap T}Q_\ell^{-1}.                      \tag{3}
\]

Then the exact image of the relaxed ellipsoid (1) under nuisance-class
summation is

\[
 \boxed{\sum_{C:H_C>0}\frac{|h_C|^2}{H_C}\le B},\qquad
 \boxed{h_C=0\text{ when }H_C=0}.                            \tag{4}
\]

Necessity is weighted Cauchy–Schwarz separately on each class, followed
by summing the *single* energy budget. Sufficiency for this relaxation is
constructive: for `l in C intersect T`, put

\[
                         z_\ell=\frac{h_C}{H_CQ_\ell}.       \tag{5}
\]

These coefficients have the required sums and exactly the energy in (4).
Disjoint classes make the minima additive. If `H_C=0`, there is no
nuisance coefficient to carry a nonzero sum. This sharpness concerns the
relaxed coefficient ellipsoid only; the minimizing coefficients need not
be realizable by the optical model or satisfy all three uncombined
derivative budgets. Several choices of positive `lambda` can give
separate necessary tests. The implementation refuses zero or negative
weights instead of silently dividing by a zero `Q_l`.

DC is a separate complex variable. Nonzero retained labels can alias DC
at 20 Hz, so dropping its class, setting its offset to zero, or applying
the generator gap to its merged amplitude would be invalid. An unknown
DC class is skipped by the class-statistic gate; a finite-grid functional
can instead cancel DC exactly.

The symbolic compiler declares the affine frequency chart
`N/20=b+B xi`. A class key consists of the rational constant character
offset modulo one and the exact rational vector `l^T B`. Equal keys
guarantee (2) for every `xi` in that chart. The free vector `xi` is not
evaluated. A chart with `N1=N2` groups that entire collision stratum;
the identity chart groups only structurally identical labels and retains
all other possible collisions. This is not an implemented exhaustive
decomposition of the native speed box into alias strata.

## 3. An actual finite-grid dual inequality without separation

Write the retained finite sum on the original grid as

\[
 y_k=\sum_C S_C v_C(k)+e_k,\qquad
 v_C(k)=\exp(2\pi i\ell_C\cdot N k/20),\quad 0\le k<200,
 \qquad\|e\|_2\le E.                                      \tag{6}
\]

Here `e` includes every omitted-label contribution as a finite-record
remainder, measurement error and any numerical/model allowance. These
terms must be bounded independently; (1) alone does not bound them at
the 200 sample sites. Exact higher-order aliases with retained modes are
also part of this remainder until included in `Lambda`.

For any complex 200-vector `w`, let `mu_C=w* v_C`. Equations (1)–(4) give

\[
 \left|w^*y-\sum_j\mu_{C(e_j)}z_{e_j}
                    -\mu_{C(0)}z_0\right|
 \le\sqrt{B\sum_C H_C|\mu_C|^2}+\|w\|_2E.                \tag{7}
\]

No distinct-column condition, Gram inverse, recovered frequency,
nonzero-wedge condition or complete detected catalog is used. Additional
class aliases simply give equal `mu` values. The test retains the three
complex generator variables rather than replacing them by the absolute
value of a merged line. When `mu_DC=0`, no DC bound is needed.

For per-axis deterministic RMS noise `eta`, its contribution to `E` is
at most `20 eta`. A uniform complex omitted tail `tau` contributes
`sqrt(200) tau`. An interval enclosing the observed functional accounts
for its arithmetic error; noise is not charged again after it is already
included in the declared `E`. The kernel distinguishes these roles.

The generic exact implementation accepts rational complex unit base
characters and recomputes every class node and all 200 functional terms
by exact powers/Horner summation. It verifies the declared within-class
equalities at those characters. It then encloses the left side over
caller-owned generator/DC rectangles and compares its squared lower bound
with an outward-rounded squared right side. Equality survives. A failed
alias identity, absent uncancelled DC bound or exhausted cap is unresolved.

The code evaluates only unrelated generic root-of-unity examples. It does
not evaluate optical characters, bind actual observations, or verify a
whole optical frequency cell. Such a cell needs interval bounds on the
same finite polynomials `mu_C`, source-bound generator/energy domains and
a finite-record remainder. Passing a rational character test at one point
cannot be reused as a whole-cell certificate.

## 4. Native phase sectors give a limited noncancellation result

The canonical `core.py` uses phase `360 N_j t + ay_j`. The independent
phase prior in `risley_lattice/model.py` is `ay_j in [-18,18]` degrees;
this is **not** inferred from the seven-degree wedge restriction. The
unshifted paired generator has the sign of `A_j`, so

\[
 z_{e_j}=\epsilon_jg_j e^{i\phi_j},\qquad
 \epsilon_j\in\{-1,1\},\quad |\phi_j|\le\pi/10.
\]

Use the elementary rational envelopes

\[
 \cos\phi_j\ge1-\tfrac12(11/35)^2
       =2329/2450>19/20=:c_*,\qquad
 |\sin\phi_j|\le11/35.                                    \tag{8}
\]

They follow from `pi<22/7` and the standard Taylor bounds. Both closed
sign sectors include a zero wedge. The generic candidate gate considers
all eight sectors without fixing phases or physical prism order. In a
positive sector, a magnitude interval `[glo,ghi]` gives real part in
`[c_* glo,ghi]`; a negative sector gives `[-ghi,-c_* glo]`. The imaginary
interval is `[-11 ghi/35,11 ghi/35]` in both cases.

Subtract these rectangles and a bounded DC rectangle from any available
class-sum rectangle. Let `d_C^2` be the exact squared distance of the
resulting rectangle from zero. The necessary condition

\[
 \sum_{C:H_C>0}d_C^2/H_C\le B
\]

and the empty-nuisance zero tests eliminate sign sectors only by strict
contradiction. Missing class statistics and unknown DC remain unrestricted.
All unexcluded sectors form a finite, conservative coefficient/parameter
candidate union. Correlations discarded by rectangles can weaken the
test, but cannot remove a compatible physical tuple. The statistic/source
premises are not certified by this generic union itself.

If all generator signs in one class agree and a DC-adjusted class
magnitude bound `|S_C-1_DC z0|<=U_C` is available, then

\[
 \sum_{j:e_j\in C}g_j
 \le\frac{U_C+\sqrt{BH_C}}{c_*},\qquad
 d\sum_{j:e_j\in C}|A_j|
 \le\frac{400}{3c_*}\left(U_C+\sqrt{BH_C}\right).          \tag{9}
\]

This can give a valid weak-wedge branch even when several generators
collide. For mixed signs, (9) is refused. For example, two equal generator
magnitudes with opposite wedge signs and equal phases cancel exactly in
their class, even with zero nuisance energy. The necessary signed-sector
test retains that possibility. This is a sharp cancellation example for
the relaxed spectral class, not an optical inverse-ambiguity construction.

## 5. Scope and evidence

The result preserves all eighteen unknown physical coordinates on the
seven-degree domain where the response/energy inputs are proved. It
does not recover the three frequencies, prove physical feasibility of a
coefficient assignment, remove source or glass freedom, or certify the
larger-angle prior. Alias grouping does not identify physical prism order.
The original 200 times are retained; no synthetic optical observations,
including zero observations, are supplied.

The v14 lower bound disproves a uniformly tiny degree-four remainder at
seven degrees. Nothing here reinstates that false premise. A larger or
adaptive retained support, a useful local remainder, or a different
approximation class is still required for practical use of (6)–(7).
The old analytic ellipsoid may be combined with (1) to control infinite
tails, but that is the previously established shifted-Parseval mechanism
and no useful new constant is asserted here.

Implementation: `risley_lattice/alias_energy_quotient_v15_2026_09_27.py`.
Controls: `experiments/alias_energy_quotient_v15_2026_09_27.py`.
Report: `experiments/results/universal_attack_2026_09_27/alias_energy_quotient_v15.json`.
Fresh replay is type-sensitive. All source, optical frequency-assignment
and physical-realizability flags remain false. Generic controls include
the exact minimum-energy lift, shared-budget exclusions, mixed-sign
cancellation, missing/DC refusals, and a 200-row free fourth-root dual.
