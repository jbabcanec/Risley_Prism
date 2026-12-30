> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PARTIAL_GENERATOR_CATALOG_V14_2026_09_27.md)

# Partial spectral catalogs with explicit missing-generator branches

September 27, 2026. New v14 work; frozen v1–v13 are unchanged. All controls
are exact generic algebra. No optical state, record, observation, expression,
derivative box, forward call or inverse evaluation is performed.

The v13 generator-gap theorem already proves an explicit relative gap on
the full native seven-degree domain. Its finite catalog algorithm requires
every nonzero retained Fourier line. This note removes that completeness
requirement **conditionally on an independently certified upper bound for
omitted generators**. A residual/frame lemma and a selective residual
functional provide concrete ways to prove such a bound. They do not prove
an optical tail, detected-line correspondence, or a regional sampling bound.

## 1. Partial selection and a candidate union

Retain the v13 notation: complex torus coefficients `zeta_l`, physical
generator indices `e_j`, wedge sines `A_j`, unknown distance `d`, and
`B_K={l in Z^3: |l|_1<=K}`. All 18 coordinates remain unknown inside the
seven-degree physical region. The frozen theorem gives

\[
 |\zeta_\ell|\le(1-\lambda)|\zeta_{e_j}|\quad
 (\ell_j\ne0,\ \ell\ne e_j),\qquad
 \lambda=\frac3{22400},\qquad
 |\zeta_{e_j}|\ge\frac{3d}{400}|A_j|.                 \tag{1}
\]

These are torus-coefficient statements, before temporal aliases are merged.
Unknown initial phases preserve their magnitudes; negative temporal speeds
do not replace `e_j` by `-e_j`.

A **partial** catalog has individually certified entries matched injectively
to labels in `B_K`, with frequency error at most `epsilon` modulo the sample
rate and magnitude intervals `[L_i,U_i]`. It need not contain any particular
nongenerator, and it may omit physical generators. Assume additionally:

* Every physical generator absent from this catalog has magnitude at most
  a supplied `Gamma>=0`.
* Distinct labels in the **entire** `B_K`, including undetected and
  zero-amplitude labels and DC, have sampled separation
  `delta>2(K+1)epsilon`.

Neither premise is inferred from a list of FFT peaks. If either premise is
unproved, the implemented catalog gate retains the unrestricted branch.
This includes exact speed collisions, zero speeds and combination aliases.

Remove DC and prune the bounded integer lattice of already selected
generators exactly as in v13. At any stage put

\[
 M=\max\{\Gamma,\max_{i\text{ remaining}}U_i\}.
\]

Every remaining entry satisfying

\[
                       L_i>(1-\lambda)M                 \tag{2}
\]

is a previously unselected physical generator. Indeed, a remaining
nongenerator has a nonzero coordinate at some unselected generator.
That generator is either present and unpruned, hence bounded by the
remaining `U` maximum, or omitted, hence bounded by `Gamma`. Equation (1)
contradicts (2). The proof uses no completeness of the nongenerator support
and no positive lower bound on all three wedge sizes.

After any number of successful selections, every unselected physical
generator belongs to the following union:

\[
 \boxed{\text{a remaining detected frequency interval}}
 \quad\text{OR}\quad
 \boxed{d|A_j|\le\frac{400}{3}\Gamma,
        \quad N_j\text{ unrestricted in its native prior}.}             \tag{3}
\]

The weak branch follows from (1), retaining the correlation with unknown
distance. Using only `d>=50` gives `|A_j|<=8 Gamma/3`, intersected with the
seven-degree sine range. At `Gamma=0`, an omitted generator has a zero
wedge, whose speed and phase remain unconstrained. Nonzero arbitrarily weak
wedges survive at positive `Gamma`. Source, glass, geometry, phase and beam
coordinates are not fixed or estimated by this statement.

The output is a compact union over **all injections** of the selected
generators into the three physical prism positions. Every remaining slot
chooses a detected alternative or the weak branch. Some alternatives are
unnecessary harmonics; retaining them is conservative. This does not make
prism permutations a physical symmetry. Fundamental intervals are lifted
modulo 20 Hz and intersected with the native speed prior. The original
physical model still has to reject or distinguish the retained assignments.

If a resource cap prevents lattice pruning, retain the unpruned superset.
Strict equality in (2) is unresolved. Failure to select all three
frequencies is therefore an explicit candidate cover, not an assertion of
recovery or nonexistence. No positive-gap termination claim is made.

## 2. A residual bound does not require detecting every coefficient

Let `V` contain **every** retained label, with rows at the original 200
times `t_k=k/20`. For a candidate frequency triple these columns are
`exp(2 pi i (l.N)t_k)`. This is a symbolic definition, not an evaluation.
Suppose the actual complex record has the representation

\[
 y=Va+e,\qquad \|e\|_2\le E.
\]

Subtract any partial fitted sum. If its nodes are exact, write
`r=y-V_D ahat_D=V b+e`, where `b_j=a_j` at omitted labels. If the partial
nodes are approximate, include their transport error `T` below. A regional
sampling-frame certificate

\[
                     V^*V\succeq\sigma^2 I,
 \qquad\sigma>0,\qquad\|r\|_2\le R                         \tag{4}
\]

implies

\[
 |a_j|=|b_j|\le\|b\|_2
        \le\frac{R+E+T}{\sigma}=:\Gamma
        \quad\text{for every omitted label}.                         \tag{5}
\]

This follows directly from the lower frame inequality and the triangle
inequality. Detected coefficient errors remain in `b`; they cannot cancel
an omitted coefficient without paying the frame norm. No estimated minimum
amplitude or list of all weak nodes is needed. The same formula holds for
every candidate in a frequency/hardware cell only when `R,E,T,sigma` are
certified uniformly for that cell. A bound checked at one matrix does not
certify a frequency region.

For per-axis deterministic RMS error `eta`, the full complex measurement
error norm is at most `20 eta`. A uniform complex truncation remainder
`tau_K` contributes `sqrt(200) tau_K`. Other finite-arithmetic errors must
be included once. If a partial fitted frequency has Hz error `epsilon_i`,
one valid origin-time transport allowance is

\[
 T\le\sum_{i\in D}|\widehat a_i|
 \min\!\left\{2\sqrt{200},\,
      2\pi\epsilon_i\sqrt{26467/4}\right\},               \tag{6}
\]

because `sum_k t_k^2=26467/4`. A coefficient parameterized at centered time
can use its corresponding centered sum instead, with the phase absorbed
consistently. Estimated frequency errors cannot simply be left out of (5).

A simple regional frame proposal is a verified Gram enclosure whose
off-diagonal row sums are below 200: the lower floor is at least 200 minus
the largest such sum. Sharper PSD or Vandermonde bounds are possible. The
current generic code verifies the supplied **exact rational matrix** by
Hermitian Schur elimination, including zero Schur pivots. It does not
construct or evaluate an optical matrix or interval Gram.

Unlike blind matrix-pencil recovery, (5) requires no `200>=2q` premise.
It requires a positive frame for `q` known symbolic candidate columns,
so necessarily `q<=200`. The full order-four ball has `q=129` and is not
excluded by this dimensional requirement; order five has `q=231` and
cannot have a positive full-column Gram on 200 rows. This is a useful
conditional distinction, **not** an order-four optical recovery theorem.
The frequencies in the candidate columns remain unknown variables in a
future region certificate. Neither their true values nor their recovery is
assumed as a conclusion of (5).

## 3. Selective functionals can survive nuisance aliases

A full positive Gram is sufficient, not necessary. For one candidate
generator `j`, take a complex vector `w` and put `c_l=w* V_l`, with
`c_j != 0`. If `r=V b+e`, `||e||_2<=E`, and `|b_l|<=B_l` for every
nuisance with nonzero leakage, then

\[
 |b_j|\le
 \frac{|w^*r|+\|w\|_2E+
             \sum_{\ell\ne j}|c_\ell|B_\ell}{|c_j|}.       \tag{7}
\]

When `c_j=1` and all nuisance `c_l=0`, this is an exact annihilator bound.
Nuisance columns may alias each other, provided the desired generator
column remains separable from their span. For a partial fit, nuisance caps
bound **residual coefficients**: a detected coefficient generally requires
`B_l >= |a_l|+|ahat_l|`, or a sharper certified error bound. Original
coefficient bounds cannot be silently substituted for these residual caps.

The exact generic functional verifier recomputes all inner products. It
refuses a zero target response, absent caps at nonzero leakage, malformed
inputs or an exhausted work budget. Magnitudes and divisions use exact
rational squared quantities and outward dyadic square roots. The entire
caller context is replay-bound.

For a varying cell, (7) instead uses a lower bound on `|c_j|` and upper
bounds on each numerator term throughout that cell; those regional
enclosures are **not** implemented here. Different generator slots can
have different `Gamma_j`. A safe unlabeled catalog cap is their maximum;
slot-dependent weak branches can use the individual bounds once their
physical source labels are bound.

If the desired generator aliases a nuisance column, two large coefficients
can cancel exactly. A merged-line cap then bounds their sum, not either
coefficient. No weak-wedge conclusion follows. The controls show both
cases with a generic fourth-root dictionary: aliasing two nuisance columns
still permits a cap for a separate target, while targeting either aliased
column leaves uncapped leakage. Large opposite coefficients on the alias
pair produce the identical zero residual. These are nonoptical examples.

The selective bound can tighten candidate amplitudes even when the
catalog's all-label separation fails. The selection/pruning theorem in
Section 1 still refuses such a branch; no selective-functional success is
used to waive that separate premise.

## 4. Research connection and limits

The retained primary text of Moitra, *Super-resolution, Extremal Functions
and the Condition Number of Vandermonde Matrices*,
[arXiv:1408.1681v4](https://arxiv.org/html/1408.1681v4), Sections 2.2–2.3
and Theorem 2.3, was reread for the finite quadratic-form bounds using
wrap-around separation. Its proof bounds the norm of a finite Vandermonde
map; that is a possible source for (4). Its indexing and separation
hypotheses must be translated before use. The weaker fact “condition
number is moderate” is not by itself a numerical lower singular-value
certificate without a scale bound. Our exact generic verifier uses the
actual Gram inequality directly. Equations (5) and (7) are elementary
linear-algebra consequences and do not depend on importing a recovery
theorem with omitted hypotheses.

The finite matrix-pencil results read in v12 require a finite node count,
small perturbation relative to the minimum retained amplitude, and enough
samples for the pencil. This note replaces that **complete-recovery**
subtask by a conditional missing-amplitude bound after any partial fit.
It does not supply a certified partial fit, matched detected lines, or a
useful physical remainder. The explicit v13 global strip tail is far too
large to make (5) useful at low truncation order. A useful regional tail or
structured residual envelope remains a necessary next result.

A sound future branch-and-bound step is therefore: retain the current
physical cell; certify any partial detections and residual bound; prove
regional frame or selective-functional bounds; apply (2)–(3) only with
their separate premises; preserve all alias, zero-wedge, missing-cap and
resource-refusal branches. The implemented kernel returns conditional
unions, not an executable physical cover controller. It is not integrated
into the frozen cover machinery and has never been run on optical data.
Outside the seven-degree region, the present physical gap is not invoked.
Blind full18 finite-record recovery remains open.

## Evidence and interface

`risley_lattice/partial_generator_catalog_v14_2026_09_27.py` supplies
`residual_frame_cap`, `functional_missing_cap`, `select_partial_generators`
and fresh exact replay for each. All outputs set
`source_binding_verified=False` and `actual_optical_recovery_proved=False`.
The supplied catalogs, matrices, data bounds, budgets and precision are
bound to typed hashes; Boolean/integer aliases are rejected. The work caps
bound the declared matrix/correlation or combination size, not every
Python bit operation or historical runtime.

The control/report pair is
`experiments/partial_generator_catalog_v14_2026_09_27.py` and
`experiments/results/universal_attack_2026_09_27/partial_generator_catalog_v14.json`.
It includes independently checked exact complex Gram examples, a selective
functional with aliased nuisance columns, nonzero leakage, missing-generator
branches, 24 enumerated partial-support covers and corrupted replay. It
binds this note, the kernel, its own script and the retained primary text.
