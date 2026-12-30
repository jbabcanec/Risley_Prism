> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FAILURE_THEORY.md)

# From archived failures to deterministic inverse theory

**September 16, 2026. Existing evidence and mathematical analysis only.**
This is the companion to [failure_geometry.tex](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/failure_geometry.tex). No solver,
certificate, or recovery experiment was run to write either note. The population
replay and its follow-up were stopped at the user's request. Their saved records
remain evidence; this document does not authorize restarting them.

## The mathematical thread

A failed numerical fit does not tell us whether the instrument lacks information.
The archived results separate three questions:

1. Does the proposed system belong to the declared physical model?
2. Do exact sampled positions determine its parameters locally?
3. With a specified measurement-error allowance, can any estimator meet the
   requested parameter accuracy?

The completed failure audit answers the first two questions at every archived
failure: 2,643 cases violate a declared physical condition, while all 15,759
admissible cases have explicit locally injective neighborhoods. This excludes
local nonuniqueness at those admissible truth centers; it does not assign a cause
to every original solver failure, prove global uniqueness, or supply a recovery
algorithm with guaranteed convergence.

The weak-prism results explain why local uniqueness can coexist with severe
accuracy limits. At exactly zero wedge, speed and rotation phase disappear from
the forward map. For the first flat plate, changing its glass index can also be
absorbed exactly by changing the initial beam position. A small nonzero wedge
perturbs this exact ambiguity: the parameters can become locally identifiable
while their observable separation remains extremely small. The numerical
curved-valley examples motivate this derivation; the derivation states explicitly
which compensation and regularity assumptions make the bound valid.

The natural organizing object is therefore the set of all systems compatible
with the same observation. Verified pairs give lower bounds on its size. Local
derivative certificates give upper bounds after restricting the domain to a
certified box. These are complementary statements about information, separate
from an optimizer's success or failure.

## Results in the companion section

### Feasible-set radius: `prop:feasibleradius`

For positive native-coordinate tolerances tau, use
`d_tau(a,b) = max_j |a_j-b_j|/tau_j`. The feasible set is
`Theta_eta(y) = {theta in Theta: ||F(theta)-y||_infinity <= eta}`.

If estimates may be arbitrary vectors, its exact optimal worst-case error is
half its coordinatewise normalized diameter. Equivalently, with inverse modulus

`omega_tau(delta) = sup{d_tau(a,b): ||F(a)-F(b)||_infinity <= delta}`,

the uniform deterministic minimax error is **omega_tau(2 eta)/2**
(`eq:feasibleradius`, `eq:moduluscriterion`). The proof uses coordinate midpoints
and the triangle inequality. It needs no probability distribution. If the output
must itself satisfy the nonlinear physical constraints, the same lower bound
holds, but equality needs an additional argument. This characterization does not
compute the global feasible set.

### Weighted local inverse stability: `prop:weightedlocal`

Write `H(s)=F(x+D s)` for positive diagonal parameter scaling D. A verified
entrywise derivative-defect enclosure `|C DH(s)-I| <= E` on a convex box, with
`E w <= q w`, `w>0`, and `q<1`, gives

`||a-b||_w <= ||W^-1 C||_infinity ||H(a)-H(b)||_infinity / (1-q)`.

This proves injectivity on that box and a quantitative local stability bound
(`eq:weightedlocal`). C is a proposal matrix; rigor comes from the enclosure,
not from a numerical singular-value cutoff. Small boxes can prove uniqueness
without proving useful accuracy or a substantial convergence basin. Neither a
small residual nor certificate closure establishes that an unknown physical
truth lies in the box.

### Exact first-plate ambiguity: `prop:plategauge`

For a flat first plate of thickness h and incident slope `q=tan(beta)`, define
`r_n(q)=q/sqrt(n^2+(n^2-1)q^2)`. Its outgoing slope is q. The compensation

`b(n)=b(n0)+h[r_n0(q)-r_n(q)]`

matches its outgoing position as well (`eq:plategauge`). Applying this separately
on both axes preserves the entire downstream trace, provided all parameters stay
admissible. Free speed, phase, and compensated index then give three independent
null directions where the parameter domain permits these variations. This
first-plate argument does not automatically extend to a later prism whose
incident ray varies in time.

### Weak-wedge continuation: `prop:weakglass`

Set `u=(n-1)tan(a1)` and follow the same beam-position compensation. On an
admissible regular family, a uniform mixed-derivative bound K implies

`||Psi(u,n')-Psi(u,n)||_infinity <= K |u| |n'-n|`

(`eq:weakglass`). Two indices `n0 +/- delta` therefore fit the actual data if
`eta >= rho + K |u| delta`, where rho bounds the center's data discrepancy. Their
glass-index minimax floor is delta. This is an **O(|u|)** statement; no quadratic
cancellation is asserted. K has not been evaluated for the archive. The optimized
saved endpoints can change additional parameters and are not claimed to follow
this particular analytical family.

### Frequency collisions and coordinates

Under the stated torus regularity assumptions, the continuous-time coefficient
at a frequency is the sum of all torus coefficients mapped to it:

`c_obs(omega) = sum_{k.N=omega} c_k(0) exp(i k.phi)`

(`eq:collisioncoefficient`). Sampling additionally aliases frequencies separated
by integer multiples of `1/dt`. A collision can defeat individual spectral phase
readout without destroying local injectivity of the full physical model. Physical
prism count, frequency-module rank, and number of readable lines are different.

The gain-coordinate transformation `(a,n) -> ((n-1)tan(a),n)` is exactly invertible
for `n>1`, `|a|<pi/2`. It can improve numerical conditioning without adding
information. The implemented safe rectangle covers only part of the transformed
domain; it is a candidate-search device, not a global completeness theorem.

## Saved evidence supporting the claims

- **Historical numerical population:**
  raw-data audit (outside the public snapshot) and
  raw_audit.json (outside the public snapshot) account
  for 669,574 retained noiseless cases, 651,172 recorded recoveries by 80 seconds,
  and 18,402 failures under the original native max-error <0.001 rule. This is
  the older campaign, not a measurement of the current improved solver.
- **Physical exclusions and finite-noise pairs:**
  [classification report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/LISA_FULL_CLASSIFICATION.md),
  per-case records (outside the public snapshot),
  and its audit (outside the public snapshot).
  All 15,759 admissible cases have verified pairs and sufficient ambiguity
  thresholds. At eta=1e-5 and native tolerance 0.001, 6,701 pairs rule out the
  accuracy target; the other 9,058 are not classified at that allowance. The
  thresholds are sufficient, not optimal; no noiseless impossibility follows.
- **Complete local-identifiability audit:**
  audit (outside the public snapshot),
  ordinary records (outside the public snapshot),
  and weighted records (outside the public snapshot).
  They account for 15,757 ordinary boxes and two weighted boxes, including exact
  speed collisions. The centers are known simulation truths; this is not a blind
  recovery experiment. The boxes use a 200-sample, 10-second prefix. Prefix
  injectivity implies injectivity for additional observations where defined; it
  does not certify continuous-time physics or an 80-second physical box.
- **Numerical mechanisms:**
  [closure report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/CLOSURE_WORK.md) and
  frozen cohort summary (outside the public snapshot)
  preserve 339 near-fit, 30 stratified, six collision, and 16 fresh pilot
  recoveries. The first 375 are adaptive development evidence; only the fresh
  16 used one frozen policy without tuning during that run. These 391 are a
  defined completed cohort, not the total of subsequent partial checkpoints or
  a population recovery rate. Failed intermediate attempts remain evidence too.
- **Concrete curved ambiguity:**
  case 723421 endpoints (outside the public snapshot)
  and full-AD audit (outside the public snapshot)
  give actual-observation bounds 2.3147779513e-9 and 2.5363433773e-9 across all
  1,600 samples. At eta=2.54e-9 the certified index half-separation is about
  0.0011, above the 0.001 target. This is a finite-noise obstruction on a
  numerically recovered, locally identifiable case. The replay shares the
  interval arithmetic primitives; it is not an independent arithmetic library.

## Scope and outstanding mathematical work

The subsequent algorithm priority is developed in
[GLOBAL_INVERSE_DESIGN.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSE_DESIGN.md): exact affine elimination,
verified region exclusions and global coordinate enclosures. It is a conditional
mathematical design with direct proofs, not an implemented all-case solver.
No new experiments were used to derive it.

All implementation certificates concern the declared reduced per-axis model,
fixed sample grid, allowed parameters, and stated interval arithmetic assumptions
in [fmodel.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/fmodel.py), [ivx.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/ivx.py), and
[ivx2.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/ivx2.py). Their elementary-function and matrix-product
error assumptions must be disclosed. They do not prove accuracy for a physical
instrument with unbudgeted model mismatch. A failed interval lower-bound check
is inconclusive; physical exclusion requires a proved violation.

Remaining analytic obligations, not an experimental work queue:

- Derive usable K bounds for specified regular families, including how margins,
  thickness, geometry, and parameter priors affect them. Do not claim an optimal
  minimum wedge or sensor limit from the symbolic continuation bound.
- Determine whether feasible alternatives exist outside local boxes. The saved
  boxes establish neither global uniqueness nor global accuracy.
- Prove any claimed collision-aware initializer completeness or convergence
  basin. Existing rescues demonstrate mechanisms, not universal success.
- Separate torus coefficient identities from temporal-line readout, sampling
  aliases, and finite-window leakage. Global torus regularity is stronger than
  physical checks at sampled phases.
- Retain the nonzero-leading-coefficient hypothesis in a single-wedge amplitude
  expansion; the all-wedges-small linearization alone does not prove positivity
  for arbitrary fixed other wedges.
- A duration lower bound remains necessary only. A sufficient accuracy claim
  at another duration requires an appropriate upper-bound theorem there. Fisher
  scales, solver stopping, and failure of a witness search do not provide it.

The archive audit (outside the public snapshot) also records
unverified generating solver/runner revisions, 204 differing duplicate outcome
comparisons, 15 schema exclusions, a 77-case email-snapshot discrepancy, and
noncontiguous retained task IDs. These provenance and selection gaps constrain
population and reproducibility claims; a numerical mechanism cannot repair them.

## Manuscript review notes

The following corrections guide integration into `main.tex`; they do not imply
that every legacy passage has already been rewritten:

- Replace universal recovered-or-impossible language with the actual local
  upper-bound and verified-pair statements. A failure label is not a proof.
- Require two verified endpoints for the same observation and use half their
  separation. A certified segment of length s proves `s |v_j|/2`; replacing this
  by `eta |v_j|/g` additionally requires certification of the saturating step.
- Replace necessary distinct-speed and universal rank-P assertions with the
  collision-aware distinction above. Treat singular spectra as diagnostics.
- Report the largest confirmed noise allowance found, not an optimal ceiling.
  Certificate closure alone does not establish the requested tolerance; every
  coordinate bound must pass, with the local-domain condition explicit.
- Preserve the exact affine dependence on `(d_W,gap,bm_px,bm_py)` when the other
  parameters are fixed. Beam angles and mixed derivatives are not included.
- Replace enumeration-free, single-fit, universal runtime, and pending-million-
  case promises with the algorithm and evidence actually reported. A positive
  locally optimized residual is not a non-Risley or prism-count certificate.

The paper's contribution is the connection between these distinctions and the
explicit inverse bounds. It does not require, and the saved evidence does not
support, a universal causal explanation of every historical failure.
