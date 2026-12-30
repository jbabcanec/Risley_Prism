> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/LISA_FAILURE_FOLLOWUP.md)

# Hardware limits versus solver failures — September 15, 2026

**Subsequent full pass completed:** all 18,402 failures now have physical-domain
checks and, when admissible, verified noise-dependent ambiguity witnesses.
See [LISA_FULL_CLASSIFICATION.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/LISA_FULL_CLASSIFICATION.md) for the complete
counts and two additional collision-aware recoveries. The material below records
the earlier selected-cohort development work.

## Result

The archived unresolved tail contains both algorithmic failures and configurations
with certified ambiguity at specified nonzero sensor-error levels. It is not a
single permanent hardware limit. This follow-up implements and checks both routes.

- Inventory: all 18,402 archived failures; 1,139 have no final vector, only 371
  have all three signed speeds within 1e-5 of truth, and 136 wrong vectors pass
  the old MSE < 1e-12 acceptance rule.
- Recovery: on 12 selected failures at 80 seconds, prefix completion with the
  original spectral initializer recovers 2; with the new FFT initializer, 4.
  The data-only two-initializer policy recovers their union of 5. Three recoveries
  pass interval physical-branch checks on **all 1,600 samples**; two do not.
- Information limits: all 12 selected endpoint pairs pass interval evaluation
  on **all 1,600 samples**. Eleven prove that error <=1e-3 in every native
  parameter coordinate is impossible to guarantee at these observations if the
  hard position-error allowance is eta=1e-5 in model position units.

These are development cohorts, not held-out population recovery rates. Their
denominators refer to different selections. Exact source/environment provenance
of the original cloud runner is still unknown. No cloud work was launched.

## A mathematical solver improvement

For a speed error dN, accumulated phase error is 2*pi*dN*t. Extending the
record improves spectral information but makes the nonlinear fit increasingly
sensitive to a frequency error. The optional `solve18_windowed` therefore:

1. Extracts frequencies using the full record.
2. Fits the physical parameters on the first 200 samples (10 seconds).
3. Evaluates each candidate on the full record and polishes promising candidates
   there. The full-record residual selects the result.
4. Tries the FFT initializer if the original initializer fails the numerical
   acceptance test; it never consults true parameters to make that decision.

The new FFT path gives CLEAN twelve line slots and near-unregularized B=1 line
subtraction. This reduces strong-line leakage from ridge shrinkage and bypasses
matrix-pencil capacity failures. Higher-order lattice fitting retains its
regularization. The improvement is a candidate-finding strategy, not a proof of
global convergence or a universal spectral resolution threshold.

The comparison holds prefix length, candidate budget (60 evaluations per stage),
full polish budget (40), and numerical stopping threshold (MSE < 1e-18) fixed
between the two front ends. Total budgets include several candidates and stages.
The comparison changes more than the line source: FFT mode also uses 12 slots
and sharp line subtraction. It does not isolate those three changes individually.
Exploratory processes overlapped, so no timing-superiority claim is made.

Recovered case IDs and maximum native-coordinate errors:

- 37551: 3.98e-11, FFT; all-sample physical check passes.
- 199242: 2.90e-10, FFT; all-sample physical check passes. Its archived label
  was `rank-deficient`; that label was not a proof of physical nonidentifiability.
- 274881: 3.71e-9, original initializer; all-sample physical check passes.
- 515381: 7.91e-10, FFT; the unmasked physical point check refuses a TIR margin.
- 476502: 3.21e-12, original initializer; the unmasked physical check also refuses.

Integration reruns confirm all five numerical recoveries. All five also have
closing second-order conditional local certificates at eta=1e-8 on the
**retained samples of the first 10 seconds**, and their bounds cover truth in
their local boxes. Those subset certificates do not establish physical validity
at omitted samples or over the full 80 seconds. The existing second-order
wrapper remains a standard-grid API; longer data was not passed to it silently.

The existing public default `solve18` remains unchanged in algorithm choice.
An explicit experimental FFT front end is available there too. The new route is:

```python
from risley_lattice.windowed import solve18_windowed
x18, mse, route, info = solve18_windowed(pattern)  # ordered samples at 20 Hz
```

`info['accepted_numerically']` is not a parameter-accuracy certificate. In
particular, tightening an MSE cutoff does not remove the need for a deterministic
bound at a defensible observation-error level.

### Attempts that did not solve the remaining cases

Refining saved 10-second estimates with separable completion recovered only
case 476502 among 31 stratified cases; its unmasked physical check refuses TIR.
Blindly spending more optimizer iterations was not an effective broad fix.
Two direct full-80-second solver pilots were stopped because their cost was
excessive for this diagnostic comparison. The first produced no completed row;
the capped retry completed cases 25034 and 29640 in about 63 and 66 seconds,
respectively, with neither recovered, then was stopped during case 37551.

Trying raw FFT bases and joint amplitude initialization on four cases retained
two known rescues but added none. Extra full-record polish improved case 25034
to error 0.00363, still above the archived 0.001 threshold; case 55086 also
remained unresolved. Those outcomes are saved separately and are not counted as
successes. The seven failures of the two-initializer policy remain unresolved;
there is no impossibility claim for them.

## Deterministic hardware restrictions

For admissible parameter vectors a and b, suppose interval evaluation proves

    ||F(a)-F(b)||_infinity <= 2 eta.

Then the midpoint of their exact patterns is a possible observation for both
systems under componentwise error <=eta. For any estimate h and coordinate j,

    max(|h_j-a_j|, |h_j-b_j|) >= |a_j-b_j|/2.

This is the triangle inequality, independent of any optimizer or statistical
model. For a **specific** observation y, the implementation separately checks
both ||F(a)-y||_infinity <= eta and ||F(b)-y||_infinity <= eta. The recorded floors
are rounded downward; data-error bounds are rounded outward. Endpoints must lie
in the model box and pass the interval physical checks. Assumptions are the
existing `ivx` A-fp/A-libm contract and the reduced per-axis physical model.

`risley_lattice/ambiguity.py::certify_pair` supports explicit sample count and
duration, actual-observation checks, and native-coordinate accuracy targets.
It reports witness thresholds even when no sensor eta has yet been specified.
Candidate discovery is not part of the proof; the final endpoint checks are.

### A concrete glass/wedge limitation

Case 257705 has a first-prism wedge angle about 0.01295 degrees. Two admissible
systems fit its same entire 80-second observation within **4.577e-7 position
units**, yet their first glass indices differ enough to force a worst-case index
error of at least **0.03214**. Thus a 0.001 glass-index guarantee is impossible
at that error allowance for this observation and parameter family.

This fits the small-wedge mechanism: to leading paraxial order the response
depends on the product `(ng-1)*wedge_angle`. Jointly separating glass index and
wedge angle relies on smaller nonlinear terms. The displayed witness supplies
the rigorous finite-instance statement; the approximation supplies intuition.

For case 470640, a corresponding index floor above 0.0014 already holds at an
actual-observation allowance below 1.437e-7. All eleven witnesses exceeding the
native tolerance involve glass index; several also involve wedge angle,
geometry, or beam position. There is no universal minimum wedge angle proved by
these twelve examples.

### What to restrict

1. **Physical operating domain:** require validated positive TIR, forward-ray,
   and grazing margins on the observations used. Masked certificates explicitly
   state their retained samples. Proving safety for every possible rotation
   phase requires a separate enclosure, beyond checking sampled times.
2. **Exactly flat prisms:** if a wedge angle is zero, its rotation speed and
   phase disappear from `cos(phase)*tan(wedge)` and `sin(phase)*tan(wedge)` in
   the exact model. Full recovery of those quantities then requires another
   measurement or a prior restriction. This is an exact structural obstruction.
3. **Weak-prism glass/angle ambiguity:** supply independent glass calibration,
   a justified narrower hardware prior, better position precision, or an
   additional informative acquisition when the verified floor exceeds the
   required accuracy. Each remedy needs its own validation; it is not yet
   established sufficient here.
4. **Clock and units:** the acquisition interval and spatial calibration must
   be known before translating these results into physical speed and sensor
   specifications. The present reference error allowance is not a measured
   sensor specification.

A necessary condition for a uniform tolerance guarantee is that every pair
separated by more than twice that tolerance in a relevant coordinate have data
separation greater than 2 eta. One verified counterexample rejects that guarantee.
Our returned upper thresholds are sufficient to exhibit ambiguity; they do not
locate the optimal sensor threshold. Lower noise than a demonstrated threshold
does not by itself prove recovery. No noiseless impossibility or permanent
80-second floor is inferred from a nonzero-noise witness.

## Paper priority

Make the central result the separation between recoverable algorithmic failures
and verified information limits. The next bounded work is to freeze this optional
solver, complete the existing-success regression cohort, and evaluate a preselected
held-out cohort. Then sweep explicit hard position-error bounds and hardware
priors, reporting actual accuracy, local upper certificates, and two-point lower
bounds separately. Do not commission another large campaign until that question
and its compute cost are fixed.

## Evidence and reproduction

All results below are in `experiments/results/lisa_2026_09_10/`:

- `failure_inventory.json`: complete unresolved-tail diagnostics and hash selection.
- `probe_saved_T10.jsonl`: all 31 selected parameter-refinement checks.
- `probe_spectral_T80.jsonl`: the 12-case spectral/physical development subset.
- `spectral_candidates_T80.jsonl`: line-extraction ablation.
- `windowed_pencil_T80.jsonl`, `windowed_fft_T80.jsonl`: paired comparisons.
- `windowed_raw_T80.jsonl`, `windowed_postpolish_T80.jsonl`: unsuccessful extensions.
- `ambiguity_T80.jsonl`: full endpoint vectors and interval witnesses.
- `recovery_validation.jsonl`: fresh public-helper integration, subset certificates,
  and regression checks on seed-2026 cases 1, 11, 30.
- `followup_summary.json`: derived summary, full-unmasked physical checks, runtime
  versions and source hashes. Numerical API and analytic witness checks passed;
  `git diff --check` passed. No Lean proof was changed or newly claimed.

Selections were fixed before running their recovery comparisons. The 31-case
list takes the first two SHA256 identities per exclusive archived label
combination (one singleton). The 12-case paired subset uses both selected cases
from basin, relation, weak-prism, rank-deficient, glitch-floor, and
relation+weak-prism. Witness selection takes the first twelve hash identities
among the 136 false accepts. These deliberately hard cohorts do not estimate a
population success rate. Original archive members were not executed or modified.

```text
python experiments/ambiguity_validation.py
python experiments/lisa_recovery_validation.py --output NEW_VALIDATION.jsonl
python experiments/lisa_windowed_recovery.py --input experiments/results/lisa_2026_09_10/probe_spectral_T80.jsonl --output NEW_FFT.jsonl
python experiments/lisa_windowed_recovery.py --input experiments/results/lisa_2026_09_10/probe_spectral_T80.jsonl --output NEW_PENCIL.jsonl --frontend pencil
python experiments/lisa_ambiguity_probe.py PATH_TO_UNRESOLVED_CASES.jsonl --output NEW_WITNESSES.jsonl
python experiments/summarize_lisa_followup.py
```

Scripts pin BLAS threads and recognize the optional local `.codex-deps` directory.
Here the compatible runtime was the bundled Python 3.12, NumPy 2.3.5, SciPy 1.18.1.
