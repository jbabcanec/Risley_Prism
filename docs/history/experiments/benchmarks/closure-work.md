> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/CLOSURE_WORK.md)

# Closing the archived failures: September 16 work

**Execution status: STOPPED at the user's request.** The replay, all six workers
and the follow-up consumer have exited. Saved evidence is preserved. Do not
restart or launch further recovery reruns without explicit user authorization.
The running-job descriptions below describe the experiment before this stop.

The current mathematical synthesis is in `../paper/FAILURE_THEORY.md` and
`../paper/failure_geometry.tex`. It derives local stability, an exact first-plate
glass/source ambiguity and its weak-wedge continuation from the model and saved
results. No new numerical evaluations were performed for that synthesis.

The user requested continued work on cases previously marked unresolved. The
target remains the original noiseless native-coordinate maximum error <0.001.
A finite-noise obstruction is a separate result and does not explain a noiseless
solver failure by itself. No threshold is relaxed to force a classification.

## Current outcome

- All **18,402** cases have a physical-domain or local-identifiability result:
  2,643 proved physical exclusions and 15,759 certified locally injective systems.
- **391 unique archived failures have been recovered**, each meeting the original
  native max-error <0.001 target and passing all 1,600 physical sample checks.
- Completed cohorts: **339/339** near fits, **30/30** stratified development cases,
  **6/6** exact collisions, and **16/16** fresh cases tested by one frozen ladder.
- A checkpointed replay was launched for the remaining **15,368** admissible
  cases, then stopped at the user's request. Its saved rows are partial evidence.
- The first new frozen-policy failure, case 271161, has been repaired in a
  separate follow-up pass. The last saved combined checkpoint is in
  `relation_followup_v1/summary.json`; the original failure stays in the baseline.

`closure_summary.json` and `closure_summary.cases.jsonl` independently recompute
every reported parameter error, choose among candidates by unmasked canonical
MSE without inspecting truth, and check the chosen estimates' physical margins.
The 375 development cases use an adaptive collection of methods. The separate
16-case fresh pilot uses a frozen integrated policy; it is too small to establish
a universal recovery claim.

## 1. Test local identifiability across the whole admissible population

`local_identifiability_audit.py` evaluated all 15,759 physically admissible
archived failures, using the known synthetic parameters as theorem centers.
This is not an oracle initialization of a recovery algorithm. **All 15,759
have explicit certified locally injective boxes**, with no omitted cases or
runtime errors. The original max-norm calculation closes 15,757 boxes; weighted
norms close the remaining two, cases 157014 and 116873. Their weighted contraction
bounds are 0.35664 and 0.07010. The second initially fails even the unweighted
point-rank test (bound 1.16688), illustrating that a failed certificate is not
a rank-loss proof.

`audit_local_identifiability.py` checked all identities and replayed 16
hash-selected ordinary proofs plus both weighted proofs successfully. The
complete source output SHA256 is
`c78dbc0ed0654b2ded5a22988f3c230522819383d55acc55f8ad740d0229a793`.

Let J_s be the Jacobian with respect to box-scaled parameters and C any numerical
left-inverse proposal. Interval arithmetic bounds `|C J_s - I| <= E`.
If `max_i sum_j E_ij < 1`, the true derivative has full column rank. The inverse
function theorem gives local identifiability. A separate interval evaluation
over a nonzero parameter box establishes an explicit injective neighborhood:
if F(a)=F(b), integrate J on the segment from a to b and apply C to obtain
`|a-b| <= E |a-b|` in scaled coordinates, which forces a=b.

Any positive diagonal weighting w can replace the ordinary max norm. The
validated condition is `max_i (E w)_i / w_i < 1`. Weight selection is a numerical
proposal; the outward-rounded final inequality is the proof. Case 157014,
whose first wedge is only 0.000127974 degrees, needs this weighting for the
explicit box. Its weighted bound is 0.35664 despite the unweighted bound
exceeding 101 on that box. The chosen anisotropic radii and weights are saved.

Scope: the current reduced per-axis optical model, its certified physical
branch, the existing A-fp/A-libm/A-blas assumptions and the ordered 10-second
prefix. Prefix injectivity implies injectivity of the complete sampled record
on the same box. These small neighborhoods do not prove global uniqueness,
large convergence basins, application accuracy at eta=1e-5, or blind recovery.
An exactly zero wedge is a negative control: the audit correctly refuses rank
certification when that prism's speed/phase become invisible.

## 2. Correct repeated-speed and near-collision initialization

`relations.py` fits a signed two-generator hypothesis before releasing all
three speeds. It enumerates both physical orders of opposite-sign tied prisms.
Physical ordering is not a forward-model symmetry. The previous collision
initializer omitted one of these orders and released speeds before separating
the repeated contributions.

The first revised stage improves the six predeclared exact-collision examples
from 2/6 to 5/6 recoveries.
The three added cases are 313904, 55086 and 73884. Their maximum errors are
6.31e-13, 4.31e-9 and 7.04e-8 respectively. Additional iterations and the first
glass/distance restart grid did not solve case 357166. An independent eight-start
glass grid, preserving leading deflection products in the proposed initial
tilts, subsequently recovers it to 4.36e-8. **All six development cases therefore
have blind recovery evidence**, using this adaptive sequence. Seven other grid
starts fail; all are preserved. This is not yet a fresh end-to-end population run.

`frequency_candidates.py` proposes physical frequency triples without requiring
three independent lattice generators. It screens with speeds fixed, then
releases them. In a frozen stratified 30-case development cohort previously
unresolved at the reference noise settings, it recovers 18/30.

`clusters.py` fits a repeated frequency cluster, then releases its splitting on
the 10-second prefix before full-record fitting. It recovers 9 of the remaining
12, bringing combined development coverage to 27/30. These are adaptive
development results, not a held-out rate or a full-population solver run.

The last three cases (260303,145328,649657) each have a weak physical fundamental
among the extracted lines, but amplitude ranking or the short screen discards
it. Keeping all twelve observed lines and twenty screened candidates recovers
all three, to errors 2.04e-11,2.95e-11,3.09e-10. **Combined adaptive development
coverage is 30/30.** All unsuccessful trials are retained alongside the successes.

## 3. Extend nonlinear fitting where the archive already nearly fits

A fixed set of 339 physically admissible failures has an archived MSE <1e-8.
Two paired protocols start from the original saved estimate, without true
parameters entering initialization:

- `archive_fit_recovery.py`: existing variable-projection and canonical polish,
  120-evaluation budget on the full 80-second record.
- `extended_archive_recovery.py`: up to 1,000 nonlinear evaluations on the first
  10 seconds, then exact canonical-model verification/polish on all 80 seconds.

Completed paired results: the existing-budget protocol recovers **124/339**;
the extended-prefix protocol recovers **291/339**. Both process every selected
case with zero runtime errors. These are numerical recovery counts against
regenerated truth, not certificates or a population rate. Timings overlap other
jobs and are not controlled speed benchmarks. Further glass and residual-frequency
proposals targeted the remaining 48. The glass grid recovers 36/48; gain-coordinate
refinement and residual-frequency proposals contribute additional successes.
Three remaining cases are resolved by proposing very unequal (1/99 or 10/90)
shares between same-speed prisms. The earlier 25/75 and 50/50 starts missed them.
Combined, the adaptive search recovers **all 339**, with every final choice based
on the full unmasked residual rather than true parameter error.

### Exact deflection-gain reparameterization

For a weak prism, optimize `u=(n-1)*tan(ax)` instead of `ax`. Recover the physical
angle by `ax=atan(u/(n-1))` and apply its exact chain-rule Jacobian. This is a
change of variables, not an approximation to the forward physics. Paraxial
optics motivates the coordinates because the leading deflection depends on u;
holding u constant follows much of the curved glass/wedge tradeoff directly.

`gains.py` uses a rectangular u/n subset that remains inside the original angle
bounds for every allowed n. It applies only to prisms estimated to have |ax|<2
degrees and does not assert that this restricted proposal domain contains every
possible truth. The final candidate is checked on the canonical model. A
directional derivative test gives relative discrepancy 3.92e-8. Several formerly
stalled weak-glass cases converge in under a second in the recorded concurrent
runs; timings are not controlled performance benchmarks. The exact-collision
case 357166 still requires additional initialization, so gain coordinates alone
are not a complete inverse method.

## 4. Verification and the population replay

The integrated `recovery_ladder.py` passes all seven selected integration cases
and all sixteen fresh, preselected pilot cases. Its expensive weakest case takes
over ten minutes under the concurrent development workload; a full run requires
substantial compute. Default `solve18` behavior is unchanged.

The population policy in `recovery_campaign.py` also incorporates the cheap
gain-coordinate, residual-frequency and small-share repairs for archived near
fits. It accepts candidates numerically only after checking the entire record
and interval physical margins. Truth is passed only to observation generation
and evaluation, never to the solver or candidate selection.

`full_replay_v1/` contains a complete copy of the solver source actually imported
by its six worker processes, input/evidence hashes, per-case checkpoints and an
atomically updated `summary.json`. Further edits to the working source do not
change the running experiment. The 391 prior recoveries remain identified as
development/pilot evidence; the replay covers the other 15,368 cases. Each new
result is scored against the original 0.001 criterion and its canonical residual
is replayed before the row is written. Failures remain visible for diagnosis.

The first observed frozen-policy failure, case 271161, ended with the correct
near-repeated frequencies after residual repair, but its geometry and glass
parameters were still wrong (native maximum error 4.568). A final long local
refinement had not been scheduled after that frequency repair. The new
`relation_refinement.polish_near_relation` temporarily ties a pair whose estimated
speed magnitudes differ by less than 1/T, runs a longer prefix fit, and releases
the relation again. It recovers this case to 2.5441e-10; the integrated helper
and frozen follow-up copy both reproduce that result and pass all physical
checks. An alternative longer unrestricted fit plus glass grid also recovers
it to 4.8954e-10, so the relation constraint is not proved necessary.

`full_replay_relation_followup.py --follow` runs a separate frozen-source
consumer over newly completed baseline failures. It preserves every original
row and scores every repair independently. Its `relation_followup_v1/summary.json`
reports the baseline failures, repairs, remaining diagnoses and combined total.
It stops when the producer completes, or after an hour without new input;
`--resume --follow` safely continues it. This adaptive follow-up must remain
separate from the original frozen-policy recovery rate. Cases not helped by
the relation hypothesis still require investigation.

Additional scoped bound checks close and cover truth for cases 357166,649657,
674223. Case723421 meets the empirical parameter tolerance and passes full-record
physical checks, but the second-order local error certificate refuses the tested
synthetic error allowance 4.87e-9. It is not reported as having a closed error
certificate. Local injectivity, numerical recovery and noise-robust accuracy
remain distinct claims.

### A finite-noise obstruction for the recovered weak-wedge case

Case 723421's first wedge is only 3.40225e-6 degrees. The new
`curved_ambiguity_probe.py` fixes its first glass index at the truth plus/minus
0.0011, follows the exact gain-coordinate curve, and refits the other parameters.
Truth is used here to propose impossibility witnesses; it is not supplied to
the blind recovery solver. Both finite endpoints pass all 1,600 interval
physical checks. Their full-record distances from the **actual** observation
are bounded by 2.31478e-9 and 2.53635e-9 model position units.

Consequently, at hard error allowance **eta=2.54e-9**, both systems explain the
same data and their certified glass-index half-separation is **0.0011 > 0.001**.
For any estimate, the triangle inequality forces at least this error for one
of the two explanations. Without additional information excluding an endpoint,
the requested accuracy cannot be guaranteed at that allowance, including the
larger 4.87e-9 allowance used in the refused error-bound check. This does not
prove that every local enclosure must fail: a sufficiently restrictive prior
can exclude the alternative, and a looser accuracy bound may close.

`audit_curved_ambiguity.py` replays both endpoints with the full interval-AD
evaluator and reproduces the bounds exactly. A 1e-10 error-allowance control
correctly declines the impossibility assertion. Endpoint and source hashes are
saved in `curved_ambiguity_723421.audit.json`. This improves the prior sufficient
actual-observation threshold for this case from 4.35e-7 to 2.54e-9. Neither value
is an optimal sensor limit, a measured hardware specification, or a noiseless
failure theorem. The original numerical recovery remains valid.

Resume an interrupted full replay with the compatible Python runtime:

```text
python experiments/full_recovery_campaign.py PATH_TO_UNRESOLVED_CASES.jsonl --output experiments/results/lisa_2026_09_10/full_replay_v1 --workers 6 --resume
```

The hypothesis that an absolute gradient cutoff caused one examined failure
did not survive a controlled comparison: keeping the original gradient tolerance
but allowing 700 iterations also solved case 367816 in 509 evaluations. The
demonstrated improvement is the larger nonlinear budget and cheaper prefix fit.
The optional implementation disables absolute gradient stopping as a design
choice, not as an established universal failure diagnosis.

Three prefix pilots recover cases 367816,693471,13901 to errors 3.60e-7,
5.53e-6,1.42e-6 in 8-12 seconds under concurrent local workloads. A separate
hand-written Gauss-Newton line search did not solve them; its negative results
remain in `precision_probe_v1.jsonl`. The successful optional helper is
`precision.polish_extended`.

## Evidence

All files below live under `experiments/results/lisa_2026_09_10/`:

- `local_identifiability_all.jsonl` and its manifest/summary: whole-population
  interval derivative and explicit-box audit.
- `weighted_identifiability_157014.json`: anisotropic weighted box proof.
- `closure_validation_controls.json`: invisible-prism negative control and
  complex-step/interval-midpoint derivative parity.
- `relation_recovery_v1.jsonl`, `relation_continuation_357166.jsonl`,
  `relation_rest_357166.jsonl`, `relation_extended_357166.jsonl`: exact-collision
  results, including failed continuation and restarts.
- `frequency_candidates_v1.jsonl`, `cluster_recovery_v1.jsonl`,
  `weak_line_recovery_v1.jsonl`: staged development search.
- `archive_fit_recovery_v1.jsonl`, `extended_archive_v1.jsonl`: paired near-fit
  cohort, with original saved estimates and physical checks.
- `refinement_probe_v1.jsonl`, `precision_probe_v1.jsonl`,
  `stopping_ablation.jsonl`, `extended_refinement_v1.jsonl`: controlled local
  refinement experiments and negative results.
- `glass_archive_v1.jsonl`, `gain_refinement_v1.jsonl`,
  `residual_frequency_v1.jsonl`, `weak_collision_v1.jsonl`: adaptive closure of
  the near-fit cohort, including unsuccessful attempts.
- `ladder_integration_v1.jsonl`, `ladder_fresh16_v1.jsonl`: integrated-policy
  tests with source hashes and cases frozen before each run.
- `closure_summary.json`, `closure_summary.cases.jsonl`: audited current totals
  and every selected recovered estimate.
- `closure_certificates.jsonl`: three closed conditional error certificates and
  one explicit refusal, with all scopes and arithmetic floors recorded.
- `curved_ambiguity_723421.json` and `.audit.json`: finite nonlinear endpoints
  and full-AD replay proving an actual-observation accuracy obstruction at 2.54e-9.
- `full_replay_v1/`: ongoing frozen-source replay of the remaining population.
- `replay_refinement_271161.jsonl`, `replay_relation_271161.jsonl`,
  `relation_refinement_validation.json`: first new failure's refinement evidence.
- `relation_followup_v1/`: separate frozen repair pass and combined progress.

The frozen September 15 classification is preserved. New recovery and local
identifiability evidence supplements it; the earlier noise-ambiguity claims
keep their original thresholds and limitations.
