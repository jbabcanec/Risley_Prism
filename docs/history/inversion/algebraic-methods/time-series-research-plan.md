> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TIME_SERIES_RESEARCH_PLAN.md)

# Time-series recovery: research and paper plan

**September 16 scope update:** This historical experimental plan is superseded
by `REWRITE_PLAN.md` and `FAILURE_THEORY.md`. The user authorizes existing-evidence
analysis and mathematics only. All local replay processes are stopped; none of
the experimental queues or restart instructions below authorize further runs.

Date: 2026-09-15. Status: proposed work, grounded in the current checkout and DIARY.md. No new solver experiments were run to produce this plan.

Updated after locating and auditing Lisa's September 10 Gmail delivery: the raw archive independently confirms 669,574 retained noiseless cases and 651,172 recoveries by 80 seconds. Every finite selected estimate's saved error matches regenerated truth. Reuse that campaign before commissioning another broad run. Exact solver/environment provenance, duplicate-run variability, and physical/deterministic validation still require work. See `experiments/results/lisa_2026_09_10/AUDIT.md` and `raw_audit.json`.

## Objective and paper claim

Develop a reproducible three-prism, 18-parameter inverse method for calibrated, uniformly sampled, time-ordered workpiece positions. Combine frequency-lattice initialization, hybrid nonlinear completion, and deterministic local parameter-error bounds. Establish the accuracy achieved at specified observation durations and bounded measurement errors, including failures and physical refusals.

Working title: **Frequency-lattice recovery of Risley-prism parameters with deterministic local error bounds**.

The mathematical contribution is the connection between spectral structure, practical recovery, validated upper error bounds, and constructive ambiguity lower bounds. The final wording must follow the measured results and proved assumptions.

Scope for this paper:

- Three prisms; the current 18 unknowns and parameter box. Source distance and prism thickness remain fixed and disclosed.
- Known position calibration and uniform sampling interval. Specify phase origin and physical prism-order assumptions.
- Guarantees concern the declared forward model and compatible parameters inside an explicitly reported local box, under the arithmetic and physical-branch assumptions.
- Retain the etch branch separately. Arbitrary prism counts, arbitrary images, unknown clocks, and global uniqueness are future questions.
- A substantial, repeatable improvement with honest limitations is sufficient. Neither perfect recovery on every configuration nor a million-case campaign is a submission requirement.

## Evidence we start from

DIARY.md is authoritative; these results are different experiments and must remain distinguishable.

- Standard seed-2026 battery: standard solver 26/30; raw separable solver 27/30; their union is 28/30. Four hybrid integration checks support that union, but there is no complete 30-case hybrid sweep. Cases 4 and 18 remain unresolved at 10 seconds. These are the existing one-based case labels.
- Case 10 is a numerical recovery of TIR-clipped synthetic data and is refused physical certification. Case 30 tests fallback and correct handling of its retained-sample mask.
- At eta = 1e-7, minimax-preconditioned certificates close and cover truth for all 26 stored standard estimates. This reused noiseless estimates; it is not a noisy-data recovery experiment.
- Actual-observation ambiguity pairs are verified for all 18 coordinates of cases 1, 20, and 22. Their tightness is evidence on those cases, not a universal theorem.
- The historical 582/600 adaptive numerical recoveries use an older pipeline and cannot be presented as deterministic certification of the current method.
- Lisa's September campaign has independently verified cumulative recovery of 83.47%, 94.25%, 96.51%, and 97.25% by 10, 20, 40, and 80 seconds on 669,574 retained noiseless cases, with 18,402 unresolved. All 834,181 finite selected vectors' parameter-error fields match recomputation exactly. Deduplication removes 43,983 rows and schema filtering excludes 15 unique cases; 204 duplicate outcome comparisons differ. The accompanying interpretation needs corrections and the generating source remains unverified. These data do not establish current hybrid or deterministic-certificate performance.

## Stage 1 — Establish a trustworthy measurement pipeline

**First deliverable:** an audit of Lisa's existing campaign, followed by one complete 30-case hybrid benchmark with deterministic certificate records.

Audit the delivered raw archive in isolation before generating additional broad cohorts. Reconcile seeds, tag priorities, duplicate/conflicting rows, missing diagnostics, malformed records, and the 77-row difference between the September 8 status email and September 10 report. Independently recompute recovery and parameter errors. Recover the exact producing solver/runner revision where possible. Correct the time-prescription interpretation and keep failure tags as diagnostics. The detailed checklist is in `experiments/results/lisa_2026_09_10/AUDIT.md`.

Completed September 15: archive inventory, selection/deduplication recount, all finite vector-error checks, recovery counts, and failure-tag counts. Next in this stage: source/environment provenance, duplicate variability and missing-task assessment, then the current hybrid/deterministic integration benchmark. No new forward solve was required for the completed audit.

Implementation:

1. Record the exact working source, including relevant untracked files, dependency versions, parameter conventions, and BLAS settings. A Git HEAD alone does not identify this dirty checkout. Preserve all existing work; use an explicit source manifest/content hashes until a reproducible revision is frozen.
2. Add an explicit solver-completion choice and certificate choice to the benchmark. Evaluate standard and hybrid completion under declared budgets. Use `certify_det2` with the minimax proposal for the candidate paper pipeline; keep pseudoinverse and first-order certificates as comparisons.
3. Remove statistical `spectral_certificate`/`certify_success` outputs from the guarantee path in `experiments/sweep.py`. Fisher scales may remain separately labelled diagnostics.
4. Separate the solver interface from the evaluator. Ground truth is available only to synthetic data generation and subsequent scoring. The current sweep stops its adaptive ladder using true parameter error; preserve that only as a clearly labelled historical/oracle diagnostic. The paper's operational stopping rule must use observations, declared uncertainty, tolerances, and budgets.
5. At first restrict deterministic certification to its verified 200-sample, 10-second setting. Reject unsupported acquisition settings until Stage 3 propagates them through the entire certificate path. `_core2` currently calls the interval forward model with default sample count and duration.
6. Preserve the solver's exact retained-sample mask through refinement, interval bounds, and ambiguity witnesses. Report omitted samples and the scope of a certificate based on retained data. Do not use truth to choose masks or hide physical failures.
7. Make restart identity depend on the complete protocol: source/configuration hash, case, solver, sample settings, noise construction/seed, eta, tolerances, and budgets. Preserve errors/timeouts and detect truncated records. Do not silently reuse an old output tag under a changed protocol.

Record for each run:

- Source and environment manifest; case-generation identity; observation/noise artifact or exact reproduction recipe and checksum.
- All 18 true parameters in evaluator records and all 18 recovered parameters; physical ordering; estimated generators; attempted branches and termination reasons.
- Number of samples, dt, acquisition duration convention, sample mask, hard uncertainty bound, and its provenance.
- Residual summaries, each parameter's absolute and range-scaled error, and each requested tolerance in native units.
- Separate statuses for estimate returned, numerical accuracy, physical admissibility, local certificate closure, certified tolerance attained, and ambiguity witness availability.
- Certificate box, bounds, contraction measure, physical margins, retained observations, arithmetic assumptions, and refusal reasons. An enclosure conditional on truth being in the box is not a proof that the real system lies there.
- Synthetic audit fields: truth inside the local box, data-bound compatibility, and coverage when all certificate hypotheses hold. Do not conflate truth outside a box with a violated conditional theorem.
- Separate recovery, certification, and witness timings; evaluation counts; failure budgets. Singular values may diagnose conditioning but provide no guarantee.

**Gate:** the full 30-case result is measured; every expected record is present; known mask/TIR cases are handled explicitly; source changes invalidate resume keys; evaluator truth cannot influence recovery or operational stopping. Zero violations of the certificate's actual conditional statement are required. Any violation stops the campaign for investigation.

## Stage 2 — Diagnose failures and make targeted improvements

**Deliverable:** a failure report for cases 4 and 18, followed by a frozen candidate solver.

- Instrument generator extraction, candidate order, angle initialization, reduced completion, fallback, and polishing. Identify the first stage where a recoverable candidate is lost.
- For diagnosis only, supply known speeds, then near-truth initializations, to isolate spectral and basin failures. Keep these oracle runs out of unknown-parameter recovery results.
- Test candidates and physical prism order explicitly. Sorting a parameter vector after generating its pattern changes this non-paraxial system. The existing sorted battery covers a restricted ordering convention; either state that restriction or demonstrate the additional orders.
- Investigate small wedges, close speed magnitudes, low-order frequency relations, weak geometry directions, and physical-boundary cases separately. Numerical singular values identify directions to investigate, not impossibility.
- Adopt only changes supported by a mechanism and paired evidence. Track fallback regressions such as case 30 and runtime on failures as well as successes.

Cohorts:

- Existing 30 cases and historical runs: regression/development evidence only.
- Audited September campaign: use a predeclared stratified subset of successes and failures for diagnosis and paired older/current solver comparisons. This subset is development evidence, not a new independent final evaluation.
- Additional development cohort, only if the archive lacks needed coverage: up to 100 configurations from a declared, versioned `case_at` stream; inspect exact vectors for duplicates with all prior cohorts. A proposed seed is 2026091501, subject to the archive inventory.
- Predeclared targeted stress cohort: near collisions, weak wedges, geometry tradeoffs, and TIR/grazing boundaries. If general physical order is claimed, include all six physical permutations on a small fixed selection, generating fresh data for each order.
- Reserve 300 fresh configurations for final evaluation, with a separate proposed seed 2026091502. Confirm non-overlap before freezing the manifest. Do not tune on final outcomes; a subsequent solver change requires a new held-out cohort or explicit relabelling as development.

**Gate:** each proposed change has a documented mechanism, no unexplained regression on the existing successes, and a paired development comparison. Cases 4/18 may remain unresolved. No impossibility label without an appropriate verified witness. Time-box unsuccessful approaches and preserve their findings in DIARY.md.

## Stage 3 — Establish accuracy versus noise and observation duration

**Deliverable:** end-to-end recovery and conditional certified accuracy on genuinely perturbed observations.

Implementation comes before the measurement grid:

- Thread acquisition settings explicitly through spectral extraction, phase projection, exact and separable refinement, interval forward evaluations, both certificate orders, and witness construction. Validate identical sample times and mask indexing everywhere.
- Keep the first campaign at the current 20 Hz sampling rate. Longer duration then means more samples at the same interval. Vary sampling rate only after complete dt propagation and anti-aliasing assumptions are checked. Nonlinear harmonics also matter; checking only the fundamental speed against Nyquist is insufficient.
- Distinguish the acquisition duration `n*dt` from the final sample time `(n-1)*dt` consistently.
- Replace the fixed noiseless MSE early-exit rule with a bounded-noise-aware candidate policy. A residual threshold can guide search; it is not a parameter-accuracy certificate. Operational stopping may report conditional local accuracy, unresolved accuracy, or exhausted budget. Do not assert unknown truth is inside a locally certified box.
- Build longer recordings as nested prefixes of the same clean/noisy acquisition. This permits a meaningful observation-length comparison. Recovery is not assumed monotone in duration; report first tested success, not a guaranteed minimum obtained by bisection.
- Generate perturbations satisfying a declared componentwise bound in position units. Keep Gaussian/SNR experiments separate as empirical diagnostics. Do not turn a noise standard deviation into a deterministic bound.
- Budget forward-model discrepancy and numerical representation explicitly when certifying synthetic data. A data floor computed using known truth is an evaluator diagnostic, not an available field measurement bound.

Proposed grid, to freeze after timing the pilot and before inspecting final outcomes:

- Reference acquisition: 10 seconds, 200 samples, 20 Hz.
- Durations: 10, 20, 40 seconds at fixed 20 Hz.
- Initial hard perturbation amplitudes: 1e-9, 1e-7, 1e-5 in model position units, plus a clean baseline. The certificate uses the declared total uncertainty budget, including any justified numerical/model component.
- Random bounded perturbations for the primary empirical recovery grid; structured bounded perturbations and proposed weak-direction disturbances in a separate stress cohort. Adversarial search failure does not prove robustness.
- Reference tolerance: 1e-3 of each parameter's box range, with the resulting native-unit tolerance stated for all 18 coordinates. Also retain the historical max-absolute-error < 1e-3 metric for comparison. Neither is automatically an application requirement.
- Final fixed-acquisition comparison on 300 held-out configurations; a preselected 30 of those configurations for the noise/duration grid. Publish exact cohort selection and every denominator. This initial size is a workload proposal, not a significance guarantee.

Validate error handling, dt/forward parity, masking, and deterministic noise construction with small meaningful tests. Benchmark 5–10 representative cases, including expensive failures, before fixing wall-time limits and the final campaign size. Estimate recovery and certificate costs separately. If reducing the grid is necessary, do so before seeing final-cohort results and record the change.

**Gate:** all modules use the same acquisition; operational decisions use no truth; all applicable conditional certificates cover; refusals and physical exclusions are visible; accuracy maps are generated from saved records. No statistical heuristic enters a guarantee.

## Stage 4 — Establish how tight the deterministic bounds are

**Deliverable:** a paired comparison of upper bounds and verified ambiguity floors on a declared cohort.

- On fixed observations and estimates, compare first-order versus second-order certificates and pseudoinverse versus minimax preconditioners. Hold noise, masks, box-search policies, and budgets fixed or disclose each difference.
- Extend actual-observation coordinate witnesses beyond cases 1, 20, and 22. Start with the stored solved development cases; then use a preselected held-out subset under a fixed budget. Report attempted, certified, and failed witness counts.
- Verify both endpoints fit the actual observation within eta, their parameter separation, physical margins, and their relation to the reported local box. Distinguish a witness for this observation from a pair proving ambiguity for some possible observation.
- Compare each verified half-separation to its corresponding certified upper bound. Do not average mixed parameter units. Report distributions and parameter groups, including missing comparisons.
- Search for higher noise ceilings only after fixed-eta performance is established. Report the largest successfully certified noise level found under a specified search policy; search failure gives no mathematical upper limit on certifiability.
- Document theorem hypotheses and the role of interval arithmetic and the approximate inverse proposal. Audit the relationship to the existing Lean logic. If Lean is edited, sync both copies and build only at C:/Users/josep/lean/risley.

**Gate:** every lower-bound claim has saved, independently checked endpoints; every upper-bound claim specifies its local box and assumptions; no claim of universal optimality or global uniqueness is made from finite experiments.

## Stage 5 — Assemble and audit the paper

Draft the model, contribution statement, and claim ledger while Stages 1–4 progress. Finalize numbers only from the frozen campaign.

Proposed narrative:

1. Physical model, acquisition protocol, unknowns, and admissibility assumptions.
2. Frequency-lattice structure and its role in initialization.
3. Hybrid recovery, candidate policy, and observable termination conditions.
4. Deterministic local upper bounds and constructive ambiguity lower bounds.
5. Paired baselines, held-out recovery, noise/duration accuracy, and bound tightness.
6. Failure cases, model limitations, and reproducibility.

Main figures:

- A representative trace, its spectrum, and the recovery stages.
- Standard versus hybrid recovery/compute comparison, including failures.
- Parameter accuracy and conditional certification versus uncertainty and duration.
- Coordinate upper bounds versus actual-observation ambiguity floors.
- A small set of failure examples with explicit mechanisms or unresolved status.

Mandatory claim audit:

- State time ordering, calibration, known source distance/thickness, parameter box, and physical-order convention in the abstract/method where appropriate.
- Replace universal solved/impossible/guaranteed-observation-time language with the actual theorem and evidence. Numerical rank evidence is not an identifiability theorem.
- Remove pending million-case placeholders and promises in `paper/main.tex`; use the completed, frozen campaign. `paper/REWRITE_PLAN.md` predates the current deterministic guarantee policy and is not the authority for claims.
- Explain the reduced per-axis forward-model assumptions and assess agreement with an independent implementation. A full 3-D ray model or measured trace is a valuable external validation; any discrepancy remains empirical model mismatch unless rigorously budgeted. Physical-hardware accuracy claims require supporting physical validation.
- Position the contribution against existing Risley parameter-identification/calibration work with a focused literature comparison. General parameter identification alone is not a novelty claim.
- Map each theorem, empirical count, bound, and figure to its source code, saved evidence, and assumptions. Match the public reproducibility package to the final manuscript.

Submission gate:

- A clean reproduction of the chosen subset from the frozen source/configuration.
- Complete held-out reporting with no silently omitted failures or overwritten history.
- Zero unresolved violations of the stated certificate theorem; explicit conditional/local scope.
- Clear comparisons showing what the lattice initialization, hybrid completion, and deterministic bounds contribute.
- No placeholder results, unsupported global claims, or conflation of a certificate closing with meeting a requested tolerance.
- Mathematical and domain review by the authors, followed by journal formatting and PDF checks.

## Coordination and stopping rules

The dependency order is Stage 1 → Stage 2 → Stage 3 → final evaluation → paper audit. Stage 4 can begin on fixed stored estimates after Stage 1; mathematical drafting can proceed alongside implementation.

Lisa has delivered the result archive, reports, and analysis scripts through Gmail. The archive is now local and the independent recount is complete. The remaining provenance request is the exact solver/runner revision, launch configuration, environment, and unfinished-task status. Use the audited results before proposing further cloud work. This plan sends no messages and schedules no cloud work.

Keep optimization bounded: once a change passes the declared regression/development gates, move to the next question. Retain unresolved cases as results. Expand sample counts only to answer a specified uncertainty or failure question. Measure compute cost before scaling certificate searches.

The first implementation package is deliberately small: an isolated audit of the delivered dataset, versioned records and statuses, explicit hybrid/deterministic choices, acquisition guardrails, truth-free solver/evaluator separation, and a complete 30-case baseline. It does not require first solving the remaining hard cases or repeating the large noiseless campaign.

## September 16 implementation checkpoint

The full **18,402-case failure classification** is complete; see
`../experiments/LISA_FULL_CLASSIFICATION.md`. Every case has a saved record, with
no omissions or runtime errors. At hard componentwise position-error allowance
eta=1e-5 model units and the historical native-coordinate tolerance 0.001:

- 2,643 cases have proved physical-branch violations on the unmasked 80-second grid.
- 6,701 have verified actual-observation ambiguity that rules out the accuracy target.
- 9,058 are physically admissible but unresolved at these reference settings.

All 15,759 admissible cases have a verified pair and a sufficient noise threshold
for ambiguity exceeding the native target. These thresholds are not optimal
hardware limits, and no pair establishes impossibility of the original noiseless
solve. At the range-scaled tolerance 0.001*RG, only 1,498 stored witnesses prove
ambiguity at eta=1e-5; that target requires its own witness optimization. All bounds
retain the interval implementation's arithmetic and reduced-model assumptions.
An additional 48 full-AD replays agree with the faster point-evaluation path.

The theory also corrects a proposed hardware restriction: equal speed magnitudes
do not necessarily destroy local full-model identifiability. All six predeclared
collision examples have second-order interval local-injectivity certificates in
nonzero boxes around truth. These are local theorem checks, not global uniqueness.
The optional repeated-generator initializer blindly recovers two of these six;
both pass physical checks on all 1,600 samples. Combined with the earlier windowed
study, there are seven targeted numerical rescues, five physically valid on the
full record. No full 18k solver rerun or held-out recovery rate is claimed.

Prioritize a frozen comparison of the collision-aware initializer on exact and
near collisions, keeping physical prism count separate from frequency-lattice
rank. There are 3,048 exact speed-magnitude collisions in the failed tail. Then
compare hardware priors and witness searches using declared application tolerances
and a justified sensor-error allowance. The earlier glass-heavy examples were a
selected false-accept subgroup; full-tail proposals often target d_W, which also
reflects tolerance scaling and does not prove the cause of the original failure.
Audit physical validity among campaign successes before reporting a recovery rate
for admissible hardware. Keep numerical recovery, physical validity, local accuracy
and ambiguity as separate outcomes throughout the paper.

## September 16 closure update

See `../experiments/CLOSURE_WORK.md` for the subsequent completed work. All
15,759 physically admissible archived failures now have explicit certified
locally injective boxes, including two cases requiring a weighted norm. Together
with 2,643 proved physical exclusions, this completes the local-identifiability/
physical-domain audit of all 18,402 cases. Global uniqueness remains unproved.

Completed numerical reruns recover 391/391 unique cases: 339 near fits, 30 stratified
development cases, 6 exact collisions and 16 fresh frozen-policy pilot cases. The
first 375 are adaptive development evidence. New methods preserve/release clustered
frequencies, keep weaker observed fundamentals, search highly unequal coincident
amplitudes, and optimize weak prisms in exact deflection-gain coordinates.
Every selected recovery passes the full 80-second physical checks. Numerical
recovery and a noise-robust error certificate remain separate: one of four
additional error-bound checks refuses its tested uncertainty allowance.
For that case (723421), a subsequent nonlinear endpoint search proves an actual
accuracy obstruction: two physically valid systems fit the same complete
observation within 2.54e-9 while their first glass indices differ by 0.0022.
Thus no estimator can guarantee 0.001 accuracy over both explanations at that
noise allowance. The full-AD replay is saved in `curved_ambiguity_723421.audit.json`.
This is conditional on the stated hard noise budget and model; noiseless
recovery, local injectivity and a noise-dependent impossibility can coexist.

A frozen-source, checkpointed six-worker replay is running on the remaining
15,368 admissible cases under `experiments/results/lisa_2026_09_10/full_replay_v1/`.
Use its completed results before reporting a population improvement. Preserve
every failure and numerical/certificate distinction; do not promote the 16/16
pilot to a universal guarantee or the local-box theorem to global uniqueness.
The first new frozen-policy failure (271161) is recovered in a separate
near-relation refinement pass to 2.55e-10 maximum error. Its original failure
remains in the baseline. `relation_followup_v1/summary.json` tracks adaptive
repairs and combined progress separately; this does not retroactively change
the frozen-policy success rate.

## Sources

- `DIARY.md`, especially the 2026-09-07 solver and bound corrections.
- `experiments/SEPARABLE_RECOVERY.md`, `experiments/results/separable_summary.json`.
- `experiments/BOUND_TIGHTENING.md`, `experiments/minimax_bounds.py`.
- `experiments/sweep.py`, `risley_lattice/solve.py`, `risley_lattice/certify_det2.py`, `risley_lattice/fmodel.py`.
- `paper/main.tex` and the existing exposition/formal material.
- [Inverse Problems scope](https://publishingsupport.iopscience.iop.org/journals/inverse-problems/about-inverse-problems/): significant original inverse-problem methods, with theoretical, numerical, and practical contributions.
- [Li et al., Applied Optics 56, 7358–7366 (2017)](https://doi.org/10.1364/AO.56.007358): prior Risley physical-parameter identification and experimental pointing calibration.
