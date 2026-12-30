> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/solver_finish_2026_11_01/README.md)

# Working-solver integration, November 1, 2026

This advances the **independent-axis numerical solver**. The complete
coupled-vector inverse in `research/full18/` and its unresolved practical
global computation are separate.

## Results

- The integrated `recover18` policy recovers **30/30** seed-2026 numerical
  records at the unchanged maximum native error threshold of .001. Worst
  observed error is **3.673e-7**. This is a development battery.
- All **28 physically admissible full records** recover and have independently
  checked point compatibility at hard position error `eta=1e-8`. Cases 10 and
  30 are TIR-clipped synthetic controls, and the final assessment refuses their
  physical branch. Case 30's old sample mask concealed its TIR violation.
- A frozen separate sample, seed 20261102, first 12 configurations, with a
  60-second subprocess budget per record: **10/12 numerical recoveries**.
  The physical subset is **9/11**; cases 5 and 11 time out. Case 3 is a
  clipped synthetic control. No policy was tuned on this sample.
- Previously fitted G1 214731, Ben90 and 371451 controls refine from native
  errors .0255, .0332 and .0799 to errors below 1e-7. This is refinement and
  wrapper integration evidence, not a new blind-recovery rate.
- The full 1,600-sample G1 record now supports conditional deterministic
  bounds below .001 at `eta=1e-8` and `1e-7`. Ben90's bound at `1e-8` closes
  but is **.001171**, wider than the requested .001. Its `1e-7` check and both
  371451 checks remain unresolved.

`SUMMARY.json` is recomputed by `summarize.py` from the saved per-case rows.
The standard battery's measured solver-plus-point-check total is 334.9 s,
median .991 s, with overlapping research processes. No controlled speedup
claim is made, and Hessian certificate costs are separate.

## What changed

`solve18` has a bounded fallback using raw CLEAN frequencies, phases and
amplitudes together. Cases 4 and 18 expose the failure it repairs: the raw
observed lines contain useful physical speeds that lattice refinement loses.
This is a small integration of an already available physical-candidate idea,
not a new global inversion theorem. It remains a heuristic rescue; the
raw-line rung alone recovered only 5/12 preliminary seed-20261101 cases.

`recover18` combines the existing hybrid completion with precision refinement
(250 evaluations, up to 750 more only after the first cap and a remaining
residual), selecting refinements by full-record MSE. `assess18` separates
full-record residual, sampled physical branch, componentwise error-bound
compatibility and conditional local accuracy. Global accuracy stays unresolved.

`certify_det2` and `certify_eta_max2` now propagate an explicit acquisition
duration and sample count to both point and box calculations. The exported
native bounds round upward. Standard-grid regression, nonstandard 173/320
grids, mask scope and 31 invalid-input checks pass. The original numerical
fields remain identical except that deliberate one-ulp bound inflation.

## Reproduction

Use Python 3.12 with the pinned `requirements.txt`, and run from the repository
root. The scripts pin BLAS threads before importing NumPy. Use a new output
filename for benchmark runs; completed evidence is never silently overwritten.

```sh
python experiments/solver_finish_2026_11_01/benchmark.py --no-certify --output new_battery.jsonl
python experiments/solver_finish_2026_11_01/certificate_grid_checks.py
python experiments/solver_finish_2026_11_01/precision_integration_checks.py
python experiments/solver_finish_2026_11_01/recovery_checks.py --certify
python experiments/solver_finish_2026_11_01/summarize.py
```

On this machine the bundled Python 3.12 plus `benchmark.py --local-deps`
uses the existing `.codex-deps` SciPy build. That build cannot be loaded by
the system Python 3.11. The selected certificate/refinement controls also
passed in the separately recorded system environment (NumPy 1.26.4,
SciPy 1.10.1); those timings are not combined with the pinned benchmark.

`bounded_benchmark.py` contains the frozen seed, count, worker count and
timeout. Its output directory intentionally refuses reuse of result files.
Its per-case timeout includes interpreter startup and point assessment.
`validation_bounded/metadata.json` records the policy and source hashes.

## Evidence and limits

`battery_final.jsonl` and its metadata contain the completed end-to-end
benchmark. `battery_truth_scope.json` independently audits all original
truths for scoring only. `validation_bounded/results.jsonl` preserves all
12 validation outcomes, including both timeouts. `recovery_*checks.jsonl`,
`staged_refinement.json` and `precision_integration_checks.json` record the
selected controls; only discovery is mocked in the wrapper integration test.
The source manifest distinguishes execution-time hashes from later captures.

Earlier interrupted runs are explicitly listed in `SUMMARY.json`; they
contribute no additional recovery rate. They remain as development history.
No source record under `research/full18/SOURCE_SNAPSHOT.json` was modified.

Still open: efficient broad-prior global recovery, exterior-branch exclusion,
arbitrary physical order, complete recovery under measurement error, and
hardware validation. Numerical agreement is not a global .001 guarantee.
The next numerical targets are the two recorded timeout cases, with new
policy development and a new untouched validation cohort kept separate.
