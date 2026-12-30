# Practical 200-spot feasibility

Phase 3 revisits the two slow misses and the ordinary-clock one-spot edit below.
Both slow records now have verified scanners. The local and global results
for the edit have different scopes. [Phase 3 and its fresh controls](../phase3_2026_11_18/README.md)

Give the ordinary workpiece command the timestamps, two screen coordinates per spot, and an inclusive tolerance. It now tries three structure-based routes before the general exact proof search. Any returned scanner is checked at every supplied time. Every reported NO covers all eighteen native coordinates. A useful runtime on every 200-spot input remains open.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/practical_2026_11_18/chirped_workpiece.json --output decision.json
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/practical_2026_11_18/chirped_workpiece.json --verify decision.json
~~~

Use **--epsilon** on both commands to override the file's allowance. **--fit-seconds** caps the parallel scanner proposals. The default is 90 seconds. The complete procedure continues when those proposals and the global inequalities leave the answer open. NumPy and SciPy accelerate discovery. The dyadic scanner checker, the analytic spectral inequality, and the integer spectral verifier can replay their respective receipts with the standard library. [Input and exact fallback](../total_decision_2026_11_18/README.md)

## Structure used in the solver

**Four of the eighteen coordinates are linear once the optics are fixed.** The source offsets, common gap and screen distance enter every screen hit and traversal test affinely. One four-variable geometry must meet all 400 screen-coordinate bounds. The nonlinear search fits the best bounded least-squares geometry at each optical trial. A separate minimax linear program bounds the smallest possible worst-coordinate error for a proposed set of optics. On a proposed optical box, outward coefficient intervals and a sparse exact dual can exclude all geometries at once. A verified exclusion on an optical box covers those settings and the entire geometry prior. On the original six-decimal record a five-row dual and a real scanner bracketed the fixed-optics optimum to \(1.38\times10^{-39}\); the global optimum over all optics remains a separate problem. [Geometry method and measurements](geometry_fiber.md)

**The three rotating wedges put a global limit on a measured trajectory.** Tangential Snell conservation writes the normalized spot as one fixed incident transverse direction plus three rotating unit vectors with positive, bounded gains. Those gains vary with time and include the effects of nonlinear refraction. A balanced sequence of test vectors cancels the fixed launch. Fermat's principle bounds its length normalization from the workpiece and native geometry. The remaining calculation bounds signed and positive-part projections of a single rotor over every legal speed and phase, then combines the three bounds over the full prior. An analytic version handles quarter turns. A second version chooses projections from the actual record and covers continuous speeds with a one-dimensional grid and a rigorous interpolation error. [Optical derivation](oscillation.md) · [Arbitrary projections and clocks](spectral_support.md)

**A plausible fit can be tested cheaply enough to try competing explanations.** Frequency estimates propose rotor assignments, multiple orders are screened on dispersed measurements, and the largest error over all 400 coordinates guides refinement. Equal-speed and slowly moving scanners have dedicated lower-dimensional proposals. None of these choices removes competing scanners from a NO proof. A dyadic point tracer uses the nearest integer \(k/20\) rotation and a certified small-angle correction. The residual angle is \((40t-2k)\arctan v\), of magnitude below one radian even for irregular clocks. It checks all Snell and traversal signs using integer and rational arithmetic and returns the actual maximum coordinate-error enclosure. The precision required for a strict noisy fit depends on the residual slack. The algebraic fallback handles unresolved exact contacts. [Boundary fitter and frozen controls](boundary_fit.md) · [Point verifier](timed_trace.py)

## Where the boundaries were tested

| Question | Outcome |
| --- | --- |
| Can each corner \((\pm100,\pm100)\) be reached, yet a changing sequence of them be impossible at 20 Hz? | Each corner has an exact stationary scanner. On the supplied changing sequence, a 200-row certificate rules out every scanner even at **ε = 10**. [Input](chirped_workpiece.json) · [NO receipt](chirped_no.json) |
| Can a radius-100 quarter-turn record be excluded on the ordinary grid? | The analytic bound proves NO at ε = 0.343003963220323, in about 0.01 s. Increasing ε by \(2\times10^{-15}\) defeats this particular bound. The general projection checker still proves NO at ε = 1. The actual optimum remains open. [Analytic receipt](oscillation_decision.json) · [Cross-check](practical_checks.py) |
| Can the true full-prior optimum be bracketed tightly from both sides? | A moving three-prism scan has 200 distinct times in 100 pairs. Each pair has a time separation of \(10^{-20}\) s and opposing coordinate errors. A global motion bound gives the lower endpoint, and a blind physical scanner supplies the upper. The saved bracket around ε = 0.001 is narrower than \(1.84\times10^{-13}\). The paired clock is essential to this result. [Generator and proof](paired_boundary.py) · [Both decisions and exact bracket](paired_boundary_results.json) |
| What happens on ordinary near-boundary fits? | On the first four held-out coupled-vector scans at ε = \(10^{-5}\), all 400 measurements were placed within approximately \(10^{-10}\) of the generating scanner's band walls. The original proposal pipeline verified 1/4. The first frozen Phase 2 fitter verified 3/4, including close and exactly equal speeds. Wall saturation describes the generating scanner. Other hardware may give a lower optimum. [Original timings](boundary_fit_previous_holdout.json) · [First frozen timings and scanners](boundary_fit_holdout.json) |
| Can the fast methods already rule out one subtly altered spot in an ordinary moving scan? | Changing one \(x\) coordinate by \(3\times10^{-5}\) in the six-decimal record at ε = \(5\times10^{-7}\) produced no certificate in a 15-second proposal budget. Tightening the original scan to ε = \(4.8\times10^{-7}\) also remained undecided in this experiment. A local minimax residual gives no global NO for either record. [Measured results](localized_edit_results.json) |

The paired scan uses only its observations in the solve. Nearby exposures are grouped to propose a smooth trace. Every accepted candidate is retraced at all exact times. For the lower bound, any scanner with error at most 0.001 places both true endpoints of the first pair inside radius nine. The previously proved full-prior endpoint displacement is at most \(M=0.032671659\ldots\times10^{-11}\) for this separation. Their measured horizontal coordinates differ by 0.002, giving \(e_*\ge0.001-M/2\). The same lower bound holds trivially for scanners with larger error. [Endpoint inequality](../global_2026_11_18/positive_radius.md)

## Frozen blind challenge

The first fitter missed the slow scan in both the development and initial holdout sets. A follow-up that estimates slow rotation from the time dependence of a short arc recovered both in 14.15 and 7.38 seconds including verification. These two records were used to develop the follow-up. [Two retrospective scanners](boundary_fit_slow_followup.json)

The combined solver was then frozen and run on six fresh ordinary-clock workpieces, with three slow cases selected in advance. Each workpiece had 200 observations and a known physical generator. Every coordinate was perturbed by an independently chosen sign with magnitude \(10^{-5}-10^{-10}\), plus display rounding of at most \(5\times10^{-15}\). The solver received only the observations and \(\epsilon=10^{-5}\). The budget allowed 45 seconds per workpiece for parallel scanner proposals. Times include the decision stages through their first certified answer or exhaustion. A separate replay verified each returned chart at all 200 times.

| Case | Generating speed regime | Outcome | Seconds |
| ---: | --- | --- | ---: |
| 8 | Unconstrained speed draw | Verified YES | 2.50 |
| 9 | Two close speeds | Verified YES | 11.52 |
| 10 | Two equal speeds | Verified YES | 7.25 |
| 11 | Slow rotations | No fast certificate | 45.01 |
| 15 | Slow rotations | No fast certificate | 33.38 |
| 19 | Slow rotations | Verified YES | 7.75 |

All six fixtures were independently certified feasible at generation. Case 15 exhausted its available proposals before the deadline. These stress cases test the search near the *generating scanner's* measurement walls. Only the paired-exposure experiment above also proves a near-matching full-prior lower bound on the true tolerance. [Protocol](practical_holdout.py) · [Per-case exact scanners, timings and solver source hashes](practical_holdout_results.json)

Repeating the two misses with the unchanged solver and its ordinary 90-second proposal budget gave the same outcome. Case 11 exhausted its proposals in 52.92 s and case 15 in 34.57 s. The slow-scan misses persist even with enough time for every current proposal. [Budget follow-up](slow_budget_followup.json)

## Reproduce

~~~powershell
python -B research/full18/practical_2026_11_18/practical_checks.py
python -B research/full18/practical_2026_11_18/practical_holdout.py --replay research/full18/practical_2026_11_18/practical_holdout_results.json
python -B research/full18/practical_2026_11_18/practical_holdout.py --budget-followup
python -B research/full18/practical_2026_11_18/practical_checks.py --localized-edits
python -B research/full18/practical_2026_11_18/paired_boundary.py
python -S -B research/full18/practical_2026_11_18/paired_boundary.py --replay research/full18/practical_2026_11_18/paired_boundary_results.json
python -S -B research/full18/practical_2026_11_18/oscillation_checks.py
python -B research/full18/practical_2026_11_18/geometry_fiber_checks.py
python -B research/full18/practical_2026_11_18/boundary_fit_battery.py --help
~~~

Generation, blind fitting, and certificate replay are distinct operations in these controls. Generation uses known hardware to construct adversarial but feasible workpieces. The solver consumes only the timed data and allowance. Timings are local wall-clock measurements and vary with process startup, scheduling and numerical libraries. These are synthetic coupled-vector experiments.
