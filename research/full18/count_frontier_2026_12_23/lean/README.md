# What the wedge-count proof guarantees

## Continuous two-wedge certificate

[WitnessBridge.lean](WitnessBridge.lean) links [the singular-value inequality](../rank/SingularBounds.lean), [the supporting-line theorem](../rank/OvalSupport.lean), [the scalar optical estimates](../rank/OvalBounds.lean) and [the minimum criterion](MinimumCount.lean). The combined [build log](WitnessBridge.log) includes all imported theorem reports. This path certifies a minimum directly from an exclusion and a witness. It does not have to run the abstract gap search.

* **All-time coverage.** The target and cell representatives have finite indices. Time ranges over any type, including a real interval. A map assigns every time to a cell. Every cell has at least one actual visit. This permits an implementation to combine repeated phase knots into one cell without inventing extra excursions. The cell enclosure covers all times assigned to it. Separate assignment functions choose any valid nearby representative for each rounded pixel and any valid nearby pixel for each representative. The theorem cell_scan_covers pays for pixel rounding, assignment distance and the cell enclosure in both directions. No optimal nearest-neighbor premise is needed.
* **Minimum two.** For a common tolerance and target, gains_minimum_two takes an admissible two-active trajectory with this certificate, a weighted centered spectral certificate and normalized scalar profiles satisfying the OvalGains hypotheses for every one-active trajectory. It derives the supporting lines via OvalGains.data and oval_supported, rules out one active wedge and concludes that the witness attains the minimum. A registration differing from the weighted centroid can use the same proof by subtracting the centroid from target, trace, rounded pixels and representatives together. This common translation leaves every coordinate difference unchanged. A single unit, for instance calibrated millimetres, must be used consistently.
* **Motor rates.** A bi-infinite table of lifted corrections with steps at most one tick is interpolated linearly. The theorem tickLine_nonexpanding proves its global Lipschitz bound, including across arbitrarily many intervals. A localized average that fixes constants and respects pointwise bounds on nonexpanding functions over the support of radius 1/64 tick retains that Lipschitz bound. In tick_program both motor signs are allowed. For N positive ticks per common turn the correction is divided by 5N. Every secant rate and every derivative where it exists lies in [4/5, 6/5] times common speed. The correction is within 33/(64·5N) turns of the nearest raw knot correction. The accompanying period and winding lemmas preserve net turns.

The proof begins at explicit interfaces. It assumes the one-active Snell trace admits the stated normalized representation with the supplied derivative bounds, the candidate is admissible, the model error corresponds to two-way coverage, and the numerical cell and spectral data are sound. It also assumes the chosen averaging operation has the listed properties. It does not execute the Python tracer or formally check the individual experimental files. The derivative result needs differentiability at the point in question. The secant result holds even without it.

For the combined build, run **python -B verify_bridge.py** in this directory. The optional Mathlib flag below works for both verifiers. This rebuilds the four local dependencies and then the bridge in one temporary directory.

## Count search

[MinimumCount.lean](MinimumCount.lean) supplies a compact decision algorithm using rational gap queries. Its [verification log](MinimumCount.log) lists all public theorems and their axioms. It is a reference algorithm with a different query schedule from the [Python implementation](../../robust_replication_2026_12_23/constant/count.py). The Lean checker does not certify that Python code, a particular image, a set of singular values or a numerical optical oracle.

## The exact statement

Fix the drawing and allowed scanner class. Each scanner has a natural-number active count, an admissibility condition and a nonnegative real error. Every admissible count lies between one and three. The oracle receives a count ceiling k, a nonnegative rational tolerance t and a positive rational gap d. It must either give a physical witness of count at most k and error at most t + d, or exclude every scanner through k at t. It may choose either answer when both are defensible. Its calls must terminate. The [earlier optical argument](../../window_inverse_2026_12_22/theory.md) addresses that separate obligation for the constant-speed model in ideal arithmetic.

* **One sweep.** Try ceilings one, two and three, stopping at the first returned scanner. Give a no-scanner result code 4. The returned code c satisfies m(t + d) ≤ c ≤ m(t), where m is the minimum count or 4 when impossible. See countSweep_result and countSweep_sandwich.
* **Two sweeps.** A sweep at (t, d) supplies a lower bound on m(t). A sweep at (t − d, d) supplies an upper bound and an actual witness at t when possible. If the bounds agree, the result is exact. Disagreement means unresolved. For positive t, countSearch tries d = t / 2ⁿ from round 0 through the given round n, retaining a proven answer.
* **Quantitative guarantee.** If round n remains unresolved, at least one nonempty cap has infimal error within t / 2ⁿ of t. If every such infimum differs from t by at least δ > 0, the search is exact by any round n with t < δ · 2ⁿ. This takes at most 6(n + 1) oracle queries by inspection of the two finite sweeps per round. The implementation needs no estimate of δ. The theorem gives a resolution bound, with no upper bound on cost per query.
* **Certificates.** At any nonnegative tolerance, including zero, a feasible scanner is minimum exactly when all counts through its predecessor are infeasible. count_certificate_iff proves this criterion. A proof of minimum three must exclude the whole family through two. A high-rank matrix is relevant only if an independently proved implication turns it into such an exclusion.

## Why contact needs extra information

For each ceiling k let E be the set of errors attained by admissible scanners with count ≤ k. Theorem count_threshold_iff says that an empty E fails, a nonempty E with infimum strictly below t succeeds and an infimum strictly above t fails. At equality, feasibility is exactly membership of t in E.

The final theorems give an abstract counterexample at t = 1. Counts and errors of all candidate settings are identical. Both models have a two-wedge fallback with zero error. The first model allows a one-wedge setting of exact error 1. The second permits arbitrarily close errors above 1, excluding that endpoint. Both models admit exactly the same total oracle function for all rational gap queries. Their correct minimum counts differ. Even a computation that knows that entire oracle function and the count function cannot answer exact contact correctly for both.

This is a limitation of the information in the gap contract. A Snell-specific procedure could use additional admissibility, clearance, attainment or algebraic data. The counterexample gives no impossibility result for such an optical procedure.

## Replay

Use Lean 4.33.0 and a matching built Mathlib tree. From this folder run

~~~powershell
python -B verify_count.py --mathlib-root PATH_TO_BUILT_MATHLIB_PROJECT
~~~

The local configured tree can be selected automatically by omitting the flag. The shared verifier checks for unsupported directives and compares the declarations, axiom reports and input hash. Keep MinimumCount.lean in UTF-8 with LF line endings for this verifier.
