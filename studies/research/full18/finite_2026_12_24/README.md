# Finitely many exceptional tenth times

**December 24, 2026 · Exact timed observations · Three ordered prisms · 18 unknowns**

The final statement is [Wedge.Publication.theorem_two](VerifiedTiming.lean). It has the same conclusion as the earlier [finite_version](../alignment_2026_12_24/TheoremTwo.lean), with the analytic parametrization premise removed. Its inputs are a positive rotor rate bound, nine distinct real exposure times and two interval endpoints. The proof works directly with the bounded optical coincidence set.

## What the theorem guarantees

Fix the rate cap $B>0$ and the other [Table 2 bounds](../alignment_2026_12_24/TableTwo.lean). Fix any nine distinct times $\tau$ and a closed interval $[a,b]$. There is a finite set $T\subseteq[a,b]$ such that **each** $t\in[a,b]\setminus T$ gives generic global identification from the ten exposures $(\tau,t)$. The schedule can be chosen before the scanner is known. Its record image has Hausdorff dimension 18. The duplicate records and the ambiguous scanners each have Hausdorff dimension at most 17. Restricting to any subset of the interval preserves the finite exception bound. An interval of positive length contains a good time distinct from all nine initial times.

The same theorem proves that ten exposures are necessary and sufficient. For nine distinct times the scan is locally identifiable on an open dense set of the strict chart with indices above one, yet a nonempty open set of records has at least two regular physical preimages. The lower bound covers schedules with repeated exposures as well.

| Lean declaration in [VerifiedTiming.lean](VerifiedTiming.lean) | What is quantified first |
|---|---|
| `theorem_two` | Fix the nine times, rate cap and interval. The finite set of excluded tenth times works for the generic identification experiment. |
| `exceptional_times_finite` | Fix the same design data. Only finitely many additional times allow ambiguity on a set of scanners with nonempty interior. |
| `generic_nine_fibers` | Fix nine distinct times. Outside a set of records of dimension at most 17 whose eligible preimage also has dimension at most 17, each bounded prior gives finitely many candidates. |
| `fixed_scanner_times` | Fix nine distinct times. Outside a meagre set of scanners, each cap and bounded interval give only finitely many times at which any distinct competitor can still match that scanner. |

The earlier [countable exceptional set](../alignment_2026_12_24/TheoremTwo.lean) works on the whole real line simultaneously for all positive caps. The finite set here may depend on the cap and interval. These are exact, two-coordinate observations on one calibrated screen. Transmission, forward propagation and positive travel are required at the observed times. The theorem gives neither a numerical upper bound on the size of $T$ nor a noise margin or an efficient recovery algorithm.

## Why exceptional times cannot accumulate

A trial consists of two scanners and a proposed tenth time, hence 37 real coordinates. The [earlier local argument](../alignment_2026_12_24/TimesTameConstant.lean) shows that a bad design time occurs on a nonempty relatively open part of the coincidence set on which time is constant. The new argument proves that a bounded set described by the optical tests admits only finitely many such values.

1. **Remove the arithmetic operations from the sign tests.** [SignsTransfer.lean](SignsTransfer.lean) reduces the tests to finitely many signs of real analytic functions. The reduction keeps the values of division and square root at the boundary. Near each point the nonzero signs persist. The vanishing conditions can be combined by summing squares.
2. **Choose a spatial coordinate.** [FactorTime.lean](FactorTime.lean) separates factors of the time displacement. A change of spatial coordinates keeps time fixed and makes the remaining equation nontrivial along one line. [FactorInduction.lean](FactorInduction.lean) reduces the spatial dimension.
3. **Produce a monic polynomial locally.** [SeriesPreparation.lean](SeriesPreparation.lean) normalizes the restriction to that line to a pure power. In the series for the normalized equation, replace the vertical variable by a small multiple of the backward shift on bounded sequences. [SeriesLift.lean](SeriesLift.lean) bounds the norm of each lifted term by $2^n$ times its original norm. [SeriesEigen.lean](SeriesEigen.lean) recovers the scalar equation on geometric sequences. The shift has a right inverse. Inverting the resulting operator near the identity and retaining the first coefficients gives a monic polynomial with precisely the required local real zeros. See [SeriesOperator.lean](SeriesOperator.lean).
4. **Handle repeated roots.** [PolyIsolates.lean](PolyIsolates.lean) chooses a relation of least degree along an ultrafilter approaching the point. Its derivative cannot vanish there, since that would give a relation of smaller degree. Elimination gives a remainder whose coefficients vanish on the base along the filter. Root lifting by the intermediate value theorem transfers local constancy to the lower-dimensional equation.
5. **Use compactness.** [SignsCompact.lean](SignsCompact.lean) takes a finite subcover of the closure of the bounded trial set. Each member contributes at most one local time value. [FiniteCore.lean](FiniteCore.lean) converts this into the finite set in Theorem 2. Closure is used for the cover only. Competitors still have to meet the strict optical conditions.

This argument avoids the general analytic cell decomposition theorem. The older conditional development stays intact as a record of the earlier proof.

## Evidence and reproduction

[VerifiedTiming.lean](VerifiedTiming.lean) and its 34 new dependencies comprise 2,202 lines. They produced 81 dependency reports. The five timed studies together comprise 366 inputs and 1,243 reports. These counts include intermediate results. The reports use only `propext`, `Classical.choice` and `Quot.sound`. Read the statement as well as its dependency report to see which mathematical hypotheses it takes.

The [manifest](verification.json) pins the new sources, the [per-module output](Proofs.log), the checker and the preceding manifest. From the repository root, run

```powershell
python -B research/full18/finite_2026_12_24/verify_finite.py
```

This checks saved evidence and regenerates the fold certificates. To rebuild all timed modules from source and check the combined dependency count, supply the prebuilt Mathlib checkout at commit `db584cd6d46c92f209a44c0f1c829460d327499d` and Lean 4.33.0.

```powershell
python -B research/full18/finite_2026_12_24/verify_finite.py --mathlib-root C:/workspace/WedgeLean/cache --jobs 2
```

The present run compiled the 35 new modules against previously built imports, checked the earlier evidence, and imported all 366 timed modules together. The combined import reproduced all 1,243 reports. Lean's bundled kernel checker separately replayed SeriesPreparation and VerifiedTiming against their imports. The independent drawing project has a different proof scope and is excluded from these totals.
