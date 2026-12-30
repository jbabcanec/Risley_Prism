# One active wedge and the measured minimum-count criterion

[Registration.lean](Registration.lean) proves `train_registered_exact`. Given a calibrated drawing, a passing spectral certificate and a passing two-wedge cell enclosure, this theorem proves minimum count two over the allowed three-slot family. It allows a different common translation for each competing design. [Train.lean](Train.lean) proves the underlying claim directly from the three vector Snell updates. The supporting lines, the normalized screen formula and the five gain estimates are conclusions of the combined proof.

## What Lean checks

1. [SnellSlots.lean](SnellSlots.lean) defines a single positive-branch vector Snell update from the incoming spot and transverse momentum. A zero slope or an index of one gives a parallel flight. The latter case includes a tilted index-one element. An active element has both positive slope and index greater than one.
2. [Train.lean](Train.lean) starts the ray 6 mm before the first face. It applies three 3 mm elements with the same two inter-element gaps and a final air flight. The proof treats all three choices of the sole active slot. It bounds the projected source position, combines the nominal air distances and accounts for every trailing glass thickness separately. A zero-active train gives a constant trace.
3. [SnellMargins.lean](SnellMargins.lean) proves positivity and the axial, discriminant and kick bounds over a whole turn. [SnellRay.lean](SnellRay.lean) proves the transmitted quadratic, the air axial momentum and the exit depth. [SnellScreen.lean](SnellScreen.lean) proves the scalar gain formula and reduces arbitrary real phases to one turn.
4. [The gain proofs](../gains/README.md) prove the derivative estimates. [SnellBridge.lean](SnellBridge.lean) combines them with the existing [supporting-line argument](../../count_frontier_2026_12_23/rank/OvalBounds.lean) and [spectral exclusion](../../count_frontier_2026_12_23/lean/WitnessBridge.lean). A one-active trace has a supporting line through every observed spot, for arbitrary phases. `train_spectral_lower` excludes counts zero and one when the spectral test passes.
5. [Registration.lean](Registration.lean) allows the spectral center to differ from the anchor used by the optical enclosure. If the upper test subtracts an anchor from every pixel, changing to centroid coordinates translates the entire spot trace by anchor minus centroid. All pairwise errors and the supporting lines transfer. A lower certificate tested at an upward-rounded tolerance and an upper enclosure tested at a smaller tolerance imply the result at every tolerance between them.

The physical box used for exclusion contains the December prior. It allows source offsets up to 5 mm on each axis, normalized forward launch with each slope at most 0.0352 in magnitude, wedge tangents from zero to 0.325, indices from 1 to 1.55, gaps from zero to 15 mm and screen distance at least 20 mm. [The separate launch proofs](../gains/LaunchAngles.lean) cover the two-degree and eighteen-degree angle caps. The larger box and arbitrary phase functions strengthen the exclusion. For feasibility, the witness must still belong to the requested physical family. Its traversal guards, narrower hardware limits and speed law remain obligations of the witness verifier.

## What the measured result uses

For pixel positions \(z_i\) in millimeters, let \(c\) be their centroid and \(a\) the selected anchor. The lower certificate uses \(z_i-c\). It requires nonnegative weights summing to one, zero weighted mean, the three weighted second moments, radial bounds and a strict variance inequality. The upper certificate uses \(z_i-a\). It requires a real visit for each cell, an enclosure for every time, assignments in both directions, and error budgets including rounding. The comparison tolerance is 5% of the original radius, before any translation.

[audit_registration.py](audit_registration.py) recomputes those coordinate and spectral checks from all 141,897 archived point centers with rational arithmetic. It verifies the stored upper error fits the original radius budget and that rounding encloses the intended threshold. T1 uses point index 2296, counting from zero. The other eleven anchor values are the sentinel −1 for zero translation. The independent audit does not trace rays. [The drive replay](../replay.py) supplies that numerical verification.

**Remaining gap.** The proof takes the spectral and enclosure records as inputs. It does not import the measured files into Lean, prove each time-cell enclosure from the stored drive commands, or certify the Python arithmetic implementation. A passing two-sided enclosure and spectral inequality suffice for minimum two. The theorem makes no claim that these certificates always exist or can always be found efficiently. It does not infer the original apparatus, timing or manufacturing tolerances.

## Replay

From this directory, run the following commands with Python 3.11. The Lean verifier uses the pinned Lean 4.33.0 toolchain and a prepared Mathlib. The optional `--mathlib-root` argument selects a different Mathlib project.

~~~powershell
python -B verify_slots.py
python -B -S audit_registration.py
~~~

The shorter command `python -B verify_optics.py` checks only the reduced optical formulas. The combined verifier rebuilds the sources in a temporary directory, checks reported dependencies for every public theorem and accepts only `propext`, `Classical.choice` and `Quot.sound`. [Replay.log](Replay.log) records the actual checks.
