# How many wedges does the drawing need?

**All twelve unadjusted experimental scan panels have minimum two at 5% of the original outer radius.** Every single-wedge explanation in the specified optical model fails. A single pair of prisms, using a different program for each drawing, passes on all 141,897 original pixel centers. No axis correction, connector removal or outlier omission enters this result.

[Per-panel bounds](Minimum.csv) · [Control construction](Search.md) · [Singular values](rank/README.md) · [Lean verification](lean/README.md) · [Exact threshold example](boundary/README.md)

![Each one-wedge error floor is above 5 percent while each certified two-wedge ceiling is below it. D4 and T4 use their original masks.](Minimum.png)

## Precisely what the result covers

The input is a calibrated, unordered drawing. Distances use symmetric Euclidean Hausdorff error between the finite pixel centers and the **whole continuous** spot path. Every target needs a nearby spot and every spot needs a nearby target. Registration is one common translation per drawing. The tolerance is fixed at 5% of that drawing's previously recorded radius. The apparatus obeys the [December optical prior](../proof_search_2026_12_03/TARGET.md). Each moving motor can vary by up to 20% of its own mean speed and duration is free. One common forward turn per second is a reference time scale.

This question concerns minimum count. The actual source count, reported rotation rates and clock cannot in general be read off a shape. [Even a perfectly timed circle](../robust_replication_2026_12_23/Count.md) has one-, two- and three-active realizations. The new programs have **equal** mean rates and may revisit strokes. They do not reproduce the published motor histories. Under the earlier constant-rate restriction, the previously certified two-wedge fits still establish nine of twelve minima. The present result does not promote D3, D4 or T4 to that stricter result.

## The two proofs on each drawing

**One fails.** Center the point matrix and divide its rows by \(\sqrt n\). Let \(\sigma_2\) be its smaller singular value, \(L\) the greatest distance of any point from the centroid, and \(d\) the least. For \(L>0\) a one-wedge error floor is
\[
           e_{\rm one}\ \ge\ \tfrac12(\sigma_2^2/L-d).
\]
In every direction the projected variance is at least \(\sigma_2^2\). If one of the modeled spots covers the point nearest the centroid, a supporting line at that spot puts all target projections below \(d+2e\) in its outward direction. Their opposite extreme is bounded by \(L\). A centered variable on that interval has variance at most \(L(d+2e)\). Every one-active trace has such supporting lines in these optical ranges, including partial scans and arbitrary speed laws. The [support proof](rank/Oval.md) and [integer moment calculation](rank/field_svd.py) spell out the hypotheses. The smallest floor across the twelve is over 6.33% of radius. The two singular values alone are insufficient to count wedges. Three [explicit examples](rank/spectral_collision.py) with identical singular values have proven minima one, two and three.

**Two work.** With a centered beam, two nearly opposing prisms nearly cancel at the axis. Rotating them together changes the direction of the spot. Changing their relative angle changes its radius. The planner searches directed moves of these two controls and joins paths into one closed scan. The [independent verifier](certify.py) propagates the exact vector Snell equations through outward-rounded intervals for all times, including each smoothing region and the closing seam. It checks assignments in both directions with integer squared distances. No timing, speed ratio, candidate settings or scan order from the publications enters the planner.

| Panel | One-wedge lower bound | Two-wedge upper bound | Mean turns per motor |
|---|---:|---:|---:|
| D4 | 9.57% | 4.7513% | 9 |
| T4 | 10.77% | 4.5607% | 8 |
| S2, the tightest fit margin | 10.80% | 4.9360% | 13 |

Both tests refer to the same original image, prior and tolerance. They prove the minimum directly. Search exhaustion is unnecessary for these panels. The command files use 4,096 knots per turn. Eleven use the original optical center. T1 uses the permitted fixed translation to its original point at zero-based index 2296. Elapsed time is 1–13 seconds per program at the reference speed.

**Robustness.** All ceilings are strictly below 4.95%, and one active is excluded even at 5.05%. By the triangle inequality, perturbing any entire target by up to 0.05% of its original radius in Hausdorff distance preserves the minimum at the original fixed 5% allowance. Re-estimating the radius or rescaling the image is a different calculation. No empirical noise model is assumed.

## What was checked

* The [independent numerical tracer](rank/independent.py) recomputes input hashes, 3D face intersections and refraction, and checks both directions on 3,637,248 sampled positions per smoothing law. Both smoothing widths passed. The worst sampled error was 4.715563%. The larger 4.9360% figure is a continuous certified upper bound.
* [Lean](lean/README.md) verifies the spectral and geometric implications, minimum-count logic, the bridge from cell bounds to full two-way coverage and the rate constraints under their stated hypotheses. The [integer arithmetic checks](lean/PanelArithmetic.lean) also check twelve individual comparisons without axioms. Python supplies the point moments and interval bounds. A single end-to-end Lean proof from the physical Snell equations and raw masks is still open.
* In the arithmetic file, \(a,b,c\) are the two diagonal entries and absolute off-diagonal of \(n^2 X^TX\), where \(X\) uses normalized rows. The squared near and far distances are multiplied by \(n^2\), before taking upward integer roots. The error term is an upper integer bound for \(0.101 n R/h\), with pitch \(h\) and physical radius \(R\). The last comparison checks the rational two-wedge upper bound against \(0.0495 R\). The generator recomputes inputs before replaying the kernel proofs.
* The control law needs finite but potentially high acceleration. At one mean turn per second the half-tick smoother has maximum acceleration 3,072 turns/s². Reducing the mean by a factor of ten reduces that to 30.72 turns/s² and multiplies elapsed time by ten. There has been no physical tracking, aperture or detector validation. These are ideal optical calculations on archived experimental data.

## What remains open

The new [support solver](support.py) removes the need to enumerate all edge subsets of a finite programmed phase graph. The broader method still requires an expensive optical search. The polar planner can return an unresolved result outside its accessible set. Neither method guarantees practical performance for every possible input.

For constant speeds, the new [diameter and contact argument](boundary/README.md) gives a class of exact threshold decisions and an integer target where the minimum changes from three to two immediately above a specific algebraic tolerance. This exposes the extra question at equality. Does a physical scanner actually attain the infimum? General unrestricted exact contact remains open.

## Reproduce

Use Python 3.11 with NumPy and SciPy and leave assertions enabled. Run from this directory. The plot also uses Matplotlib. The numerical programs are data, with no hardware driver.

~~~powershell
python -B certify.py
python -B rank/independent.py --half
python -B -S rank/field_svd.py
python -B -S rank/spectral_collision.py
python -B boundary/integer_example.py
python -B -m unittest test_pair test_support rank.test_svd boundary.test_diameter
~~~

To generate fresh commands in a separate copy, run the planner and write a new manifest there. Replay the verification afterwards. The planner can run on individual labels or the full original collection.

~~~powershell
python -B program.py
python -B certify.py --write
python -B certify.py
~~~

For Lean 4.33.0 use the matching Mathlib build and the project toolchain. The panel arithmetic file needs only the pinned Lean executable.

~~~powershell
python -B lean/verify_bridge.py --mathlib-root PATH_TO_BUILT_MATHLIB_PROJECT
python -B rank/verify_oval.py --mathlib-root PATH_TO_BUILT_MATHLIB_PROJECT
python -B panel_lean.py
~~~

### A new drawing

[resolve.py](resolve.py) accepts a JSON object with keys "points_mm" (an array of coordinate pairs) and "epsilon_mm" (the full tolerance). Values can be decimals or rational strings. For a drawing in pixel units, use the measured calibration first. The output records a proof or the strongest established bounds for this search.

~~~powershell
python -B resolve.py drawing.json result.json
python -B resolve.py drawing.json result.json --verify
~~~

Counts one to three are literal. Four codes the absence of an allowed count. A lower bound of four proves impossibility. An upper bound of four means that no witness has been established. MINIMUM requires matching bounds. UNRESOLVED retains the bounds without treating a search failure as a proof. The earlier [constant-speed solver](../robust_replication_2026_12_23/constant/README.md) applies to the separate constant-speed question.
