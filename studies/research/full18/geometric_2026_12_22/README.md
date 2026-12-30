# Untimed continuous scans

**22 December 2026** · [Illustrated results](Untimed_Curves.pdf) · [One scanner for four paths](shared.json) · [Individual proofs and lower bounds](receipts.json)

One fixed pair of identical wedges in the December coupled vector Snell model traces all four archived paths within **95 µm per coordinate**, including the motion between observations. The common optical settings and motor reference angles are fixed. Only signed rates and the chosen observation window change. The solver sees ordered coordinates. No input times, ratios or missed sample indices are required.

For a scan spanning **at least one period** of a periodic spot, the four 100 µm tests are YES and the four 10 µm tests are NO. Without that condition the YES proofs still work. The general full-model 10 µm cases remain open. The previous [assigned-clock study](../realizability_2026_12_22/regular/README.md) has a different specification and its results are unchanged.

## The target and the guarantee

We used the [existing extraction of Thorlabs Figure 10](../guarantee_2026_11_30/real_scans/README.md). We kept the first copy of each series, omitted the same 16 startup rows as in the earlier studies, retained order and joined consecutive points by straight segments. We added no closing edge or missing spots. The unseen motion of the actual beam and measurement errors are unknown. Scale, position and orientation of the target are fixed.

Let the target polygon be \(P\) and the physical scan be \(S\). We seek continuous nondecreasing surjections \(\alpha,\beta\) onto their respective parameter intervals with

\[
\max_s \|P(\alpha(s))-S(\beta(s))\| \le e.
\]

This is an oriented continuous Fréchet comparison. Both paths must be covered. Either can pause in the comparison. The physical motors turn at constant signed rates. Physical transmission and forward travel must hold throughout. The default norm for the optical solver is the maximum absolute coordinate error. Specify the Euclidean norm separately.

A positive proof gives a concrete, stricter matching with a positive duration assigned to every edge. The verifier bounds the spot and travel over each entire interval with directed arithmetic. Progress times are part of the exhibited solution. Without a time constraint one may multiply all speeds by a common positive factor within the prior and divide all progress times by that factor. Geometry alone cannot recover absolute speed.

## One instrument

The [joint search](shared.py) uses two identical 3 mm wedges of index \(3/2\), both of slope \(7/120\), hence angle \(\arctan(7/120)\approx3.33847^\circ\). Motor reference angles are \(2.7^\circ,-93.5^\circ\) at time zero. The normal source is displaced by \((-17,17)\) µm. Both model gaps measure 2.84 mm and the final screen distance is 45 mm. The third slot has slope zero and index one. That slot contributes only air travel, leaving 50.84 mm from the second nominal exit plane to the screen. The physical Thorlabs apparatus used different wedges. These are feasible model settings and confer no hardware identification or uniqueness.

| Trace | Retained spots | Motor rates in °/s | Verified window in seconds | Common setup upper bound per coordinate |
|---|---:|---:|---:|---:|
| Limaçon | 128 | +11.25, +22.5 | 11.610–61.436 | 91.87 µm |
| Trifolium | 128 | −11.25, +22.5 | 27.753–77.717 | 94.92 µm |
| Rose 1 to −10 | 704 | −2.25, +22.5 | 123.988–403.144 | 93.74 µm |
| Rose 1 to 10 | 703 | −2.25, −22.5 | 124.091–410.288 | 93.38 µm |

The first comparison point is later than the common home position. Motion before and after the stated windows is outside the match. Each window exceeds a full simultaneous motor period. A common 22.5°/s fast magnitude was chosen for the example. Progress knots were rounded to milliseconds **before** verifying all 1,659 connecting intervals. The stored upper bounds here and below are rounded outward for display.

The fitter first estimates the signed integer fast-to-slow ratio \(k\) separately from each ordered record. For a given ratio, \(\theta_2-k\theta_1\bmod 1\) is invariant under change of time origin. A circular fit to these invariants supplies common home angles. A joint linearized minimax problem shares six variables across records, comprising two source coordinates, the common wedge slope, the gap and two reference phases. It eliminates the tangential time corrections and refines nonuniform progress. The linear program uses the sum of the two slope columns of the exact optical Jacobian. The model settings are rounded to short rationals and every trajectory is checked afresh. The search choices were developed on these records. Fit failure has no exclusion meaning.

## Bounds and separate designs

The lower bounds apply to **every continuous periodic motion** observed for at least one period. They follow solely from the target. The upper bounds below use independent optical designs for each trace and metric. The per-coordinate designs use two active wedges and a third glass plate. The Euclidean designs use three active wedges. These are distinct from the shared design above. Each cell lists a strict lower bound and an attainable upper bound in µm.

| Target | Per coordinate | Euclidean | Detour from target in an earlier point-only solution, Euclidean |
|---|---:|---:|---:|
| Limaçon | (29.658, 57.18] | (41.264, 67.58] | ≥ 1,588 |
| Trifolium | (22.556, 77.37] | (29.781, 66.28] | ≥ 2,332 |
| Rose 1 to −10 | (39.068, 89.91] | (55.197, 93.88] | ≥ 482 |
| Rose 1 to 10 | (32.817, 88.42] | (41.665, 94.10] | ≥ 474 |

[study.py](study.py) rechecks a valid 10 µm point-only example for each record, then encloses an intermediate spot and minimizes its distance over every polygon segment. The last column proves a detour for that particular solution. It does not exclude other scanners.

## What the theory settles

- [Continuous verification](pathproof.md) bounds each whole matched interval by endpoint discrepancies and an acceleration enclosure, with subdivision and checks of the physical guards. [Search details](fit_curve.md) explain how the initial numerical candidates are found.
- [Periodic geometry](repeat.md) gives a necessary and sufficient test for **arbitrary continuous** periodic paths observed over at least one period, in \(O(n^2)\) arithmetic operations and \(O(n)\) working storage. Two monotone sweeps find compatible cuts of a prefix and suffix, including cuts on the same edge. Passing this geometric test leaves the optical constraints to check.
- [Near repeats](drift.md) characterize the sharp tradeoff for arbitrary continuous paths between the fit error and maximum discrepancy under a shift of at least half the duration. For the positive rose at 10 µm per coordinate, every such shift must produce a discrepancy above 45.634 µm somewhere in the overlap.
- [Radial structure](closed_curves.md) excludes 10 µm even on partial and nonperiodic scans for a centered, normally launched two-active-wedge subclass. The same note gives a theoretical algebraic decision route with bounded integer turns.
- [Turn bound with an additive gap](turn_bound.md) gives a draft finite search argument for arbitrary real rate ratios with free duration, if an extra tolerance \(\eta>0\) separates the two decisions. The constants are checked by [cap.py](cap.py). The exhaustive search would be impractical. No universal exact turn bound or efficient exact optical decision follows.

## Reproduce from the Wedge root

Run the saved proofs using standard Python. The shared check verifies equality of all non-rate settings, identical wedges, the common fast speed, complete cycles, strict travel and continuous accuracy. The separate study also verifies both metrics and the point-only detours.

~~~powershell
python -B -S -m research.full18.geometric_2026_12_22.shared
python -B -S -m research.full18.geometric_2026_12_22.study
python -B -S -m research.full18.geometric_2026_12_22.closed_checks
~~~

Run the example with no input timestamps. The example [rose.json](rose.json) has 703 rows and a 0.1 mm default allowance. The first pair checks the saved [fit](rose_fit.json) and [exclusion](rose_exclusion.json). The next commands run fresh searches. The last command deliberately drops the period requirement. An UNKNOWN answer leaves the question unresolved.

~~~powershell
$d = "research/full18/geometric_2026_12_22"
$m = "research.full18.geometric_2026_12_22.scan"
python -B -S -m $m "$d/rose.json" --full-period --verify "$d/rose_fit.json"
python -B -S -m $m "$d/rose.json" --full-period --epsilon 0.01 --verify "$d/rose_exclusion.json"
python -B -m $m "$d/rose.json" --full-period -o "$d/new_fit.json"
python -B -m $m "$d/rose.json" --epsilon 0.01
~~~

NumPy and SciPy are needed only for proposal search and the associated numerical tests. New proof outputs use exclusive creation. The optional PDF regeneration command also requires ReportLab and the indicated Windows fonts.

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B -m research.full18.geometric_2026_12_22.shared --output "$d/new_shared.json"
python -B -m research.full18.geometric_2026_12_22.study --output "$d/new_receipts.json"
python -B -m unittest discover -s $d -t . -q
python -B -m research.full18.geometric_2026_12_22.report
~~~

For an individual path use [scan.py](scan.py) with ordered x,y observations in mm. The command accepts JSON or CSV in the [December engine format](../realizability_2026_12_22/engine/README.md). Choose `--metric euclidean` for a circular error budget or `--full-period` to require periodic coverage. Optical search is a partial decision procedure. A YES always comes with a physical path. A NO is limited to a checked obstruction under the selected assumptions. Search failure returns UNKNOWN. The original timed solver remains separate.
