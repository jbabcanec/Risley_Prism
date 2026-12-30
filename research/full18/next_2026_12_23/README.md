# Minimum wedge count, exact contact and field verification

**23 December 2026. All twelve archived drawings still require exactly two active wedges at 5% of their original radius.** The new programs have a worst certified continuous error of **4.7917%**. Lean now proves the geometric exclusion directly from the three physical Snell stages and checks the four-point arithmetic for each drawing. The drive enclosures still use a separate exact-integer Python verifier.

[Per-panel bounds](fast1.csv) · [Measured exclusions](Field.lean) · [Lean replay](Verified.log) · [Exact decision proof](Decision.md) · [Near-contact turn limits](exact/README.md) · [Grid checks](Grid.csv)

## What the claim means

Each input is a calibrated, unordered set of pixel centers. The commanded spot must stay close to some target throughout the motion, and each target must be visited within tolerance. Use a single camera translation per drawing, the [December optical ranges](../proof_search_2026_12_03/TARGET.md), ideal coupled transmitted rays, positive travel, and free duration. The same pair of wedges suffices across all panels using different motor programs, equal forward mean speeds and up to 20% speed variation. The lower bound allows arbitrary phase histories.

These are replays of published drawings. No new optical hardware was operated. They establish a minimum for reproduction under the stated assumptions. Neither the installed count nor the original velocities are uniquely identified. The earlier [constant-rate count](../count_frontier_2026_12_23/README.md) remains at nine of twelve on these masks.

## Results and limits

| Question | Result | Remaining limit |
|---|---|---|
| How many active wedges on the original drawings? | Minimum two on all 12, with all 141,897 points retained. | The conclusion uses the stated scale, tolerance, model and speed class. |
| Does a prescribed control grid admit a closed tour? | [grid.py](grid.py) decides this for an integer contact model. All 12 pass. | A negative grid test excludes only that grid and margin. |
| Can unlimited turns be handled at exact equality? | [Decision.md](Decision.md) gives a finite decision for one or two active slots, closed absolutely continuous drives and prescribed integer means. With the stated third-prism menu it decides the minimum through three in an 8 mm disk. | [loops.py](loops.py) implements the rational affine-band case. A full symbolic Snell decomposition is still required for the general optical decision. |
| Is a uniformly fast implementation available? | Median measured rebuild time fell by a factor of 4.22. A separate proof shows that expanding every revolution may cost exponentially many steps for constant speeds. | No practical runtime guarantee over arbitrary hardware, rate choices and windows follows. Compact symbolic decisions are a separate question. |
| What has Lean checked? | 142 axiom reports across 25 modules, including the three-slot reduction, the measured four-point exclusions, the smoothing kernel and several exact-decision lemmas. | Image import, interval ray arithmetic, all two-wedge time-cell enclosures and the full decision implementation remain outside Lean. |

## Measured performance

| Quantity | Previous programs | New programs |
|---|---:|---:|
| Certified minima | 12/12 | 12/12 |
| Worst continuous upper bound | 4.9360% | 4.7917% |
| Stored commands | 303,104 | 99,328 |
| Total common turns | 74 | 73 |
| Median planning and verification, seconds | 20.083 | 4.762 |

The old grid used 4,096 samples per turn. The new rule takes the first power of two from 512 through 4,096 with planning buffer \(98.304/N\) no more than one third of the allowance, trying finer grids on failure. T3 needed a retry. The planner still has search budgets. [fast.py](fast.py) replaces repeated rational arithmetic on the pixels with one exact integer denominator. Only the proposal calculation needs floating coordinates. [replay.py](replay.py) independently ran each command through the original verifier and required every numeric field to match. The older schedules were regenerated and checked against the archived drive hashes. The new D3 scan adds one turn. D1 and S2 save one each.

The benchmark used three processes per variant on the same AMD Ryzen 7 5700, Python 3.11.4, NumPy 1.26.4 and SciPy 1.10.1, with single-thread BLAS and OpenMP settings. The run order was baseline, variable, variable, baseline, baseline, variable. Timings sum the twelve per-panel intervals from coordinate construction through planning, failed trials, optical verification and singular-value checks. Imports, initial archive decompression and writing outputs are excluded. The baseline ran in 20.238, 19.027 and 20.083 seconds. The new path took 4.998, 4.762 and 4.598 seconds. See [the benchmark](bench.py), the three baseline tables [1](base1.csv), [2](base2.csv), [3](base3.csv) and the new tables [1](fast1.csv), [2](fast2.csv), [3](fast3.csv). These are development-set timings on one computer.

| Panel | Points | Ticks per turn | Turns | Certified upper bound |
|---|---:|---:|---:|---:|
| D1 | 4,234 | 1,024 | 4 | 4.7778% |
| D2 | 4,083 | 1,024 | 4 | 4.6760% |
| D3 | 8,501 | 1,024 | 8 | 4.7202% |
| D4 | 7,758 | 1,024 | 9 | 4.7917% |
| S1 | 12,842 | 1,024 | 4 | 4.7623% |
| S2 | 22,833 | 1,024 | 12 | 4.7270% |
| S3 | 10,890 | 1,024 | 3 | 4.7254% |
| S4 | 17,948 | 1,024 | 7 | 4.6872% |
| T1 | 4,158 | 2,048 | 2 | 4.6655% |
| T2 | 21,667 | 2,048 | 11 | 4.6637% |
| T3 | 4,164 | 4,096 | 1 | 4.7198% |
| T4 | 22,819 | 2,048 | 8 | 4.6081% |

The [independent six-plane calculation](Independent.log) sampled 1,191,936 positions, with worst sampled error 4.207717% and minimum sampled axial clearance 2.683520 mm. The [half-tick smoothing check](Half.log) repeated that many positions. At a nominal one turn per second the computed peak acceleration is 98,304 turns/s² for the narrow kernel and 3,072 turns/s² for the wider one. Real motors may require substantial slowing. Stretching time by a factor \(k\) divides speed by \(k\) and acceleration by \(k^2\). The mathematical model sets a speed ceiling and allows free duration. Neither simulation establishes a specific motor's tracking accuracy.

## A complete alternative on each specified grid

The new graph search uses the chosen grid size and anchor from the benchmark, without reading its drive. At tick \(i\) and integer offset \(j\) include edges to \((i+1\bmod N,j+d)\) for \(d=-1,0,1\) within the offset range. Each vertex has the spot from the [certified co-rotation optics](../count_frontier_2026_12_23/Search.md). All phases use one conservative maximum enclosure pad over the whole grid. The offset limit is \(\lfloor 11NR_{\rm up}/800\rfloor+1\), using the upward radius bound in mm. Invalid ray boxes or a negative residual budget abort that grid construction.

Each spot center and pixel coordinate is floored to an integer in units of \(10^{-5}\) mm. From the floored allowance subtract the ceiling of the optical pad and three units for two planar floorings. Retain a vertex exactly when some pixel is within that integer radius, with the same threshold for marking contacts. In the first pass floating nearest-neighbor proposals only supply indices. An exact squared-distance comparison validates each contact. If the first pass fails, the second pass completes missed contacts by exact spatial buckets. Its width is the greater of one and the radius, so adjacent buckets suffice. Signed 64-bit arithmetic is used only within explicitly checked coordinate bounds.

A closed tour exists exactly when a cyclic strongly connected component touches every target. Necessity follows by following the tour in both directions around its cycle. For sufficiency, route from one vertex to each required contact and back along directed paths. This has no search-depth cutoff. The graph has at most three outgoing edges per vertex. With \(V\) vertices and \(n\) targets the exact fallback can check \(O(nV)\) pairs in total, plus spatial-index and component work. The graph and one contact index per target suffice as a compact witness. Explicit expansion can be much longer. The 12 checked components all contain the zero-offset phase-zero start. To expand a witness in that convention use the grid's offset limit as the start vertex, omit the repeated terminal vertex and subtract the offset limit from the column indices. The saved short programs came from the benchmark planner.

## Lean and the four measured points

For each panel, select three widely separated original pixels and one near their centroid. Weight the first three equally in the covariance and the last by zero. The fourth still has to be visited. For the centered coordinates let \(L\) bound every distance from the centroid and \(d\) bound the fourth distance. The smaller covariance eigenvalue \(\lambda_2\) satisfies
\[
 \lambda_2 > L(d+2e).
\]
The [physical one-wedge proof](optics/README.md) gives a supporting line at every trace point. The spectral inequality contradicts the forward visits to the four selected points. The zero-active case is constant. [Subset.lean](Subset.lean) proves this conclusion for any larger target containing those four, allowing arbitrary registration. The second direction of Hausdorff coverage is needed for the positive two-wedge claim.

[Field.lean](Field.lean) proves twelve separate lower bounds. Each uses exact rational coordinates, a squared-radius budget, membership in the input and the physical prior. The numerical inequalities are discharged in Lean. [Rows.json](Rows.json) records the original zero-based indices. [field_proof.py](field_proof.py) reconstructs the file byte for byte and recomputes all original radii. The optional floating selector can be rerun independently. The [registration audit](optics/audit_registration.py) also checks the all-point arithmetic.

The combined proof chain includes [gain estimates](gains/README.md), [three optical slots](optics/Train.lean), [translation and rounding](optics/Registration.lean), [concrete quartic averaging](Kernel.lean), [band selection and composition](Turn.lean) and [sorting of lifted profiles](Sort.lean). The checker requires an axiom report for every public theorem and accepts only the standard Lean axioms of propositional extensionality, classical choice and quotient soundness. It rejects unfinished proofs. The axiom report count includes reused dependencies. The link from the source archive to the four-point literals and the construction of physical two-wedge cell enclosures are still checked by external programs.

## A separate constant-speed result

On the [15,458-point integer fixture](../count_frontier_2026_12_23/boundary/IntegerContact.csv) with arbitrary constant signed speeds, the [turn theorem](exact/README.md) gives matching order \(\delta^{-1/2}\) near the sharp contact allowance \(e_*\). Every feasible pair at excess \(\delta\) needs more than \(0.75/\sqrt{\delta}\) turns on each motor for \(0<\delta\le10^{-6}\) mm. A pair with at most \(\lceil3.5/\sqrt{\delta}\rceil+0.5\) turns suffices. Some rational allowances with short binary descriptions therefore require exponentially many physical revolutions.

A [separate algebraic argument](exact/Degree.md) puts the sharp diameter's degree at least at four. [compare.py](exact/compare.py) decides the minimum on that fixed target for every rational tolerance from 2.973 through 50 mm. For instance 2.974342143 mm needs three wedges and 2.974342144 mm needs two. The proof and arithmetic replay concern this fixture. The general equality problem for arbitrary constant-rate partial windows remains open.

## Replay from the repository or extracted archive root

Use Python 3.11, NumPy and SciPy. The last command additionally requires Lean 4.33.0 with a matching built Mathlib tree. Supply its project directory with the optional Mathlib flag when needed.

~~~powershell
$folder = "research/full18/next_2026_12_23"
python -B "$folder/replay.py"
python -B "$folder/field_proof.py"
python -B "$folder/grid.py"
python -B "$folder/independent_check.py"
python -B "$folder/independent_check.py" --half
python -B "$folder/optics/audit_registration.py"
python -B -m unittest discover -s $folder -t .
python -B -m research.full18.next_2026_12_23.exact.turns --cloud
python -B -m research.full18.next_2026_12_23.exact.degree
python -B -m research.full18.next_2026_12_23.exact.compare
python -B "$folder/verify_all.py" --mathlib-root PATH_TO_MATHLIB
~~~

For new matched timing runs use the following commands in separate processes.

~~~powershell
python -B "$folder/bench.py" --sizes 4096
python -B "$folder/bench.py"
~~~
