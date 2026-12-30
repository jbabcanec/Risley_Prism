# Blind synthetic wedge-count tests

**Every one of the 35 independently generated motor scans has a verified constant-speed fit.** The inverse established 31 minimum counts and four ranges of two to three. In the full 47-case suite all six planned impossibilities were proved. A chain of exactly touching disks remains unresolved at constant speed. A separate controller model establishes existence on that chain with three prisms.

[Constant-speed results](results.csv) · [Extended results](extended.csv) · [Input clouds](scans/) · [Constant receipts and sources](receipts.json.gz) · [Extended receipts](extended.json.gz) · [Solver](solver.py) · [New optical exclusions](Annulus.md)

## What was tested

The input consists of unordered rational point coordinates and a rational tolerance in mm. The score is the symmetric Euclidean Hausdorff distance from the finite set to **every instant** of one continuous unblanked scan. Camera registration permits one common translation. The [December optical prior](../../proof_search_2026_12_03/TARGET.md) has three physical slots and requires at least one active prism. A stationary active prism still counts. A slot contributes to the count if its tangent is positive and its index exceeds one.

* **Constant** allows signed constant rates up to 3.5 turns/s and a finite positive observation window, with arbitrary starting phases. No complete-turn assumption is made.
* **Extended** allows a constant scan or the specific [three-prism design with equal mean speeds and at most 20% variation](../../robust_replication_2026_12_23/Guarantee.md). It adds only that three-active design. The extra witness is an ideal continuous-control existence result. There is no finite command file for this exact-contact example.

All counts refer to the selected model. The output never assumes that a drawing determines the original hardware.

| Cases | Inputs | Proven minimum | Verified 2–3 | Proven impossible | Unresolved feasibility |
|---|---:|---:|---:|---:|---:|
| Hand-designed motor scans | 17 | 16 | 1 | 0 | 0 |
| Fixed-seed random motor scans | 18 | 15 | 3 | 0 | 0 |
| Other constructed cases, constant | 12 | 3 | 2 | 6 | 1 |
| **All, constant** | **47** | **34** | **6** | **6** | **1** |
| **All, extended** | **47** | **34** | **7** | **6** | **0** |

There were 19,115 input rows and 18,047 distinct positions summed across the 47 files. Repeated rows have no effect on set distance. Of 34 exact minima, 15 are one, 15 are two and four are three. The 35 motor scans have 16,311 rows.

| Generating active count | Cases | Minimum one | Minimum two | Minimum three | Two to three |
|---|---:|---:|---:|---:|---:|
| 1 | 10 | 10 | 0 | 0 | 0 |
| 2 | 13 | 1 | 12 | 0 | 0 |
| 3 | 12 | 1 | 3 | 4 | 4 |

Five drawings with proved minima needed fewer prisms than the generating scanner. For instance, co-rotating prisms can draw a circle that a single prism can also cover within the allowance.

## Evidence and limitations

[generate.py](generate.py) intersects the ray with each rear plane in three dimensions. It projects optical momentum into the tangent plane and restores the outgoing unit normal component. This implementation is separate from the scalar kick equations used by the verifier. The generator rounds coordinates to \(10^{-5}\) mm before adding a rational shift. It includes tilted and displaced launches, negative and unequal rates, short arcs, repeated points and bounded noise. The second block draws six cases per active count with seed 8380017. No draw was rejected or resampled based on the solver's result.

The solver reads only the two-column file and tolerance. Source settings, source count, times, sampling order and reference labels do not enter discovery. Every source scanner is checked independently against the full point set and continuous time interval. Original settings are upper bounds. Separate reference minima use either a one-active witness or simple Cartesian span bounds above 94 mm for one active and 190 mm for two after allowing \(2e\). Six negative controls use disconnection or excessive span. The reference column is left blank where those separate checks do not establish a minimum. The original and newly found scanners share the same interval verifier, so these tests do not independently establish that verifier's correctness.

The benchmark informed the search improvements described below, including the random cases. It is a regression suite. It does not estimate unseen-system reliability, validate actual lab equipment or prove a universal inverse.

### Why a returned count is justified

1. Necessary tests include connectivity of the radius-\(e\) disks, [optical reach](../../window_inverse_2026_12_22/extent.md), the [sharp two-active diameter](../../count_frontier_2026_12_23/boundary/README.md) with [rational comparison](../../next_2026_12_23/exact/Degree.md), the [singular-value depth bound](../../count_frontier_2026_12_23/rank/README.md), and [convex hull support](../../window_inverse_2026_12_22/hull.md). The new [annulus, curvature and collinear contact tests](Annulus.md) add one-active obstructions. The first two imply that any one-active trace lies within 0.5 mm of a circle of radius below 46 mm, and that its full supporting oval has curvature radius below 105 mm.
2. Discovery tries an exact stationary construction, co-rotating circular arcs, angular ordering and harmonic decomposition, the previous [continuous spectral fit](../../window_inverse_2026_12_22/propose.md), a split rotating component and integer-speed radial patterns. The heuristic dictionary is finite. Numerical fits alone never certify a count.
3. The [rational interval verifier](../../window_inverse_2026_12_22/verify.py) checks in-prior hardware, positive travel and refraction, both directed distances, every target and the entire time window. Stationary constructions use an exact disk intersection test. Agreement of upper and lower bounds proves a minimum. A failed proposal has no rejection value.
4. The extended mode reruns [the 8 mm chart checker](../../robust_replication_2026_12_23/certificate.py) when that theorem is needed. It verifies an exact registration inside the closed 8 mm disk and a closed spanning walk with no edge exceeding \(2e\). The three-prism theorem then supplies ideal motor control. The theorem cannot lower an already found minimum. Rejections for both models in this suite come only from disconnection (four) and excessive span (two), both independent of the motor law.

### Failure review

* A single rotating frequency can come from multiple prisms. Allowing two co-rotating contributions to a dominant frequency recovered the mixed-sign three-motor example. A separate angular-ordering search solved an open random scan missed by local threading. The annulus exclusion then proved two necessary on random draws 09 and 18.
* The five-spoke target at 0.59 mm was missed by the first search. Fitting frequencies congruent modulo the number of arms produced a verified three-prism scan with signed advances \(7,2,-3\). One fails the depth test. Two remain undecided.
* Three differently moving prisms, the square and random draws 13–15 also have certified upper count three and lower count two. A two-prism search failure is insufficient to call these minima.
* Twelve consecutive integer points on a line at tolerance 0.5 mm force eleven exact tangencies. One prism is impossible by strict convexity. The constant-speed search produced no two- or three-prism certificate. The extended mode fits the chain inside radius 5.5 mm, follows the edges out and back, and proves three suffice even at equality. This is the only additional theorem-only result.
* The two-point transition at \(e=1\) was tested at \(1-10^{-80}\), \(1\) and \(1+10^{-80}\). The solver rejected the first and proved minimum one at both other values. Zero tolerance was also tested for a singleton and distinct points.

## CLI and replay

Use Python 3.11 with NumPy and SciPy for discovery. Run from the Wedge repository root without optimization flags. The inverse accepts a CSV with two columns and optional x,y or x_mm,y_mm header, or a JSON array of coordinate pairs. Decimal text and fraction strings are exact. The output uses the native [18-field ordering](../../realizability_2026_12_22/engine/proof.py) for continuous constant-rate scans, plus duration and translation.

~~~powershell
$folder = 'research/full18/end_to_end_2026_12_23/synthetic'
$module = 'research.full18.end_to_end_2026_12_23.synthetic'
python -B -m "$module.solver" "$folder/scans/three.counter.csv" --eps 1.42 --out "$folder/my-proof.json"
python -B -m "$module.solver" "$folder/scans/three.counter.csv" --eps 1.42 --replay "$folder/my-proof.json"
python -B -m "$module.solver" "$folder/scans/adversarial.tangent_chain.csv" --eps 1/2 --model extended
python -B -m "$module.benchmark"
python -B -m "$module.extended"
python -B -m unittest "$module.test_synthetic"
~~~

The output path must be new. Replay uses the same model as the solve. The default is constant. Use the bounds search to skip numerical discovery, or the arc search for just stationary and co-rotating proposals. MINIMUM gives equal proved counts. FEASIBLE gives a checked upper count and a lower bound. NO excludes the whole selected class. UNKNOWN means feasibility was not established and any displayed lower count remains conditional on feasibility. Replaying UNKNOWN checks any supplied lower bound and input binding, never an impossibility claim.

The benchmark replay regenerates the inputs, compares the stored CSV files, rechecks each discovery receipt, reruns the independent source checks and compares the report. The extended replay verifies each constant receipt before reassessment. To intentionally replace the benchmark outputs after modifying discovery, run the benchmark module with the write flag, then the extended module with the write flag. The Python evidence and arithmetic derivations are distinct from the project's Lean proofs.
