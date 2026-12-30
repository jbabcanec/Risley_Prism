# Blind recovery from an unordered finite scan

**December 22, 2026 · Coupled vector Snell model**

[Turn lower bound](turn_lower_bound.md) · [All camera images (local build)](../DECEMBER.md#local-graphics) · [Run the solver](#run-the-solver) · [Archived field evaluation](../realistic_shape_2026_12_22/README.md)

Given a finite drawing, find a physical scanner and the smallest number of active wedges that reproduce it within one common error allowance. The drawing supplies no timestamps, traversal order, reference phase, winding labels, optical origin or known count. A window can end partway through the motion. The motors have arbitrary constant signed real rates within the [December prior](../proof_search_2026_12_03/TARGET.md). The duration is free. One fixed translation registers the whole scan to the camera.

The comparison is symmetric Euclidean Hausdorff distance. Every foreground center must be near the path. Every spot along the continuous path must be near the foreground. The path must transmit throughout. An isolated mark counts, even when the proposal method used a thinned centerline. Sparse exposures with unobserved travel ask a different question.

An active wedge has positive tangent and index greater than one, even when stationary. Other glass plates can be flat. The count is between one and three. The returned scanner is a design. Many settings can produce the same image, including different active counts. Without timing there is an exact rate-duration scaling freedom.

## What is settled

| Question | Result | Scope |
|---|---|---|
| Completely free finite windows with any positive error gap | [Bounded phase replacement and search](theory.md) | General mathematical termination in ideal arithmetic. The exhaustive search can be enormous. |
| Can we use integer directions for a positive gap? | [One simultaneous polynomial formula](compiler.md) | Yes. The worst-case height exponent is sharp for the phase approximation problem. |
| Does exact feasibility admit a polynomial cutoff on turns? | [Exponential required advances](turn_lower_bound.md) | No, already with at most two active wedges, fixed rational tolerance and a bounded number of dyadic target points. This is a research proof, with no lower bound on symbolic runtime. |
| Requested tolerance outside the optimum error values | [Exact decision by refinement](inverse.py) | At most three exceptional positive tolerances per fixed drawing. No uniform practical time bound. |
| One active wedge | [Strict convexity](hull.md) and a [real-algebraic decision](compiler.md) | Convexity is a fast necessary condition for every allowed tilt, displacement and window. Full quantified elimination remains costly. |
| Is three ever provably necessary? | [Calibrated extent](extent.md) | Yes, on open sets in the full prior. The size test needs a physical scale. |
| What happens at exact equality? | [Closure and nonattainment](closure.md) | Full-prior nonattainment for real-coordinate targets with at most two active wedges. A separate rational example fixes the optics. |
| Can one line hit many exact contacts? | [Contact theorem](contacts.md) and [arithmetic tests](contacts.py) | Fixed safe algebraic torus or strip. All two-motor contact dimensions and part of three dimensions, with an explicit external transcendence input. |
| Is there a universally efficient complete implementation? | Open | Hard configurations include equality at an escaping optimum, unknown optics, and small-scale exclusion of all two-wedge designs. |

The mathematical claims here are research drafts. Exact arithmetic checks, independent review and proof replay support specific steps. There is no formal verification of the whole argument.

### Original tolerance and termination

Let \(h_k\) be the infimum of the two-way error over strictly valid scans with one through \(k\) active wedges. Then \(h_1\ge h_2\ge h_3\). The [gap solver](solve.py) at \((a,g,k)\) can exclude every scanner at \(a\) or produce one at \(a+g\). Neither result is silently used at the other tolerance.

For a request \(e>0\), [inverse.py](inverse.py) uses only NO from \((e,g,k)\), and only YES from \((e-g,g,k)\). Take \(g=e/2^{j+1}\). If \(e<h_k\), any sufficiently small gap forces the first test to exclude. If \(e>h_k\), a sufficiently small gap forces the second test to produce a scanner. Every fixed gap is retried with unbounded work, since making the gap shrink while increasing a single budget need not suffice. At round \(r\) each index \(0\le j\le r\) receives \(8\cdot2^{r-j}\) boxes. Any count already settled by stronger evidence can be skipped. Thus in ideal arithmetic the unrestricted procedure identifies the minimum or excludes all counts whenever \(e\) differs from all three infima. It can settle some equalities directly. At zero allowance a nonempty finite continuous image must be a singleton, and the stationary construction realizes it.

The [escape analysis](closure.md) gives further mathematical reductions, with the analytic-decision inputs stated there. Unbounded advance limits are rational subtori swept along a residual arc. In two dimensions the existence of such a limiting fit can be tested by finitely many real-algebraic tests. Failure gives a hard turn bound at the original tolerance. A fit in the closure can fail to be attained by any finite scanner. The [lower bound](turn_lower_bound.md) exploits that obstruction to produce even strictly feasible rational targets requiring exponential advances. The same family admits linear-bit rational witnesses. A solver that handles large windings symbolically remains a viable research direction.

## Run the solver

Run from the Wedge project root. Point discovery uses NumPy and SciPy. Image discovery also uses Pillow and scikit-image. The proof engine for rational point lists is standard-library Python with project imports. Output paths are created exclusively so a previous result is preserved.

~~~powershell
python -B -m research.full18.window_inverse_2026_12_22.picture drawing.png --mm-per-pixel .025 --output picture_proof.json
python -B -m research.full18.window_inverse_2026_12_22.inverse drawing.png --mm-per-pixel .025 --verify picture_proof.json

python -B -m research.full18.window_inverse_2026_12_22.inverse points.json --eps .10 --output points_proof.json
python -B -S -m research.full18.window_inverse_2026_12_22.inverse points.json --eps .10 --verify points_proof.json
~~~

The JSON input is an array of planar coordinate pairs in mm. For instance, [[0,0],[0,1],[0,2]] is a valid array. The picture reader uses a single contrast threshold, half maximum contrast from the border median by default. The default allowance is three pixels. Set **--threshold** to override the contrast or **--eps** for an allowance in mm. Repeat any overrides when verifying. With no calibration a nominal outer radius of 6 mm is chosen relative to the image center. The resulting physical scale is a design choice.

**--no-discovery** on the inverse command skips numerical proposals. **--rounds N** adds bounded general refinement to that command. It defaults to zero. **--unbounded** requests indefinite refinement and can exhaust resources or run forever at a threshold. The picture command uses ridge proposals and original-mask verification. See [compiler commands](compiler.md) for symbolic queries and the fixed rational scanner equality test. Short general Z3 runs ended UNKNOWN. A fixed-arc test passed at a derived exact tangency and failed at a tolerance smaller by \(10^{-14}\) mm.

| Output | Meaning |
|---|---|
| MINIMUM | A verified design and a matching lower bound on count at the requested tolerance. |
| FEASIBLE | A verified design with a possibly smaller minimum. Inspect lower_count and upper_count. |
| NO | Every permitted count fails at this tolerance. |
| UNKNOWN | Search unfinished. A lower bound can still exclude smaller counts. A result without evidence has nothing to replay. |

A continuous witness includes ordered settings, duration, translation and an independently replayable proof. The units and order are signed turns per second, slope magnitudes, home phases in turns, glass indices, screen distance, gap, two source tangents and two source offsets. Each of the first four groups has three entries. Lengths are in mm. The other witness formats include a stationary disk construction and a nested receipt from refinement. A successful replay of UNKNOWN verifies only the attached exclusion.

## What ran

[Discovery and local geometry](propose.md) · [Point designs](propose_scores.json) · [Per-input minimum bounds](counts.csv) · [Camera proofs](camera_scores.json) · [Camera chart (local build)](../DECEMBER.md#local-graphics) · [Archived masks](field_scores.json)

Numerical discovery estimates continuity through crossings, fits a free progression and signed advances, then refines the coupled optics. The 14 directional settings determine four affine physical variables. Two additional translation columns enter the same linear solve. The numerical fit does not certify anything. Every accepted candidate is checked in both directions on the original input by the [continuous verifier](verify.py). Exclusions come from proven geometry or global search.

| Inputs | Allowance | Verified designs | Minimum proved | Design count matches source | NO | Unresolved with no design |
|---|---:|---:|---:|---:|---:|---:|
| Fine shuffled coordinates | 0.10 mm | 34/36 | 24/36 | 34/36 | 0 | 2 |
| Same subjects on 25 µm grid | 0.10 mm | 30/36 | 23/36 | 29/36 | 0 | 6 |
| Independent simulated noisy cameras | 3 px | 16/24 | 13/24 | 15/24 | 0 | 8 |
| Archived published figure masks | 3 px | 0/12 | 0/12 | — | 3 | 9 |
| Archived stock simulations, repeated conditions | 3 px | 2/16 | 1/16 | 2/16 | 0 | 14 |

The first two rows are paired measurements of 36 generated systems. The third row uses 24 different generated systems, eight per count, with random optical positions, signed continuous advances, tilt, displacement, blur, nonuniform illumination and sensor noise. The solver receives a calibrated 513 × 513 image. The drawing search and verification took a median 1.07 s per simulated camera in this run. The largest accepted upper bound was 2.572 pixels rounded up. Generator witnesses passed on all 72 point representations and 24 camera frames. The missed synthetic targets were feasible.

For the cameras, 8/8 one-active, 4/8 two-active and 4/8 three-active sources had verified reproductions. Frame 23 came from a three-wedge source and has a **proved minimum of two**. The other three recovered triple-source frames had bounds [2,3]. None of the small synthetic three-wedge designs has a proof that three are necessary. The [calibrated reach tests](test_extent_family.py) prove minimum three separately using supplied large-span witnesses. They are not blind recovery trials.

The archived field replay uses the same three-pixel tolerance and pitch as the [earlier study](../realistic_shape_2026_12_22/README.md). Every pixel is kept up to one common shift, verified exactly. D2, S3 and S4 have disconnected closed tolerance-disk unions. No continuous scan can match each of those masks under this metric. Occlusion, plotting choices and extraction affect that result. The remaining nine are inconclusive. None of these outcomes rules out the reported physical apparatus. The four stock settings were each tested under four interventions. The new search found two designs on closed scans and none on the eight finite-window stress inputs. The earlier centered-cycle search performed better on the centered closed subset. These are retrospective comparisons.

## Reproduce

~~~powershell
$env:OPENBLAS_NUM_THREADS=1
$env:MKL_NUM_THREADS=1
$env:OMP_NUM_THREADS=1
python -B -m unittest discover -s research/full18/window_inverse_2026_12_22 -t . -q
python -B -m research.full18.window_inverse_2026_12_22.propose_battery
python -B -m research.full18.window_inverse_2026_12_22.audit_counts
python -B -m research.full18.window_inverse_2026_12_22.camera_battery
python -B -m research.full18.window_inverse_2026_12_22.field_replay
python -B -m research.full18.window_inverse_2026_12_22.gallery
~~~

The validation run passed 73 local tests, 23 earlier blind tests and 76 realizability tests. Field replay also uses PyMuPDF and the PDFs in the project. The default battery commands regenerate inputs and replay saved results. A new discovery run requires a new destination or a clean copy without the exclusive score output. The original camera hash record has been preserved. Only **extent.py** changed in its recorded file list after discovery, to support one-shot iterators and normalize direct-call tolerances. The camera replay reports the change and rechecks every stored proof. All evidence replayed. The public solver had already normalized its inputs.

These data establish that the solver can recover finite untimed scans and certify some minima. They also expose substantial failure rates on the harder archived inputs. A failed proposal carries no impossibility claim.
