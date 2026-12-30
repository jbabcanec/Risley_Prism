# One picture to a verified scanner

December 22, 2026 · Coupled vector Snell optics · One, two or three active wedges

**December 23 physical optimality** · [Active angle theorem and sharp example](SnellSharp.md) · [Physical maximum for fixed phases](PhysicalLength.md) · [Global sensitivity](AmbientSlots.md) · [Replay](snell_verification.txt)

**December 23 verification** · [Results and review](Review.md) · [Segmentwise analytic theorem](LineAnalytic.md) · [Singular proof](SingularCompression.md) · [Lean replay](compression_verification.txt)

**Sharp constants and originality** · [Sharp bounds and examples](SharpRate.md) · [Optimal coefficients in Lean](SharpConstants.lean) · [Priority assessment](Priority.md)

**December 23 theory update** · [Fixed-map minimum and stability](rigidity.md) · [Lean proof of the stability estimate](Rigidity.lean) · [Sharp length bound](sharp_compression.md) · [Audit and related results](compression_review.md)

**General theory** · [What an image determines](inverse_theorem.md) · [Why unbounded winding can be compressed](compression.md) · [The polynomial test for all motor laws](hierarchy.md)

For any exact drawing with empty interior, every limiting realization has a finite realization on the same static optics if zero travel at a face is allowed. The best clearance distinguishes exact physical feasibility from a positive exclusion gap. For noisy observations the polynomial test bounds the best possible replication error at each count and gives a finite certificate for every strict separation. These arguments apply across the entire prior. They are separate from the numerical search below. The polynomial test has not been implemented in the launcher.

[Windows launcher](Drawing.pyw) · [Instructions](drawing.md) · [48 simulated camera scans](Camera.html) · [Example input](Example.png) · [Proof and settings](Example.json) · [Comparison to the generator](Example.csv)

The input is a single picture or an unordered set of positions. The solver gets no count, time, tracing order, starting phase, speed ratios or optical settings. It tries to recover a physically valid scanner that reproduces every foreground point, and to prove the smallest active count compatible with the same error allowance. The fit and the lower-count test are separate.

![Simulated camera input, blind reconstruction, and six separate medium lobes](Three_Wedges.png)

The example has 34,912 foreground pixels at 0.10 mm per pixel. The allowed error was three pixels. The recovered continuous scan stays within **2.05 pixels** in both directions. Six separated lobes peak between 47.20 and 58.31 mm from the bounding-box center. The two-kick inequalities prove that a two-wedge scanner can have at most two such excursions here, one per open end. One wedge is excluded by physical extent. The same data prove both a working three-wedge design and minimum three. This is a simulated, noisy, incomplete scan from the geometric development family. The picture is shown with a maximum-intensity thumbnail so the thin strokes remain visible. Every test uses the original resolution.

## Run the solver

Double-click **Drawing.pyw** inside this folder in the Wedge checkout. Choose a PNG or JPEG with a plain background, enter the calibration if known, and recover the drawing. The app can overlay the generated path, show the threshold mask and export a JSON proof. It uses Python 3.11 with Pillow, NumPy, SciPy, scikit-image and Tkinter. For the sample above choose **Example.png**, pitch **0.1** and tolerance **3 pixels**. The numerical worker and PNG/JPEG handling were exercised headlessly. The actual desktop window has not been visually tested.

Alternatively run in PowerShell from the Wedge root.

~~~powershell
$pkg = "research.full18.direct_inverse_2026_12_22"
$dir = "research/full18/direct_inverse_2026_12_22"
python -B -m "$pkg.solver" "$dir/Example.png" --mm-per-pixel .1 --verify "$dir/Example.json"
python -B -m "$pkg.solver" scan.png --mm-per-pixel .025 --output result.json
python -B -m "$pkg.solver" scan.png --mm-per-pixel .025 --verify result.json
~~~

For a JSON list of [x,y] millimetre positions, set **--eps** in mm. For pictures the default is three pixels and the default foreground threshold is half the maximum absolute contrast from the median border. A threshold override is available. If pitch is unknown, the outer radius from image center is normalized to 6 mm. **Any physical dimensions and count proof then refer to that assumed scale.** The optical model assumes a single constant-speed interval, flat entry faces, three 3 mm slots and one translation, with the [December physical bounds](../proof_search_2026_12_03/TARGET.md). An active slot has positive wedge tangent and index greater than one, even if stopped. A partial scan may start and end anywhere. Arbitrary missing interior strokes, perspective warps or background clutter are outside the image model.

| Solver result | Meaning |
|---|---|
| MINIMUM | The design is verified. Lower counts, if any, are excluded. |
| FEASIBLE | A verified design exists. The true minimum is between the reported bounds. |
| UNKNOWN | No design was verified. A lower bound can still exclude some counts. |
| NO | The model cannot reproduce the drawing at this allowance. |

The proof covers the maximum Euclidean distance in both directions between the entire continuous optical path and all foreground centers. Total turns appear in the design. A permitted duration converts them into one example rate vector. The output includes all 18 physical chart values in order plus the two camera offsets. An unverified proposal is only a numerical suggestion.

## What the same image cannot determine

Here are two separately verified designs on **Example.png**. The generating parameters were retained only for evaluation. Numbers below are rounded.

| Parameter | Generator | Recovered |
|---|---:|---:|
| Signed total turns | −4.8500, 6.7900, 0.9700 | −4.8502, 6.7904, 0.9700 |
| Wedge angles in degrees | 15.908, 16.962, 9.090 | 16.802, 17.455, 11.466 |
| Indices | 1.545, 1.545, 1.520 | 1.505, 1.524, 1.410 |
| Detector distance in mm | 182.000 | 181.781 |
| Gap in mm | 9.000 | 10.509 |
| Maximum two-way error in pixels, at most | 1.46 | 2.05 |

For the stated set-distance observation model, every estimate of the original gap has a worst-case error at least half the difference, **0.7546 mm**. The analogous lower bound on slot three's index exceeds **0.0549**. [The calculation](ambiguity.py) checks both designs against the same input. These are deterministic compatibility bounds under the stated tolerance. They make no claim about sensor likelihood. A common rescaling of motor rates with reciprocal duration, and reversing the whole path with corresponding initial phases, preserve geometry exactly.

### What came back correctly across the camera study

The [parameter audit](Parameters.csv) compares all trials to the hidden simulator parameters **after** discovery. On the 48 standard camera frames the full solver found 44 verified fits. Of those, 42 used the generating count. The following medians cover those 42 only. They quantify the returned design, with no inference of confidence intervals.

| Quantity | Median discrepancy |
|---|---:|
| Largest absolute advance error per design, allowing permutation and simultaneous reversal | 0.00432 turns |
| Largest active wedge-angle error per design, in optical order | 1.053° |
| Largest active index error per design, in optical order | 0.0260 |
| Detector distance | 23.12 mm |
| Inter-slot gap | 1.645 mm |

Only 18 of those 42 designs used the original active slots. The numerical constructor puts the active wedges in leading slots and fills unused slots with air. The hidden generators can place them anywhere and retain passive glass. The smaller-count exclusions range over every allowed placement. Accurate trace reproduction and small motor-advance errors therefore coexist with substantial errors in native hardware. The angle and index rows pair active slots in physical order, skipping passive plates. Reordering is allowed only for the advance-set diagnostic.

## How geometry supplies a first guess

[seed.py](seed.py) uses local tangent continuation and intrinsic length. For a trial curve it differentiates the spatial length itself when updating the model. Locations at equal fractions of each curve's length provide registration independent of how fast either part was drawn. The proposal can add another rotating contribution by projecting its geometric effect off the variations already explained. An independent [endpoint method](../geometric_inverse_2026_12_22/landmarks.py) and two full-cycle support initializers supply other candidates. These seeds can use approximate optics. Refinement and verification use the coupled Snell equations.

[sensor.py](sensor.py) estimates a subpixel ridge and endpoints, then fits the original foreground with normal displacement and a minimax correction. [crop.py](crop.py) adds a search over longer candidate orbits, with a robust distance field, a cut at the largest missing model interval and free real advance refinement. This helps when the visible scan is a large fraction of a cycle. The angular trial grids are bounded heuristics. Their failure has no role in proving an exclusion. The unchanged [continuous verifier](../window_inverse_2026_12_22/verify.py) checks transmission, physical bounds and both directions of geometric error.

## Quantitative tests

Every row uses one search policy for all input images, with no named shape rules or known count. Comparable baselines are the [previous direct geometric experiments](../geometric_inverse_2026_12_22/README.md). The basic evaluation uses the same fixed initialization and search limits for all four groups and no open/closed flag. Each affirmative proof and every generating witness was replayed. The fine and quantized positions are two renderings of the same 36 trajectories.

| Basic protocol | Earlier direct | Verified now | Minimum proved | Returned count matches generator |
|---|---:|---:|---:|---:|
| Fine partial scans at 0.10 mm | 27/36 | 36/36 | 24/36 | 36/36 |
| Quantized partial scans at 0.10 mm | — | 33/36 | 23/36 | 33/36 |
| Original noisy frames at 3 pixels | 16/24 | 22/24 | 15/24 | 20/24 |
| Fresh noisy frames at 3 pixels | — | 21/24 | 13/24 | 21/24 |

[All frames](Camera.html) · [Summary](Camera.png) · [Fine](fine.json) · [Quantized](quantized.json) · [Original camera](camera.json) · [Fresh camera](fresh.json)

The displayed table records the frozen basic run. The [full search](extended.py) applies the same additional crop procedure to every drawing that still needs it, reusing early successes. [Its results](extended.json) improve the fresh camera group to **22/24 verified and 14/24 minimum**. The other three groups are unchanged. The [interactive viewer](Camera.html) shows the full results. Across both standard camera groups the full solver verified **44/48** with **29 proved minima**, including verified fits for 14 of 16 three-active sources. One three-active source has a verified minimum of two. A different two-active source received a three-active witness. None of these standard small-scale three-active scans has a proved minimum of three. The new seed changes the simulated scanner and noise draws, keeping the same camera model. These are synthetic evaluations.

### Independent stress tests for the count proof

| Stress protocol | Through-two exclusion | Blind verified fit | Blind minimum three | Source witness checked |
|---|---:|---:|---:|---:|
| Noisy, large-span point sets at 0.25 mm | 4/4 | 2/4 | 2/4 | 4/4 |
| Same four point sets rendered as 2,049 px noisy pictures at 0.10 mm/px | 4/4 | 2/4 | 2/4 | 4/4 |
| Six perturbed large-span designs on the 513 px camera | 0/6 | 1/6 | 0/6 | 6/6 |

The first four were used to develop the optics and discovery method. The second row is paired with the first. The third is a separate, difficult stress cohort. Different source perturbations and sampling prevent attributing all differences to resolution. These are full searches including the extra crop method. In the first two groups the solver independently discovered two complete proofs per group. For the other two it proved the lower bound from the drawing, and the saved generator proves the upper bound separately. Those upper bounds cannot be counted as blind recovery. See [cloud and camera stress results](challenge.json) and [paired pixel results](resolution.json).

## New mathematics and its boundaries

- [Excursion test](obstruction.md) gives an exact-arithmetic, shape-based exclusion of all two-active scanners in the stated prior, including unknown center, free window and signed real rates. Its inequalities need sufficiently strong measured excursions. A two-active instrument can reach the enclosing radius of the demonstration clouds. Extent alone cannot explain the conclusion.
- [Finite local segments](local.md) convert the absence of a shared lower-count regular subarc into a positive tolerance margin for fine enough unordered observations. The polynomial compiler does not require a turn cutoff. The restricted smoke tests succeeded. The full unknown-optics SMT experiment timed out. No unverified backend result is used as a certificate.
- [Global open inverse](global.md) shows generic finiteness, absence of escaping rotations and linear stability to the finite list for ideal images with two exposed regular endpoints satisfying the jet hypotheses. The effective three-active coordinates include translation and total advances. The theorem supplies no practical numerical constants for a particular photograph.
- [Intrinsic-length recovery](seed.md) gives local generic identification for an ideal regular three-active open stroke using ten positions at specified fractions of its geometric length. This requires a trace with resolvable continuation. Ten isolated unordered dots do not suffice by that argument.

These are research proofs with arithmetic and numerical tests. They have not been formalized in Lean. General efficient enumeration, small-scale through-two exclusions and reliable discovery on every noisy or intersecting scan remain open.

## Replay

All commands run in the checkout. The camera viewer uses matplotlib. The optional solver test uses the local Z3 binary when present. The benchmark creation commands refuse to overwrite the archived runs.

~~~powershell
$pkg = "research.full18.direct_inverse_2026_12_22"
python -B -m unittest discover -s research/full18/direct_inverse_2026_12_22 -t . -p "*test*.py" -q
python -B -m "$pkg.battery" camera fresh fine quantized
python -B -m "$pkg.extended"
python -B -m "$pkg.challenge"
python -B -m "$pkg.resolution"
python -B -m "$pkg.ambiguity"
python -B -m "$pkg.parameters"
python -B -m "$pkg.camera_view" --check
~~~
