# From a drawing to a working scanner

**22 December 2026** · [Interactive gallery](Pattern_Recovery.html) · [Open your own drawing](Recover_Pattern.cmd) · [Checked scores](scores.csv)

Supply a picture or an unordered set of dots. The solver returns a working optical design and, when smaller designs can be excluded, the **minimum number of active wedges among one, two and three**. It receives no timestamps, stroke order, direction of travel, motor ratios or hardware labels.

## Use it

In this Windows checkout, double-click **Recover_Pattern.cmd** and select an image. It runs locally with Python, NumPy, SciPy and Pillow. The program writes an HTML comparison and JSON evidence to a new pair of files in the runs folder. Switch between input, overlay and recovered path or play the motor cycle. The standalone gallery shows 12 regular examples and 4 controls. The Python program processes new images.

Choose a complete thin stroke on a plain contrasting background without labels, grids or borders. The optical axis defaults to the center of the picture, even if the shape itself is asymmetric. Supply a known different origin with **--origin X Y** in pixels from the top left. Each thresholded foreground pixel center counts. Without a calibration the outer radius is normalized to 6 mm. The default allowance is three pixels. The result page zooms to the stroke after solving.

From the Wedge root, use the following PowerShell commands for the picker, a calibrated example and replay of an existing result.

~~~powershell
$d = "research/full18/blind_shape_2026_12_22"
$m = "research.full18.blind_shape_2026_12_22"
python -B -m "$m.see"
python -B -m "$m.see" "$d/predictions/p001.png" --mm-per-pixel .03 --epsilon .10
python -B -m "$m.recover" "$d/predictions/p001.png" --mm-per-pixel .03 --epsilon .10 --verify "$d/predictions/p001_image.json"
python -B -m "$m.recover" "$d/stress_results/s17.png" --verify "$d/stress_results/s17.json"
~~~

[recover.py](recover.py) also accepts two-column CSV, a JSON list of coordinate pairs, or a JSON object with observations and epsilon. For CSV use **--epsilon** in mm. The optional header is x,y or x_mm,y_mm. The **-o** option writes the evidence to a new file.

| Status | Meaning |
|---|---|
| MINIMUM | A scanner works and every smaller positive count was excluded under the model. |
| FEASIBLE | A scanner works. The minimum lies between the reported lower and upper counts. |
| UNKNOWN | No scanner was verified. The search can still supply a count lower bound. |

The model assumes a centered, normal beam, known optical origin and complete repeating trace over a common motor cycle. Count every nonzero-slope element with index greater than one, even if stationary. Flat or index-one slots do not count. Tilt, source displacement, cropping or shifting the origin can invalidate a count exclusion. The image does not determine traversal order, absolute speed, the original hardware or its unique ordering.

## Independent synthetic tests

The search was fixed before comparing the predictions to the regular labels. Generating images used independent three-dimensional ray and plane intersections. The [saved score table](scores.csv) includes every case. All 42 regular images had a two-way continuous error bound below 2.36 pixels.

| Input | One wedge | Two wedges | Three wedges | Proved minimum matching generating count |
|---|---:|---:|---:|---:|
| Calibrated pictures | 4/4 | 4/4 | 4/4 | 12/12 |
| Unknown magnification and varied optics | 10/10 | 10/10 | 10/10 | 30/30 |
| Distinct regular pictures | 14/14 | 14/14 | 14/14 | **42/42** |
| Shuffled point sets for the first 12 subjects | 4/4 | 4/4 | 4/4 | 12/12 |

The relative signed turn sets agreed on all 42 regular images up to reordering and simultaneous reversal. Permuting physical slots can change the exact trajectory. Each proposed ordering was verified separately. The results cover these generated families, with distinct nonzero turn magnitudes no larger than five and a known optical origin. They do not establish a success rate for arbitrary photographs or hidden experimental setups.

The [first battery](benchmark.py) used 769 × 769 drawings at 0.03 mm per pixel with a 0.10 mm allowance. The same subjects were presented separately as [2,304 shuffled observations](trials.md) per scan with varying jitter and bounded noise. The [second battery](stress.py) used 513 × 513 drawings at unknown scale and a three-pixel allowance. Indices were drawn between 1.32 and 1.55, gaps between 1.5 and 8 mm, screen distances between 30 and 80 mm and wedge tangents between 0.03 and 0.14. The search received none of these values.

| Separate control | Generated | Minimum at the allowance | Explanation |
|---|---:|---:|---|
| P101 | 2 | 1 | Both wedges rotated together. |
| P102 | 3 | 1 | All three wedges rotated together. |
| P103 | 3 | 3 | A mirror axis exists. Radial components still exclude two. |
| P104 | 3 | 2 | Two suffice when the third contribution is weak enough. |

The same conclusions held for the four corresponding point sets. The first two controls reflect a fundamental ambiguity even with perfect resolution. Take \(j=1,2,3\) aligned active wedges of slope \(2/(25j)\), index \(3/2\), common rate \(1/8\) turns per second, gaps 4 mm and remaining slots of air. Equivariance makes each scan a circle. At fixed phase its radius \(R_j(d)\) is affine in the screen distance. [ambiguity.py](ambiguity.py) verifies strict travel and \(0<R_j(20)<3<R_j(200)\). Earlier stages are independent of this distance, and the last air flight increases. Setting

\[
d_j=20+180\frac{3-R_j(20)}{R_j(200)-R_j(20)}
\]

produces the identical radius-3 mm circle with all three hardware counts. The screen distances are approximately 60.81964, 64.88137 and 68.90240 mm.

## Algorithm and evidence

1. **Exclude smaller counts.** A single wedge has constant radius. Two active wedges on a complete centered orbit always have a reflection axis, by reversing time about an alignment of their faces. [The mirror test](lower.md) checks all orientations with allowance for twice the target error. [The radial test](radial.md) uses connected components in radial bands and forced rotational symmetries, including on mirror-symmetric targets. Neither argument assumes the proposal search cap.
2. **Search from geometry.** [propose.py](propose.py) removes order and duplicates. A sum of rotating vectors initializes primitive signed frequency sets. For three rates \(p<q<r\), choose a time when the first and last phases align. The middle phase has a representative in \([-\pi/v,\pi/v]\), with \(v=(r-p)/\gcd(q-p,r-p)\), because consecutive alignments change it by \(2\pi(q-p)/(r-p)\). Search that residual phase and amplitude fractions. Align the outer envelope, then score in both directions. Two vectors instead use the inner and outer radii.
3. **Refine physically.** Project errors off the local tangent to remove time progress, fit the normal errors, and test physical prism orders under coupled vector Snell refraction. Proposals use glass index 1.5, nominal geometry and trailing air slots. Distinct nonzero signed turn values are searched up to **--cap**, default five, maximum 28 for an eight-second cycle. These choices affect the chance of finding a design. They never justify an exclusion.
4. **Verify every arc.** For the discrete foreground \(P\) and continuous physical scan \(S\), require symmetric Euclidean Hausdorff distance at most \(e\). Every foreground location must be covered and the entire scanner trajectory must stay within the allowance. [The verifier](verify_curve.md) uses directed interval bounds for optics and travel, curvature bounds for intervening arcs and exact comparisons of distances along chords. Sampling gaps and pixel quantization must be included in the tolerance. The numerical drawing in [the viewer](see.py) is for inspection. The saved JSON supplies the proof.

## Reproduce

Using the variables above, replay the evidence, verify the exact ambiguity, run the tests and rebuild the gallery.

~~~powershell
python -B -m "$m.score"
python -B -S -m "$m.ambiguity"
python -B -m unittest discover -s $d -t . -q
python -B -m "$m.see" --gallery
~~~

[score.py](score.py) checks the prediction source fingerprints, regenerates the inputs, replays each certificate and compares recovered trajectories with the independent numerical forward model. Standard Python suffices to verify proofs on supplied coordinates. Image extraction and trial generation require the numerical and image packages.

To repeat the searches in fresh directories and score after saving predictions, run the following.

~~~powershell
python -B -m "$m.benchmark" --predict "$d/new_predictions"
python -B -m "$m.benchmark" --check "$d/new_predictions"
python -B -m "$m.stress" --predict "$d/new_stress"
python -B -m "$m.stress" --check "$d/new_stress"
~~~
