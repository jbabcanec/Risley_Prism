# What the Thorlabs comparison measures

[Measured data](../guarantee_2026_11_30/real_scans/README.md) · [Calibrated masks](../realistic_shape_2026_12_22/profile_data) · [Distance verifier](field.py) · [Reproduction script](field_audit.py) · [Tests](test_field.py)

## Measurement and model

The [offline comparison](Thorlabs.html) opens with the [joint two-wedge fit](common.json). It uses one slot order, one pair of starting phases, one image translation and the same optical parameters for all four panels. Only the motor settings and the chosen time scale vary. The fit uses every distinct spot center from all four panels. Switching to red ink scores this same design against the printed pixels. **Individual fit** opens the separate one-, two- and three-wedge solutions. The viewer shows a polygonal approximation within 0.2 µm of the model before display rounding. Its scores cover the full continuous path.

The source is the locally archived Thorlabs *Risley Prism Scanner* application note, Revision 1. Pages 15–16 describe a 635 nm laser, two PS810-A wedges on PRM1Z8 stages and a BS106-VIS beam profiler. The wedges' flat faces point toward each other. Figure 10, page 18, shows the four measured scans. The printed labels give relative speeds. There is no timestamp column or full bench calibration in the figure. The 200 mm screen distance on page 28 is for the separate Figure 14 model of a discrete raster. It cannot be used as the measured Figure 10 detector distance.

The December model has three 3 mm slots with flat entrances and sloped exits. In particular the first bench wedge faces the opposite way. A reproduced drawing demonstrates the existence of a compatible shape in the chosen optical model and tolerance. It cannot verify the original physical setup. The source supplies no unique numerical nominal trajectory for a direct bench ray-trace replay.

The previous [extraction](../guarantee_2026_11_30/real_scans/extract_thorlabs.py) and [rasterization](../realistic_shape_2026_12_22/profile.py) provide two representations of the same four experiments. The audit reads the original PDF, checks every printed marker center against the full archived CSV including repeats at its 0.0001 mm export precision, then verifies the thresholded mask pixel for pixel. The SHA256 digest of the local PDF is **485cbcdb0084b897f40517c7787682a70e01f0528068e547aece346c81b3c54b**.

| Panel | Location in Fig. 10 | Relative rates on figure | Printed centers with repeats | Distinct centers | All red pixels | µm/pixel |
|---|---|---|---:|---:|---:|---:|
| T1 | Top left | 1, 2 | 144 | 144 | 4,158 | 12.99133 |
| T2 | Top right | 1, 10 | 1,438 | 716 | 21,667 | 12.914323 |
| T3 | Bottom left | 1, −2 | 144 | 144 | 4,164 | 12.912392 |
| T4 | Bottom right | 1, −10 | 1,440 | 717 | 22,819 | 12.853599 |

All data are in mm using the printed axis ticks. The cloud comparison retains startup and uses the unique positions, with no time, order or connecting edges. Both rose records contain two identical halves. Their half-lengths, 719 and 720, exceed the numbers of unique centers because some coordinates recur within a half. One pixel corresponds to a rendering at three pixels per typographic point. It is a unit on the digitized graph, unrelated to the original camera's sensor pitch.

The red foreground also contains plotted connecting strokes and marker widths. For T4, the red pixel at approximately (−0.07337, 2.75468) mm lies **0.33243 mm** from the nearest printed center. It is within 0.00714 mm of a red line segment in the PDF at segment index 17,088 of 34,155, near the transition between the duplicate records. The last printed center before the repeat is (−0.2525, −0.4505) mm and the next is (−0.0454, 3.0954) mm. This portion of the drawing includes a long connecting stroke toward the repeat. No pixels were removed. The full-mask and marker-center questions have different answers.

## Error definition

For finite target \(P\) and the closed **image** \(C\) of the entire continuous observation interval, write
\[
 D_{P\to C}=\max_{p\in P}\min_{c\in C}\|p-c\|_2,\quad
 D_{C\to P}=\max_{c\in C}\min_{p\in P}\|c-p\|_2,\quad
 H=\max(D_{P\to C},D_{C\to P}).
\]

The first is the worst miss of an observed point. The second is the largest excursion of the predicted path away from every observed point. The combined maximum is the symmetric Euclidean Hausdorff error. It is possible to follow all observed dots closely and still have a large excursion between sparsely recorded dots. An open trajectory has its actual endpoints and no artificial closing chord. The RMS column is \(\sqrt{|P|^{-1}\sum_{p\in P}d(p,C)^2}\), weighting every distinct observed location equally. It does not assume a time distribution on the continuous path.

The intervals cover numerical error on the supplied coordinates and proposed scanner. They do not include uncertainty from the printed figure, manufacturer tolerances, unknown observation timing, or the sensor. A lower bound for a candidate is not a lower bound for all scanners.

## Reference comparison using the earlier ordered fit

These values use the [earlier common two-wedge design](../geometric_2026_12_22/README.md). That search used ordering, dropped the first 16 startup positions, and joined the other locations. This is a separate reference design for interpreting the error scale. The new distance computation **includes all startup positions** and fits nothing. Each stored window covered a whole shared period, so the same image is obtained from one full cycle. There is no additional translation.

Intervals below are in **micrometres**, rounded outward to 0.1 µm. The same design is used for the two representations in each row pair.

| Panel and comparison | Data to curve | Curve to data | Overall maximum | Data RMS |
|---|---:|---:|---:|---:|
| T1 printed centers | 122.2–122.4 | 203.2–203.4 | 203.2–203.4 | 51.9–52.1 |
| T1 red pixels | 150.7–150.9 | 90.7–90.9 | 150.7–150.9 | 50.9–51.1 |
| T2 printed centers | 124.1–124.3 | 183.3–183.5 | 183.3–183.5 | 42.7–42.9 |
| T2 red pixels | 153.7–153.9 | 109.7–109.9 | 153.7–153.9 | 44.3–44.5 |
| T3 printed centers | 130.5–130.7 | 183.3–183.5 | 183.3–183.5 | 53.6–53.8 |
| T3 red pixels | 156.2–156.4 | 88.6–88.8 | 156.2–156.4 | 52.9–53.1 |
| T4 printed centers | 115.5–115.7 | 174.8–175.0 | 174.8–175.0 | 39.7–39.9 |
| T4 red pixels | 321.1–321.3 | 83.7–83.9 | 321.1–321.3 | 45.5–45.7 |

A three-pixel tolerance is roughly 39 µm here. It applies to the **worst** miss. For example, the reference scanner on T4 has an RMS below 46 µm on red pixels while the maximum exceeds 321 µm. The earlier sub-95 µm claim compares against a different object and norm, specifically a trimmed, ordered interpolated path with a separate maximum for each coordinate. These results should not be pooled.

## Why the continuous numerical bounds hold

1. Read rational coordinates and parameters. Decimal floating entries mean their shortest round-trip decimal. Set duration large enough to keep the signed revolutions per second within the physical cap. The first three supplied values are total turns. Solve the [validated December ray equations](../realizability_2026_12_22/engine/bounds.py) at the actual endpoints of every partition cell. Check physical traversal over every cell by the [global majorant](../geometric_2026_12_22/pathproof.py) or interval subdivision.
2. For a cell of duration \(h\), the deviation from the chord of true endpoints is at most \(Mh^2/8\), where \(M\) bounds the norm of the second time derivative. Add the larger endpoint rounding enclosure. Without the global bound, a valid interval rectangle containing the ray at every progress value gives a common bound by comparison to both endpoints. The supremum \(w\) over cells controls both directions of the distance between the curve and its polygonal approximation.
3. Subtract the translation from the target and round onto the same dyadic lattice. Each target moves by less than two lattice units. Store bounding rectangles for points and segments in binary trees. Prune only when the lower squared distance to a box proves that it cannot improve an existing distance.
4. For a target point use exact rational projection onto every potentially closest segment, clipped to its endpoints. The reverse search on a chord uses a midpoint reference \(m\). If the chord lies inside the ball of radius \(h_0\) about \(m\), points farther from \(m\) than \(d(m,P)+2h_0\) cannot beat the nearest point of \(m\) anywhere along the chord. All distance cutoffs are rounded up. For the remaining points the squared distances to \(p+t v\) share quadratic part \(\|v\|^2t^2\). The lower envelope of their affine remainders has rational breakpoints. Convexity between those breakpoints puts the largest nearest squared distance at a breakpoint or an endpoint. This checks the whole chord.
5. Each individual distance is rounded up by less than one dyadic unit. Computing RMS of those rounded distances and rounding it up costs less than two units by the Euclidean triangle inequality. Distances and their maxima change by at most the uniform displacement of either argument, and the same pointwise bound passes to RMS. A common pad of \(w+4\) dyadic units thus covers all four quantities. The conversion to binary floating output advances a representable number outward on both sides. If the requested interval width is not achieved or validity cannot be established, the routine raises an exception.

## Reproduction

Run from the project root with the archived PDF and Python dependencies already used for digitization.

~~~powershell
python -B -m research.full18.geometric_inverse_2026_12_22.field_audit --baseline
python -B -m research.full18.geometric_inverse_2026_12_22.field_view --check
python -B -m unittest research.full18.geometric_inverse_2026_12_22.test_field -v
~~~

The **measure** and **verify** routines themselves use the Python standard library and the project. Replaying the receipt recomputes its exact bounds for the supplied candidate. The tests include an independent all-intersections envelope calculation, a rational stationary design, closed and partial circles with analytic extrema, and comparison with the existing continuous feasibility checker.
