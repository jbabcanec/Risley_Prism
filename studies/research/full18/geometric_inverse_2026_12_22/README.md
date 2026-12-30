# Recovering Risley scans from geometry alone

22 December 2026 · Coupled vector Snell model · Active counts 1, 2, 3

[Interactive measured comparison (local build)](../DECEMBER.md#local-graphics) · [One scanner on all four](Shared_Scanner.png) · [Settings and errors](Shared_Scanner.csv) · [Solver](recover.py) · [Theorem for one piece](jets.md) · [Several pieces](shape.md) · [Implicit algebraic drawings](algebraic.md)

**One fixed two-wedge design reproduces all four measured drawings with a pooled RMS spot distance of 24.252–24.552 µm.** A second experiment fits three drawings, freezes the design including registration, and chooses only the motor ratio on the fourth. All four repetitions recover the published relative rates up to slot order and simultaneous reversal. The pooled held-out RMS is 26.186–26.487 µm. No measured times, traversal order, clock estimated from point spacing, or supplied ratios enter either fit.

The inverse from ideal local geometry has a generic finite solution after accounting for unobservable freedoms. Arbitrary photographs and open scans still lack a complete practical algorithm. The tests below report what can be established on each kind of input.

## What is being compared

[Thorlabs, Risley Prism Scanner, Fig. 10, p. 18](https://media.thorlabs.com/globalassets/family-pages/sharedassets/r/ri/risley_prism_scanner_app_note.pdf) shows observations from a two-wedge experiment. We digitized the locations of its plotted markers and separately scored the entire red foreground. The [source audit](field.md) checks each location and the masks against the archived PDF. Retain startup. Count repeated locations once within each panel. Use the printed millimetre axes. We have no raw camera stream or complete bench calibration. The bench has flat faces facing each other. Our three-slot model uses flat entrance faces, so even the first wedge orientation convention differs. This is a compatible replacement design in the December model. Equality with the original hardware is neither assumed nor established.

For measured positions \(P\) and a continuous screen path \(C\), the RMS is the square root of the mean squared Euclidean distance from each distinct spot to its nearest point on \(C\). A long scan cannot pass by hitting only one lobe. We also bound the maximum in **each** direction. The larger is the two-way Hausdorff error \(H\). The ray and distance intervals in [field.py](field.py) cover the continuous path between simulation samples. They bound numerical error for the given coordinates. They omit uncertainties of the printed calibration, the optical model and the measurement process.

![Red observations and teal predicted paths on the same axes](Shared_Scanner.png)

### One fixed scanner

The following distances are in µm. Entries headed by ≤ or ≥ are rounded outward. Signed rates use our physical slot order. Reversing both rates retraces a complete cycle.

| Panel | Turns | Spots | Spot RMS | Worst spot ≤ | Path to spots ≤ | Any path needs ≥ | Full ink H ≤ |
|---|---|---:|---:|---:|---:|---:|---:|
| Limaçon | 2, 1 | 144 | 24.998–25.299 | 83.641 | 200.540 | 191.910 | 111.190 |
| Rose | 10, 1 | 716 | 24.499–24.800 | 123.017 | 162.938 | 144.509 | 155.529 |
| Trifolium | 2, −1 | 144 | 22.539–22.839 | 103.903 | 177.404 | 172.809 | 132.120 |
| Rose | 10, −1 | 717 | 24.183–24.484 | 116.882 | 162.835 | 135.433 | 344.895 |

The two active face angles are about 1.73230° and 2.15514°. Their indices are 1.500007 and 1.499966. The nominal detector distance is 74.93381 mm, gap 8.99470 mm. The third slot is air. Positions, tilt, registration, home phases and all optical parameters are shared. The [full vector and numerical proofs](common.json) record total turns as the first three entries of x. A proof rescales those into rates for a permitted duration. Absolute motor speeds cannot be inferred from these drawings. The fitted settings have extra digits to make the calculation reproducible, without implying comparable physical precision.

**Why is the largest error 200.54 µm when the RMS is about 24.4 µm?** A continuous trace must cross unsampled gaps. If \(H\le e\), the union of closed radius-\(e\) disks about the observations contains the path, and every disk touches it. Thus the union is connected. Half the longest edge of a Euclidean minimum spanning tree on the spots is a lower bound on \(e\) for *every* continuous path. The [exact connectivity computation](../realistic_shape_2026_12_22/profile.py) gives the floors in the table. Even unrestricted paths must have a worst panel of at least 191.910 µm. The shared scanner's **worst-panel error is within 8.630 µm of the best possible** on these four finite sets. This statement concerns maximum two-way distance. There is no equivalent claim of optimal RMS.

**Minimum count.** At a common **201 µm** allowance each set has a two-active witness and a one-active exclusion. The [convexity and depth test](../window_inverse_2026_12_22/hull.py) excludes all one-active settings including open windows, unknown translation, displacement and tilt. It applies up through at least 794.887 µm on every one of these four spot sets. See the minimum field of [common.json](common.json). The 201 µm allowance rounds up the largest achieved error after seeing the fits. It is a retrospective statement about the calibrated spot sets. The original 100 µm symmetric allowance on those sets is impossible even without an optical model by the connectivity lower bounds.

**The original three-pixel test still fails.** The four thresholds are 38.56–38.98 µm for the rasterized plots. Scoring the fixed scanner on all 52,808 red pixel centers gives pooled RMS 28.553–28.853 µm, with the larger maximum errors above. Even fitting each red mask separately at each count gave no passing witness. No general impossibility proof follows. Ink includes symbol width and connecting strokes. On T4 a long red stroke near a repeated record lies over 332 µm from any printed marker, as the [PDF audit](field.md) documents. Nothing was erased before scoring. Open the [viewer (local build)](../DECEMBER.md#local-graphics), choose the last rose, switch from spots to ink and inspect the largest gap.

### Transfer to a drawing withheld from the optical fit

Each row uses a different fit on the other three panels. No held-out observations enter the optical solve or its initial guesses. Given the fourth unordered point set, try every primitive signed pair of total turns of height at most 12, up to simultaneous reversal, keeping motor order. There are 184 choices including equal speeds and a stopped motor. This is a retrospective evaluation. The research team already knew the published labels and developed the methods on this collection. There is no claim of a prospective independent bench test.

| Held out | Winning turns | RMS in µm | Two-way error ≤ | Every other pair ≥ |
|---|---|---:|---:|---:|
| T1 | 2, 1 | 25.567–25.867 | 200.647 | 477.318 |
| T2 | 10, 1 | 26.252–26.552 | 163.940 | 254.566 |
| T3 | 1, −2 | 25.272–25.573 | 177.458 | 1199.435 |
| T4 | 10, −1 | 26.422–26.723 | 162.930 | 208.453 |

Exactly one choice in each fold passes 201 µm. The last column is a lower bound on the competitors' errors in µm for **that fold's frozen scanner**. The proof does not extend to arbitrary optical settings, a new home angle, partial windows, or larger winding numbers. [Transfer](transfer.py) records a rational phase at which to test each alternative. [Shared report](shared_report.py) encloses that ray by directed arithmetic and tests its distance from all spots. If that lower bound is insufficient it uses the full two-way interval calculation. All 732 competing pairs are excluded. The winning paths and training settings are in [transfer.json](transfer.json).

### How the estimates were made

1. [Initial search](experiment.py) tried all three counts on all eight representations, using only the shape. The first two-wedge passes recovered three of the four relative rates on the marker sets. We retained [all first results](measured.json).
2. [Support registration](registration.py) uses the mean and first angular harmonic of the support function to normalize both the proposed and observed shapes. This reduces dependence on an unknown optical center. [Comparison](comparison.py) repeats the entire three-count experiment using the new initializer. For each count keep the smaller sampled two-way error of the two runs and certify it independently. All four selected two-wedge ratios agree with the printed labels up to the stated conventions. Fitting the four independently gives pooled spot RMS 22.254–22.654 µm. [Individual results](Thorlabs.csv) · [Independent overlays](Thorlabs.png) · [Count intervals](count_bands.json).
3. [Joint fit](common.py) uses the individual two-wedge proposals. Compute the dominant complex coefficients on the *proposed scanners*. A phase shift along a primitive rate pair \(n\) preserves \(n_2\phi_1-n_1\phi_2\pmod1\). Fit those congruences for two common home angles, try both physical orders, then refine one optical vector using normal displacement and a shared translation. The same weights and iteration budget apply on every panel. Nothing from a published ratio or an earlier ordered fit is used as an input.
4. [Field verification](field.py) checks strict physical propagation and covers each continuous path by rigorous chord envelopes. Numerical search proposes a design. A successful proof checks the whole drawing at its stated tolerance. An unsuccessful search provides no exclusion.

## What follows from geometry alone

A photograph hides the choice of starting point, the direction along a complete trace and the absolute speed scale. Its local tangent and curvature survive a change in traversal speed. At a regular point on the exact Snell map \(F\), with unit image normal \(\nu\) and signed rates \(v\), one has \(\nu^\top D_\phi F\,v=0\). This equation contains no observed time. Higher spatial derivatives add constraints, and contacts at distinct positions need no given order.

| Exact input | Result | Remaining limitation |
|---|---|---|
| [One regular piece](jets.md) | For generic ideal scans, graph derivatives through order 15 suffice to distinguish counts. Order 17 gives a finite effective inverse for three active wedges, locally unique near a generic solution. | Exceptional parameters and poor derivative estimation limit direct use on pixels. |
| [Unordered local pieces](shape.md) | Sufficient for generic finite effective candidates within a placement are up to 11 positions for one active wedge, 14 tangents for two, and 16 curvature records or eight through third derivative for three. Eight generic curvature records from a triple already exclude one and two. | Local phases were relaxed independently. Remaining candidates must still fit a common scan. |
| [Exact implicit set](algebraic.md) | For a degree-\(d\) polynomial drawing with optional closed polynomial clips, equality with a finite strict window through two active wedges reduces to finite real algebra. A derived primitive direction bound is \(640d\). | At three, the bound \((1536d)^2\) has a residual case if a whole translated two-dimensional phase torus maps into the polynomial zero set. The second query can exclude it. |
| Finite noisy set | Every reported witness can be checked on the continuous exact optical model. Smaller counts are excluded only by separate proofs. | General fast discovery, small-scale exclusion of two, and threshold equality remain open. |

These are research proofs with reproducible arithmetic checks. The implicit [compiler](algebraic.py) has been syntax checked on all four query types. No practical unrestricted symbolic elimination or Lean formalization of these new theorems is claimed. The separate [prior finite-window analysis](../window_inverse_2026_12_22/README.md) concerns finite observations at positive tolerance.

## Running the direct numerical inverse

For complete cycles [shape.py](shape.py) searches signed integer directions and harmonic shapes from geometric supports. For an open window [landmarks.py](landmarks.py) detects two endpoints by local one-sided tangents. Given trial total advances, the endpoint positions and tangents give a linear solve for two rotating coefficients and translation. Three components require another position. The phase of that landmark is searched as an unknown. Nothing assigns a traversal order or uniform times to the observed pixels. Both routes use a simpler optical approximation for the seed and the coupled vector Snell map for refinement and verification. [free.py](free.py) removes the along-curve direction from local corrections, retains endpoint motion, and penalizes misses in both directions. The search can miss viable settings, including ones with poorly separated endpoints, very weak components or greater winding.

| Frozen test | Tolerance | Verified by generating count 1 / 2 / 3 | Total verified | Proved minimum |
|---|---|---|---:|---:|
| [Complete cycles](shape_battery.py), signed primitive turns through 6, shuffled 40 µm grid | 120 µm | 6/6 · 6/6 · 6/6 | 18/18 | 12/18 |
| [Open scans](free_battery.py), real signed advances, fine shuffled clouds | 100 µm | 12/12 · 10/12 · 5/12 | 27/36 | 19/36 |
| [Noisy simulated pictures](raster_battery.py), open scans | 3 pixels | 8/8 · 5/8 · 3/8 | 16/24 | 12/24 |

The smallest verified count matched the generating count on all complete cycles. The six triples remain bounded between two and three. On open clouds three generated pairs used a three-active witness. One generated pair did so in the camera test. A verified reproduction can use a different scanner. The older window initializer had 34/36 on the same fine open clouds, so discarding traversal estimates still costs coverage there. Different suites have different noise and tolerances.

From the repository root, Python 3.11 with NumPy, SciPy, Pillow and the project dependencies. The output path must be new. Supply the true calibration to interpret millimetres. For JSON input use a list of [x,y] pairs in millimetres and supply **--eps**. For images the default tolerance is three rendered pixels.

~~~powershell
$pkg = "research.full18.geometric_inverse_2026_12_22"
python -B -m "$pkg.recover" drawing.png --mm-per-pixel .025 --measure --output drawing_proof.json
python -B -m research.full18.window_inverse_2026_12_22.inverse drawing.png --mm-per-pixel .025 --verify drawing_proof.json
~~~

The modes are **--mode open**, **--mode cycle** or **--mode both** (default). The two default proposal caps are 5 total turns for open seeds and 12 for cycle directions. A cap never enters a physical impossibility claim. A MINIMUM answer includes all necessary lower-count exclusions, FEASIBLE includes a verified upper count, UNKNOWN retains numerical candidates when available, and a global exclusion requires its own certificate. The verifier expects nonempty evidence.

### Replay from the project root

~~~powershell
$pkg = "research.full18.geometric_inverse_2026_12_22"
python -B -m unittest discover -s research/full18/geometric_inverse_2026_12_22 -t . -q
foreach ($name in "jets_rank","shape_multijet","rank_two","rank_three","shape_battery","counts","free_battery","raster_battery","experiment","comparison","scorecard","common","transfer","shared_report") {
    python -B -m "$pkg.$name"
    if ($LASTEXITCODE) { throw $name }
}
python -B -m "$pkg.field_view" --check
~~~

These commands replay the saved evidence, with training refits in transfer. The original measured search files and the benchmark results are preserved. The creation switches refuse to overwrite them. [Data extraction and dependencies](field.md) · [Measurements](comparison.json) · [Complete cycles](shape_scores.json) · [Open windows](free_scores.json) · [Camera frames](raster_scores.json).
