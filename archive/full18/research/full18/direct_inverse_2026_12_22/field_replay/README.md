# Field checks of the two-active Snell model

**Latest results.** [Smooth speed and alignment tests](Reconstruction.md) · [Panel table](reconstruction.csv). The expanded motion model passes the 5% criterion on 10/12 untouched panels and 12/12 with the previously documented axis and path corrections. D3 passes on the original pixels. The initial constant-speed experiments are preserved below.

**Follow-up on the same twelve panels.** [Revised speed recovery and the two extraction checks](Recovery.md) · [Side-by-side scores](comparison.csv). The wider search and a separate phase calculation each recovered 12/12 signed ratios. The original masks still give 9/12 at 5%. The revised extraction gives 11/12. This page records the initial search.

[Verification scope](../PhysicalStatus.md) · [Three-prism field-of-regard check](field_limit.txt) · [Half-cone proof](../FieldLimit.lean)

The separate three-prism test compares angular range with [Ostaszewski et al. (2006)](https://doi.org/10.1117/12.679097), Table 1, p. 9. Run **field_limit.py** in this directory with the original *Ostaszewski 2006 Risley Prism Beam Pointer.pdf* in the reference folder. The paper reports a 72° half cone. This is one ray's angle to the axis. The test cannot be applied to a 72° total span. The report supplies no trajectory for the 12-panel comparison.

Dark, nearly neutral pixels supply a heuristic mask for the experimental traces. Overlap, axes and printing can contaminate those masks. Thorlabs ink uses the average tick scale as an isotropic pixel pitch. Marker centers use independent tick scales on the two axes.

The local archive contains **12 experimental panels in three publications**, all involving two wedges. They supplied three kinds of evidence. Eight are traces of plotted experiments at a chosen scale, four are calibrated plots of beam-profiler spots, and those same four can be scored as printed ink. Two further charts show independently programmed pointings on the Thorlabs system. There are no new bench measurements in this replay.

[Reproduction script](replay.py) · [Numerical intervals by panel](scores.csv) · [Complete settings, pointings and checks](receipts.json) · [Scope of the theorem](../SnellSharp.md)

## Fresh fits to the twelve masks

A two-active, centered, axial, complete-cycle search took the first proposal from the [existing search](../../blind_shape_2026_12_22/propose.py) on each mask. The search received the foreground coordinates, a 5% outer-radius proposal scale and a cap of ten turns per motor. We fixed two active wedges, used no speed labels for selection and scored every proposal even when it failed. The ratio is signed fast over slow, invariant under common reversal. The cap and retrospective error allowances come from the earlier [figure study](../../realistic_shape_2026_12_22/README.md).

**11 of 12 proposals had the published ratio. Nine met the 5% allowance. None met three pixels.** A ratio match alone was insufficient on D3 and T4. The earlier corrected D4c extraction is shown separately to make the sensitivity to axis removal visible.

| Panel | Ink pixels | Published | Proposed | RMS upper (px) | Two-way upper (px) | Within 5% |
|---|---:|---:|---:|---:|---:|---|
| D1 | 4,234 | +4 | +4 | 1.44 | 4.58 | Yes |
| D2 | 4,083 | −4 | −4 | 1.75 | 6.92 | Yes |
| D3 | 8,501 | +8 | +8 | 3.64 | 24.24 | No |
| D4 | 7,758 | −8 | −9/4 | 6.82 | 22.86 | No |
| S1 | 12,842 | +4 | +4 | 4.02 | 12.73 | Yes |
| S2 | 22,833 | +10 | +10 | 4.31 | 13.82 | Yes |
| S3 | 10,890 | −4 | −4 | 2.59 | 11.39 | Yes |
| S4 | 17,948 | −10 | −10 | 4.05 | 11.72 | Yes |
| T1 | 4,158 | +2 | +2 | 2.76 | 9.46 | Yes |
| T2 | 21,667 | +10 | +10 | 2.54 | 9.62 | Yes |
| T3 | 4,164 | −2 | −2 | 2.54 | 9.67 | Yes |
| T4 | 22,819 | −10 | −10 | 2.83 | 25.56 | No |
| D4c, second extraction | 7,607 | −8 | −8 | 2.74 | 7.29 | Yes |

The [continuous verifier](../../geometric_inverse_2026_12_22/field.md) checks strict optical travel and bounds the symmetric Euclidean Hausdorff error over the entire curve. RMS weights distinct target centers equally and uses distance to the curve. The table rounds upper endpoints up. The CSV also gives lower endpoints and directed maxima. Numerical bounds condition on the printed coordinates and the proposed scanner. They exclude uncertainty in the source figure and apparatus.

The disks of radius three pixels about the foreground centers form two components on each of D2, S3 and S4. A continuous curve inside their union cannot cover both components within three pixels. Axis removal or printing can cause such gaps. For the other nine original masks, a failed candidate leaves open the possibility of a better fit.

## Sources and missing information

| Records | Measurement status | Registration and limits |
|---|---|---|
| D1–D4 | Duma and Dimb (2021), Fig. 12 b1, b2, c1, c2, p. 24. Black experimental ink isolated from superposed simulations. | The paper reports incremental angles, a nominal 1 m screen distance and summary radii. No calibrated per-point file is available. Color overlap and printed axes affect the mask. The nominal 1 m distance exceeds the December prior. |
| S1–S4 | Schitea, Tuef and Duma (2013), Fig. 9 a–d, p. 9. Experimental printed lines and markers. | No raw trajectory, clock or per-pixel calibration. An axis estimate fixes the origin except for S2, which uses the image center. |
| T1–T4 | Thorlabs, Risley Prism Scanner, rev. 1, Fig. 10, p. 18. Four beam-profiler scans of a pair of PS810-A wedges. | Printed ticks calibrate positions in mm. No timestamps or full bench geometry. The bench had facing flats. The December hardware has three 3 mm slots with flat entry faces. A compatible drawing cannot establish the actual hardware. |
| Thorlabs discrete charts | Figs. 11–12, p. 19. Software raster and uploaded heart. | The source describes the programmed targets and repositioning. It does not explicitly label every dot a profiler measurement. Evaluated separately as printed targets. |

The [D/S extraction](../../realistic_shape_2026_12_22/external/README.md) sets each outer radius to approximately 6 model mm. Its model dimensions cannot be read as measured lengths. The [Thorlabs extraction](../../geometric_inverse_2026_12_22/field.md) includes startup positions, removes duplicate coordinates and scores the foreground separately. In particular, the T4 plot contains a long connecting stroke across duplicate records. All pixels remain in the comparison.

Other local material gives insufficient data for this test. The Ostaszewski three-prism pointer reports performance summaries in Table 1, with no planar spot record. The Amirault lidar report gives alignment results and coverage plots. The four-wedge drilling study measures workpiece effects outside this three-slot model. The project illustration of a single ray across optical surfaces and the controlled stock and camera simulations contribute no experimental scans. No measured three-active trace, synchronized phase log or measured two-dimensional independent motor sweep was identified.

## Calibrated Thorlabs replay

The [archived common fit](../../geometric_inverse_2026_12_22/common.json) uses the same settings and registration across all four panels except for rate choices and time scale. Across all 1,721 distinct centers it gives **24.252–24.552 µm pooled point RMS**. Here H is the larger of the two directed maxima. On each panel the largest excursion of the continuous path between dots sets the center H. Using the printed strokes and marker widths instead changes the comparison.

| Panel | Centers | RMS upper, µm | Worst center miss, µm | Center H upper, µm | Ink H upper, µm | Held-out H upper, µm |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 144 | 25.299 | 83.641 | 200.540 | 111.190 | 200.647 |
| T2 | 716 | 24.800 | 123.017 | 162.938 | 155.529 | 163.940 |
| T3 | 144 | 22.839 | 103.903 | 177.404 | 132.120 | 177.458 |
| T4 | 717 | 24.484 | 116.882 | 162.835 | 344.895 | 162.930 |

The last column uses the [archived leave-one-panel-out settings](../../geometric_inverse_2026_12_22/transfer.json), each fit on the other three panels. This replay keeps those training fits fixed, recomputes all four winning path bounds and tests the other 183 primitive signed pairs in each fold, up to common reversal, at height at most 12. Exactly one passed **201 µm** in each fold, with all 732 alternatives excluded under that fold's fixed optics and registration. The allowance was selected after seeing earlier results. Only the listed full cycles were compared. Fit training was not repeated.

For the two discrete charts the same common model, including its translation, can hit all 16 raster markers and 137 heart markers within 1 µm when each target gets its own pair of motor angles. These 153 pointings are new calculations. Each printed center is read from PDF drawing commands against 15 tick marks on each axis and rounded to six decimals in mm. Two initial phase choices come from the scanner's leading harmonics, followed by a two-angle least-squares solve. The strict interval tracer checks each rounded solution. This is a **reachability** test. It gives no estimate of physical aiming accuracy, no transit test between points and no evidence for a constant-speed continuous scan of the heart. All angle pairs and target coordinates are in the JSON.

## What the rank check establishes

The [active-phase theorem](../SnellSharp.md) concerns exact continuous phase sets. Each two-wedge proposal uses commensurate integer turns by construction, so its scan follows one direction in the active torus. Finite dots and finite-width strokes cannot establish the rank of the underlying experiment. The theorem supplies no recovery algorithm or measurement tolerance.

A separate control calculation allows both active angles to vary independently. For each candidate the script fixes the optics, centers the first two angles at 0 and ¼ turn, and allows **±1/64 turn on each**. The 96-bit outward tracer verifies strict propagation for every pair in that square. The script differentiates the Snell recursions in radians using intervals and checks the determinant against the existing analytic Jacobian at the center. In particular, for incidence p, fixed-index and fixed-slope discriminant p² − c, and kick k, the derivative is −k dp / √(p² − c). The remaining updates follow the product and quotient rules.

Every fitted candidate, including the rejected mask proposals, has strictly positive determinant on this square. The shared Thorlabs design gives an enclosure of **1.9489–2.4526 model mm²/rad²**. Thus the proposed model admits a genuinely two-dimensional response there under independent angle control. This says nothing about whether the bench executed that control. No three-active case or sharp asymptotic coefficient was tested by the field records.

## Reproduction

From the Wedge root, with the three original local PDFs in resources/References, Python 3.11, NumPy, SciPy, Pillow, PyMuPDF and scikit-image installed, run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/field_replay/replay.py
python -B research/full18/direct_inverse_2026_12_22/field_replay/replay.py --search
~~~

The first command validates PDF extraction, archived settings, saved candidates, discrete controls and interval scores. The second also reruns proposal selection and discrete fitting. The floating search may vary with numerical libraries. Both compare against the saved JSON and CSV. The initial creation used --search --save, which refuses to replace existing outputs. The original evidence, source PDFs and calibrated inputs remain unchanged.

[Separate fixed-ratio follow-up on D3, D4 and T4](Fixed.md) includes the two translated-center exclusions and a replay of all eight additional designs.
