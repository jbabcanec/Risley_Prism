# Reconstruction with imperfect alignment and variable motor speeds

23 December 2026 · [Panel results](reconstruction.csv) · [D3 timing example](D3_schedule.csv) · [High-precision check](D3_precision.json) · [New scan solver](reconstruct.py) · [Offline verification](verify_scans.py)

**All twelve published panels have a compatible two-wedge scan at 5% of outer radius after the two previously documented extraction corrections. Ten of twelve pass on the untouched extractions.** D3 passes on the same 8,501 pixels that failed earlier. None of the selected fits passes the three-pixel requirement.

| Evidence | Constant speeds with expanded optical search | Allowing smooth speed variation |
|---|---:|---:|
| Original twelve images | 9/12 | 10/12 |
| Same twelve panels after the D4 and T4 extraction checks | 11/12 | 12/12 |

Each panel has its own candidate. The three publications contain multiple figures from the same apparatus. These are retrospective tests on published images. There was no new laboratory acquisition. The mean signed fast-to-slow turn ratios from the [geometry search](Recovery.md) still agree with all twelve published values. Instantaneous speed ratios may vary.

![D3 original and refitted paths with speed schedule](D3_fit.png)

## What changed on D3

The [expanded constant-speed search](apparatus.py) adjusted refractive indices, wedge tangents and phases, spacings, launch tilt, transverse source offset and registration. Difficult fits also tried both wedge orders and different placements of the two active wedges. The best certified upper error on D3 fell from about **24.24 to 11.392 pixels**. Free tilt and displacement by themselves gave no additional passes. The registered constant and variable fits are separate searches, so their optical parameters can differ.

The [variable-speed search](relative_path.py) starts with the original two-active, centered axial model. It adjusts wedge tangents, common phase, screen registration and a smooth timing correction. It uses relative angle as a parameter and never needs measured timestamps. The signed full-cycle counts stay fixed. The input image for D3 was not edited.

| D3 test | Two-way maximum, px | Outcome at 8.01124 px |
|---|---:|---|
| Original wider search | 24.223–24.240 | Miss |
| Expanded constant-speed search | 11.341–11.392 | Miss |
| Four-term correction | 7.658–7.709 | Pass |
| Six-term correction | 7.812–7.863 | Pass |
| Eight-term correction, refined interval | **7.8960–7.9011** | **Pass** |
| Independent single smooth lag pulse | 7.918–7.931 | Pass |

Intervals in this table are rounded outward. The selected solution minimizes the certified speed variation among passing proposals in this small search. The four-term correction has a lower maximum error and a larger speed excursion. A separate [single-pulse fit](variable_clock.py) with two timing parameters also passes. This multiplicity is one reason the photograph alone cannot identify the actual motion.

The selected schedule can run over three seconds. One motor makes eight turns and the other makes one. Each stays within **12.58% of its own mean**, neither reverses, and both stay below 3.01 turns per second. Three seconds is a feasible example. The published panel supplies no measured timing curve. The fit establishes that smooth timing variation can explain the shape within the chosen tolerance. It cannot show that motor irregularity caused the discrepancy. The point RMS on D3 is about 3.92 pixels, slightly higher than the earlier 3.63-pixel upper bound. The acceptance criterion concerns the worst error over the whole path.

## The two extraction corrections

The [earlier comparison](comparison.csv) fixed both rules before this extension. There was no further selection of pixels. The original radii, pixel scales and 5% limits are unchanged.

| Panel | Original error upper, px | Revised error upper, px | Approximate limit, px |
|---|---:|---:|---:|
| D4 | 11.222 | 7.306 | 7.951 |
| T4 | 17.331 | 9.338 | 12.518 |

These are the outputs of the clock search, which retains a passing baseline. On D4 the [axis procedure](axis_check.py) locates the three-row horizontal axis one row lower. On T4 the [vector path audit](profiler_notes.md) removes 218 pixels unique to a connector joining two identical sequences of 720 positions. The other ten inputs are identical. Each updated mask replaces its original once in the revised score. The original D4 and T4 remain misses under the searches run here. Their inclusion in the untouched benchmark matters.

## Nominal long-arm calculation

The Duma and Dimb study reports a 1 m distance, 25 mm gap and index 1.517 for its comparison simulations. The sensitivity run uses these nominal values and a matched pair of 3°53′ wedges. The inactive third slot and its 28 mm of air leave 972 mm to the screen. The mean radius in Table 3 sets an estimated pixel scale. This is a different optical model from the default December layout. It uses the default flat-entry convention and 3 mm slots, with parallel spindle axes. We have no complete calibrated build file for that bench.

On this separate model, constant speeds pass two of the four D panels. The speed search passes three of four, including D3 at **7.542 pixels or less** with up to 32.57% relative speed variation. D4 still fails on both extractions. The nominal test allows speed variations up to 45% for sensitivity analysis. Its results do not enter the 12-panel aggregate. No shared hardware fit or unique physical calibration is claimed. The earlier pooled Thorlabs center RMS of 24.252–24.552 µm remains a separate measurement.

## What the verifier establishes

Write the two signed mean turn counts as \(k_1,k_2\). In normalized progress \(s\in[0,1]\), the angle in turns is
\[
 q_i(s)=q_{i0}+k_i s+F(s),\qquad
 F(s)=\sum_{j=1}^{K}\bigl(A_j\sin(2\pi j s)+B_j\cos(2\pi j s)\bigr).
\]
The sum includes both the sine and cosine term at each frequency. Adding the same angle to both active wedges rotates the centered axial Snell trace without changing its radius. A periodic dynamic program finds a starting correction. A local constrained search then minimizes the sampled maximum in both directions. The common proposal orders are 4, 6 and 8. A passing original constant candidate is retained. The default speed ceiling is 20% deviation from the mean after the change of time. These are modeling choices for this retrospective study. They are not experimentally measured tolerances.

Choose \(c=(1/k_1+1/k_2)/2\) and normalized physical time \(\tau=s+c(F(s)-F(0))\). Since \(F\) is periodic and \(1+cF'>0\), this is an increasing bijection of the full cycle. Relative to its own average, motor \(i\) runs at
\[
 \frac{1+F'(s)/k_i}{1+cF'(s)}.
\]
This fractional linear expression reaches its extrema at the endpoints of the enclosed derivative range. [clock_study.py](clock_study.py) checks both, chooses an integer duration compatible with the 3.5-turn-per-second cap and records the resulting physical schedule. In the saved files, **schedule** is that physical choice. The speed fields inside **interval** refer to the original progress parameter used for the geometry proof.

[clock_bounds.py](clock_bounds.py) uses outward interval arithmetic. It bounds the clock derivative between samples by a third-derivative remainder, checks transmission and positive travel, and encloses each curved segment by a chord with bounded error. It computes both maximum distances between the continuous path and the full set of extracted points. It never accepts a curve solely on a sampled objective. No claim about finite optic aperture, acceleration capability, actuator bandwidth or measurement uncertainty is included.

A second D3 pass at 112-bit precision and a 0.005-pixel enclosure target tightened the original 7.8907–7.9407 pixel interval. The [direct check](check_reconstruction.py) separately inverted the clock at 65,537 equal physical times and evaluated both motor angles in the coupled Snell equations. It agreed with the common-rotation shortcut within \(4\times 10^{-14}\) model mm. The time-sampled check is a diagnostic. The interval result decides acceptance. These checks are numerical certificates, separate from the project's Lean theorems.

## Reproduce or try another drawing

Use Python 3.11 with NumPy, SciPy, Pillow, PyMuPDF, scikit-image and Matplotlib. From the extracted project root run

~~~powershell
$d = "research/full18/direct_inverse_2026_12_22/field_replay"
python -B "$d/verify_scans.py" --quick
python -B "$d/verify_scans.py"
~~~

The first replays D3. The second replays all selected clock fits from [stored exact coordinates](coordinates.json.gz), including the nominal sensitivity runs. No source PDFs are needed for these two checks. The original three PDFs are needed to regenerate the masks or repeat the full search below. The source locations and extraction details are in the [field notes](README.md).

~~~powershell
python -B "$d/apparatus.py"
python -B "$d/clock_study.py"
python -B "$d/clock_study.py" --long
python -B "$d/variable_clock.py"
python -B "$d/check_reconstruction.py"
python -B "$d/plot_reconstruction.py"
~~~

Add **--search** to the first three commands to repeat proposal selection. Floating optimization may differ with library versions. For a new two-prism drawing supply a CSV with columns **x_px,y_px** centered on an estimated optical origin with positive y upward.

~~~powershell
python -B "$d/reconstruct.py" points.csv --output fit.json
~~~

Optionally provide **--pitch-mm** with a known millimetres-per-pixel value. Without it the solver uses a 6 mm design radius and tests shape. The search assumes a complete cycle, two active wedges and at most ten turns per motor. Failure leaves the scan unresolved. A fresh run from an unlabeled D3 coordinate CSV reproduced the selected interval exactly.
