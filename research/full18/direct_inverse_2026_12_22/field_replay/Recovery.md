# Two prism speed ratios and scan geometry

23 December 2026 · [All twelve comparisons](comparison.csv) · [Original results](scores.csv) · [Wider search](ratio_scores.csv) · [Independent geometry calculation](phase_vote.csv)

**Both methods recovered all 12 published signed ratios on the original 141,897 pixels.** The full-curve test passed on 9 of the original 12 images. Two identifiable drawing artifacts account for two more passes in a separate re-extraction. D3 still fails.

| Test | First run | Wider search, original images | Wider search, revised extraction |
|---|---:|---:|---:|
| Published signed fast-to-slow ratio | 11/12 | 12/12 | 12/12 |
| Whole curve within 5% of the original outer radius | 9/12 | 9/12 | 11/12 |
| Whole curve within three pixels | 0/12 | 0/12 | 0/12 |

The same data were used to diagnose the failure and assess the revision. This is a retrospective result on twelve panels from three publications. A held-out test on previously unseen scans is needed to estimate generalization. Correct speed ratios alone imply neither a unique inverse nor recovery of both individual motor speeds.

## How the last speed ratio was recovered

The [first search](../../blind_shape_2026_12_22/propose.py) discarded the correct D4 candidate before the final Snell fit. The [revised selector](ratio_replay.py) increases the search width from 4 to 16, keeping the cap of ten turns per motor and the same two-active centered axial model. It ranks candidate scans by the root mean square of nearest distances in both directions, with equal weight per direction. All original ink pixels contribute. The search uses 4,800 samples around each proposed curve. The [separate verifier](replay.py) still tests the worst distance in either direction over the **continuous** curve, with strict optical travel checks.

On D4, the wider search included both −8 and +10. The smaller sampled maximum alone favored +10. The two-way RMS favored −8 at about 3.11 pixels versus 4.59 pixels. Published labels enter the comparison only after predictions have been selected. A second [phase calculation](phase_vote.py) uses the angular positions and radii of the pixels and a two-term small-angle approximation. It independently selected the same twelve ratios. All 16 combinations of its radius and amplitude settings recovered D4. Fourteen recovered every ratio. Both exceptions involved D3. The phase test ranks possible ratios and does not certify optical feasibility.

## Three plots determine the geometry score

All numbers below are upper bounds in pixels, rounded upward where shown. The test uses the original radius, original pitch and full two-way maximum. Each modified extraction is fitted again by the same wider selector.

| Plot | Original wider fit | Re-extracted fit | Allowed, approximately | Evidence |
|---|---:|---:|---:|---|
| D3 | 24.240 | 24.240 | 8.011 | No input change. The earlier fixed-ratio search reduced the bound to 13.070 and still missed. |
| D4 | 21.308 | 7.298 | 7.951 | [Axis check](axis_check.py) shifts the three-row horizontal axis band down one row. |
| T4 | 25.552 | 9.340 | 12.518 | [PDF path check](profiler_notes.md) removes the line between duplicate sweeps. |

For D1–D4 the new horizontal center is the midpoint of the densest three-row band of neutral ink. Only D4 changes, from row 157 to 158. The detector removes rows 157–159 and restores row 156. The net foreground count falls from 7,758 to 7,607. This is the same geometric correction previously observed in D4c. The present comparison keeps D4's original pixel scale.

For T1–T4 the duplicate-path check examines the actual vector commands in the source PDF. Only T4 contains a single continuous path joining two identical marker sequences with an unusually large jump. The check removes 218 pixels specific to that join while preserving the printed markers and other strokes. Without refitting, T4 already passes at 10.389 pixels. With the revised search it passes at 9.340 pixels. No S panel was changed. Neither correction uses fitted residuals to decide which pixels to keep.

## What would close the remaining gap

D3 has the right ratio of +8. In a diagnostic sample of 65,536 angles, 237 of 8,501 target pixels were beyond the allowance, all in one lower-left arc of the source raster. The two-way test also checks predicted points between observed positions. A small average error can therefore coexist with a severe local mismatch. The [fixed-ratio follow-up](Fixed.md) proves that changing the center or tuning a perfectly centered, axial, complete cycle cannot reach 5% on the original D3 or D4 at the published ratios.

A pass for D3 needs an admissible curve whose **entire** two-way error is at most 8.0112 pixels to the displayed precision. The best fixed-ratio bound is still about five pixels too large. A meaningful next test would allow a nonaxial launch or physical decentering, keep the same original observations, and bound all remaining parameter regions. The earlier local search already tried tilt and displacement. Its failure leaves that broader class undecided. Calibrated spot coordinates and the corresponding motor readings through the suspect arc would distinguish a real mechanical departure from an extraction problem. The paper's nominal 1 m screen distance also lies outside the current 200 mm upper limit. A separate reconstruction of the bench should use its measured layout.

For **12/12 on the untouched images** D4 and T4 would also have to pass on the original ink. For **three pixels**, D2, S3 and S4 already have disconnected three-pixel neighborhoods, which excludes every continuous curve at that allowance. The Thorlabs pooled RMS of 24.252–24.552 µm is a separate measure of distance to printed marker centers. It has no completion threshold and was not optimized in this run.

## Reproduction

Use the project environment and source PDFs described in the [field notes](README.md). The saved [physical proposals](ratio_replay.json), [axis results](axis_check.json), [profiler evidence](profiler_check.json) and [changed-input proposals](changed_inputs.json) preserve the separate runs. The commands below verify existing results without replacing them.

~~~powershell
$d = "research/full18/direct_inverse_2026_12_22/field_replay"
python -B "$d/ratio_replay.py" --search
python -B "$d/phase_vote.py" --stress
python -B "$d/axis_check.py"
python -B "$d/profiler_check.py"
python -B "$d/compare_masks.py"
~~~

The floating search can depend on the numerical libraries. Omit **--search** to check the saved wider proposals without regenerating them.
