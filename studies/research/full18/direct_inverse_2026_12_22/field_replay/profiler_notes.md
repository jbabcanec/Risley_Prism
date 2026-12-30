# Thorlabs profiler markers and the line between repeated sequences

[Script](profiler_check.py) · [Intervals and changed pixel coordinates](profiler_check.json) · [Original mask scores](scores.csv)

The fourth plot has an extra line between two identical sequences of 720 marker positions. The marker at the end of the first sequence and the first marker of its repeated copy are 276.41 raster pixels apart. Every consecutive pair within either copy is at most 35.84 pixels apart. The PDF draws a continuous red line across that jump. Counting this line as part of the desired scan made T4 fail. **Removing just the ink unique to the join brings the two-way error down from 25.55 to 10.39 pixels, below the original 12.52-pixel allowance.** This retrospective test leaves the original benchmark unchanged.

## What the measured positions say

I kept the original mask-based proposals, the original translation, the entire predicted cycle and the original 5% outer-radius tolerance. Each marker center comes from the PDF’s vector circles, calibrated independently on each axis and rounded to 0.0001 mm. Duplicate positions do not affect distance maxima. The scorer retains every distinct position. These are measurements as plotted, with the paper's finite precision. No original laboratory acquisition file was available.

| Plot | Distinct centers | Maximum center to curve, upper (µm) | Maximum curve to centers, interval (µm) | Original limit (µm, approx.) |
|---|---:|---:|---:|---:|
| T1 | 144 | 95.97 | 201.07–201.18 | 159.84 |
| T2 | 716 | 107.04 | 170.15–170.26 | 162.39 |
| T3 | 144 | 94.84 | 183.70–183.81 | 160.10 |
| T4 | 717 | 112.56 | 169.27–169.38 | 160.90 |

All 1,721 distinct plotted points are close enough to their proposed curves. In the reverse direction, some points along each continuous model curve lie farther than the allowance from any observed marker. Gaps between samples affect the reverse test. **All four point sets fail the full two-way criterion under these frozen fits.** This comparison uses four independent settings. The shared-optics RMS reported in the [field study](README.md) uses a different fit.

## Drawing-level diagnostic

The same source-only rule was applied to every panel. It uses no optical residuals, fitted rates or panel-specific cutoffs. It was developed after inspecting the original misses.

1. Check whether the printed red marker sequence repeats exactly in two equal halves, the jump at the join is longer than every within-copy step, and the red line segments form one connected ordered stroke.
2. If all conditions hold, locate the last path vertex within four pixels of the last marker of the first copy before the stroke midpoint and the first vertex within four pixels of the next marker after the midpoint. The segment run between them is the connector.
3. Remove only foreground pixel centers within 1.5 pixels of this connector. Protect everything within four pixels of any marker or within 1.5 pixels of any other segment. These raster margins are analysis choices. They leave the markers and nearby trace ink intact.

Only T4 satisfies all conditions. Its connector comprises zero-based segments 17,047 through 17,090. T2 repeats its markers but its stroke is discontinuous. T1 and T3 do not repeat their marker lists. The check preserves every other original pixel and never changes the tolerance, origin or pitch.

| Plot | Ink before | Removed | Ink after | Two-way upper (px) | Original limit (px, approx.) |
|---|---:|---:|---:|---:|---:|
| T1 | 4,158 | 0 | 4,158 | 9.453 | 12.303 |
| T2 | 21,667 | 0 | 21,667 | 9.613 | 12.574 |
| T3 | 4,164 | 0 | 4,164 | 9.652 | 12.399 |
| T4 | 22,819 | 218 | 22,601 | 10.389 | 12.518 |

The printed graph identifies a connection between repeated copies. It cannot establish where the beam traveled between measurements. All four adjusted ink sets pass at 5% under the original mask fits. The T4 optical settings are also identical in the later ratio replay. This supplemental test uses the original T3 settings.

## Replay

From the Wedge root run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/field_replay/profiler_check.py
~~~

The script checks the original source extraction and mask receipts, then verifies the new intervals with the continuous Snell scorer. Its 0.0001 mm tolerance controls numerical enclosure width. The two-way acceptance comparison uses the squared original radius divided by 400 in exact rational arithmetic with outward interval endpoints. The JSON lists all removed T4 pixel centers in its original zero-based raster grid with x increasing rightwards and y increasing downwards.
