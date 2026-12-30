# Experimental figure traces from two research papers

These eight panels are reproductions of experimental traces in publications already in the project. They span two papers from overlapping research groups using commercial components. They are distinct from the manufacturer's four panels. They are neither raw camera frames nor eight independent instruments. No experimental count or speed labels enter the solver. The figure captions were read during source extraction, so the comparison is a retrospective test.

- D1–D4 come from Duma and Dimb, [Applied Sciences 11, 8451 (2021)](https://doi.org/10.3390/app11188451), Fig. 12, PDF page 24, panels b1, b2, c1 and c2. The caption identifies the **black** trace as experimental and the superposed red and blue curves as simulations. We thresholded neutral dark pixels to isolate the black layer. Overlap, occlusion and color compression can alter this mask.
- S1–S4 come from Schitea, Tuef and Duma, [Proc. SPIE 8789, 878912 (2013)](https://doi.org/10.1117/12.2020386), Fig. 9, PDF page 9, panels a–d. Section 5 describes these as experimentally determined patterns. Both printed black lines and black markers count. We cannot recover the unpublished intermediate positions or distinguish any graphical interpolation.

## Results

The [frozen solver](../../blind_shape_2026_12_22/README.md) returned **0/8 verified fits** at its default three pixels and turn cap 5. Raising the allowance to 5% of the observed outer radius and the cap to 10 gave **6/8** first-pass fits. Correcting one missed horizontal dotted axis raised this to **7/8**. The two changes in the wider comparison are confounded. These scores are conditional on the mask, optical origin and full centered cycle assumption.

| Target | Published ratio | Default | Wider first pass | Verified whole-curve bound, px | Bound relative to normalized radius |
|---|---:|---|---|---:|---:|
| D1 | +4 | Unknown | 2 minimum | 4.73 | 3.06% |
| D2 | −4 | Unknown | 2 minimum | 7.34 | 4.73% |
| D3 | +8 | Unknown | Unknown | — | — |
| D4 | −8 | Unknown | Unknown | — | — |
| S1 | +4 | Unknown | 2 minimum | 14.44 | 4.66% |
| S2 | +10 | Unknown | 2 minimum | 14.13 | 4.87% |
| S3 | −4 | Unknown | 2 minimum | 13.09 | 4.22% |
| S4 | −10 | Unknown | 2 minimum | 13.26 | 4.56% |
| D4c, corrected D4 | −8 | Unknown | 2 minimum | 7.49 | 4.92% |

Each successful reconstruction selected the reported signed fast-to-slow ratio, allowing global reversal and permutation in scoring. The proposed hardware has been checked in its own physical order. The error bounds are outward-rounded, symmetric Euclidean Hausdorff bounds between the complete continuous model trajectory and foreground pixel centers. Neither exact bench identification nor proof of model adequacy follows.

Small error allowances can also conflict with the extracted pixels themselves. At 3 px the graph joining every two foreground centers no farther than 6 px is disconnected for D2, S3 and S4. Therefore no single continuous curve can satisfy both Hausdorff directions for those three masks. Gaps can arise from axis removal and printing. The solver's UNKNOWN status or lower-count exclusion alone must never be interpreted as a three-wedge identification.

## Reproducibility

[panels.py](panels.py) extracts the native PDF raster with PyMuPDF. Every receipt records the source filename, page, image object, hash, origin, thresholded count and pixel scale. Select pixels with maximum RGB channel below 125 and channel range below 65. Estimate each printed axis by its largest dark projection (mean grayscale below 210) and remove that line with its two neighbors. S2 lacks a clear axis and uses image center with no deletion. For D4 the first projection selected row 157 while the black axis spans rows 157–159. D4c instead chooses row 158, the three-row maximum of neutral ink, removing those rows and centering there. No geometric corrections or image completion were used. Each scale puts the outermost surviving point at approximately 6 mm. This is a normalization, independent of bench magnification.

[recheck.py](recheck.py) also verifies the binary PNG masks and counts components by exact integer offsets. Replay from the Wedge root with the existing source PDFs available.

~~~powershell
python -B -m research.full18.realistic_shape_2026_12_22.external.recheck
~~~

The 16 original predictions were created with the panels module's **--run --workers 3** option. It requires a fresh output directory for the receipts. The D4c sensitivity check uses the same task function with tag D4c. S2's wide run took about 150 seconds under concurrent load. Trying a two-wedge construction directly after ruling out one wedge, before attempting the costly all-axis exclusion, produced byte-identical evidence in S2_direct.json. This repeat is excluded from the score.
