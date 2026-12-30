# Camera and registration stress test

[Scores](scores.csv) · [Fixed protocol](run.py) · [Input pictures and proofs](frozen) · [Post-hoc checks](diagnostics.py)

Six new synthetic optical designs were each tested under five paired conditions. The input is a 513 × 513 grayscale bitmap. The frozen solver uses its default foreground threshold, three-pixel Euclidean allowance and automatic normalization to a 6 mm outer radius. It receives neither magnification nor trajectory settings. Only the calibrated shift condition explicitly supplies an origin. All claims concern the thresholded pixel centers and a complete modeled trace.

| Condition | Verified designs | Minimum equals original count | Relative turn set matches | Largest design bound |
|---|---:|---:|---:|---:|
| Clean rendering | 6/6 | 6/6 | 6/6 | 2.4773 px |
| Blur, illumination variation and noise | 6/6 | 6/6 | 6/6 | 2.3228 px |
| Noisy frame shifted 10 px, origin supplied | 6/6 | 6/6 | 6/6 | 2.2945 px |
| Same shifted frame, origin assumed at image center | 2/6 | 0/6 | 0/6 | 2.9908 px |
| Noisy frame with one isolated saturated pixel | 0/6 | 0/6 | 0/6 | — |

**The displaced circles are the important failure.** On [subject 01](frozen/01_shift.png) and [subject 04](frozen/04_shift.png), one wedge generated the drawing. With the assumed origin at (256, 256), both had a proven minimum of two. Using the true origin (262, 248) returned one on the exact same bitmaps. The minimum under a wrong registration can differ from the physical count. The other four unregistered cases were inconclusive. The correct-origin generating design is independently certified on all 24 non-defect inputs at the true scale.

All six defect frames returned UNKNOWN. In each one, the saturated pixel at (17, 19) is farther than six pixels from every other foreground pixel center. Its closed three-pixel disk is disconnected from the rest of the disk union. A continuous curve inside that union cannot cover both groups within three pixels. The replay checks this separately from the solver. A single saturated pixel can also change the contrast threshold.

## Method

The [catalog-informed project example](../../realistic_yes_2026_11_18/README.md) motivates index 1.51509, angle 3°53′ with independent ±29 arcsecond variation and nominal gaps 6–10 mm. The models use 105–125 mm screen distance, centered normal launch, three 3 mm slots with inactive flat glass, and an 80 s common cycle. Fastest magnitude is 22.5°/s. There are two one-wedge circles, two pairs and two triples. Relative turns are compared up to slot reordering and simultaneous reversal. This small set deliberately stays within five turns and uses a complete period. Real sensors, tilt, missing arcs and unbounded turn counts are outside this test.

The renderer uses independent 3D plane intersections and refraction, 16,385 positions, 0.07 mm per pixel and an eight-subpixel stroke at 3× supersampling. The optical path is rendered with uniform line weight. It does not model integration over dwell time. The camera proxy combines a spatial gain field and background gradient with Gaussian blur of 0.85 px standard deviation, Poisson shot noise at four counts per grayscale level and Gaussian read noise of 2.5 levels. The displaced condition translates that frame by (+6, −8) pixels. The light trace stays within the frame. Solver and protocol fingerprints were written before the first prediction. The replay checks these hashes, reproduces the bitmaps, replays each claimed bound and cross-checks each working design with an independent numerical forward implementation at 8,192 times. Continuous coverage follows from the directed certificate.

## Separate diagnostics after scoring

Removing a bright pixel with no other foreground pixel in its 3 × 3 neighborhood, replacing it by the median background and recomputing the threshold restored exactly the original noisy foreground in six of six defect cases. The original proofs then replayed. This changes the target and assumes isolated detections are defects.

A separate algebraic circle fit, attempted on all six shifted frames without labels, proposed an optical origin. For the two circles the estimates were (262.006, 248.004) and (261.986, 248.005). Both yielded verified one-wedge scans. The four remaining cases rejected a circle at the proposed origin. This is a specific check for circles, with no general solution for unknown registration.

## Reproduce from the Wedge root

~~~powershell
$m = "research.full18.realistic_shape_2026_12_22.camera"
python -B -m "$m.run"
python -B -m "$m.diagnostics"
~~~

To conduct a fresh run, supply a new folder.

~~~powershell
python -B -m "$m.run" --predict "research/full18/realistic_shape_2026_12_22/camera/new_run"
python -B -m "$m.run" --check "research/full18/realistic_shape_2026_12_22/camera/new_run"
~~~
