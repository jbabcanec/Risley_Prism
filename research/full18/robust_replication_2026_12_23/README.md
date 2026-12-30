# Wedge count and guaranteed reproduction

**The count is the fewest active wedges capable of drawing the observed shape at a given tolerance.** The same perfectly timed circle can come from one, two or three. [Count.md](Count.md) gives the exact example, the algorithm and its limits. [Guarantee.md](Guarantee.md) proves the new three-prism construction. [Summary.csv](Summary.csv) contains all original masks and their exact geometric thresholds.

## Results on the original masks

| Question | Finding |
|---|---|
| Can one active wedge fit at 5% of the outer radius? | Excluded on all 12 by strict convexity |
| Is the minimum exactly two at 5%? | Proven on 10 of 12. Nine have constant-rate witnesses. D3 uses programmed speed variation. |
| What about D4 and T4? | Two or three on the original masks. Two on the separately adjusted masks. |
| Can the same optics reproduce all 12 at 5%? | Yes. One fixed three-wedge design with separate controls passes 12/12. The largest certified upper bound is 4.755%. |
| Can the same optics meet three pixels? | Yes on nine. The largest of their certified upper bounds is 2.856 pixels. The remaining three are impossible for any continuous single spot under this metric. |

The minimum comparison allows different hardware in the December prior and signed speeds within 20% of each moving motor's own mean. The duration is free. The three-prism programs use equal forward means and a different trajectory for each drawing. A one-active exclusion and a feasible two-active witness at the same tolerance suffice independently of how large the search space is. A three-active witness alone cannot settle necessity. The complete general gap algorithm for arbitrary constant rates has a potentially prohibitive runtime. The programmable count theorem assumes a finite menu of mean directions.

These are computations on stored coordinates from three publications. They preserve every point in each original mask and the earlier image scales. The nine tighter programs and twelve 5% programs are separate. At one turn per second, scans take 11–78 seconds and 24–292 seconds respectively. Other timing and absolute tracking requirements need a separate check. The tests establish shape reproduction in a calibrated ideal model. They do not recover the authors' hardware, brightness, exposure timings, speed ratios or measured spot RMS. The earlier Thorlabs RMS estimate is unchanged. No bench tests were performed.

## Why three pixels sometimes fails

The exact geometric threshold is half the longest edge of a minimum spanning tree through the target. A beam must pass between separated components. If the required connection is longer than twice the allowance, part of the route necessarily leaves the permitted region. A blanked beam or a score based only on exposure samples changes the problem.

| Original | Components at three pixels | Smallest possible ideal error |
|---|---|---|
| D2 | 4,071 + 12 | √37 / 2 ≈ 3.04138 px |
| S3 | 9,961 + 929 | √17 ≈ 4.12311 px |
| S4 | 17,922 + 26 | √17 ≈ 4.12311 px |

Within an 8 mm radius, every connected finite graph at twice the allowance has a constructive solution with one fixed design. Every compact connected drawing has a solution to any positive tolerance. The numerical command generator reserves additional room for rounding, interpolation and smoothing. The ideal control theorem holds even at the exact geometric threshold.

## Evidence

* [Count certificates](panel_counts.csv) combine the earlier [two-active full-cycle fits](../direct_inverse_2026_12_22/field_replay/Reconstruction.md) with independent geometric lower bounds. A blank upper count means that particular search did not supply a two-active witness. The [5% programs](field_drive.csv) supply the missing upper bounds of three.
* [Three-pixel programs](field_drive_3px.csv) and [5% programs](field_drive.csv) record the certified bounds and SHA-256 digests of uncompressed integer command files. Each verifier rechecks every target, including any point omitted as a redundant waypoint. The whole trajectory between knots is covered by inequalities.
* [Lean source](UniversalFit.lean) and [verification log](UniversalFit.log) cover 26 geometric, noise and finite-search results. [Optical intervals](certificate.py), the [controller proof](Guarantee.md) and the [count arguments](Count.md) have separate verification scopes. There is no end-to-end Lean verification of the physical controller or count code.
* An independent sampled [3D vector tracer](crosscheck.py) recomputes mask components, motor commands and optical paths. Its 495,312 samples on the 5% runs and 2,633,555 samples on the tighter runs support the interval checks. The sampled maxima were 3.2391% and 2.0000 pixels. Sampling by itself cannot certify the continuous trajectory.
* [Obstructions.md](Obstructions.md) shows why even an excellent fit need not identify a signed speed ratio. [The constant-speed API](constant/README.md) documents exact, gap and unresolved answers.

## Reproduce

Run from this directory in the Wedge tree or the unpacked archive, with Python 3.11. The two command replays use the standard library. Leave Python assertions enabled. NumPy and SciPy are needed for generation and independent checks. For Lean use version 4.33.0 with a matching built Mathlib tree. The local verifier can also use a compatible local build or intact Mathlib cache.

~~~powershell
python -B certificate.py
python -B -S field_drive.py replay
python -B -S field_drive.py replay --three-px
python -B crosscheck.py
python -B crosscheck.py --three-px
python -B panel_counts.py
python -B summary.py
python -B -m unittest test_drive test_circulation constant.test_count constant.test_bracket
python -B verify_universal.py --mathlib-root PATH_TO_MATHLIB_PROJECT
~~~

Use the following input format to compile a new scan. Coordinates are registered millimetres inside the 8 mm disk. In this example 0.10 mm is reserved for the waypoint graph and 0.02 mm for the digital controller. A successful replay gives the actual certified upper bound. Command files store two integers per knot in units of 10⁻¹² of the half-angle tangent offset. The third offset is the negative sum of the first two. Use the supplied angles function for a numerical preview.

~~~json
{"points_mm":[[0,0],[0.2,0],[0.2,0.2]],"epsilon_mm":0.10,"reserve_mm":0.02}
~~~

~~~powershell
python -B drive.py input.json scan.json
python -B -S drive.py input.json scan.json --replay
~~~

A failed compilation is inconclusive unless the graph is disconnected at the **full** allowed tolerance. An out-of-field target exceeds this one design's guarantee. A motor program is a mathematical reference signal, with no device driver or authorization to actuate hardware.
