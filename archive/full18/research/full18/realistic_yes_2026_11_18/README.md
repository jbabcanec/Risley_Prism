# Fast YES on a catalog-informed Risley bench

Given timed screen coordinates and an error allowance, the fast search returns a scanner after its ray trace passes every coordinate band. On four synthetic benchtop workpieces with a **10 µm** per-coordinate allowance, discovery plus rigorous verification took **74–260 ms** in a warm Python process. The corresponding cold study workers took **1.20–1.41 s** to deliver the first certificate. All four returned scanners met the selected optic and motor specifications. [Timed results and exact scanner charts](study_results.json) · [Bench assumptions and manufacturer data](hardware.md)

## Starting configuration

We chose N-BK7 at 632.8 nm with index 1.51509 and a 3°53′ physical wedge angle. The catalog specifies ±30 arcseconds for the wedge and nominal 2° beam deviation. The slow pair rotates at +3.0 and −1.8 rpm. In the faster configuration three wedges rotate at +31.8, −50.4 and +70.2 rpm. The nominal common gap is 8 mm and the screen is 120 mm beyond the last exit vertex. These are simulation operating points within two documented classes of rotation stage. [Hardware guide](hardware.md)

One native length unit represents 1 mm in this study. The modeled pair includes a plane-parallel glass element in the third slot. The three-slot model assumes flat entrance faces and 3 mm axial thickness. The physical Thorlabs pair has a different face arrangement and approximately 3.86 mm axial thickness. A YES certifies this coupled model. The observations are synthetic and include exact timestamps, 1 µm quantization and bounded coordinate perturbations. [Geometry and setup](hardware.md) · [Observation generator](study.py)

## Run the included workpiece

From the repository root, use the ordinary workpiece command in YES-only mode. The second command independently replays the returned evidence.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/realistic_yes_2026_11_18/three_wedges_workpiece.json --yes-only --output decision.json
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/realistic_yes_2026_11_18/three_wedges_workpiece.json --verify decision.json
~~~

For repeated queries, the Python API **quick_yes(times, pairs, epsilon)** in **decide_workpiece.py** reuses the current process. It returns a normal verified YES receipt or **None** if this search finds no witness. The CLI gives proposal discovery five seconds by default, adjustable with **--fit-seconds**, and performs the final interval replay after receiving a chart. On a miss it returns **NO_WITNESS_FOUND** with exit code 1. The ordinary two-sided Any Refinement command also tries this proposal on eligible records. A YES-only miss leaves the full-prior feasibility question open. [Public entry point](../total_decision_2026_11_18/decide_workpiece.py)

## Why the search is fast

With small wedges, each rotor contributes an approximately circular motion to the screen spot. Its signed rotation rate appears as a frequency in the complex signal formed from the two screen coordinates. The search estimates two or three rates from the actual timestamps, uses their amplitudes to estimate spacing and distance, and corrects the settings using the coupled Snell equations. It tries nominal stock wedges and their manufacturing tolerance before allowing more general wedge angles. A flat slot is still traced as glass. The returned chart contains all eighteen settings. Only the workpiece and tolerance are supplied to discovery. [Proposal implementation](fast_yes.py)

Discovery uses bounded subsets of distinct timestamps for its initial frequency and parameter estimates. Before a YES, an outward-rounded dyadic calculation checks the native prior, strict ray conditions and every reading in its original band. The approximate circular model contributes no error allowance to this certificate. The spectral search starts at eight distinct times with positive ε. Short arcs, unresolved rotor rates, or extremely tight tolerances can still produce a miss. The constant-spot witness has its own exact check. [Timed interval verifier](../practical_2026_11_18/timed_trace.py)

## Measured development results

| Synthetic workpiece | Timed spots | Warm proposal | Warm certificate | Warm total | Cold total | Max coordinate error, rounded up |
|---|---:|---:|---:|---:|---:|---:|
| Slow matched pair | 144 | 20 ms | 54 ms | 74 ms | 1.20 s | 4.419 µm |
| Three active wedges | 257 | 28 ms | 157 ms | 185 ms | 1.25 s | 4.203 µm |
| Slow pair, perturbed parts and jitter | 183 | 29 ms | 111 ms | 140 ms | 1.30 s | 8.451 µm |
| Three wedges, perturbed parts and jitter | 319 | 52 ms | 208 ms | 260 ms | 1.41 s | 8.514 µm |

The cold measurement starts before launching an observation-only Python process and ends when its first receipt is available. The warm measurements are medians of two subsequent executions in that process with single-threaded BLAS. Input generation is outside the timings. All twelve receipts passed independent replay. These four configurations were used during development. The extra check on returned charts compared the physical wedge angle, fixed index and rotation rates with the selected hardware limits. The fast search also has a general-angle fallback, so an arbitrary later model YES needs its own parts check if stock components are required. [Reproducible study](study.py) · [Saved measurements](study_results.json)

For these four returned charts, a separate all-phase bound places the beam center within **2.335 mm** of every prism face center. This leaves at least **7.705 mm** to the conservative clear-aperture radius under the stated scale. Beam diameter, mechanical alignment, stage runout and measured hardware spot error are outside this center-ray check. [Aperture bound and replay](aperture.py)

## Six fresh workpieces with the search fixed

We fixed the solver and the sampling rule before drawing three additional pairs and three triples with seed 20261118. The draws varied signed speeds, actual wedge angles within ±29 arcseconds, phase, launch alignment, spacing, distance and recording schedule. All draws were retained. Every returned scanner passed full optical verification plus the independent wedge, glass and motor checks. The workpieces had 158–248 spots. Warm end-to-end times ranged from **104 to 269 ms**, with a **177 ms median** across the six workpieces. Cold-process times ranged from **1.32 to 1.84 s**. The largest certified coordinate error was **8.888 µm**. This is evidence for the stated bench family and tolerance. Six draws do not establish a success rate for arbitrary workpieces. [Prespecified sampling rule and all receipts](fresh_results.json)

Run the following from the repository root to regenerate the studies and replay the saved evidence.

~~~powershell
python -B research/full18/realistic_yes_2026_11_18/study.py --output local_study.json
python -B research/full18/realistic_yes_2026_11_18/study.py --prospective --output local_fresh.json
python -S -B research/full18/realistic_yes_2026_11_18/study.py --replay research/full18/realistic_yes_2026_11_18/study_results.json
python -S -B research/full18/realistic_yes_2026_11_18/study.py --replay research/full18/realistic_yes_2026_11_18/fresh_results.json
python -S -B research/full18/realistic_yes_2026_11_18/aperture.py research/full18/realistic_yes_2026_11_18/study_results.json
~~~
