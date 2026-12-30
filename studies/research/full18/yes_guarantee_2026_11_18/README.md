# Finding a compatible scanner over a full-turn stock range

A timed workpiece gives a position and an inclusive tolerance at each exposure. The solver returns an executable scanner description in native angle coordinates. One scanner must pass every original observation and all six sampled face apertures. It can differ from the hardware that made the pattern. The fast search can miss. The complete command decides the same physical question, including exact contact, with unbounded practical running time. [Manuscript source](manuscript.tex) · [PDF](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/output/pdf/stock-scanner-feasibility.pdf)

## What the range covers

| Quantity | Permitted settings |
|---|---|
| Active wedges | Two with the plane-parallel plate in any slot, or three active wedges |
| Physical wedge angle and index | PS810 nominal 3°53′ with independent ±30″ tolerances, N-BK7 index fixed at 1.51509 at 632.8 nm |
| Motor rates | Independently chosen in ±25°/s for the pair, ±720°/s for the triple, including stopped and co-rotating stages |
| Orientation | One full turn per rotor, including the chart seams |
| Source and geometry | Launch angle ±25° per component, source offset ±5 mm, common gap 2–15 mm, screen distance 50–200 mm |
| Aperture | Circular face-plane radius 10.04 mm at each of six interfaces, including the tilted-face height contribution |
| Workpiece | Any finite number of exact rational times and coordinates, including repeated timestamps, irregular schedules and zero tolerance |

Lengths use millimetres. The three ordered simulated elements each have a flat entrance, 3 mm axial thickness and a source 6 mm before the first face. The catalog lens thickness and the face orientation of the published Thorlabs demonstration differ from this model. The index, speeds and tolerances describe two named hardware profiles. Beam footprint, alignment, runout, inter-exposure aperture clearance and measured manufacturing performance require additional specifications. The underlying 18-unknown coupled inverse and its original native prior have a separate entry point. [Catalog references and physical differences](../realistic_yes_2026_11_18/hardware.md) · [Full18 research](../README.md)

## Commands

From the repository root, these commands find and independently replay a scanner on a 257-spot input. The input contains the observations. The solver receives no generating scanner.

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/realistic_yes_2026_11_18/three_wedges_workpiece.json --stock-profile triple --yes-only --output decision.json
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/realistic_yes_2026_11_18/three_wedges_workpiece.json --stock-profile triple --verify decision.json
~~~

Use `--stock-profile pair` for the slow two-wedge hardware. The public workpiece command with a stock profile and no mode continues a fast miss to exact YES/NO proof enumeration. `--yes-only` stops after finite proposals and reports `NO_WITNESS_FOUND` on a miss. This status says only that the fast search found no certified scanner. A `NO` requires replayable exclusion evidence. `--bound 0.001` computes the size of a guaranteed cover for a promised 1 µm screen margin. `--cover 0.001` searches this cover after the fast proposals. `--max-nodes` optionally caps that search. `--exact-equalities` also permits expensive exact geometry elimination during proposal fitting. Python with NumPy/SciPy supports numerical discovery. Algebraic and rational LP paths use the repository's isolated exact arithmetic installation.

For a point chart, the wedge normal is the signed slope times the unit vector with angle
`2 atan(p_j) + 40 (t − phase_origin_s) atan(v_j)`. Its physical speed is `20 atan(v_j)/π` Hz. Missing phase origin means zero seconds. A negative wedge slope adds half a turn to the mounting orientation of the physical wedge. `tx,ty` are source slopes, `bx,by,g,d` are millimetres. Keep the exact chart or defining equations in the receipt for replay. Rounding a display value can matter at a closed band edge.

An implicit geometry receipt gives the optics, rational free settings and one to four independent equations for the remaining settings. A determinant interval excluding zero proves that those equations define the geometry exactly. The receipt also gives intervals for the resulting millimetre settings, so the scanner can be evaluated to the needed precision. This path handles workpieces pinning both screen coordinates to a point even when the geometry has no convenient decimal representation. [Implicit scanner and independent replay](implicit_geometry.py)

## Why the search improves

1. **The four geometry variables can be solved together for every reading.** Once the directions are fixed, tracing the ray gives affine expressions in two source offsets, the gap and the screen distance. Every screen band becomes two linear inequalities. Every aperture is a convex norm bound in the same four variables. Rotors can have equal rates without affecting this result. A fast fit supplies a proposal. Rational interval enclosures or exact active equations supply the certificate. [Geometry fitter and equality projection](geometry_witness.py)
2. **Aperture tangency can be removed whenever the screen has any spare tolerance.** For every allowed choice of optics a reference geometry keeps the ray within 7.691 mm of every face center at all phases. Moving a small fraction toward that geometry creates positive aperture clearance. The change in the screen pattern is bounded explicitly. This proves that screen margin alone suffices for a finite search. [Range and continuation bounds](range_bound.py)
3. **Whole regions can be discarded safely.** At a representative optical setting enlarge the screen bands by the maximum possible motion across the region. If even the relaxed four-variable geometry problem is infeasible, all optical grid representatives there can be skipped. The final rational solve has explicit bounds for coefficient rounding and aperture approximation. Precision increases until those bounds hold, even at a losing grid point. [Cover search and precision criterion](stock_search.py)
4. **Closed contacts require their own arithmetic.** Two 10 µm readings may intersect at exactly 0.300 mm. No outward interval with binary endpoints fits into that singleton at any precision. The solver retains rational intersections, checks exact optical identities, and can solve equalities in geometry. Rows that need finer arithmetic can be replayed individually. Other workpieces have positive slack too small for any chosen fixed precision, even with distinct times. [Counterfamilies and lower bounds](obstructions.md) · [Stock verifier](stock.py)
5. **The number of exposures need not increase the dimension of the mathematical search.** Fix the number of slots, eliminate each row's internal rays once as a template, and encode the rotation on a common rational clock. The mathematical decision then uses 12 global variables for the pair or 15 for the triple. The unrestricted model uses 18 at its native phase origin. The degree grows with the tick count and common denominator. This gives a polynomial bound in the number of samples *and the numerical clock size* at fixed dimension. The code implements the clock formulas and a separate complete proof search. A production implementation of the reduced sign-condition sampler remains open. [Clock construction](clock_chart.py) · [Decision theorem and proof](manuscript.tex)

## Practical limits and checks

The relevant margin is the requested tolerance minus the smallest attainable worst-coordinate error. A tolerance of 10 µm can leave zero margin. Even at a **full 10 µm positive margin**, the proved aperture-aware cover of one triple orientation chart with timestamps within ±120 s of their center has approximately **3.53 × 10⁷²** grid points before pruning. This is a sufficient count for this method. It gives no lower bound on other methods. The exact graph handles zero margin, but the project has no useful uniform runtime for all feasible records on either profile.

The tests below exercise the global inequalities, arbitrary-clock identities, exact contacts, aperture boundaries, fixed-geometry projection, blind discovery and rejection of altered receipts. The stress sweep narrows the intersection of opposite observation bands around a moving stock scan while keeping ε fixed. It independently verifies a feasible source at each width and withholds that scanner from discovery. Historical catalog-study timing tables refer to earlier search code and a different phase prior.

**November 18 baseline.** Keeping a three-wedge scanner, 43 exposure times, two observations per exposure and a 1 µm effective band halfwidth, the original fast route passed with a 6.3 s span and a 630 s span. With a span of 18,900 s it missed. The three interleaved exposure sequences identify a rate modulo 1/1350 Hz within each sequence. Multiple in-range rates fit that evidence closely. This search ranked 54 combinations of rate candidates and retained at most three from that stage. It tried 36 scanner charts in total. A separately saved scanner passes the same workpiece. The 11-width co-rotating pair sweep passed from 10⁻³ through 10⁻⁹⁶ mm with higher-precision corrections. The first experiment tests frequency discovery and the second tests numerical refinement. [Sparse-clock workpiece](sparse_clock_workpiece.json) · [Verified scanner](sparse_clock_witness.json) · [Reproducible sweeps](full_phase_checks.py)

The November 19 phase fit recovers the 18,900 s workpiece directly. The first command now finds a scanner blind. The second verifies the new receipt. The sparse part of `full_phase_checks.py --stress` still runs the older proposal algorithm for comparison. [Clock theory, current limits and reproduction](../clock_recovery_2026_11_19/README.md)

~~~powershell
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/yes_guarantee_2026_11_18/sparse_clock_workpiece.json --stock-profile triple --yes-only
python -B research/full18/feasibility_2026_11_18/solve_workpiece.py research/full18/yes_guarantee_2026_11_18/sparse_clock_workpiece.json --stock-profile triple --verify research/full18/clock_recovery_2026_11_19/recovered_sparse.json
~~~

~~~powershell
python -S -B research/full18/yes_guarantee_2026_11_18/range_checks.py
python -B research/full18/yes_guarantee_2026_11_18/geometry_checks.py
python -B research/full18/yes_guarantee_2026_11_18/mixed_checks.py
python -B research/full18/yes_guarantee_2026_11_18/implicit_checks.py
python -B research/full18/yes_guarantee_2026_11_18/stock_checks.py
python -B research/full18/yes_guarantee_2026_11_18/full_phase_checks.py
python -B research/full18/yes_guarantee_2026_11_18/full_phase_checks.py --stress
~~~
