# Timed inversion with unknown prism dimensions

**December 25, 2026.** Give the solver measured transverse coordinates in millimeters and times in seconds. The free fit requires no launch distance, thickness, gap, screen distance or offset. It starts the ray at the first entrance. The current routine needs either the fourteen directional settings or starting estimates and search intervals for them.

~~~sh
python -B research/full18/solve_scan.py geometry research/full18/geometry_2026_12_25/example.json
~~~

The [input](example.json) and [saved numerical result](example_result.json) exercise all fourteen directional variables. The [earlier certified solver](../realizability_2026_12_22/engine/README.md) retains its original receipt format and reference geometry. Its witnesses and exclusions concern that narrower class.

## Input

Use the keys in the example. Each row of observations gives the calibrated x and y coordinates at the corresponding time. The tolerance epsilon_mm limits the absolute error of each scalar coordinate. Use a positive numerical tolerance for floating-point inputs.

| Key | Meaning |
|---|---|
| directions | Fourteen numbers in beam order. Three signed rates in Hz, three nonnegative wedge magnitudes in radians, three thick-side phases in radians, three relative refractive indices and two launch tilts in radians. |
| direction_bounds | Optional fourteen pairs of lower and upper limits in the same order. Omit for fixed directions. An equal pair fixes just that entry. |
| launch_distance | Optional reporting distance upstream of the first entrance in mm. Omit to report offsets at the entrance. |
| thicknesses | Omit or set to "free" to vary all three. Use "common" for one shared unknown, a positive number for known common thickness, or a three-element array for known unequal thicknesses. |
| bounds_mm | Optional intervals keyed by bx, by, g, d, h1, h2, h3. An equal pair fixes a measured quantity. Offset bounds refer to the selected reporting plane. |
| max_nfev | Optional budget for the local direction search, normally 300 function evaluations. |

For a forward calculation, supply action "trace", times, thicknesses as a triple, optional launch_distance, and parameters in the 18-entry order defined in [model.py](model.py). The additional four quantities enter after the indices as screen distance and gap, then after the two tilts as the x and y offsets. Air has unit index. Both gaps have the same width. The screen and all entrance planes are normal to the nominal axis. Transmission and forward travel are tested at every supplied instant. Aperture, inter-exposure clearance, transit time and motor dynamics are outside this model.

## What the screen can identify

The incident beam has slope $s_0$. Its first entrance position is $p_0=b+L_0s_0$. Let $r_1$ be its transverse slope in the first glass. The first transverse exit point solves

$$
(I-r_1u_1^\top)x_1=w,\qquad w=p_0+h_1r_1.
$$

At fixed directions and remaining lengths the time-varying exit slope $u_1$ multiplies the same $w$ at every instant. Any positive first thickness satisfying $h_1+u_1(t_k)\cdot x_1(t_k)>0$ at all supplied times gives the very same spots with $b=w-h_1r_1-L_0s_0$, subject to any offset or thickness bounds. Changing the first thickness translates the later vertices and screen together along the axis. Independent knowledge of an absolute axial position can change the question.

For three independently unknown thicknesses the raw parameter count is 21. Removing the demonstrated first-thickness freedom leaves 20 coordinates. This count alone gives no uniqueness result. One unknown common thickness gives 19 parameters and couples all stages. Prescribed thicknesses leave the usual 18. The [timing proofs](../finite_2026_12_24/README.md) concern the reference case. Known common thicknesses admit a change of scale with matching data and prior bounds. [Possible extensions for unequal known thicknesses](unequal_thickness_notes.md) remain under investigation.

## Reading a result

The [inverse](inverse.py) eliminates the linear coordinates during local least squares. It then tests all seven lengths in a linear program with a common slack on the physical inequalities. The final settings must pass a fresh evaluation of the forward equations, nominal length bounds, strictly positive axial travel and the requested residual threshold.

- **NUMERICAL_FIT** gives a floating-point witness. The representative_mm block contains one choice of lengths. In free mode equivalent_settings reports the interval for the first thickness, its endpoint conventions and the offset formula for that family. A null upper endpoint means unbounded above. The family holds the other fitted settings fixed. Further solutions may exist.
- **UNRESOLVED** leaves existence open. The directional refinement is local and can miss a solution. The geometry routine supplies no certified exclusion.

## Reproducible experiment

The example has 80 noiseless positions at 1,024 samples/s. The generating rates are 105, −147 and 71 Hz. The three thicknesses are 1.7, 4.6 and 2.4 mm. The two equal gaps are 8.3 mm and the screen distance is 114 mm. The remaining settings and generation procedure appear in [test_inverse.py](test_inverse.py). The starting values perturb all fourteen directions with seed 37. The example supplies no lengths to the inverse. It is a local synthetic test with a nearby starting point.

The free fit recovered the second and third thicknesses, gap and screen distance to within $10^{-5}$ mm. The largest screen discrepancy was below $10^{-10}$ mm. The numerical first-thickness lower endpoint was approximately 0.10905109 mm, open, with no upper limit. In the replay, first thicknesses of 1.7, 8.9 and 19 mm all met the same $10^{-7}$ mm coordinate allowance after adjusting the offsets. The chosen representative near the lower limit is one feasible setting. The common-thickness test separately recovered 4.5 mm. The tests include an inconsistent record, an independent three-dimensional Snell trace, changes of plane and scale, and all six axial travel boundaries.

Run from the repository root with NumPy and SciPy. Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 for the tests. The CLI sets these in its own process.

~~~sh
python -B -m unittest research.full18.geometry_2026_12_25.test_model research.full18.geometry_2026_12_25.test_inverse -v
~~~

[Saved test output](tests.log) records the 16 passing checks. The recorded run used NumPy 1.26.4 and SciPy 1.10.1. No historical optimizer or Lean compilation is needed for these tests.
