# Fixed-ratio follow-up on D3, D4 and T4

[Original experiment](README.md) · [Script](fixed.py) · [Interval receipts and settings](fixed_ratios.json)

All three original 5% misses improved in worst distance. **None met the unchanged allowance.** These trials used the published ratios after seeing the blind results. The [blind scores](scores.csv) remain unchanged. Every foreground pixel, original pitch and origin was retained. The input hash check binds the original mask together with its original proposal and score precision.

| Panel | Fixed ratio | Threshold, px (approx.) | Original H upper, px | Best new H, px | Best model ID |
|---|---:|---:|---:|---:|---|
| D3 | +8 | 8.0112 | 24.240 | 13.0530–13.0692 | D3 / steep |
| D4 | −8 | 7.9506 | 22.856 | 11.6040–11.6200 | D4 / steep |
| T4 | −10 | 12.5176 | 25.552 | 19.0742–19.1209 | T4 / steep |

The objective was the larger of the two directed maximum distances, H. Improving that objective can increase typical errors. For example, T4 point RMS rose from at most 2.825 px to 7.6370–7.6838 px. The [continuous optical verifier](../../geometric_inverse_2026_12_22/field.md) checks every reported candidate. The full-curve lower endpoints in the table exclude those candidates at the stated allowance.

## What changed

| Model ID | D3 H upper, px | D4 H upper, px | T4 H upper, px |
|---|---:|---:|---:|
| shared_translation_only | — | — | 26.540 |
| shared_refined | — | — | 22.317 |
| mask_refined | 13.962 | 12.337 | 19.670 |
| steep | 13.070 | 11.620 | 19.121 |

The first row retains the calibrated Thorlabs design and registered rates and adjusts translation only. The second starts from those settings but releases the two wedge tangents, phases, launch direction, beam offset and registration. This changes the design, so the second row makes no claim of a joint fit across the four panels.

The mask starts use the blind settings on D3 and T4. The D4 start uses the correct-ratio D4c design as an initializer only. Every D4 residual is evaluated on original D4. The steep variant resets the screen distance to 20 model mm, the gap to 5 model mm and the initial tangents to 0.29, with indices chosen to approximately preserve the first-order kicks at the screen. Both motor orders were tried and the smaller sampled maximum advanced to the exact check. The original order won on each panel. In every refinement the rates stayed fixed, including their signs. Translation was free. Trials near the limits of the beam prior are model proposals only.

Each iteration linearizes the maximum errors against nearest pixels and nearest curve chords using the analytic coupled Snell Jacobian, retains extreme residuals by arc and sign, and solves a bounded local minimax problem. Only the final interval score establishes the distance. There is no global optimizer bound for the tilted or displaced model.

## A stronger exclusion for D3 and D4

For centered axial input and a complete two-active cycle with relative rate m, advancing the slow phase by one over |m−1| turns rotates the whole output by the same angle. The image is invariant under that rotation about some center c. Any translation moves c. The following test covers all possible translations, regardless of the optical parameters.

Suppose an invariant curve is within two-way distance e of the pixel set P. For every pixel p, choose a curve point within e. Rotate both points by any symmetry power about c. The rotated curve point is within e of a pixel. Consequently each rotated p lies within 2e of P. Also, the orbit of a curve point averages to c. This bounds the distance from c to the origin by the outer pixel radius plus e.

For D3 and D4 the initial center square [−180,180]² px covers this bound. The script recursively divides that square into four equal parts. A floating nearest-neighbor query picks a candidate pixel and rotation for each box. With 96-bit outward rotations, the interval calculation encloses the rotated pixel for **every center in the box**. Rounding that rectangle out to 0.0001 px, the script computes the minimum squared distance to all target pixels in integers. A strict lower bound above (2e)² rules out the box. The comparison uses (2e)² equal to the squared outer radius divided by 100.

All boxes were excluded in 73 leaves for D3 (order seven) and 79 for D4 (order nine), with maximum depth eight. Thus no translated invariant curve of the prescribed symmetry fits either original mask at 5%. This includes centered axial complete cycles of those ratios. Partial windows, nonaxial or displaced launch, and T4 remain open. No inference about the quality of the original bench follows from these mask obstructions.

## Verification

From the Wedge root run

~~~powershell
python -B research/full18/direct_inverse_2026_12_22/field_replay/fixed.py
~~~

Add --search to repeat the floating proposals before checking them. The default checks all stored settings, masks, continuous scores and the two translated-center exclusions. Original receipts are read only.
