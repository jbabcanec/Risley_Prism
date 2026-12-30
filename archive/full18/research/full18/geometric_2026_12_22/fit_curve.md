# Fit an ordered trace with no assigned times

[Search](fit_curve.py) · [Verification](pathproof.md) · [Tests](test_fit_curve.py)

Given a sequence of points in mm, use their piecewise linear interpolation as the target. Choose a single scanner, one signed speed ratio and a strictly increasing sequence of progress values. Each segment of the target is paired in order with an entire scanner arc, with linear interpolation between corresponding parameters. The search uses no exposure times, scanner settings or file identifiers. The timing is an output.

## Procedure

1. Use the row indices as a provisional coordinate to initialize two complex tones by signed spectral pursuit. Assign the leading pair in order of increasing absolute frequency. Round the signed ratio to an integer or supply a signed fast-to-slow integer ratio with absolute value at least two. Recompute both complex amplitudes and the center jointly. Initialize two wedge tangents from the leading-order refractive kicks and the corresponding distances. The first two slots are active, the third is flat, and the indices initially equal 1.5. All subsequent fits use the coupled vector Snell equations.
2. For a proposed scanner, let \(e_i=F(t_i)-y_i\) be its screen error, \(v_i\) the instantaneous velocity, and \(J_i\) the derivative of the spot with respect to the optimized hardware coordinates. The full derivative includes the travel to each rotating exit. Each trial progress correction moves one spot by \(v_i\Delta t_i\) to first order. Back off before any adjacent times cross. The ratio of the first two rates remains fixed by default.
3. Eliminate this local progress correction. For any nonzero normal \(n_i\) perpendicular to \(v_i\), the least linearized error in the chosen norm, before imposing order, is
   \[
   \inf_{\Delta t_i}\|e_i+J_i\Delta x+v_i\Delta t_i\|
   =\frac{|n_i^\top(e_i+J_i\Delta x)|}{\|n_i\|_*}.
   \]
   Indeed the line of available errors is characterized by its scalar normal coordinate. The dual norm gives the maximum of that coordinate on the unit ball. For Euclidean distance the dual is Euclidean. For coordinate error the dual is the sum of absolute values. The maximum over the rows can therefore be reduced by a small linear program with two signed inequalities per vertex. Initial hardware increments change the two active slopes, one initial phase and two offsets. A common phase shift along the orbit is redundant with the free progress coordinate. Iterate with recentering and a line search evaluated on the physical model. A vanishing or poorly conditioned velocity can defeat the search.
4. The optional third wedge starts from zero slope. Its Cartesian slope derivatives can be obtained by evaluating the tangent derivative at initial phases separated by a quarter turn. Rotate the columns at candidate signed integer harmonics, solve a small linear program on up to 80 current worst rows, then refine the best starts on all rows. The current search tries nonzero multipliers up to three times the main absolute ratio, capped at 96, omitting the existing two. A sample of 16 evenly spaced positions per segment plus the final endpoint ranks the nonlinear trials.
5. Absorb the first progress into all three initial phases. Set the base speed to a signed power of two chosen so no absolute speed exceeds 3.5 turns/s. Rescale times inversely. The integer ratios survive decimal serialization exactly. A scanner with these rates traverses the same geometric path. Its absolute speeds have no claim to be the observed rates.

These steps are numerical proposals. The independent [interval proof](pathproof.py) must establish hardware feasibility, strict travel and the error limit everywhere on each matched arc. Failure to find such a proposal is inconclusive.

## Using the two error conventions

~~~python
from research.full18.geometric_2026_12_22.fit_curve import fit, fit_axes
from research.full18.geometric_2026_12_22.pathproof import certify, verify

x, times = fit_axes(points)
proof = certify(x, times, points, ".1", metric="axis")
assert proof and verify(x, times, points, ".1", proof, metric="axis")

x, times = fit(points)
proof = certify(x, times, points, ".1", metric="euclidean")
assert proof and verify(x, times, points, ".1", proof, metric="euclidean")
~~~

The coordinate version uses two active wedges. The Euclidean version can use three. Call `fit(points, third=False)` to restrict the Euclidean search to two. The coordinate version has an optional `relax_ratio=True` setting for adjusting the slower rate. The integer ratios in the results below were inferred from the ordered coordinates without this adjustment. No timestamp, cycle count or missed exposure location was supplied.

| Archived trace | Samples | Two active rates, coordinate fit | Three active rates, Euclidean fit |
|---|---:|---:|---:|
| Limaçon | 128 | 1, 2 | 1, 2, −4 |
| Trifolium | 128 | 1, −2 | 1, −2, 3 |
| Positive-ratio rose | 703 | 1, 10 | 1, 10, −25 |
| Negative-ratio rose | 704 | 1, −10 | 1, −10, −19 |

The entries are signed multiples of the first rate, which can itself be negative. All eight checks proved the respective 100 µm criterion on the complete interpolated paths. The third harmonic is a design choice allowed by the broader December model. It is not an inference that the original two-wedge apparatus contained a third rotating wedge.

The tests use the [archived extraction protocol](../guarantee_2026_11_30/real_scans/README.md), taking the first copy of each trace and dropping the first sixteen startup rows. There are no other row edits and no forced closure from the last point to the first. The polyline is a declared geometric target. The continuous trajectory of the measured bench between its samples is unknown. Neither exact hardware recovery nor uniqueness of any ratio follows from a successful match.

Run from the repository root with NumPy and SciPy available.

~~~powershell
python -B -m unittest research.full18.geometric_2026_12_22.test_fit_curve -v
~~~
