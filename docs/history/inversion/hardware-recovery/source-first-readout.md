> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_FIRST_READOUT_2026_09_22.md)

# Conditional source-position errors after the wedge contraction

The two eliminated source positions have explicit error bounds for the same
candidate as the source-first three-wedge iteration. At signed wedge sines
|A_i| <= 1/80, per-axis record RMS error at most 1e-5, 128 wedge updates
with error at most 1e-12 per update, and error at most 1e-12 in each final
clipped source readout, the bounds are

    |px_hat - px_true| < 5.735e-5,
    |py_hat - py_true| < 6.961e-5,
    ||(px_hat,py_hat) - (px_true,py_true)||_2 < 9.019e-5.

These are native source-position units. The comparison fixes the seven
free hardware parameters and all rotors at their true values. This result
does not recover those remaining parameters or bound the full scan
residual. No optical record or inverse iteration was evaluated.

## Clipped affine source derivative

The source-first wedge coordinates are v_i = Gxi(0) A_i, with positive
X-axis zero-source gains. For either chosen axis, the fitted DC is

    P0 F(A,p) = B(A) + S(A) p,       S(A) >= m > 0.

Its physical readout at target DC b is

    p(v,b) = clip((b-B(A))/S(A), -5, 5).

On an unclipped piece, differentiation of the DC equation gives

    D_v p = -(P0 R_A / Gx(0))/S,
    D_b p = 1/S,

where R = F-P1. The leading rotor terms vanish under the DC extractor.
The derivatives vanish almost everywhere in the interiors of clipped
pieces. The continuous clipped quotient is locally Lipschitz; integrating
its almost-everywhere derivative along the convex wedge rectangle gives
the global bounds. The same reasoning applies for arbitrary target b.

With the collective sampling certificate gamma = 0.72,

    L_axis = sqrt(1/gamma) * ||R_A,axis / Gx(0)||_2 / m_axis,
    K_axis = sqrt(1/gamma) / m_axis.

The Y-axis numerator must be divided by the **X-axis** gains because both
readouts use the recovered X-scaled wedge coordinates. The aggregation
checks every independent X/Y beam pair in each geometry leaf. It does not
replace those denominators with the Y gains.

If e_v bounds the error of the recovered wedge vector, eta_axis bounds the
axis's record RMS error, and mu_p bounds the final source arithmetic error,
then

    |p_hat - p_true| <= L_axis e_v + K_axis eta_axis + mu_p.

This follows by first comparing wedges at a fixed target DC and then
comparing DC targets at a fixed wedge. The true source lies in the native
prior, so its noiseless clipped affine readout equals the true source even
at a prior endpoint. Source arithmetic must return a point in [-5,5].

## Saved-cover aggregation

The control aggregates the existing complete direct-feature covers. It
recomputes only gain expressions and rational bounds from saved physical
derivative enclosures: 2,304 independent beam pairs at Amax 1/160 and
11,584 at Amax 1/80. All dependency hashes and geometry partitions are
checked. It evaluates no new physical boxes.

At Amax 1/80 the global wedge-to-source constants are

    L_x <= 0.537737840541,
    L_y <= 0.682596320366.

The exact finite wedge error is read from the sharper 128-step certificate
in `native_source_first_chart.json`, so these bounds describe that same
source-first candidate. The finite certificate's X-record RMS bound is
1e-5; this source readout additionally assumes Y-record RMS error at most
1e-5. At Amax 1/160 the bounds improve to px error below 2.594e-5, py error
below 2.894e-5, and source-vector error below 3.886e-5.

An independent read-through audit by the harmonic-physical-initialization
agent passed the clipping lemma, Y-over-X gain chain, independent beam
pairs, shared-candidate finite error, correlated X-noise comparison, and
final source arithmetic allowance. The audit scope is saved in the report.

Implementation and reproducible certificate:

- [`source_first_readout.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/source_first_readout.py)
- [`source_first_readout_control.py`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/source_first_readout_control.py)
- `source_first_readout.json` (outside the public snapshot)

The source-first contraction and finite wedge certificates remain
unchanged. Their complete prior, sampling assumptions, and execution
conditions continue to apply; see
[`SOURCE_FIRST_CONTRACTION_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SOURCE_FIRST_CONTRACTION_2026_09_22.md)
and [`NATIVE_SOURCE_FIRST_CHART_2026_09_22.md`](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/NATIVE_SOURCE_FIRST_CHART_2026_09_22.md).
