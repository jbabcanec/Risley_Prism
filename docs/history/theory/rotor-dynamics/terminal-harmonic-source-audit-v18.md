> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/TERMINAL_HARMONIC_SOURCE_INDEPENDENT_AUDIT_V18_2026_09_27.md)

# Independent audit of the v18 original-source terminal harmonic gate

The source and mathematical review found no correctness defect. The source
compiler binds the actual flat-reference rows, exact clock, unit terminal
rotor and formal targets. The numerical source API was reviewed statically
and never executed. All numerical checks use free generic expressions or
scalar chart inequalities; source checks compile only a four-sample symbolic
graph. The author already covers full200 symbolic compilation, which this
audit does not duplicate.

## Coordinate, sign and qualification checks

The original terminal coordinate is a tangent, not a sine amplitude.
For \(t\ge0\), the squared amplitude \(t^2/(1+t^2)\) is increasing because

\[
 \frac{u^2}{1+u^2}-\frac{t^2}{1+t^2}
 =\frac{(u-t)(u+t)}{(1+t^2)(1+u^2)}.
\]

The two squared inequalities in `sine_amplitude_covers_tangent` therefore
enclose the complete chart image, with the correct reversal of negative
interval endpoints. Closed positive and negative sectors both retain zero.
A crossing interval cannot pass either unsplit sector; both closed
intersections are required for coverage. An amplitude lower bound above zero
cannot be imposed on a zero-containing tangent interval. The exact tan15
comparison also checks \(v<2\), excluding the false branch that squaring
\(2-v\) alone would introduce.

The future source API first reconstructs the caller's source and confines all
eighteen intervals to its actual bounds. It then checks all three wedge
intersections and the terminal amplitude enclosure, and binds exactly the
paired actual sample/axis targets. Every target uses its own original axis
RMS allowance and the source's original sample count. The nonnegative slack
test is done before squaring. The bound uses the cell's distance lower
endpoint, so it covers every candidate distance. These are implications for
compatible candidates; they do not establish unconditional output bounds,
physical existence, or coverage outside the fifteen-degree intersection.

## Correlation, noise and affine corners

The compiled correlation is unpolarized:
\(C=\sum_k[u_{kx}(y_{kx}-F_{0kx})+u_{ky}(y_{ky}-F_{0ky})]\).
The gap compiler applies the amplitude sector sign exactly once. Its weights
depend only on the original terminal phase and speed chart, and have no
amplitude division. The reference outputs exclude terminal speed, phase and
wedge while retaining terminal glass. The original input \(a_3\) remains in
the candidate even though it is absent from the correlation's ancestors.

For each selected sample the two squared unit components sum to one.
The total coordinate-error norm is at most
\(\sqrt{N(\eta_x^2+\eta_y^2)}\), hence the stated correlation error radius
\(\sqrt{Nm(\eta_x^2+\eta_y^2)}\) is valid. It is a conservative consequence
of the separate budgets, not an allocation of the entire RMS allowance to
every row. The source binds both axes at each selected sample, even when the
caller selects samples in a nonchronological order.

The sharper endpoint constants are \(8337/88000\) and 6. Their physical
proof belongs to the independently reviewed reverse-flattening theorem.
For fixed remaining inputs, both gaps are affine in the same four hardware
coordinates; the code verifies this algebraically and completes all sixteen
corners of each admitted variant. Exact amplitude elimination uses the
lower amplitude endpoint in the lower gap and the upper endpoint in the
upper gap, relying on strictly positive distance. A nonpositive gap, a strict
noise equality, no completed variant, or a domain/cap failure cannot exclude.
The original source prefix survives collection and corner substitution,
including domains of canceled operations.

## Distinct evidence and scope

The independent generic fixture tests the upper gap, unlike the author's
constant lower-gap example. Its correlation contains every affine coordinate,
a shared radical cancellation, and a remaining nonlinear squared term. The
collected whole-cell upper-gap minimum is exactly 2. An independent 405-point
exact product check confirms the lower bound; the two-axis noise radius 1
excludes, while radius 2 preserves equality. All completed variants have
sixteen corners. Other tests cover nonaffine refusal, zero amplitudes in both
sectors, source-domain failures and typed replay corruption.

The symbolic source audit uses sample selection `(3,0)` from an original
four-sample source. It checks the exact caller order, paired axes, four formal
target inputs, all eighteen physical inputs, retained source prefix, and
structural rotor/reference dependencies. Reordered sample context, altered
axis weight nodes, changed clocks and Boolean/integer substitutions are
rejected by fresh source replay. Numerical optical evaluators, derivative
paths, source certificate entrypoints and observation constructors are patched
to raise throughout this portion of the audit.

No author or frozen file was edited. The final report binds both current
author modules, note, control and author report. There is still no executed
optical exclusion, useful global-confinement result, complete native-prior
coverage, or full18 reconstruction demonstrated by these checks.
