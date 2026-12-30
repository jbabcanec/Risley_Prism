> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COUPLED_PROFILE_TRANSPORT_INDEPENDENT_AUDIT_V20_2026_09_27.md)

# Independent audit of whole-cell coupled-profile transport

September 27, 2026. The reviewed module is
`risley_lattice/coupled_profile_transport_v20_2026_09_27.py`, with its matching
author proof and control report. This audit changes none of those files.
Only unrelated generic expressions, row values and rational algebra are
executed. No actual optical source, physical rotor, observation or numerical
optical operation is used.

## Mathematical check

For every declared row inequality

\[
 A_lF+G_lB+C_l(q)x\le b_l(q),\qquad x\in K,
\]

nonnegative fixed multipliers with \(\sum_l\alpha_lG_l=0\) give

\[
 (\sum_l\alpha_lA_l)F\le
 \max_{v\in\operatorname{vertices}(K)}
 \sum_l\alpha_l[b_l(q)-C_l(q)v].
\]

This is valid without feasibility, optimizer optimality, rank or Slater
premises. The four bounded products need no cancellation; only the two
free baselines do. The module checks this cancellation exactly rather than
bounding a nonzero coefficient of a free variable.

The sixteen endpoint images cover the common-distance product polytope,
including its degenerate faces. Each complete corner expression is enclosed
over the same nonlinear cell and with the same multipliers. Taking the
largest upper endpoint is therefore valid. Original constraints linking
the products and nonlinear coordinates may be relaxed by this Cartesian
construction, which only weakens an exclusion test.

With \(\lambda=\sum_l\alpha_lA_l\), the error support is
\(\sqrt{N\eta_x^2\|\lambda_x\|_2^2}
+\sqrt{N\eta_y^2\|\lambda_y\|_2^2}\). The code combines repeated row
weights before this calculation, uses the supplied original sample count,
keeps both axis budgets separate, and requires a strict signed radical
comparison. Equality does not exclude. A zero row functional can still
detect inconsistent declared inequalities when their support upper is
negative; it does not create a noise-based existence or exclusion claim.

The proof's conditional finite-cover statement is also correct: for one
fixed multiplier vector the support is a finite maximum of continuous
corner functions. A strict gap persists locally, and compactness supplies a
finite subcover if every point has such a gap. This needs valid inequalities
throughout the tested class and continuous coefficient functions. Converting
that cover into successful interval certificates additionally needs a
convergent domain-safe enclosure scheme. The note explicitly preserves
these missing premises and makes no practical runtime or optical gap claim.

## Direct composition with the coupled-profile implementation

The independent control constructs a four-row, two-axis fixed-feature
problem with signed features, nonzero product coefficients and both nonzero
noise allowances. It translates **every actual inequality dictionary** from
`coupled_profile_problem` into constant DAG outputs, preserving the exact
row and baseline blocks. Its exact dual is
\(\lambda=(1,-1,2,-2)\), the combined product coefficient is
\((0,4,-4,-8)\), and the common-product support is \(6\).

The values give pairing \(11\). The separate squared noise supports are
\(1/4\) and \(4\), so the strict gap is independently verified. The
transport reproduces the original profile certificate's support, weights,
noise and verdict exactly. The generic baseline variables remain free;
their cancellation is part of the proof, not a supplied bound.

A second composition changes one right-hand side to \(q^2\), retaining
all other inequality blocks. Its exact support is \(6+q^2\). The cell
\([-1,1]\) still excludes, while \([-2,2]\) correctly remains unresolved.
An independent finite rational grid checks every product corner directly;
the theorem, not that grid, supplies the whole-cell guarantee.

## Replay, domains and limitations

The control additionally challenges foreign data, axes, row identities,
product domains, multipliers, right-hand-side associations and nonlinear
input boxes. Typed digest replay rejects Boolean/rational aliases, missing
corners and invented source-provenance flags. Incomplete compilation and
arithmetic caps yield unresolved. Original invalid square-root and reciprocal
domains remain active even when their selected coefficient is multiplied by
zero. Singleton products and all-zero multipliers are retained.

No mathematical or implementation defect was found. Natural interval
evaluation can still lose algebraic cancellation inside a complete corner
expression; the implementation is sound without claiming optimal bounds.
The generic module verifies its declared expression/inequality context,
not whether those inequalities describe an optical system. All optical
source-binding, physical feasibility and full18 recovery flags therefore
remain false. A future source adapter must establish the actual row
premises and coordinate/noise association before reusing this gate.
