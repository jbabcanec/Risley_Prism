> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md)

# A common all-flat baseline and a shared-error reverse-path cone

The actual-model ingredient is the v18 reverse-flattening theorem. This note
binds its cone to one original all-flat baseline per axis, derives a complete
fixed-feature convex relaxation, and implements its whole-cell dual. The
original-source compiler authenticates the physical row map and builds the
analytic baseline and rotor features symbolically. **No actual optical or
rotor expression, observation, state or derivative was evaluated.** The
numerical original-feature API is implemented but remains unexecuted.

## 1. Physical hypotheses and the exact baseline

Keep all eighteen original unknowns and their physical prism order. Every row
used in the test must separately have physical wedges at most fifteen degrees
and the three half-margins \(R_i^2\ge1/2\). A direct source of this premise is
the v16 output gate; v17 order-hull inheritance can supply other rows only
when that additional source proof is actually available. These are rowwise
conditions, not a margin assertion on the whole phase torus.

`REVERSE_FLATTENING_REFERENCE_CONE_V18_2026_09_27.md` proves that flattening
faces in order 3,2,1 preserves the margins along each of those one-coordinate
paths. Consequently, with actual rotor components \(u_{kj}\), signed sine
amplitudes \(A_j\), and \(x_{kj}=dA_ju_{kj}\),

\[
 F_{ka}=B_{0a}+\sum_{j=1}^3 g_{kaj}x_{kaj},\qquad
 1/3125\le g_{kaj}\le (11/2,11/2,6)_j.                    \tag{1}
\]

The averaged gains can differ at every row. For rows directly qualified by
the v16 small-output gate the third lower bound improves to \(8337/88000\).
We use that stronger bound only with the direct qualification proof.

Let \(t_a\) be the unknown beam tangent, \(a_a=t_a/\sqrt{1+t_a^2}\), and
\(p_a\) its source position. All flat faces return the beam to direction
\(a_a\) in air. Each thickness-three plate contributes
\(3a_a/\sqrt{n_j^2-a_a^2}\), while the source-height six, two air gaps,
and terminal distance contribute \((6+2g+d)t_a\). Thus

\[
 B_{0a}=p_a+(6+2g+d)t_a+
          3a_a\sum_{j=1}^3(n_j^2-a_a^2)^{-1/2}.          \tag{2}
\]

This is one common baseline for every selected row of that axis. It remains
affine in the four shared unknowns \((d,g,p_x,p_y)\), depends on all three
glasses and the appropriate beam, and is independent of every rotor speed,
phase and wedge. The flat reference need not belong to the narrowed candidate
cell. It is a comparison function, not a candidate witness.

The theorem never compares arbitrary mixed-sign fifteen-degree candidate
rows by a jointly monotone connecting path. In particular one cannot replace
the support cost below by the seven-degree mixed-pair cost. The earlier T5
ordering results, v11 mixed cones, v16 finite monotone interpolation/shared
RMS dual, and v14/v15 common-affine corner arguments are prior work. The new
physical content is the proved fifteen-degree reverse path and the actual
common formula (2); the generic support/projection tools are elementary
applications to that new relaxation.

## 2. Exact fixed-feature relaxation

For fixed finite features, set

\[
 \ell_k=\sum_j\min(m_jx_{kj},U_jx_{kj}),\qquad
 u_k=\sum_j\max(m_jx_{kj},U_jx_{kj}).                      \tag{3}
\]

Allowing the gains independently throughout their declared box gives exactly
the interval \([\ell_k,u_k]\); this follows because a linear functional maps
a box onto its entire interval range. This relaxation asserts no optical
realizability and no common response function for arbitrary rows.

For one axis and any optional closed baseline bound \(B\in I_0\), the exact
least squared error of the row-cone relaxation is

\[
 E_* =\min_{B\in I_0}\sum_k
        \operatorname{dist}(B,[y_k-u_k,y_k-\ell_k])^2.     \tag{4}
\]

If \(I_0=\mathbb R\), a minimizer lies between the least left endpoint and
greatest right endpoint. The objective is convex and piecewise quadratic.
The implementation sorts all interval endpoints and the baseline endpoints;
on each open segment it also tests the mean of the active endpoints if that
mean belongs to the segment. These finitely many rational candidates include
a minimizer, even with zero-width intervals and a flat minimum. No numerical
optimizer or strict convexity assumption is used.

Let \(f_*\) be the fitted row vector and \(\lambda=y-f_*\). The exact support
of \(\mathcal C=I_0\mathbf1+\prod_k[\ell_k,u_k]\) is

\[
 h_{\mathcal C}(\lambda)=h_{I_0}(\sum_k\lambda_k)
                  +\sum_k\max(\lambda_k\ell_k,\lambda_ku_k).
\]

At the projection,
\(\lambda\cdot y-h_{\mathcal C}(\lambda)=\|\lambda\|^2=E_*\).
For an unbounded baseline the exact projection has \(\sum\lambda_k=0\);
at a finite baseline endpoint the corresponding support endpoint is retained.
These identities are checked in exact arithmetic. Thus \(E_*\le N\eta^2\)
is necessary and sufficient for the **finite relaxed** per-axis RMS fit, and
the returned dual certifies its failure. This is not a recovered physical
baseline or a solution of the remaining nonlinear source cell.

## 3. Whole-cell dual without choosing a baseline or hardware

Choose fixed signed rational weights \(\lambda_{ka}\). Define the exact
shared expression

\[
 H(q,Z)=\sum_a B_{0a}(q,Z)\sum_k\lambda_{ka}
       +\sum_{k,a,j}\max(m_{kaj}\lambda_{ka}x_{kaj},
                            U_j\lambda_{ka}x_{kaj}).      \tag{5}
\]

Every qualified compatible point satisfies

\[
 \lambda\cdot y-H(q,Z)\le
 \sqrt{N\eta_x^2\sum_k\lambda_{kx}^2}
 +\sqrt{N\eta_y^2\sum_k\lambda_{ky}^2}.                  \tag{6}
\]

This charges each original axis budget once; selected rows never replace
original \(N\). Rows are distinct actual sample/axis keys. If an axis's
weights sum to zero its baseline cancels identically **before enclosure**.
Otherwise (2) is retained as one shared expression. Exact feature terms keep
the same \(dA_j\), speeds and phases across every row. Every collision,
zero wedge, signed amplitude and comparison equality survives.

A whole-cell upper enclosure \(U_H\) of (5) gives the strict exclusion test
\(\lambda\cdot y-U_H>\sqrt{b_x}+\sqrt{b_y}\). The implementation checks
the two-radical inequality exactly, preserving sign conditions before either
squaring. It retains both the grouped and exactly collected full expression,
including the original operation domains; cap/domain failure leaves the cell
unresolved. A proposed dual may be selected at a center, but only this fresh
whole-cell enclosure authorizes exclusion. A weak chosen dual is not a
feasibility or completeness verdict for the nonlinear cell.

The support in (5) is generally only piecewise affine in the affine hardware
because the maximizing gain switches with feature signs. The present kernel
uses a whole-DAG enclosure and makes no unchecked sixteen-corner minimum
claim. Convex support upper bounds could be maximized at affine corners in a
future enhancement, with all source correlations retained.

## 4. Original source and qualification binding

`shared_flat_baseline_v18_2026_09_27.py` has three layers:

* `common_baseline_profile` is the exact finite relaxation (4).
* `compile_baseline_dual` / `certify_baseline_dual` bind generic named DAG
  outputs and enclose (5) over their entire input box. Their optical source
  and row-qualification flags remain false.
* `compile_all_flat_baseline_source` freshly authenticates the actual reduced
  source through `flat_terminal_reference_source_v18_2026_09_27`, then
  constructs (2) and \(dA_ju_{kj}\) in a smaller exact expression DAG.

The source input charts are the authenticated original charts:
\(h_j=\tan(\pi\Delta tN_j)\), \(p_j=\tan(\phi_j/2)\), wedge tangent
\(a_j\) with \(A_j=a_j/\sqrt{1+a_j^2}\), and beam tangents. Unit rotor
recurrences compute the actual clock rows; clamps to \([-1,1]\) agree exactly
with those unit identities for every real chart input. They limit interval
overestimation and do not change the exact formula. There are no optical ray
evaluations in this smaller program. All eighteen inputs, original source
constraints, native prior descriptors, row associations and physical order
remain bound in the carrier/declaration. The scalar formula's roots are on
their original positive branches. Source replay rejects changed equations,
clock, row map or formula declaration.

The future numerical source API implements **direct** row qualification only.
It verifies all three tangent boxes lie within \(\tan15^\circ=2-\sqrt3\)
by the exact rational comparison \(c<2,(2-c)^2\ge3\). For every selected
row it checks

\[
 r=B(d_-)-|y_{ka}|\ge0,\quad r^2\ge N\eta_a^2,
 \qquad B(d)=d/14-17501/25984.                            \tag{7}
\]

At any compatible candidate, (7) implies its original coordinate satisfies
the v16 gate, hence the half-margins and the stronger third coefficient.
Every check binds the same target, RMS allowance, original clock and cell.
No guessed order-hull membership is accepted. The qualifying premise is
threshold-conditioned, so this is a compatibility exclusion, not an
unconditional optical residual lower bound.

That numerical source API and its replay were **not executed**. Controls
perform symbolic source compilation/reconstruction with numerical entrypoints
patched to fail. The compiled analytic binding is real progress beyond a
caller-declared baseline, but no actual whole-cell optical exclusion, useful
runtime, driver integration or blind full18 recovery has been demonstrated.

## 5. Generic strengthening over independent pairs

In a free nonoptical 200-row example, all feature rows are \((1,-1)\) with
gain box \([1,2]^2\), giving offset interval \([-1,1]\). One hundred
generic values are 1 and one hundred are 6. Formula (4) has common baseline
\(7/2\), fitted values \(5/2,9/2\), residuals \(-3/2,+3/2\), and exact
minimum squared error 450. At \(\eta=1\), the original budget is 200.

Every two-row subproblem has least squared error either zero or \(9/2\),
below that same original budget. Independent row baselines fit everything.
Nevertheless the common-baseline dual has zero total mass, support 300,
data pairing 750, gap 450, and noise bound 300, so the whole cell is excluded.
The baseline can be any shared nonlinear function in a broad box; its exact
cancellation does not set any upstream coordinate to truth. This illustrates
a shared-error constraint that independent pair checks miss. It neither
claims those generic features are a physical rotor trajectory nor instantiates
an optical observation.
