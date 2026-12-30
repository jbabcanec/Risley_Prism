> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_JOINT_ROWS_V15_2026_09_27.md)

# Joint row proposals with a fresh correlated source proof (v15)

This component closes a specific proposal-to-proof interface. A generic LP
may choose rational residual weights and five common slopes. Those choices
are then compiled into the actual shared expression and checked again over
the whole original product. The LP's objective, status and rowwise interval
bound are not accepted as an optical certificate.

The earlier `COFACTOR_CELL_PIPELINE_2026_09_27.md` already separates point or
surrogate proposals from correlated whole-cell source replay. The September
17 augmented affine cofactor argument and `COFACTOR_SUPPORT_2026_09_27.md`
already provide small signed supports. This work does not claim that logic
or sparse dual selection as new. The new interface combines arbitrary
normalized row weights with v14's common-slope sixteen-corner proof, while
retaining both original grouping and exact cross-row polynomial collection.

## Fixed proposal and exact four-affine reduction

Write the actual selected residual rows as

\[
r_i(q,z)=F_i(q,z)-y_i,\qquad
z=(d_W,g,p_x,p_y)\in Z.
\]

Here each row is affine in the same four coordinates; the remaining fourteen
coordinates are retained. A proposal consists of ordered actual row IDs,
exact rational weights \(\lambda_i\) with
\(\sum_i|\lambda_i|\le1\), and a single slope vector
\(a=(a_A,a_p)\in\mathbb Q^3\times\mathbb Q^2\).
Define \(f=\sum_i\lambda_i r_i\). For every fixed nonaffine input,
\(f-a_p\cdot p\) is affine in \(z\), hence is exactly its multilinear
barycentric interpolation of the sixteen vertex values of \(Z\). This
remains true for singleton affine coordinates; repeated vertex values do
not authorize omitting their declared corner identities.

At a common wedge anchor \(A_0\), suppose a full-domain proof for corner
\(c\) encloses its base value by \(V_c\), its three base derivatives by
\(G_{cj}\), and its quadratic Taylor coefficient by \(Q_c\). The latter
already includes the factor \(1/2\); it is not a raw second derivative.
The v13/v14 proof gives, throughout the original outer cell and wedge box,

\[
 f_c(A)\ge a_A\cdot A+a_p\cdot p_c+c_c,\qquad
 c_c=\underline V_c+\underline Q_c-a_A\cdot A_0-a_p\cdot p_c
 +\sum_j\min\big((G_{cj}-a_{Aj})(X_j-A_{0j})\big).
\]

Therefore \(c=\min_c c_c\) yields the common plane
\(f\ge c+a_A\cdot A+a_p\cdot p\) on the whole original product.
Neither different slopes per corner nor a minorant only on a localized
inner subset is accepted. The final scalar box lower bound minimizes this
one plane over the original five-coordinate inner box.

## Preserving cancellation without discarding domains

`joint_row_minorant_v15_2026_09_27.py` first builds the selected weighted sum
with the source's original grouping. Independently, the frozen cofactor
collector expands only addition, negation, multiplication and squares into
an exact sparse polynomial in original DAG node IDs. Inputs and nonlinear
nodes, including roots, reciprocals and clips, are exact shared atoms.
Equal monomials are collected before interval evaluation. It does not use
identities such as \(x/x=1\) or \(\sqrt{x^2}=x\).

Every original node remains a prefix of both alternatives. The arithmetic
engine evaluates all original value domains, even if a term's coefficient
cancels. A canceled undefined reciprocal consequently does not become a
valid certificate. Source expansion caps replace a complete subexpression
by its exact original-node atom. A global collection failure discards the
collected alternative and retains the complete grouped expression. No
truncated polynomial is evaluated as the original function.

Each available alternative independently receives a complete sixteen-corner
proof with the same slopes. The larger of their verified intercepts is
valid because both planes have identical slopes and domain. An unfinished
alternative contributes nothing. With fewer than sixteen remaining corner
calls it is not started. Grouping can be stronger than expansion, so the
grouped proof is kept even when collection succeeds.

## Actual source and formal-data binding

`seven_degree_joint_rows_v15_2026_09_27.py` reuses the frozen v13 physical
sine chart and v9 canonical unclipped source reconstruction. It preserves
all eighteen physical inputs, native prior restrictions, prism order,
sample/axis associations, and the original root and denominator domains.
All thirteen outer coordinates remain retained inputs; narrowed source
priors need not have positive widths. The v13 sine/tangent chart containment
and native angular-membership qualification remain in force. Extra source
constraints remain restrictions rather than assumptions that can be erased.

Source compilation takes no target values. It transports individual actual
output rows and formal target inputs using the frozen residual compiler.
Its internal zero carrier weights are a transport convention, not chosen
proposal weights and not zero observations. It then appends all sixteen
raw affine corners per selected row. This supplies a shared source for
generic rowwise proposal records without certifying any numerical record.

The separate numerical entrypoint freshly replays that actual source,
checks the ordered row IDs, binds caller data to those actual sample/axis
rows, checks the physical chart and complete affine box, and reruns the
combined-expression proof. A source fingerprint is checked again at the
end. Typed canonical digests accompany fresh equality checks, preventing
Boolean/integer metadata aliases from passing replay. Numerical optical
entrypoints are source-reviewed only in this work; the controls patch them
and all optical numerical evaluators to raise.

For row allowances \(\eta_i\ge0\), compatibility implies
\(f\le\sum_i|\lambda_i|\eta_i\). A strictly larger verified whole-box
lower excludes that selected-row cell. Equality survives. Allowances enter
once, after the raw residual proof. Also \(f\le\|F-y\|_\infty\), so a
raw lower is a full-record sup-residual lower. These statements do not
establish v12's separate anchor, variation or sign-design premises, and the
wrapper does not mark those premises verified.

## Abstract control and limitations

The automatic generic proposal uses
\(r_0=h^2+p+1\), \(r_1=h^2+p-1\), \(h\in[-1,1]\), and the full native
four-affine box. The joint LP selects \((1/2,-1/2)\) and zero slopes.
Independent row interval records and the uncollected combined proof give
the lower \(1/2\); exact shared collection gives the scalar identity
\(f=1\), verified through all sixteen corners. The optional abstract v12
interpretation has a complete set of thirty-two weighted-norm support
rows, anchor residual one and outer variation one; no optical target or
state is involved. Zero slopes also make the displayed lower unconditional
on those inverse premises.

Controls also retain shared nonlinear atoms, original undefined domains,
the grouped fallback, global collection caps, incomplete corner budgets,
foreign row maps and forged numerical/semantic claims. Full 200-sample
actual-source compilation is symbolic only, with four hundred formal
target inputs and 6,400 row-corner outputs. Exact node counts and source
hashes are recorded in the accompanying report.

This is not a proof that optical intervals are sharp enough to exclude a
useful cell. No optical observation, state, center, derivative enclosure,
contractor or forward/inverse evaluation was instantiated. Full eighteen-
parameter global recovery remains open; this component supplies a checked
route by which a future proposal could produce one useful residual bound.
