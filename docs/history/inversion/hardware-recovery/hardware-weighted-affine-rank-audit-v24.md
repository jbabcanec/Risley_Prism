> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/HARDWARE_WEIGHTED_AFFINE_RANK_INDEPENDENT_AUDIT_V24_2026_09_27.md)

# Independent audit of the hardware-weighted affine rank reduction

September 27, 2026; new v24 files only. The author module, proof and saved
control were read independently. The companion audit uses unrelated exact
rational matrices, free symbols and a small symbolic source compilation.
Every numerical optical entry point is blocked during that compilation.
No optical observation, state, rotor, derivative or expression is evaluated.

The reduction and its stated scope pass. It supplies a conditional rank
target that retains the actual moving source columns. It neither proves a
positive rank floor on an optical cell nor completes full18 confinement.

## Algebra and zero branches

For each axis, elimination of its scalar source column is an orthogonal
weighted projection. Completing the source square gives

    H_a=R_a-m_a m_a^T/S_a,  S_a>0.

Nonnegative squared weights make S_a=0 imply m_a=0, so H_a=R_a is the
correct zero-mass branch. That branch can contain nonzero geometry
information even though no source value is identified. Omitting it from
an edge-only implementation would be wrong; the author retains it.

I independently checked the within-axis exterior-product identity and the
two-dimensional Cauchy-Binet identity. Together they give the edge Gram
and the sum of squared edge minors in the note. Some individual source
gains may vanish; only the total mass is divided by. Unequal axis weights,
column scales, duplicate rows and zero source columns are included in the
audit fixtures. Direct exact matrix rank agrees with the reduction.

Writing L for the block unit-triangular change of variables gives
G=L^T diag(H,S_x,S_y)L. Its inverse has norm at most 1+e, with e any
upper bound on the norm of the source regression block. Thus the stated
full-Gram floor is safe. The audit checks every principal minor of the
claimed rational lower matrix in its distinct dense examples, without
floating eigenvalues. This confirms the generic bound, not an optical
curvature floor.

The division-free expression satisfies Q=S_x S_y H when both masses are
positive and det(Q)=S_x S_y det(G). If a mass vanishes, Q may vanish
despite retained geometry rank. The compiler's three strict predicates
therefore remain sufficient conditional gates, never a complete rank
classification at zero masses. No new divisions are appended to the
original expression graph.

## Bounded sources and active pieces

The exact scalar clipped minimizer follows by checking the two endpoints
and the unconstrained vertex of each convex source quadratic. The audit
uses this independent construction, rather than copying the author's
clipping expression, and exercises all nine two-axis face combinations.
The weighted energy is a single original objective. A zero axis weight
does not make its unweighted residual energy disappear or supply a
separate noise certificate.

The active-face addition m_a m_a^T/S_a has the stated positive sign.
It can restore curvature in the distance/gap coordinates without changing
the singular rank of the original four-column matrix. At a clipping
threshold, `face_geometry_gram` describes the selected closed quadratic
piece. It does not assert a unique ambient Hessian of the clipped profile
at that transition. For a singleton source interval its selected free
piece may be confined to a lower-dimensional equality region; adjacent
active pieces still govern neighboring points. Exact minimizer values
remain valid at all these boundaries.

## Original one-active-prism obstruction

Substituting flat gains and constant before/after directions in the
original gap recurrence gives, for active prism j,

    J=(3-j)D+(j-1)t_0 K.

The same distance/gap change and the two corresponding source changes
annihilate every row of both axes. This requires no normal beam, supplied
frequency, measured derivative or sampled optical evaluation. The null
direction is a statement about the original affine columns, not a
counterexample inferred from the universal-gain relaxation.

Its physical source-box scope is local: a sufficiently small signed step
from an interior native affine point stays within all four bounds. A
boundary point need not allow both signs or any nonzero feasible step.
The direction and transmission state are unchanged because all fourteen
nonlinear coordinates stay fixed. The theorem concerns this allowed
zero-wedge stratum; it asserts neither singularity nor ambiguity for all
active moving systems.

## Source and replay boundary

The audit compiles only three symbolic sample times and selected rows in
a different order from the author control. It checks the original clock,
fourteen nonlinear inputs, all four native affine coordinates, actual
coefficient names, zero cross-axis source columns and complete original
domain prefix. Rank metadata, row ordering, scale and weight changes,
source restrictions, typed aliases and resource caps are independently
challenged. Generic canceled-domain examples retain their invalid source
nodes and refuse evaluation; no such numerical test uses an optical DAG.

Fresh source binding proves what expression was compiled. It does not
prove its data-dependent agreement premise, admissibility, determinant
sign, useful conditioning, or an observed-data residual gap. The original
separate-axis RMS budget still uses the original sample count. The saved
audit report binds the author note, module, control and report, as well as
the source modules used by this independent review.

No author correctness defect was found. The conditional shared-hardware
rank expressions are a useful input to a future whole-cell curvature
certificate; their positivity on enough of the native search remains an
open obligation.
