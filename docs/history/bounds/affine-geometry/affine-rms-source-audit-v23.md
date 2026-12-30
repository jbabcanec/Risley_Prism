> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_RMS_SOURCE_INDEPENDENT_AUDIT_V23_2026_09_27.md)

# Independent audit of the v23 shared-source RMS determinant

The source, proof and generic control were reviewed independently. No
correctness defect was found. The audit executes unrelated exact matrices
and expression DAGs only. Actual optical construction and replay are
symbolic, with all numerical optical entrypoints patched to raise; no
actual observation, including a zero placeholder, is supplied.

## Mathematical checks

The compiler normalizes the entire common affine box before forming the
Gram data. Zero-width coordinates remain columns with zero scale. For
G=C^TWC, nonnegative axis weights imply G is positive semidefinite; adding
delta I for delta>0 makes H positive definite independently of source rank.
All its eigenvalues are at least delta, so det(H)>=delta^4.

The multiplier signs were independently reconstructed from the Lagrangian

    x^T H x-2h^T x+c+mu_plus.(x-1)+mu_minus.(-x-1).

Its stationary point is H^-1 v with v=h+(mu_minus-mu_plus)/2. Its unrestricted
minimum is c-sum(mu_plus+mu_minus)-v^T H^-1 v. On the cube the extra multiplier
terms are nonpositive, and delta||x||^2<=4delta. Thus subtracting the full
4delta gives a lower bound for the **original** residual energy. This holds
for arbitrary nonnegative multipliers, not only optimal proposals. The
five-by-five determinant is det(H) times this lower bound minus the allowed
energy. Its sign is therefore correct without divisions, rank selection or
an inferred singular-value floor. Omitting the ridge charge would be wrong.

The original noise budget is

    N*(weight_x*eta_x^2+weight_y*eta_y^2).

N remains the original sample count for sparse selected rows. One shared
z is used across all rows and both axes. Strict positivity is required;
zero-noise and attained-boundary examples remain nonexcluded when they fit.
The determinant family may be complete at a fixed coefficient problem with
optimized weights and multipliers, but this does not assert that any one
fixed certificate is useful over a large nonlinear cell.

## Distinct generic checks

A dense five-row system uses nonzero offsets, a noncentral four-box with a
singleton, original N=7, both axes, unequal RMS allowances, and weights
(2/7,5/7). An independent Sympy matrix engine reconstructs C,G,h,c,H,v and
the exact Schur determinant for six choices of positive ridge and arbitrary
nonoptimal multipliers. All compiled intervals contain the exact answer;
486 independently evaluated rational cube points dominate the lower bounds.
This does not call the author profile oracle.

A different nonlinear whole-cell example has actual shared first-column
coefficients (q,1) and right sides (1,-q), with other columns zero. The
correlation gives h=0 identically and minimum residual energy 1+q^2. Over
q in[-1,1], independent coefficient intervals admit the false common fit
z_1=1 by independently choosing A_1=1 and the second offset=-1. The collected
whole-expression determinant excludes at original N=5 and eta_x=1/4;
the uncollected natural interval expression loses the cross-row cancellation.

Multiplying both right sides by q^2-1/4 creates exact interior fits at q=+/-1/2,
while the two outer endpoints q=+/-1 separately exclude. The whole-cell
certificate correctly survives. This checks that endpoint successes do not
authorize a whole nonlinear region. Collection keeps the complete source
prefix; an unused invalid square-root domain remains unresolved even when
it does not enter the selected determinant. Arithmetic and collection caps
are checked separately. Typed aliases, caller row ownership, weights,
ridge, data and nonlinear box changes cannot replay an unrelated proof.

## Actual-source review and symbolic replay

The independent source fixture has five samples with four selected rows in
the nondefault order `(4,Y),(2,X),(0,Y),(3,X)`, weights(2/5,3/5), ridge1/37
and nonzero multipliers on both box sides. Fresh compilation/replay retains
the exact clock, actual sample/axis output indices, fourteen nonlinear
inputs, full four-affine native box and the entire coefficient prefix.
Its four target names and two noise names are formal inputs only.

Narrowed glass/source restrictions and an added source inequality change the
authenticated fingerprint and cannot attach to a broader original graph.
The full native affine box remains an outer fiber when an actual source
restricts an affine coordinate; this is sound for lower exclusion and is
not a restricted-source feasibility witness. Source equation/output mutation,
typed provenance corruption, self-hashed determinant metadata, node caps
and extension-mode drift are refused. The graph is unchanged after replay.

The source compiler reconstructs the frozen clipped extension. Universal
mode agreement is the saved theorem on transmitted outer-prior points,
with distinct positive air-vertical floors; it does not claim uniformly
positive later exit roots. The v18 flat-reference note explicitly records
this distinction. The optional data-radius extension instead requires its
original normalized-root margin hypotheses. Neither a clipped root nor
source compilation itself proves physical admission.

The future numerical wrapper was inspected statically, never called. It
first replays the actual source and original row selection, bounds the
complete caller input cell, and binds the target dictionary to those keys.
For data mode it checks `slack=R-|y_i|>=0` and
`slack^2>=N*eta_axis^2`. A compatible candidate therefore has |F_i|<=R from
the same original RMS budget, justifying the saved margin theorem without
spending a second noise allowance. The wrapper then evaluates the whole
shared determinant and checks the source fingerprint again. Actual
exclusion follows only from its strict whole-cell lower interval, if that
future authorized numerical step is successful.

The report binds the author source, note, control and report, this audit,
and the reused source/collector contracts. No original optical exclusion,
positive nonlinear gap, full18 recovery, or new angle-error basin was
established by these controls.
