> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_FIBER_PROFILE_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the interval affine-fiber profile

Date: 2026-09-27. Audited module:
`risley_lattice/affine_fiber_profile_2026_09_27.py`, including its use of
`poly_dual.verify_bound` and actual optical coefficient extraction.

Verdict: the five-variable rational dictionary, interval sign branches,
dual lower certificates, and uniform upper witnesses are sound. The
profile retains all four affine hardware coordinates and every closed sign
branch, including rank loss, singleton coordinates, and zero source gain.
Resource exhaustion preserves conservative bounds rather than reporting
physical feasibility or silently dropping unprocessed branches.

## Interval quantifiers

For a fixed affine coordinate vector l in one sign box, each output lies
in its midpoint plus or minus
`r_beta+sum_j r_Aj*|l_j|`. Subtracting this radius from the absolute midpoint
residual gives a pointwise lower bound valid for every coefficient choice;
adding it gives the worst residual over the interval coefficient family.
The optimistic and robust LP rows implement these two signs correctly.
Taking the minimum lower bound over all closed sign boxes is necessary for
a whole-box exclusion. Boundaries at zero can belong to multiple boxes;
they are never omitted.

The returned lower L satisfies `L<=min_l residual_C(l)` for every fixed
coefficient choice C. The returned upper U comes from a single affine
witness whose residual is bounded for every C, and therefore also bounds
every fixed-C minimum. It need not equal the supremum of those minima.
This quantifier distinction is material, not a proof defect.

For example, use four identity rows with target zero, a fifth row with
four independent coefficients in `[1,2]` and target five, and affine box
`[-2,2]^4`. Each fixed coefficient vector a has exact profile
`5/(1+sum(a))`; its profile range is `[5/9,1]`. The optimistic lower is
`5/9`, whereas the best common robust witness has residual `5/3`.
Indeed the all-one and all-two coefficient choices imply
`max(|sum(l)−5|,|2sum(l)−5|)>=5/3`, attained with every `l_j=5/6`.
The implementation returns `[5/9,5/3]` with an explicit interval-coefficient
gap; it does not mistake that gap for an exact coefficient-family range.

## Five-variable dictionary and residual proof

On each sign branch, let L be the affine lower corner and let cap be its
nonnegative maximum row violation. The substitution
`l=L+delta`, `rho=cap−v` gives five nonnegative variables. Original row
slacks and finite upper-bound slacks are nonnegative at `delta=v=0`, so
no phase-I, rank assumption, or numerical feasible start is needed.
Restricting `rho<=cap` preserves the LP minimum because that corner with
rho equal to cap is explicitly feasible; it does not purport to preserve
the entire epigraph.

The stored dictionaries have the form `x_basic=b−A*x_nonbasic`. Solving a
positive entering coefficient divides its row, introduces the leaving
variable with coefficient `1/pivot`, and subtracts the corresponding
multiple from every other row. Objective updates have the same substitution
sign. The code performs these exact operations. Bland's smallest improving
index and the smallest leaving basis index among minimum-ratio ties handle
degeneracy. The dictionary always has five nonbasic columns, even though
their variable identities change. A zero cap is already a certified zero
minimum. Bit-limit aborts discard an uncommitted pivot and retain the last
feasible dictionary.

The extracted nonnegative inequality multipliers are not trusted as exact
dual solutions. For objective c and rows `A*x<=b`, the independently
recomputed lower certificate is

```
−mu*b + min_[lower,upper] (c+A^T*mu)*x,       mu>=0.
```

The full five-coordinate box supplies the exact residual correction.
Thus even clipped multipliers from unfinished iterations give valid bounds.
The nonnegative residual objective also permits taking the maximum with
zero. A completed solve is labeled optimal only if this bound equals the
independently checked feasible primal objective. Partial/omitted branches
remain represented; an omitted branch contributes lower zero.

Verification reconstructs the actual LP rows and sign boxes from the
supplied interval problem. A foreign row set or altered claimed lower is
not accepted merely because its own internal dual certificate is consistent.
The verifier proves the reported numerical bounds and status; descriptive
iteration counters are not an independently certified complexity theorem.

## Actual source and scope

The source adapter checks every original optical equation, guard, and
native prior descriptor and the selected exact output equations. The
coefficient order `(T,J,K_x,K_y)` matches the affine coordinate order
`(d_W,gap,source_x,source_y)`; beta is `6*K*beam+3*H`. The opposite-axis
source coefficient is exactly zero. All eighteen coordinates remain in
the source, with fourteen nonlinear coordinates and four affine unknowns.
Zero K and rank loss require no division and are retained.

During review, the author strengthened replay of the scope flags and
coordinate-index descriptors, including rejection of a claimed physical
existence verdict. The graph profile verifier also now binds the caller's
requested output-row association. Its default is all canonical rows; a
sparse certificate must match an explicit caller `row_keys` selection.
Otherwise a certificate could choose a different row-to-target context even
though its internal numerical LP proof was valid for those different rows.
The independent control checks rejection before any data binding, using
opaque sentinels instead of an optical record, and checks the positive
sparse-binding protocol through mocks.

The intervals enclose every solution of the supplied source graph cell.
Dropping coefficient correlations can weaken exclusion but cannot remove
a genuine source solution. Additional source constraints remain obligations.
A feasible affine witness for the enclosing formula family is not a
physical witness for those additional constraints or for the optical
equations. Source-cell and target/noise context are freshly bound during
replay. Floating inputs denote their exact stored binary values; enclosure
of intended physical constants remains the caller's responsibility.

The independent control
`experiments/affine_fiber_profile_independent_audit_2026_09_27.py` adds
full five-free-variable cases with all sixteen possible minimizing sign
branches. Their exact profile follows from the separate inequality
`D<=(1+sum(w))*rho`, with an explicit equality witness. It also covers
heterogeneous allowances, duplicate degeneracy, the robust quantifier gap,
independent endpoint row reconstruction and dual residual replay, finite
caps, malformed/forged certificates, and source preservation. Optical
evaluators and actual graph contractors are patched to raise during source
controls. The source-hashed report is
`experiments/results/universal_attack_2026_09_27/affine_fiber_profile_independent_audit.json`.

All solved LPs are abstract algebraic fixtures. No optical observations,
states, forward evaluations, actual optical graph contractions, or inverse
trials are used. This is executable progress in shared affine profiling,
not a full18 inverse, physical-existence proof, or runtime guarantee.
