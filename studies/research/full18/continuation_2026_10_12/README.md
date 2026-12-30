# Computational reformulations of the completed full18 inverse

October 12, 2026. Continuation of [report revision 13](../REPORT.md).

The complete coupled-vector inverse remains the starting result. The work
here changes the computation needed for its recovery outputs and local
correction. A [passing local finite-noise certificate](curvature_certificate/README.md)
now covers the unchanged prescribed native box and original working input
allowance. Practical full-prior recovery remains unfinished.
The imported report, proof sources, and saved certificates are unchanged.

The [October 13 continuation](../continuation_2026_10_13/global_exclusion/README.md)
uses this certificate for structural exterior exclusions. It proves a full
geometry-cylinder exclusion and global necessary optical bounds; complete
exclusion of exterior optical branches is still unfinished.

## Where the previous path stopped

The strongest existing generic exact chart retains thirteen optical
coordinates, recovers the final squared index through two degree-at-most-64
norms and a subresultant, and reconstructs geometry linearly. Exceptional
charts remain in the complete inverse. The later eighteen-coordinate
algebraic corrector is unstable at its fixed kappa=0.1 witness. Automatic
chord preconditioning fixes the center instability, but its full native
plus/minus 0.001 box has an inconclusive lag bound of 1.3707389514134782.
The correlation-preserving lag theorem is derived but unevaluated.

## New results

1. [Correct the projected exact residual](projected_residual_corrector.md).
   Freeze a verified projection C of the scaled exact optical Jacobian,
   charging its entire center inverse defect.
   The update is `x <- x + C[y-F(theta0+Sx)]`. At a compatible center it
   preserves the old chord's tangent and first-order data response while
   removing repeated algebraic root solves and off-image inverse guards.
   Its finite certificate depends on the projected optical Hessian, center
   residual, center defect, and the same hard observation-error bound.
   The [integrated curvature certificate](curvature_certificate/README.md)
   passes using signed center Taylor terms through degree four, a full-box
   fifth-order remainder, and weighted contraction. On the original native
   plus/minus .001 box at eta=1e-8, its self-map bound is below .831575,
   contraction factor below .156280, and largest native uncertainty below
   .000132681. This does not assert that the earlier coarse scalar Hessian
   criterion passed.

2. [Compute global ranges by one-block queries](query_directed_global_inverse.md).
   The eighteen coordinate ranges and native minimax accuracy decision
   require one existential projection per coordinate, followed by univariate
   root isolation. Applying established block quantifier elimination gives
   a singly exponential arithmetic bound in shared parameter dimension for
   these outputs, replacing the conservative full-CAD route. The proof
   retains strict boundaries, singular fibers, and exact equality tests.
   Large optical degrees, coefficient costs, and implementation remain.

3. [Use a small lifted final-prism system](lifted_sagittal_last_prism.md).
   Conditional on upstream optics and three geometry coordinates, all
   sagittal equations become affine in `(d^2,d,n3^2)`, plus one quadratic
   consistency equation and unsquared signs. A rank-three chart uses only
   three-by-three determinants. It exchanges dimension for smaller
   expressions; no performance advantage is yet established. Noisy slabs
   give sound necessary LP relaxations, not exact reconstruction.

## The bounded proof task now passes

The fixed C and complete outward bounds are saved in
[curvature_certificate/](curvature_certificate/README.md), with an independent
exact rational replay of the final inequalities. Neither the box nor the
working observation allowance was reduced. Every full-data solution inside
the box is covered; the projected fixed point itself still needs a check of
all 400 original residuals for a particular reported record.

Use the one-block global queries as the complete fallback and the lifted
sagittal slabs as possible exclusions. A local certificate, however good,
still needs exclusion or retention of every compatible system outside its
box before a global recovery claim is justified.

For a proposed center, the accuracy check splits into at most 36 one-sided
exclusion queries outside its native tolerance box, plus a separate
consistency check. Geometry-coordinate queries add a strict affine row to
the same shared-geometry constraints. This connects local correction to
global accuracy without reconstructing the entire compatible set.

## Checks and limits

The derivations received independent in-session mathematical review. The
exact SymPy checks in [verify_reformulations.py](verify_reformulations.py)
pass for the sagittal expansion, noise factorization, branch-sign
counterexample, chord tangent identity, and zero mixed/noise and pure
geometry Hessian identities. The chord check uses an abstract polynomial
left inverse; it is not an optical experiment or a finite-box proof.

Run from the repository root:

```powershell
python research/full18/continuation_2026_10_12/verify_reformulations.py
```

No optical recovery campaign, practical runtime benchmark, complete global
implementation, or additional Lean proof was produced in this continuation.
The general tools used here are established methods; no literature-priority
claim is made.
