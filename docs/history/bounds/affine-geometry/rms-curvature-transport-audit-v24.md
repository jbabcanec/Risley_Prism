> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_CURVATURE_TRANSPORT_INDEPENDENT_AUDIT_V24_2026_09_27.md)

# Independent review of the curvature and active-face RMS bound

September 27, 2026. This reviews the v24 theorem and its exact generic
control utility. It does not evaluate an optical source or authenticate
physical coefficients. Frozen artifacts and the author's files are not
modified by the audit.

The mathematical lower bounds are sound. One input-domain gap was found
in the initial generic utility and repaired by its author before this
final audit: C=(1/q,0,0,0), b=1/q can cancel from a residual at an active
anchor, although the original inputs have a pole at q=0. The old utility
could return a whole-interval certificate after that cancellation. The
final utility checks every supplied C,b denominator before constructing
Gram matrices or residuals, including zero-weight rows. The independent
tests retain the original counterexample and a distinct zero-weight pole.
Both return unresolved across the pole; valid positive- and negative-sign
denominator intervals remain usable. An expression already simplified by
the caller cannot reveal its previous domain; the note now states this
limit. This remains a generic rational-expression utility, not an optical
domain-preserving DAG interface.

## Mathematical checks

For f=x^T Gx-2h^Tx+c, the Hessian is 2G. With G>=m S^{-T}S^{-1},
the correction is ||S^T e||²/m, where the Lagrangian gradient is -2e.
This agrees with the standard gradient correction ||gradient||²/(2*mu)
at Hessian floor mu=2m. The fixed preconditioner does not rotate the
physical cube. Every signed diagonal-dominance guard and every original
Gram-domain premise is required over the same region.

There is a second direct proof of the virtual-face lower bound. At its
free stationary point y, form active bound multipliers
mu_plus=-gradient_a f(y) for upper-active coordinates and
mu_minus=gradient_a f(y) for lower-active coordinates. The signed guards
make them nonnegative. The corresponding Lagrangian is convex, stationary
at y and equals f(y), because y_A is on the selected bounds. It follows
that f(y) is a lower bound for the whole cube even if y_F is outside it.
Full Gram positive semidefiniteness is essential. Free-block positivity
alone does not suffice for an arbitrary indefinite full matrix.

The optional admission inequalities ensure y_F belongs to the cube;
they establish attainment of f(y), not equality of the rounded correction
f(x0)-D²/m with that minimum. Equality guards are retained. If active
signs fail, an uncharged face value is invalid. The hybrid formula charges
the exact worst active box support, with factor two from each interval's
width. The audit checks its support identity independently.

The quadratic term K²*rho²/m is the error from profiling at an anchor,
not a claim that the physical profile varies only quadratically. The
unrelated family (x-q)²+1+q has profile1+q and an exactly canceled
quadratic anchor defect. The charged isotropic ridge envelope
4delta+K²rho²/delta has infimum4K*rho; it does not supply a uniform
second-order substitute for verified curvature.

## Distinct exact controls and scope

The main independent fixture has a dense two-dimensional free block
D=[[2,1],[1,1]], preconditioner D^{-1}, a nonzero active coupling
(1/10,-1/20), and a singular full four-dimensional Gram. Both signs of
the active coordinate are tested, with free stationary points inside and
outside the cube. All four families have exact face value37/9. The
whole-interval lower certificate succeeds in every case, while feasible
admission is true only for the inside families. Exact cube comparisons
check the lower bound separately from the algebraic proof.

Other controls verify guard caps, strict budget equality, empty faces,
zero rank, the factor-of-two convention, full-PSD necessity, active-support
penalties, the repaired rational domains and fresh author-source hashes.
No author's optical experiment is rerun. The generic checker does not own
original row keys or N; the caller must supply the original weighted RMS
budget N*(lambda_x eta_x²+lambda_y eta_y²). It does not authenticate
coefficient provenance or give every edge a fresh error allowance.

The independently read retained primary text is Boyd and Vandenberghe,
*Convex Optimization*, Section9.1.2, printed459-460, equations9.7-9.10:
https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf . Its strong-convexity
gap bound supports the factor convention above. No global optical
convergence or full-prior positive rank is imported. The wording about
normal incidence now explicitly identifies the all-flat degenerate
stratum, rather than claiming that every normal-beam system is singular.

No remaining mathematical or implementation defect was found within this
generic interface's declared rational-function scope. Original optical
curvature, active-sign and residual-gap enclosures remain separate proof
obligations. All optical numerical execution counters are zero.
