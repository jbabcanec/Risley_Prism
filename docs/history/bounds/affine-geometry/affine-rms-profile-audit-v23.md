> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_RMS_PROFILE_INDEPENDENT_AUDIT_V23_2026_09_27.md)

# Independent audit of the exact four-affine RMS oracle

September 27, 2026. Root review of the separate inverse agent's v23 module.
Only unrelated exact rational quadratic systems are evaluated. No optical
source or rotor is imported, instantiated or evaluated by this audit.

The independent construction uses a dense seven-row, four-column rational
matrix, unequal axis weights, a translated unequal-sided box, and54 prescribed
KKT optima:27 active-face patterns at zero and positive ridge. Residuals are
constructed using a separate SymPy linear solve so the desired gradient is
known in advance. The expected objective, both-axis errors and bound
multipliers are then computed directly from the original residual rows,
without using the author's Gram builder or LDL solver. Every returned
minimum and multiplier matches. OriginalN=13 is retained for these seven
selected rows. Exact KKT implies a global minimum by the sum-of-squares
quadratic remainder, irrespective of enumeration order.

A distinct asymmetric two-axis problem needs an interior axis weight:
targets0 and1 share one bounded scalar, and their RMS radii are1/8 and3/4.
Both single-axis fits and the equally weighted profile fail to exclude.
The exact choice(lambda_x,lambda_y)=(2/3,1/3) has minimum2/9, budget19/96
and strict gap7/288. The denominator-two schedule correctly remains
unresolved; denominator three finds the separator. The independent interval
criterion gives the same incompatibility because the allowable scalar
intervals are disjoint. Thus completeness is not inferred from testing only
the two endpoints or one balanced weight.

A rank-two example has its optimum at a corner and attains both RMS limits.
The equality survives, while a small exact tightening excludes. A face cap
without a KKT witness retains an unresolved result. Zero-rank, singleton and
zero-noise behavior is also replayed. Caller-owned rows, axis weights, ridge,
budgets and typed scope flags cannot be changed on proof replay.

The all-face existence proof is valid: at a minimizing point, a null vector
supported on strictly interior coordinates has zero quadratic and linear
variation; moving to a boundary reduces the free set without changing the
objective. Eventually its free Gram block is positive definite or empty.
The KKT verifier, not this search argument, authorizes each actual bound.

The separate-axis completeness proof also checks out. The upper image of
the two continuous convex squared residuals over a compact convex box is
closed, convex and upward-closed. A budget outside it has a strict separator
with nonnegative weights. Continuity on the compact box allows rational
weights without a positive-noise, full-rank or Slater premise. This proves
a complete certificate family for the fixed affine problem, not a finite
uniform weight-search budget or nonlinear optical confinement.

For positive ridge the original profile lower bound is the regularized
minimum minus4*delta, optionally clipped below at zero. This charge is
necessary, and the independent controls check it against the zero-ridge
optimum. The actual-source polynomial compiler is separate. Neither a
generic affine witness nor a generic strict gap authenticates optical
coefficients or proves physical existence. No defect was found.
