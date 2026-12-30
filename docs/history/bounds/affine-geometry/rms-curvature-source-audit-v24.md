> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_CURVATURE_SOURCE_INDEPENDENT_AUDIT_V24_2026_09_27.md)

# Independent audit of the v24 original-source curvature certificate

The author module and proof were read independently. No mathematical or
implementation defect was found. The audit evaluates unrelated rational
matrices and symbolic generic families only. Original optical checks use
symbolic source compilation/replay with numerical APIs patched to raise.
No optical observation, state, rotor value, source enclosure or derivative
is evaluated.

## Matrix theorem, signs and floor obligation

For the actual normalized shared design C and nonnegative row weights W,
G=C^TWC is positive semidefinite. With an invertible caller-fixed S, the
compiler's transformed design is CS, so E=S^TGS. For each row it emits all
eight choices of off-diagonal signs. Requiring all32 inequalities

    E_jj-sum_{k!=j}sigma_k E_jk-m >= 0

is pointwise equivalent to E_jj-sum_{k!=j}|E_jk|>=m. Symmetry and
2|u_j u_k|<=u_j^2+u_k^2 then give E>=mI. The separate premise m>0 is
strict; individual guard equality is sound. This is a sufficient verified
curvature condition, not an assertion that all positive-definite matrices
are diagonally dominant in an arbitrary fixed metric.

The metric orientation is essential. E>=mI implies

    G>=m S^(-T)S^(-1),  G^(-1)<=S S^T/m.

Therefore the correction is ||S^T e||^2/m, **not** ||S e||^2/m. The code's
indices implement the former. Singular S is refused; a change of coordinates
cannot repair a rank-deficient G. Source authentication by itself never
sets `curvature_verified` to true.

Let f(x)=x^TGx-2h^Tx+c and add the valid nonpositive box terms
mu_plus.(x-1)+mu_minus.(-x-1). At the chosen anchor a their value is box0,
and negative half the Lagrangian gradient is

    e=h-Ga+(mu_minus-mu_plus)/2.

The exact Lagrangian minimum is f(a)+box0-e^TG^(-1)e. The admitted metric
floor replaces that inverse correction by the larger ||S^Te||^2/m and
therefore yields a valid lower bound. Arbitrary nonnegative multipliers
are sound; optimality or complementary slackness is not required. The
surplus is m*(f(a)+box0-budget)-||S^Te||^2. Its positivity is used only
when **every** guard is verified on the same whole nonlinear cell.

The budget remains N*(w_x eta_x^2+w_y eta_y^2), with original N even for
sparse rows. Both axes share one affine vector and their original noise
balls. There is no additional noise charge for checking curvature or for
individual guard rows.

## Distinct exact controls

The independent fixed fixture uses a dense nonsymmetric four-row design,
two additional zero design rows, a noncentral four-affine box, unequal
offsets, both axes and original N=11. Its exact rational preconditioner is
the inverse of the dense design; E=I/2. A prescribed active endpoint has
nonzero upper multiplier, while the other anchor coordinates are interior.
The independently derived stationarity residual vanishes and the bound
attains the original KKT energy. Every guard is exactly zero at m=1/2.

Three further arbitrary anchor/multiplier pairs are reconstructed using a
separate matrix engine. Their 96 signed guards match the compiled values;
243 exact cube points dominate their lower bounds. All three examples
distinguish ||S^Te|| from the incorrect ||Se||. Proposing m=1 leaves a
strictly positive scalar surplus but fails the guards, and exclusion is
correctly refused. A rank-two source with positive residual likewise
remains unresolved for this full-rank gate.

The moving fixture scales dense design rows by
(1+q,1-q,1+q^2,1), with q in[-1/4,1/4]. The same rational S makes E exactly
diagonal; m=1/4 is valid throughout. The actual affine residual at a fixed
anchor has a constant nonzero pair of additional components, giving a
strict whole-cell bound. This family differs from the author's triangular
example. Multiplying the additional components by q introduces an exact
interior fit. The whole-cell curvature still holds, but the strict surplus
gate correctly fails.

The audit checks all33 outputs from one collection pass, complete unchanged
prefix retention and transactional grouped fallback at a global collection
cap. It also checks an unused invalid original square root, arithmetic
caps, false floors, incomplete collection metadata, typed Boolean aliases
and caller changes to S, source cell, noise and targets. Failed enclosure
or failed curvature never becomes exclusion.

## Actual-source and numerical-wrapper scope

A distinct seven-sample original graph is compiled with five nondefault
ordered rows, weights(2/5,3/5), nontrivial S, m=1/17 and both multiplier
signs. Fresh reconstruction verifies actual row/axis output ownership,
exact clock, all14 nonlinear inputs, the full native four-affine box and
the entire source operation prefix. All five targets and both RMS fields
remain formal inputs. Narrowed glass and an extra source inequality are
bound by the source fingerprint; they cannot replay on a broader graph.

The data-radius extension remains a separate unverified compilation
premise. Static inspection of the future numerical wrapper confirms the
same original-RMS cap test, nonnegative R-|y_i| with squared comparison
against N*eta_axis^2, before using that extension's agreement theorem.
It then requires the complete source enclosure, curvature guards and
surplus, and rechecks the original source fingerprint. This optical
numerical path was not executed and received no numeric target mapping.

The report binds the final author source/note/control/report and this
independent audit. It verifies the conditional certificate logic; it does
not establish an actual optical curvature floor, actual optical exclusion,
a uniform nonlinear separation gap or full18 recovery.
