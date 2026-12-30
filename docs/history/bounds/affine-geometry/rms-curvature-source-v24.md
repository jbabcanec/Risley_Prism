> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_CURVATURE_SOURCE_V24_2026_09_27.md)

# A source-bound curvature gate for the original RMS profile

This v24 implementation retains the original fourteen nonlinear coefficient
functions and one common four-affine box. It builds on the v23 exact RMS
profile and source compiler. Optical controls compile symbols only; no
optical input, observation, derivative or numerical enclosure is evaluated.

## The conditional lower certificate

Use the v23 normalization C=AR, b=y-beta-Am and the original weighted energy
f_q(x)=sum_i w_i(C_i x-b_i)^2 on x in [-1,1]^4. The allowed energy remains
B=N*(lambda_x*eta_x^2+lambda_y*eta_y^2), with original N even for sparse
rows. Set G=C^TWC and h=C^TWb. Choose a fixed rational cube anchor x0,
nonnegative box multipliers mu_plus,mu_minus, an invertible rational matrix
S and a proposed positive m. These choices are proposals, not evidence of
curvature or optimality.

The new gate certifies E(q)=S^T G(q) S >= m I on the entire nonlinear cell.
For every row j it encloses all eight polynomial expressions

    E_jj - sum_{k != j} sigma_k E_jk - m,  sigma_k in {-1,+1}.

All 32 lower bounds must be nonnegative. This is equivalent pointwise to
diagonal dominance of E-mI with nonnegative diagonal. For a real symmetric
matrix that implies positive semidefiniteness: each off-diagonal pair is
bounded using 2|u_j u_k|<=u_j^2+u_k^2. Consequently

    G >= m S^(-T) S^(-1) > 0,
    G^(-1) <= S S^T / m.

No fixed sign of an off-diagonal entry is assumed. Equality in the guards
is allowed since m itself is strictly positive. A positive surplus without
these guards cannot exclude anything.

Let e=h-Gx0+(mu_minus-mu_plus)/2 and
box0=mu_plus.(x0-1)+mu_minus.(-x0-1). Completing the square in the box
Lagrangian gives, for every cube point,

    f_q(x) >= f_q(x0)+box0-e^T G^(-1)e
           >= f_q(x0)+box0-||S^T e||^2/m.

Therefore the polynomial surplus

    m*(f_q(x0)+box0-B)-||S^T e||^2

must be nonpositive for a compatible system. Its strictly positive whole-cell
lower bound, together with all curvature guards, excludes the full affine
fiber. Arbitrary nonoptimal anchors and multipliers are sound. At a KKT
anchor the defect and complementary box term vanish. The surplus has degree
at most four in the shared C,b coefficients, rather than the degree-ten
five-by-five determinant. It has no ridge penalty. Polynomial degree alone
does not bound expression width, bit growth or total nonlinear search cost.

## What improves, and where it cannot apply

With an admitted fixed curvature matrix and a KKT anchor at q0, a bound
||S^T e(q)||<=K*rho costs at most K^2*rho^2/m. The objective variation still
needs its own correlated bound; an O(rho^2) defect is not an O(rho^2) bound
on total profile variation. Without a verified original curvature floor,
the ridge argument instead pays 4*delta+K^2*rho^2/delta. Optimizing delta
makes this loss linear in rho. A preconditioner cannot manufacture rank.

The native prior contains rank-deficient optical strata, so the full-four
gate cannot cover every cell. Its failure is unresolved and leaves the
rank-safe v23 determinant or v24 tangent family available. A separate v24
theory note treats curvature on an active free face; this source module
does not claim to compile that additional mechanism.

The generic family C=(I with C_01=q, plus one zero row), b=(q,0,0,0,1),
q in [-1/4,1/4], has exact profile 1. With m=1/2 and x0=0, its new lower
bound is 1-q^2-2q^4 >=119/128. At original N=5 and eta_x=2/5 the allowed
energy is 4/5, so the whole family excludes. The cube tangent at q=1/4 is
only 7/16 and fails this budget. This explicitly separates curvature from
the cheaper tangent specialization on an unrelated affine family.

A second generic design is an invertible upper-triangular matrix with a
zero residual row appended. Its unpreconditioned diagonal-dominance guards
fail. Taking its exact rational inverse as S makes E=I, so all guards pass
at m=1. This demonstrates a verified change of coordinates, not a numerical
rank heuristic. A different family with exact interior fits must survive.

## Source, collection and execution contract

The compiler reconstructs the frozen coefficient source, original rows,
clock, prism order, all fourteen nonlinear inputs, full four-affine native
box and extra restrictions. Its targets and both RMS allowances remain
formal. All source nodes and domains stay as an unchanged prefix. The
actual-source declaration distinguishes authenticated formulas from an
unverified curvature floor and unverified data-radius premise.

All 32 guards and the surplus can be collected in a single bounded exact
polynomial pass using the frozen cofactor engine. Nonpolynomial nodes remain
shared source atoms. The operation is transactional: a limit retains the
entire original grouped program; no partial expression is used. Valid grouped
and collected enclosures of the same expression are intersected. A source
domain failure remains unresolved even if algebraic cancellation makes a
selected expression independent of that domain.

Fresh verification rebuilds the complete program from caller-owned source,
row keys, box, anchor, weights, preconditioner, m and multipliers. Future
numeric wrappers additionally check the nonlinear box, actual data and the
original RMS-derived data-radius premise before using the saved extension
agreement theorem. They then require the whole-cell guards and surplus and
recheck source identity. These optical numeric wrappers remain unexecuted.

This is a correlated enclosure implementation of existing convex quadratic
duality. It does not establish an optical curvature floor, useful optical
exclusion, global positive gap, full18 recovery or angle-error basin.

The author control passes 48 checks. It includes independent exact box KKT
comparison with active constraints and translated priors, arbitrary nonoptimal
multipliers, strict-guard failure despite a positive surplus, rank zero,
singleton coordinates, typed replay mutations and original-domain retention.
The full 200-sample symbolic program has 129,791 nodes, preserving the
94,750-node coefficient prefix, 400 formal targets and 416 total inputs.
The curvature guards make this carrier larger than the v23 determinant;
the claimed advantage is its lower-degree scalar correction on admitted
curvature cells, not a smaller source program or measured optical runtime.
