> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COUPLED_PROFILE_TRANSPORT_V20_2026_09_27.md)

# Transport a coupled profile certificate over a nonlinear cell

September 27, 2026. This is a generic exact certificate bridge, not an optical
execution or a claim that the global inverse is finished. It combines the
v20 coupled finite-row relaxation with v19's common-product hull. Frozen
v1-v19 files are unchanged. Every numerical control is explicitly nonoptical.

## One dual, shared nonlinear coefficients, all product corners

Write x=(d,r1,r2,r3), with d in a positive closed interval D and
amplitude magnitudes a_j in nonnegative closed intervals I_j. Retain
r_j=d*a_j. Its exact convex product hull P has the sixteen primitive endpoint
vertices v19 proved. The same x occurs in every inequality.

Suppose a candidate obeys the finite family

    A f + G B + C(q) x <= b(q).                         (1)

Here f contains distinct selected rows, B contains two unbounded per-axis
baseline offsets, A and G are constant exact matrices, and the same unknown
nonlinear state q occurs in every entry of C and b. Certified row bands,
duplicate-state equalities, and more general row differences can all supply
rows of (1). An equality is two inequalities. Every row must be valid on the
entire candidate class being tested; a center-only row is insufficient.

Choose one exact nonnegative multiplier vector alpha satisfying
G^T alpha=0 EXACTLY. Put lambda=A^T alpha. Then for every candidate,

    lambda*f <= alpha*b(q) - (C(q)^T alpha)*x
              <= H(q):=max_(v in vertices(P))
                   sum_l alpha_l [b_l(q)-C_l(q)*v].     (2)

This is direct weak duality. It needs neither an optimizer status, Slater's
condition, optimal multipliers, nor a continuity theorem for primal feasible
sets. It also allows bounded product-coefficient residuals from approximate
dual proposals: only the unbounded baseline coefficients must cancel exactly.
Unbounded row variables are accounted for by lambda, not numerically dropped.

For a whole nonlinear cell Q, enclose all sixteen COMPLETE expressions in
(2), each with the same q and the same alpha. The maximum of their upper
bounds U bounds every compatible row functional. Incomplete corners cannot
prove (2). Independent enclosures of C entries remain valid but can lose
shared-q cancellation. Original restrictions coupling q and x only shrink
the Cartesian relaxation; they do not prove that a relaxation point is a
physical candidate.

The generic implementation preserves the original DAG prefix and all its
operation domains. It never accepts caller-supplied corner evaluations or a
claimed support optimum. Invalid domains or resource limits give unresolved.
Source binding and validity of the inequalities themselves remain caller
obligations; this module is not an optical source adapter.

## Original separate-axis noise, charged after combination

For one original N-sample record assume sum_k e_ka^2<=N*eta_a^2 on each
axis, and y=f+e. Selected rows remain distinct. Applying (2) gives

    lambda*y - U <= sqrt(N*eta_x^2*sum_(axis x)lambda_i^2)
                    +sqrt(N*eta_y^2*sum_(axis y)lambda_i^2). (3)

The weights are formed after combining all constraint rows, so repeated
appearances of an error cancel before its norm is charged. N is the original
sample count even when only a subset of rows is selected. A strict failure
of (3) excludes the declared relaxation over the complete cell. Equality
survives. The two nonnegative radicals are compared exactly by the existing
signed double-squaring gate. No stochastic assumption is used.

## What converts a fixed-state gap into a finite covering theorem

Assume a compact region Q, a fixed finite family (1) valid throughout it,
and continuous C,b on Q. Suppose at EVERY q in Q some nonnegative alpha
with exact baseline cancellation strictly separates the given data/noise
set. For that fixed alpha, H is a finite maximum of continuous functions.
Its strict gap persists on a neighborhood of q. Compactness gives a finite
subcover and therefore finitely many fixed-dual certificates covering Q.

This theorem is conditional on pointwise strict separation. It is not an
automatic performance bound. A feasible false fit in the relaxation, a
zero separation margin, an invalid row premise, or failure of the enclosure
scheme to converge prevents that conclusion. Even existence of a finite
cover supplies no useful count or runtime bound.

A quantitative sufficient condition is also elementary. If near q0

    |b_l(q)-b_l(q0)|<=L_b,l*rho,
    |C_lj(q)-C_lj(q0)|<=L_C,lj*rho,

and X_j=max_(x in P)|x_j|, then each corner, hence H, changes by at most

    rho * sum_l alpha_l [L_b,l + sum_j X_j*L_C,lj].       (4)

A verified center support upper plus (4) gives a cell support upper. A
center candidate residual is an upper bound on profile distance, not the
lower/separating certificate needed here. The implementation instead uses
direct whole-DAG enclosures; it does not assume an unproved Lipschitz constant.

The old v12 forward/profile-continuity theorem already supplies a different
conditional transport mechanism. The contribution here is transport of a
fixed coupled-row DUAL with bounded shared-product residuals. This avoids
silently assuming Hausdorff continuity of changing feasible polyhedra.

## Primary research checked for this construction

Boyd and Vandenberghe, *Convex Optimization* (2004), author full text:
https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf . The already retrieved
primary text and its source index are retained under
`tmp/common_baseline_affine_research_v18_2026_09_27/`.

The current read scope is section4.4.2, printedp156 (SOCP definition),
section5.2.3, printedpp226-227 (weak/strong-duality distinction and the refined
affine constraint qualification), and section8.1.2, printedpp399-400
(projection and strict separation). Section8.1.3 was checked in v18.
The book explicitly does not infer strong duality from convexity alone.
For a complete fixed-row relaxation, separation of its projected closed
polyhedron plus the compact axis-noise set can handle zero noise and
lower-dimensional boundaries without claiming strict SOCP feasibility.

Equations (1)-(4) are proved here directly. The source provides the standard
convex-analytic framework, not an optical gap, actual model coefficients,
finite-runtime estimate, or a new universal inverse theorem.

A focused new bibliographic search also located Christian Jansson, "Rigorous
Lower and Upper Bounds in Linear Programming," SIAM Journal on Optimization
14(3),914-935 (2004), DOI https://doi.org/10.1137/S1052623402416839 . Crossref's
publisher-deposited abstract explicitly covers verified bounds for interval
input data and describes the benefit of finite variable bounds. This is
relevant to our bounded-product residual correction and the need to cancel
unbounded baseline coefficients exactly. The publisher full-text request
returned403; no theorem or computational-complexity claim from that unread
paper is used here. The metadata, hash and exact read scope are retained in
`tmp/coupled_profile_research_v20_2026_09_27/`. The actual support correction
in (2) is established by the direct proof above.

## Evidence and current boundary

The module and experiment use `coupled_profile_transport_v20_2026_09_27`.
Generic controls include a nonlinear interior/endpoint distinction, joint
two-axis noise equality, exact unbounded-baseline cancellation, original
domain preservation, common-product correlation, input/certificate corruption,
and resource exhaustion. They instantiate no optical observation, including
zero. Numerical original-source certification is absent from this module.

Useful actual optical confinement, original physical existence and complete
full18 reconstruction remain open. The archive ledger is unchanged.
