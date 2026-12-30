> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_RMS_SOURCE_V23_2026_09_27.md)

# A shared-source polynomial certificate for the original RMS contract

September 27, 2026. New v23 work. Frozen v1-v22 are unchanged. Numerical
controls concern unrelated rational systems only; optical construction is
symbolic, with formal uninstantiated observations and RMS allowances.

The four-affine decomposition, source binding, complete circuit family,
whole-cell collection and deterministic RMS support are prior results.
The v22 uniform-gain relaxation loses six nuisance directions. This route
instead retains the actual shared coefficient functions of all fourteen
nonlinear coordinates. Its contribution is a rank-safe RMS box dual with
an explicitly removed regularization penalty, one five-by-five polynomial
surplus for all selected rows, and original-source binding. It is not a
new duality theorem, complete nonlinear search, or optical recovery.

## 1. One common box and the original two error budgets

Write the original source output as F_i(q,z)=beta_i(q)+A_i(q)z, with
z=(d,g,p_x,p_y) in the complete native four-box. All selected rows share
the same q and z. Let z=m+Rx, where R contains the box halfwidths and
x belongs to[-1,1]^4; zero-width coordinates are permitted. Define

    C_i=A_i R, b_i=y_i-beta_i-A_i m,
    w_i=lambda_axis(i), lambda_x,lambda_y>=0, lambda_x+lambda_y=1,
    G=C^T W C, h=C^T W b, c=b^T W b,
    B=N*(lambda_x*eta_x^2+lambda_y*eta_y^2).

N is the ORIGINAL sample count, even for sparse selected rows. For every
candidate fitting the original separate-axis RMS balls,

    f_q(x)=sum_i w_i*(C_i x-b_i)^2 <= B.               (1)

This uses selected residuals only as a subset of each complete sum. Row
keys are distinct original sample/axis pairs. No independent row errors,
fresh edge budgets or reduced sample count are substituted.

## 2. A rank-safe lower bound with a charged ridge

Fix delta>0 and nonnegative box multipliers mu_plus,mu_minus in R^4.
Put H=G+delta*I and v=h+(mu_minus-mu_plus)/2. For x in the cube,
add mu_plus*(x-1)+mu_minus*(-x-1), whose sum is nonpositive. Completing
the square in the resulting positive-definite quadratic gives

    f_q(x) >= L(q)
      := c-sum(mu_plus+mu_minus)-4*delta-v^T H^(-1)v.   (2)

Indeed delta*||x||^2<=4*delta. The subtracted4*delta is mandatory: the
regularized profile itself is not a lower bound for the original profile.
This argument does not assume G has full rank or a positive singular-value
floor. H is positive definite for every real coefficient matrix, since
u^T H u=||sqrt(W)Cu||^2+delta||u||^2. Thus det(H)>=delta^4>0.

The compatible-data implication (1) therefore gives the necessary inequality

    S(q):=det([[H,v],[v^T,c-sum(mu_plus+mu_minus)-4*delta-B]]) <=0. (3)

The Schur-complement identity makes S=det(H)*(L-B). The compiler uses
division-free subset expansion, not an actual inverse. The determinant
orders are always4 and5. Together they need112 subset-recursion products,
in addition to forming the shared Gram sums, whose work is linear in the
selected row count. This is a compilation-size statement, not a bound on
whole-cell interval tightness, rational bit growth or global search cost.

All coefficient entries remain expressions in the SAME nonlinear source.
No Cartesian interval coefficient family replaces their shared dependence.
One strict whole-cell lower bound S>0 excludes the entire native affine
fiber over that nonlinear cell. Equality, failed arithmetic and resource
limits retain the cell.

## 3. Tightness and what the exact generic oracle supplies

The separate AFFINE_RMS_PROFILE_V23 oracle checks exact box KKT conditions.
It searches at most81 faces, accepting a verified KKT witness as soon as
one is found. Rank-deficient zero-ridge problems require no singular solve:
a null direction moves an optimum to a smaller face until the free
columns are independent, or no free variables remain.

Let p=min_cube f and p_delta=min_cube(f+delta||x||^2). Then

    p <= p_delta <= p+4*delta,
    p-4*delta <= p_delta-4*delta <= p.                (4)

An optimal regularized box multiplier makes (2) equal p_delta-4*delta.
Every strict fixed-coefficient RMS infeasibility has a separating pair of
nonnegative axis weights, by separation of the closed convex upper image
of the two squared residual energies. Rational weights approximate a
strict separator, and sufficiently small positive rational delta preserves
its gap. Rational multipliers can approximate optimal real multipliers
because H remains positive definite. Thus this certificate family does
not lose strict fixed-fiber exclusions at rank changes or zero noise.
The old exact circuit family is already complete for its band contract;
the point here is direct use of the original RMS balls and a compact
source-dependent polynomial, not re-proving affine elimination.

For a fixed strict certificate, continuity can supply a neighborhood in q.
This does not prove a useful global gap, a finite useful covering count,
or that one multiplier works over a large nonlinear region. The outer
fourteen-dimensional confinement problem remains.

## 4. Source and implementation obligations

`affine_rms_source_v23_2026_09_27.py` first reconstructs the frozen actual
clipped-extension coefficient source, including its original prism order,
exact clock, rows, bounds, constraints and physical agreement scope. Its
entire expression prefix is retained. The four affine coordinates remain
in the full native box and the other fourteen remain unknown. A narrower
supplied affine box or additional source restrictions are retained through
the source fingerprint; excluding the larger native fiber is sound, while
survival never supplies a physical witness.

Every target and both RMS allowances are formal inputs during source
compilation. Weights, ridge and all box multipliers are fixed caller-owned
certificate choices and freshly replayed. The generic enclosure optionally
uses the frozen exact polynomial collector before interval evaluation.
Nonpolynomial atoms retain their original operation domains. Collection
limits preserve the complete grouped expression; no omitted term is treated
as zero. Only the intersection of valid same-expression enclosures is used.

The future numerical source wrapper additionally checks the full declared
nonlinear box and exact caller-owned row/data map. In data-extension mode,
each selected row must satisfy |y_i|+sqrt(N)*eta_axis<=R, tested by exact
nonnegative slack and its square. This derives the required compatible-row
amplitude premise from the same original RMS balls, without spending noise
again. Universal extension mode retains its separate transmitted-point
agreement theorem. Numerical optical APIs are implemented but unexecuted.

This family uses actual nonlinear beta,A, not the v22 universal gain tuple.
For example the prior formal terminal response F_s(0)=d(n-1) already
changes with glass at fixed flat baseline. The new compiler retains that
material dependence. This is not a claim that every finite scan separates
all six nuisance directions, nor that mere symbolic compilation excludes
an optical candidate.

## 5. Primary research and exact read scope

The construction uses ordinary Lagrangian lower bounds and convex quadratic
duality, credited to Boyd and Vandenberghe, *Convex Optimization* (2004),
author-hosted full text: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf.
The retained original text was read at Sections5.1.1-5.1.3, printed215-216,
and5.2.3, printed226-227, including refined Slater and dual attainment.
The book was already retrieved and hash-bound in v18. The present read
extends the recorded scope; it does not claim the entire book was read.
The positive-ridge cube problem is strictly feasible at x=0, so its box
dual attains. The exact oracle also verifies KKT directly.

The earlier research audit of van Leeuwen and Aravkin's variable-projection
paper correctly warned that adding a quadratic penalty changes the profile.
Equation(4) and the explicit4*delta correction address that specific issue.
No stationary-point convergence result is promoted to a global guarantee.

The new read scope and exact retained-text/excerpt hashes are recorded in
`tmp/affine_rms_research_v23_2026_09_27/source_index.json`. Acquisition was
not repeated and the v18 source artifacts remain unchanged.

## 6. Controls and current execution boundary

The author controls pass67 checks. Independent exact KKT proposals from the
separate oracle reproduce the determinant lower bound on unrelated rational
systems, including rank zero, active box bounds and a regularized perfect-fit
example that would be falsely excluded without the4*delta subtraction.
A generic shared nonlinear coefficient family has a strict whole-cell gap
after exact collection although its independent coefficient boxes contain
a common false fit. A separate generic family has excluded outer endpoints
and an exact interior fit, which the whole-cell gate correctly retains.

Actual three-sample and sparse source replays bind the original row order,
clock, both RMS allowances, all eighteen coordinates and additional source
restrictions. A full200-sample source compiles all400 formal target inputs:
the94,750-node coefficient source is an unchanged prefix of the119,064-node
program. There are416 input names: fourteen nonlinear coordinates,400
formal targets and two formal RMS allowances. No optical target, including
zero, is assigned to those formal inputs. Numerical optical wrappers remain
patched to fail throughout these source controls. Their implementation is
reviewed statically; no optical exclusion, reconstruction or runtime result
has been executed.
