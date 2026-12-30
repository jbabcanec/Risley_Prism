> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/AFFINE_RMS_PROFILE_V23_2026_09_27.md)

# Exact four-affine RMS profiling with changing rank

This is a fixed-coefficient, generic exact oracle and a completeness theorem
for its certificate family. No optical observation, point, rotor, forward
map, expression evaluation or derivative evaluation is used in its controls.
Actual optical coefficients and their whole-cell source association belong
to the separate v23 symbolic Gram compiler. This module cannot authenticate
optical coefficients supplied by a caller.

## Prior coverage and the distinct missing operation

The 14-nonlinear plus four-affine decomposition is already in September17's
`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md` and
`ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md`. The frozen
`AFFINE_FIBER_PROFILE_2026_09_27.md` supplies an exact five-variable
Chebyshev LP, rank-free sign branches, interval coefficient bounds and
actual-row replay. The augmented cofactor family was already complete for
fixed affine band feasibility; v6 added correlation-preserving expression
compilation. No new elimination dimension or general convex duality is
claimed here. The Hilbert estimate in `FEATURE_PROFILE_RESIDUAL_2026_09_22.md`
controls a five-feature nonlinear profile's error; it is not this exact
four-affine, two-axis squared-error oracle.

The new operation minimizes an all-row quadratic on the entire four-variable
box, with a single original RMS budget for each axis. It is exact even when
the coefficient rank changes or a coordinate is a singleton. It produces
rational bound multipliers for a correlated, division-free whole-cell Gram
certificate. This preserves shared hardware-dependent response coefficients,
which the v22 constant-gain quotient deliberately discarded. It does not
prove that those actual coefficients exclude any optical cell, or that their
full finite-record map is globally identifying.

## Exact problem and noise convention

For selected distinct actual row IDs, a generic rational matrix A with four
columns, right side b, and a nonempty rational box Z, write residual

\[
 r_i(z)=A_i z-b_i,\qquad
 Q_a(z)=\sum_{i:\operatorname{axis}(i)=a}r_i(z)^2.
\]

The original record has N samples **per axis** and RMS allowances eta_x,
eta_y. A necessary candidate condition on a subset of rows remains
`Q_a <= N eta_a^2`. Selecting fewer rows does not replace N by the selected
count. The declaration permits at most N selected rows per axis. It binds
their exact order, identifiers, coefficients, right sides and axis ownership.

For fixed nonnegative rational weights w_x,w_y, not both zero, solve

\[
 V(w)=\min_{z\in Z}[w_xQ_x(z)+w_yQ_y(z)],\quad
 E(w)=N(w_x\eta_x^2+w_y\eta_y^2).
\]

Only `V(w)>E(w)` excludes. Equality is retained. No per-row noise allowance
or second fresh noise budget is introduced. A returned feasible affine
witness is checked separately against **both** axis budgets, including an
axis whose optimization weight is zero. It is only a generic affine witness;
no physical existence claim follows.

Write Z=m+R[-1,1]^4 with nonnegative diagonal R, including zero diagonal
entries for singleton coordinates. Let C=AR, b0=b-Am. Then

\[
 Q(x)=x^TGx-2h^Tx+c,\quad
 G=C^TWC\succeq0,\quad h=C^TWb0,\quad c=b0^TWb0.
\]

Every original coordinate is retained even when its interval is a singleton.
An unused normalized coordinate does not create a physical free coordinate.

## At most 81 faces, with no singular solve

Describe a face by four symbols in `{free,-1,+1}`. On a face, fix its endpoint
coordinates and solve the stationary equations for the free coordinates
only when their principal Gram block is positive definite. Exact LDL with
strictly positive pivots performs this test and solve. The zero-dimensional
face is included. Discard candidates outside the closed cube.

There is always a minimizing face of this type. Choose a global minimizer
with as few strictly interior coordinates as possible. On those coordinates
the gradient vanishes. If their Gram block is singular, choose a nonzero
null vector supported there. Along this direction the quadratic and linear
terms both vanish. Move to the first cube boundary without changing the
objective, contradicting minimality of the number of interior coordinates.
Thus the remaining block is positive definite, or has size zero. This proof
includes G=0, zero axis weights, duplicate columns and singleton physical
coordinates. It uses no pseudoinverse or rank continuity assumption.

All arithmetic in the finite face solve is rational. After a point is
proposed, the certificate reconstitutes the actual G,h,c and checks the exact
box KKT identities. Let g=2Gx-2h. Interior coordinates require g_j=0;
x_j=1 requires g_j<=0; x_j=-1 requires g_j>=0. These imply
`g.(y-x)>=0` for every y in the cube. Since G is positive semidefinite,

\[
 Q(y)-Q(x)=g^T(y-x)+(y-x)^TG(y-x)\ge0.
\]

Consequently a KKT witness can finish the search before all 81 faces. A
resource cap without such a witness returns unresolved and supplies no
profile lower bound or exclusion. The proof verifier reconstructs KKT from
the actual caller context; it does not trust face-search history. Bit caps
limit checked retained rational sizes, not an operating-system runtime bound.

## Separate-axis scalarization is a complete certificate family

Define the upper image

\[
 U=\{(u_x,u_y): \exists z\in Z,\ Q_x(z)\le u_x,
                                  Q_y(z)\le u_y\}.
\]

It is convex by convexity of each quadratic and Z. It is closed because Z
is compact: for a convergent sequence in U, take a convergent subsequence of
the witnessing points. If the budget point `(N eta_x^2,N eta_y^2)` is outside
U, strict separation gives a nonzero vector w>=0; nonnegativity follows from
U's upward closure. Normalize w_x+w_y=1. The gap is
`V(w)-E(w)>0`. Since Q_x,Q_y are bounded on compact Z, this gap is continuous
in w. A nearby rational nonnegative weight also has a strict gap, including
the possibility of perturbing a boundary weight into the simplex.

Thus a rational axis-weight certificate exists for every incompatible fixed
problem. Slater's condition, strictly positive noise, a full-rank matrix and
a unique minimizer are unnecessary. A finite search that fails to find a
weight is unresolved, not a feasibility proof. The included schedule lists
rational simplex weights by increasing denominator. Eventual exclusion is
conditional on unbounded schedule and arithmetic resources; no uniform
finite denominator or practical complexity is asserted.

## Positive ridge as a removable certificate device

For rational delta>0 minimize `Q_delta(x)=Q(x)+delta||x||^2` on the cube.
H=G+delta I is positive definite. The same KKT test gives rational endpoint
multipliers mu_plus,mu_minus>=0 with

\[
 Hx=v,\qquad v=h+(\mu_- -\mu_+)/2,
\]

and complementary slackness. The exact regularized minimum is

\[
 V_\delta=c-\boldsymbol1^T(\mu_++\mu_-)-v^TH^{-1}v.
\]

The original profile is bracketed by

\[
 \max(0,V_\delta-4\delta)\le V\le Q(x_\delta),\qquad
 0\le V-(V_\delta-4\delta)\le4\delta.
\]

The latter bound follows from `V<=V_delta<=V+4delta`. The report exposes the
unclipped `raw_profile_lower_bound=V_delta-4delta` as well as its nonnegative
clipping. This explicitly pays for regularization; it does not silently
replace the original inverse problem with a penalized profile. That scope
addresses the warning in `AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md`.

For any supplied nonnegative multipliers, even if they are not optimal, the
same Lagrangian gives the valid original lower bound

\[
 c-\Sigma\mu-4\delta-v^TH^{-1}v.
\]

The separate source compiler can therefore treat these oracle outputs as
untrusted proposals. With E the original weighted budget, the division-free
strict gate is

\[
 \det\begin{pmatrix}G+\delta I&v\\v^T&c-\Sigma\mu-4\delta-E\end{pmatrix}>0.
\]

Since det(H)>=delta^4>0, its sign is exactly the lower-bound gap. It remains
valid through rank changes. All entries must be compiled from the **same**
actual source expressions over the **same** nonlinear cell, with one fixed
weight and multiplier vector; independent coefficient boxes can discard
the cancellations. The oracle itself makes no whole-cell claim. At a fixed
strictly incompatible problem, a separating rational weight and sufficiently
small positive rational delta retain strict exclusion; the exact face oracle
then supplies rational optimal ridge multipliers.

## Implementation and controls

`affine_rms_problem` authenticates the generic declaration.
`quadratic_data` exposes the normalized Gram, linear and constant terms.
`solve_affine_rms` proposes and exactly checks a minimizing point.
`certify_affine_rms` and `verify_affine_rms` replay its mathematical proof
without trusting optimization metadata. `search_axis_weights` is a bounded
proposal schedule. Exact integers and Fractions are accepted; binary floats
and Boolean aliases are refused. Replay uses typed canonical hashes and
actual caller-owned weights/ridge, not certificate-selected settings.

The decisive unrelated example has four shared coordinates and two copies
of the identity matrix, with targets -1 on one axis and +1 on the other.
Each axis alone fits exactly; the midpoint survives every necessary
per-row rectangle using the original N=4 noise radius. But with per-axis
RMS eta=1/2, the common weighted profile is4 and the budget is1. The automatic
weight schedule proves incompatibility with weights(1/2,1/2).

Controls also include 256 independently clipped diagonal box optima, a
dense off-diagonal KKT construction, changing-rank and rank-zero examples,
singleton boxes, original-N sparse noise, attained boundaries, arithmetic
and face caps, source/row/typed-context corruption, and 15 independently
computed inverse/adjugate determinant identities for positive ridge. These
are exact generic algebra controls, not optical trials.

## Remaining global obligation

The actual four-affine RMS profile retains hardware information absent from
the six-dimensional gain-relaxation quotient. That does not prove it varies
in every nuisance direction, has a useful global gap, or isolates the true
18 coordinates. The new source determinant must be soundly enclosed with a
strict sign over actual nonlinear cells, on a stated original-model domain.
Whole-prior coverage, physical row association and the positive separation
gap remain independent obligations. The seven-degree transmission theorem
and conditional five-unknown inverse keep their existing scopes; a blind
5–7degree initialization tolerance is not established here.
