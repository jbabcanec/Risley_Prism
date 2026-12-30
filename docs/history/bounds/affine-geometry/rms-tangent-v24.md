> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RMS_TANGENT_V24_2026_09_27.md)

# A ridge-free moving residual-dual source certificate

This v24 component is an alternative whole-cell certificate for the same
four-affine profile, not a new elimination dimension or a global inverse
theorem. Numerical controls use unrelated generic matrices and expressions.
Actual optical compilation is symbolic: all target/noise inputs remain
formal, and all numerical optical entrypoints are patched to fail in the
source controls. Frozen v1-v23 are unchanged.

## 1. Prior relation and the new implementation choice

The 14+4 affine decomposition dates to September17. Frozen v19 selects one
rational row-weight vector common to all proposed nonlinear scenarios and
affine corners; its finite-scenario result requires a fresh whole-cell source
gate. Frozen v23 already retains actual shared nonlinear coefficients in an
all-row RMS Gram determinant. That determinant has a source-dependent
effective dual; moving duals themselves are not first introduced here.

The present certificate uses the standard support plane of a convex
quadratic, equivalently its quadratic Fenchel dual, at a caller-fixed
normalized affine anchor. It requires no ridge, inverse, determinant or
rank choice. The four gradient expressions are collected **before** their
absolute-value support is applied. This implementation order retains
cross-row cancellations that collecting a final expression with opaque
absolute values would lose. The entire original source domain prefix remains.

At a fixed coefficient problem this is ordinary convex duality, not a
stronger exact profile. Relative to v23 it avoids the 4delta loss and high
degree determinant, while sometimes giving a weaker bound at a poor anchor.
Neither method dominates all finite whole-cell choices. The nonconvex family
below explains why one fixed row dual may fail, while a source-dependent
residual dual works. It is not evidence that v23 would fail on that family.

## 2. Exact tangent certificate and original noise

Retain the entire affine box z=m+Rx, x in[-1,1]^4, including singleton
coordinates. On every selected original row write residual C_i(q)x-b_i(q),
where C_i=A_i R and b_i=y_i-beta_i-A_i m. For fixed weights w_x,w_y>=0
with sum1, set

    Q_q(x)=sum_i w_axis(i)*(C_i x-b_i)^2
          =x^T G x-2h^T x+c,
    G=C^T W C, h=C^T W b, c=b^T W b.

G is positive semidefinite at every actual source coefficient realization,
even when its rank changes. Let a in[-1,1]^4 be a fixed rational normalized
anchor. Define g(q)=2(Ga-h), and I(q)=c-a^TGa. The exact identity is

    Q_q(x)=I(q)+g(q).x+(x-a)^T G(q)(x-a).

Consequently

    Q_q(x)>=L_a(q):=I(q)-sum_j |g_j(q)|.              (1)

There is no claim that a is a physical affine solution. It is a certificate
choice in the normalized box; the same coefficient expressions define the
quadratic and its gradient. This operation does not differentiate optics.

For original per-axis sample count N and allowances eta_x,eta_y, compatibility
on selected rows implies

    Q_q(x)<=E=N*(w_x*eta_x^2+w_y*eta_y^2).

The selected count never replaces N. The scalar certificate is
`L_a(q)-E>0` on the whole declared nonlinear cell. Strict positivity excludes;
equality, arithmetic failure or an unresolved interval retains the cell.
One weighted use of the original two RMS budgets is charged. There are no
independent row errors or additional noise budgets for different supports.

For the Fenchel interpretation take
u(q)=sqrt(W)*(C(q)a-b(q)). The inequality
`||v||^2>=2u.v-||u||^2`, followed by exact support of the common affine cube,
is exactly (1). The residual dual u moves with q even though a is fixed.
No numeric square root of a weight is needed in the compiler: it uses W
directly. Thus zero axis weight is retained.

## 3. Exact scope of completeness

At a fixed coefficient problem, let a be any minimizer of Q on the cube.
Its normal-cone condition is `g.(x-a)>=0` for every cube point x. Therefore
`min_x g.x=g.a` and (1) equals Q(a), the exact box minimum. Rank, uniqueness,
positive noise and interior optimality are unnecessary.

The frozen v23 oracle supplies such a rational minimizer for rational
coefficients, including degenerate faces. For arbitrary real coefficients,
the bound in (1) is continuous in a; rational anchors approximate any
minimizer and retain a strict separation gap. The v23 closed convex
two-axis upper-image argument likewise supplies rational nonnegative axis
weights for every strictly incompatible fixed problem. Together these
give a complete **family** of strict fixed-coefficient certificates.

They do not say one fixed anchor or weight works over every nonlinear box.
If a compact nonlinear set has a strict positive incompatibility gap and
continuous coefficient functions, each point has a strict rational-anchor
certificate on a neighborhood. Compactness gives a finite subcover. This
existential statement supplies no useful box count or runtime. It assumes
the strict gap; it cannot establish global identifiability or eliminate
genuine ambiguities. Implemented caps and interval dependency can still
leave a box unresolved.

## 4. A nonconvex family no fixed row dual separates

This is an unrelated generic example, not an optical scan. For q in[-1,1],
one active affine coordinate x in[-1,1], and three retained unused columns,
take

    C(q)=(-2q,1-q^2)^T,  b(q)=(1-q^2,2q)^T.

Then C^T b=0 and

    ||C(q)x-b(q)||^2=(1+q^2)^2*(1+x^2)>=1.            (2)

The anchor a=0 has g=0 identically. With both rows on one axis, original
N=2 and eta_x=1/4, the collected tangent surplus is enclosed exactly by
[7/8,31/8] on the whole q interval. The uncollected natural interval formula
loses the orthogonality and does not exclude.

At(q,x)=(-1,0) and(1,0), the actual residuals are(0,2) and(0,-2). Their
midpoint is0. Therefore0 belongs to the convex hull of the entire residual
family. No fixed real row functional can be strictly positive on the whole
family, and no fixed linear separator can distinguish0 from this union.
This impossibility includes unnormalized weights and is stronger than a
finite proposal failing to find a weight. It concerns one common fixed
linear separator, not multiple nonlinear certificates or nonlinear feature
separation. The moving quadratic residual dual in (2) succeeds nonetheless.

Multiplying b(q) by q creates an exact interior fit at q=0,x=0 while both
outer endpoints still exclude. The whole-cell tangent correctly fails to
exclude that region. This guards against turning endpoint or finite-scenario
success into a nonlinear-cell proof.

## 5. Correlation-preserving construction and replay

`compile_tangent_program` accepts the frozen v23 generic row interface,
actual output names, ordered original(sample,axis) keys, four-affine box,
N, normalized weights and anchor. Targets and both RMS allowances are
appended as formal inputs. It directly forms

    I=sum_i w_i*(b_i^2-(C_i.a)^2),
    g_j=2*sum_i w_i*C_ij*(C_i.a-b_i).

The grouped surplus is always retained. The frozen exact polynomial engine
expands only addition, negation, multiplication and square over exact DAG
atoms; roots, reciprocal and min/max remain exact opaque atoms. It separately
collects I and all four g_j before creating abs(g_j)=max(g_j,-g_j). It does
not cancel a denominator against its numerator, invent a root branch, or
discard the domain of an unused original node. Term/degree/bit limits use
exact whole-node fallback, never truncated polynomials. A global collection
limit falls back transactionally to the complete grouped DAG.

The numerical generic gate intersects valid grouped/collected enclosures
of the **same** surplus and requires its lower endpoint to be positive.
Typed replay reconstructs actual source, row mapping, box, weights, anchor,
input cell, targets, noise and resource settings. A modified proposal's
claimed objective or source flag has no authority. Anchor/weight inputs are
exact int/Fraction only; inherited source coefficient literals retain the
frozen exact stored-binary semantics for floating literals.

## 6. Original source association, kept separate from numerical execution

`compile_optical_tangent` reconstructs the frozen actual coefficient
extension and attaches the new tangent program to its entire prefix. It
retains all fourteen nonlinear inputs, all four affine physical coordinates,
native bounds, physical prism order, exact clock and original row indices.
Added source restrictions stay in the authenticated source fingerprint;
the full native four-box remains a sound outer fiber if an attached source
narrows an affine bound. Zero wedge and speed-collision branches are retained.
Source construction does not prove physical existence.

Universal extension mode inherits its proved agreement on transmitted
outer-prior points; it does not assert uniformly positive later exit roots.
Data-extension mode retains its separate margin premises. The future numeric
wrapper verifies actual source and caller input bounds, and when a radius R
is supplied requires `R-|y_i|>=0` and `(R-|y_i|)^2>=N*eta_axis^2` before using
the data-dependent agreement theorem. This derives the necessary output cap
from the same original noise balls. Those optical numerical wrappers are
implemented for later authorized work but never executed here.

Generic controls include the exact convex-hull obstruction, hidden fit,
243 rational cube comparisons at three arbitrary anchors, an exact optimal
box-anchor comparison, rank-zero/noise-boundary cases, and replay/domain/cap
adversaries. Actual sparse and full200 source programs are only compiled and
replayed symbolically with numerical APIs patched. The full200 run uses an
explicit bounded collection budget and reports its fallback status honestly.
No useful actual optical cell exclusion, full18 recovery, or blind angular
initialization tolerance has been proved.
