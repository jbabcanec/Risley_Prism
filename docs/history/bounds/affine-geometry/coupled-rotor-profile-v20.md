> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/COUPLED_ROTOR_PROFILE_V20_2026_09_27.md)

# A coupled fixed-feature RMS profile and exact separation witnesses

September 27, 2026. New v20 work. Frozen v1–v19 files are unchanged. Only
unrelated generic data, free algebra and exact scalar controls are evaluated.
No optical observation, feature, physical rotor, state or numerical source
expression is instantiated.

The v18 profile is complete for one common baseline plus independent row
intervals. The v19 screen retains shared amplitude–distance products but
uses a chosen row support dual; its scenario selector does not prove a
continuous cover. This contribution constructs the full fixed-feature
polyhedral row relaxation, including shared products and optional exact
row couplings, and proves completeness of its separation certificate family
under the two original RMS budgets. The implemented numerical LP remains an
untrusted, conservative proposer, not a complete numerical SOCP solver.

## The declared convex problem

Fix ordered row IDs and original sample/axis keys. Let \(u_{ij}\) be three
signed fixed features per row, with declared gain bounds
\(L_{ij}\le\gamma_{ij}\le U_{ij}\). Let

\[
 K=\{(d,r):d_-\le d\le d_+,\quad
               a_j^-d\le r_j\le a_j^+d\},\qquad d_->0,
\]

with nonnegative amplitude bounds. This is exactly the v19 common-product
polytope, with its complete sixteen corner images. Zero amplitudes and
singleton coordinates are retained.

Define \(\ell_{ij}=\min(L_{ij}u_{ij},U_{ij}u_{ij})\) and
\(v_{ij}=\max(L_{ij}u_{ij},U_{ij}u_{ij})\). The selected fitted row vector
\(F\), two common baseline variables \(B\), and the **same** \((d,r)\) for
all rows obey

\[
 B_{a(i)}+\sum_j\ell_{ij}r_j\le F_i
 \le B_{a(i)}+\sum_jv_{ij}r_j.                           \tag{1}
\]

Each row interval is exactly the range of its independent gain box because
\(r_j\ge0\). Optional constraints are finite declared linear bands
\(c^-\le e\cdot F\le c^+\), including duplicate-state equalities. Baseline
intervals can be supplied or left free. These give one closed polyhedron
\(P\) in \((x,B,F)\), where \(x=(d,r)\in K\). No gain or baseline is
silently supplied from truth.

The implementation exposes every remaining inequality as

\[
 C_lx+G_lB+A_lF\le b_l.                                 \tag{2}
\]

The \(A,G\) blocks are constant rational row/baseline coefficients. This is
the interface for a later whole-cell source transport: fixed multipliers can
keep those cancellations exact while only \(C,b\) vary with nonlinear
coordinates. This module itself declares no such source binding.

For original sample count \(N\), let
\(E_a(\tau)=\{e_a:\|e_a\|_2\le\sqrt N(\eta_a+\tau)\}\), with
\(\eta_a,\tau\ge0\). Rows may be a selected subset; \(N\) is unchanged.
The excess profile is

\[
 V=\inf\{\tau\ge0: y\in C+E_x(\tau)\times E_y(\tau)\},
 \qquad C=\operatorname{proj}_F P.                       \tag{3}
\]

Set \(V=+\infty\) if \(P\) is empty. For nonempty \(P\), the infimum is
finite and attained: \(C\) is a polyhedron, hence closed, and a bounded
sequence of profile levels restricts \(F\) to a compact neighborhood of the
fixed data. Thus \(V=0\) means compatibility with this declared relaxation.
It does not imply optical realizability or uniqueness.

## Exact finite support certificate

Choose rational \(\alpha_l\ge0\) with exact \(G^T\alpha=0\), and set

\[
 \lambda=A^T\alpha,\quad c=C^T\alpha,\quad
 H=\alpha\cdot b+\max_{v\in\operatorname{vertices}(K)}(-c\cdot v).
                                                               \tag{4}
\]

For every point of \(P\), summing (2) proves \(\lambda\cdot F\le H\).
No cancellation of the bounded product coefficients is required; their
residual is supported over the same sixteen common-distance vertices.
Independent product intervals are unnecessary. Exact baseline cancellation
is mandatory because the baseline coordinates in (2) remain unbounded;
any declared baseline bounds are themselves included among those inequalities.

Consequently

\[
 \lambda\cdot y-H>
 \sqrt{N(\eta_x+\tau)^2\|\lambda_x\|_2^2}
 +\sqrt{N(\eta_y+\tau)^2\|\lambda_y\|_2^2}               \tag{5}
\]

proves \(V>\tau\). All cuts and row bands first form **one** signed
\(\lambda\). The two original RMS budgets are then charged once, not once
per edge or multiplier. The strict two-radical comparison retains its sign
conditions before squaring. Equality gives no exclusion. A zero row dual
with \(H<0\) proves that the linear relaxation itself is empty, independently
of noise.

This weak-dual implication needs no Slater condition, rank premise,
nonzero amplitude or strict feasible point. `certify_coupled_dual` rebuilds
all blocks and all sixteen supports from the actual declared problem.
It does not trust a proposed objective or support value.

## Completeness of the certificate family, not of the proposer

The family (4)–(5) is complete for **strict incompatibility of the declared
fixed rational relaxation** at each fixed \(\tau\ge0\).

If \(P\ne\varnothing\), the Minkowski sum
\(C+E_x(\tau)\times E_y(\tau)\) is closed because \(C\) is closed and
the noise set is compact. A point outside that closed convex set admits
strict separation. The separating \(\lambda\) has finite support on
\(C\). Maximizing \(\lambda\cdot F\) over the linear polyhedron \(P\)
has an attaining LP dual. Splitting its multipliers between (2) and the
inequalities defining \(K\) gives \(\alpha\ge0\), \(G^T\alpha=0\) and
\(A^T\alpha=\lambda\). The LP product multipliers upper-bound the vertex
support in (4); weak duality gives the reverse inequality. Hence (4) attains
the exact support of \(C\), and (5) follows.

If \(P\) is empty, ordinary linear Farkas separation gives such an
\(\alpha\) with \(A^T\alpha=G^T\alpha=0\) and \(H<0\). The base product
polytope itself is nonempty, so the contradiction cannot be attributed to
invalid product bounds hidden in the constructor.

All linear coefficients in this module are rational. The cone
\(\{\alpha\ge0:G^T\alpha=0\}\) is a rational polyhedral cone; rational
points are dense in each of its faces. The vertex maximum and the two noise
norms are continuous. Therefore a strict real certificate can be replaced
by a rational one while keeping exact cancellation. This is an existence
result for finite exact certificates, including zero noise and degenerate
products. It does not imply that a particular rounded solver output finds
one, nor that rational primal witnesses decide every boundary case.

The retained Boyd–Vandenberghe author text, *Convex Optimization* (2004),
Section 4.4.2, printed p.156, identifies the primal profile constraints as
SOCP constraints. Section 5.2.3, pp.226–227, explicitly distinguishes convexity
from strong duality and notes the affine-constraint LP specialization.
Sections 8.1.2–8.1.3, pp.399–402, supply point separation and support duality.
The text is retained under `tmp/common_baseline_affine_research_v18_2026_09_27/`.
We use polyhedral projection plus strict separation, not an unverified
SOCP Slater assertion at zero-noise boundaries.

## Numerical proposal and primal upper witnesses

The proposal LP uses \(\alpha\ge0\), \(\sum\alpha\le1\), exact baseline
balance equations, sixteen epigraph constraints for (4), and variables
\(t_a\ge\|\lambda_a\|_\infty\). A rational outward coefficient
\((\eta_a+\tau)\sqrt{Nm_a}\) upper-bounds that axis's noise by its product
with \(t_a\). This conservative LP need not detect every SOCP separator.

Only proposed multipliers are retained. Rational rounding clips negative
proposal entries to zero. If rounding leaves a baseline coefficient, adding
a nonnegative multiplier of a known opposite baseline row restores exact
balance. This can weaken the proposal, so the final signed row weights,
product support and sharper Euclidean noise are always recomputed. A solver's
success flag, epigraph, objective and claimed margin are not evidence.
Caps, failed proposals and weak results remain unresolved.

A separate exact primal checker validates a supplied common product point,
both baselines, the full fitted vector, every coupling and the two squared
noise budgets. A valid witness at slack \(\tau\) proves only \(V\le\tau\)
for the declared relaxation. It is not a physical existence certificate.
Calling the dual at threshold \(\tau\) uses \(\eta+\tau\); callers must not
charge the same allowance again outside this profile definition.

## A coupling fixture that independent checks miss

There are six generic rows on one axis, with values \((0,1,0,1,0,1)\),
\(N=6\), and \(\eta=1/3\), so the one original energy budget is \(2/3\).
All features are \((1,0,0)\), gains are \([0,1]\) in that component,
\(d\in[1,2]\), amplitudes \((1,0,0)\), and the baseline is free.
The uncoupled row cone fits the generic values exactly with \(d=r_1=1\),
\(B=0\). Now impose three disjoint duplicate-pair equalities.

Any one equality alone is compatible: replacing its pair by \((1/2,1/2)\)
costs energy \(1/2\le2/3\), and all other rows stay at their data. The three
equalities jointly require at least \(3/2\), attained by all fitted rows
equal to \(1/2\). The excess profile is exactly \(1/2-1/3=1/6\).
The automatic dual combines the three equality rows before charging noise;
the simple exact choice gives alternating weights \(\mp1/3\), support zero,
data gap one and noise \(2/3\). It excludes at zero added slack and retains
the exact profile boundary \(1/6\).

A second generic fixture has noiseless rows requiring unequal products
\(r_1,r_2\) although both must equal the same \(d\). Independent product
boxes fit; the common-product residual support is identically zero and
excludes. These fixtures show effects of shared constraints, not optical
recoveries. They do not assert that arbitrary declared row couplings have
been proved for a physical source.

## Remaining global obligation

The fixed features and coupling inequalities require independent actual-source
proofs before optical use. A complete fixed-feature relaxation still need
not identify the rotor coordinates: its row-gain relaxation can admit false
fits. Useful global confinement requires an observation-dependent positive
gap outside the retained rotor region, or valid sharper couplings that
produce that gap. Zero and weak wedges and aliases prevent a universal
noise-stable claim. Whole-cell transport must retain the constant row/baseline
blocks and enclose the varying coefficient/right-hand-side expression; no
Hausdorff continuity of moving edge constraints is assumed here.
