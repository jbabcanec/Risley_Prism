> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SHARED_SCENARIO_DUAL_V19_2026_09_27.md)

# One signed row dual across scenarios and affine corners

September 27, 2026. New v19 work; frozen v1–v18 files are unchanged.
All executed values are unrelated generic examples. No optical observation,
state, rotor value, expression enclosure, derivative, forward or inverse
operation is evaluated.

The v18 fixed-feature common-baseline projection already supplies an exact
dual for **one** feature configuration. The v15 joint row/common-slope LP
already treats numerical optimization as proposal only, followed by source
reconstruction. The v18 affine-support research supplies the exact
sixteen-corner reduction and cites Boyd–Vandenberghe's support/separation
duality. This contribution does not claim a new convex duality theorem. It
selects one fixed row dual shared by a finite family of proposed nonlinear
scenarios and affine corners, with both original per-axis RMS budgets, then
rechecks it in exact arithmetic. It removes a manual dual choice from the
next whole-cell source gate.

## Finite-family problem and quantifiers

Bind distinct ordered row IDs and sample/axis keys, original sample count
\(N\), values \(y_i\), and nonnegative per-axis RMS allowances
\(\eta_x,\eta_y\). A supplied scenario \(s\) declares closed rational row
intervals \([\ell_{si},u_{si}]\). They can come from gain-box supports at a
proposed nonlinear configuration and a complete affine corner. Their origin
and coverage are **not** proved by this generic interface.

On an axis with an unspecified free baseline, impose
\(\sum_{i\in a}\lambda_i=0\). A common scalar offset then cancels exactly.
On an axis without that condition, all baseline uncertainty must already be
included in the declared row boxes. The fixed dual's support at scenario
\(s\) is

\[
 h_s(\lambda)=\sum_i\max(\ell_{si}\lambda_i,u_{si}\lambda_i).
\]

Its exact noise support is

\[
 R(\lambda)=\sqrt{N\eta_x^2\sum_{i\in x}\lambda_i^2}
             +\sqrt{N\eta_y^2\sum_{i\in y}\lambda_i^2}.
\]

One strict inequality

\[
 \lambda\cdot y-\max_s h_s(\lambda)>R(\lambda)             \tag{1}
\]

separates every declared scenario using the **same** weights. Equivalently
it separates their convex hull, including the allowed free baselines and
the product of two noise balls. Checking a different dual for each scenario
does not establish (1). Selected rows never replace original \(N\), and
duplicate sample/axis rows are refused.

This remains a finite-family result. A positive scenario certificate is
optimistic evidence for a continuous-cell separator: omitted nonlinear
configurations can invalidate it. Conversely, failure to find (1) can reflect
the convex hull, the conservative proposal objective, solver limits or a poor
proposal. It proves neither finite-union feasibility nor physical feasibility.

## A sparse LP proposal with a conservative noise objective

Let \(m_a\) be the number of selected rows on axis \(a\). Choose a rational
outward upper bound
\(c_a\ge\eta_a\sqrt{Nm_a}\), and variables \(t_a\ge0\) satisfying
\(|\lambda_i|\le t_a\) for rows on that axis. Then

\[
 R(\lambda)\le c_xt_x+c_yt_y.
\]

The selector maximizes \(\delta\), subject to

\[
\begin{split}
 z_{si}&\ge\ell_{si}\lambda_i,\quad
 z_{si}\ge u_{si}\lambda_i,\\
 \delta+\sum_i z_{si}+c_xt_x+c_yt_y-\lambda\cdot y&\le0
                         \quad\text{for every }s,\\
 t_x+t_y&\le1,
\end{split}                                                    \tag{2}
\]

and the requested zero-mass equalities. An empty axis has \(t_a=0\).
Normalization removes the homogeneous scale ambiguity. It does not fix
hardware or give each scenario independent weights. With \(m\) rows and
\(S\) scenarios, the specification has \(m+3+Sm\) variables,
\(2m+1+S(2m+1)\) inequalities and at most two equalities. Matrices are sparse;
variable, constraint and nonzero limits are checked before allocation.
The square-root coefficient is rounded outward by integer comparisons.

The infinity-norm majorant is intentionally conservative. For dense balanced
weights it can equal the Euclidean support; for sparse or unequal weights
it can lose a separator. No completeness or optimality claim is made for
this proposal mechanism. A future SOCP proposer can use the same exact
checking interface without changing the proof obligation.

The numerical optimizer is untrusted. Its support variables, objective,
status and claimed margin never enter a certificate. Only its row weights
are rounded to rationals. Subtracting the exact mean on each required axis
restores zero mass. A common positive rescaling, if needed, restores the
proposal normalization. These changes can destroy a numerical margin, so
the implementation recomputes every support and the **sharper Euclidean**
noise expression from the final rational vector. Strict comparison of the
two square roots preserves signs before squaring. Equality is unresolved.
Resource or solver failure also remains unresolved.

## A shared-constraint example

Use four generic rows on one axis, \(N=4\), \(\eta=1/2\), and \(y=0\).
Two scenario centers are

\[
 f^{(1)}=(2,0,-2,0),\qquad f^{(2)}=(0,2,0,-2).
\]

Each row initially has an additional independent interval radius \(1/4\).
For each center the control supplies all sixteen corners of a four-coordinate
generic affine box. A common distance \(d\in[1,2]\) scales both the feature
center and its interval radius; the corners also add a shared affine
baseline shift. Thus 32 distinct scenario declarations must share one dual.
A free baseline is allowed and is canceled by zero mass, not fixed to its
true value. The distance corners change the actual support bound.

The separate exact v18 profiles have residual directions
\((-7/4,0,7/4,0)\) and \((0,-7/4,0,7/4)\). Each fails even noiseless
separation of the other scenario. The joint selector instead finds

\[
 \lambda=(-1,-1,1,1).
\]

Each of the 32 supports is \(-3d\), with \(d=1\) or \(2\). Their maximum
is \(-3\), so the gap is 3 and the original RMS support is 2, proving strict
finite-family separation. No scenario uses different weights, and no affine
corner is silently omitted. Choosing the larger distance alone would give
the wrong maximum.

## Why a complete whole-cell recheck is indispensable

The nonlinear generic family

\[
 f(q)=(q(q+1),q(q-1),-q(q+1),-q(q-1)),\quad q\in[-1,1]
\]

has precisely those two endpoint centers, but \(f(0)=0=y\). Thus the same
positive finite-scenario certificate coexists with an exact interior fit.
Its combined weighted expression is \(-4q^2\), whose whole-interval upper
bound is zero. A whole-cell support gate must retain this family.

In contrast the affine generic family

\[
 g(q)=(1+q,1-q,-1-q,-1+q)
\]

has the same endpoint centers and the fixed combined expression \(-4\).
With positive shared distance \(d\in[1,2]\), its support is \(-4d\),
and the complete four-affine corner gate can prove the uniform separation.
These are free mathematical examples, not optical trajectories or records.

The export payload is exactly
`{'row_ids': ordered_ids, 'row_weights': exact_weights}`. The companion v19
affine-baseline support gate must match those IDs, reconstruct the actual
source/context, preserve the complete nonlinear cell and all sixteen affine
corners, and apply the same original RMS contract. The scenario certificate
and optimizer metadata have no authority to bypass that gate. Generic
whole-cell rechecks can execute; original optical wrappers remain source-only.

## Scope and replay

`shared_scenario_dual_v19_2026_09_27.py` reconstructs every canonical input
context before checking it. Typed digests distinguish Boolean/integer
aliases. Replay binds row IDs, axes, targets, every scenario interval,
original \(N\), both allowances and baseline conditions. It never trusts
certificate-selected scenario coverage or asserted source provenance.

This is an automatic fixed-dual proposal, followed by an exact finite
support proof and a separate whole-cell obligation. All eighteen original
unknowns remain the source gate's inputs. Neither successful generic controls
nor the symbolic API establish useful actual optical exclusion, whole-prior
confinement, fast blind recovery or a physical candidate.
