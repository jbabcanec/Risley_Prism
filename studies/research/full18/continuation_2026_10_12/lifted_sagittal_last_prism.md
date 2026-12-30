# A small lifted last-prism system instead of degree-64 norm coefficients

Date: October 12, 2026.

## Result and scope

The existing exact sagittal reduction already removes the last squared glass
index and all four geometry coordinates on a guarded generic chart, leaving
thirteen optical coordinates. This note does **not** improve that dimension
count. It gives a different representation of the same necessary sagittal
information: retain three upstream geometry coordinates, replace the last
distance and squared index by three lifted coordinates, and solve an affine
system intersected with one quadratic equation. A full-rank chart needs only
three-by-three determinants. This avoids constructing the degree-64 norm
polynomials and their subresultant at each retained-optics trial.

For exact observations, the resulting rows plus explicit signs are equivalent
to all original sagittal equations. They are not equivalent to the entire
optical inverse; the positive-root final refraction, traversal, original
bounds, and both coordinates of every observation still require verification.
For bounded-error observations, a related affine outer relaxation supplies
sound exclusions but does not determine an exact index by substitution.

The new point is the common lift `(d^2,d,n_3^2)` and its small determinant
chart, not the sagittal identity itself. No numerical optical recovery,
full-prior runtime improvement, generic nonzero-pivot proof, or Lean
verification is claimed. The imported sources listed in
`../SOURCE_SNAPSHOT.json` are unchanged.

## 1. Coefficients from retained optics and upstream geometry

Follow `../theory/exact_sagittal_index_elimination.md`. Let `x` denote the
thirteen retained optical coordinates: the first two indices, three wedges,
three phases, three speeds, and the two incident-beam coordinates. At sample
`k`, trace the first two prisms conditionally on `x` to obtain

\[
p_k=T_k b+c_k g+e_k,\qquad q_k\in\mathbb R^2,
\]

where `q_k` is the external transverse direction cosine entering prism 3.
Put `z=(b_x,b_y,g)`. The position `p_k` is affine in `z`; the direction
`q_k` and final wedge slope `u_k` are independent of `z`. Retain all upstream
optical predicates and geometry-dependent traversal inequalities.

With planar determinant `[v,w]=v_x w_y-v_y w_x`, define

\[
\alpha_k=|q_k|^2,\quad \delta_k=[q_k,u_k],\quad
A_k(z)=[y_k-p_k,q_k]-3\delta_k,\quad
B_k(z)=[y_k-p_k,u_k].
\]

Both `A_k` and `B_k` are affine in `z`. The known exact sagittal equation is

\[
A_k-d\delta_k+H_k B_k=0,\qquad
H_k=\sqrt{G-\alpha_k}>0,\qquad G=n_3^2.                 \tag{1}
\]

On the original strict external branch `alpha_k<1` and
`G in [169/100,81/25]`, so `G-alpha_k>0` automatically. This observation
does not remove any other Snell or traversal predicate.

## 2. Exact affine lift and unsquared signs

Introduce `D=d^2`, retaining `d in [50,200]`. Squaring (1) yields a row
linear in the same three lifted unknowns at every sample:

\[
\underbrace{(\delta_k^2,-2A_k\delta_k,-B_k^2)}_{m_k(z)}
\begin{pmatrix}D\\d\\G\end{pmatrix}
=-A_k^2-\alpha_kB_k^2=:r_k(z).                         \tag{2}
\]

This is one common lift for the whole record, not independent values of
`D,d,G` at different samples. Add the one quadratic equation

\[
D=d^2                                                       \tag{3}
\]

and the unsquared branch conditions

\[
(A_k-d\delta_k)B_k\le 0\quad\hbox{for every }k.              \tag{4}
\]

**Equivalence theorem.** For fixed `x,z`, positive `G-alpha_k`, and the
original distance/index bounds, (2)--(4) hold if and only if all equations
(1) hold.

Proof: (1) immediately gives (2)--(4). Conversely, (2)--(3) imply
`(A_k-d delta_k)^2=(G-alpha_k)B_k^2`. If `B_k=0`, the first factor is also
zero, so (1) holds. Otherwise both factors are nonzero, and (4) forces
opposite signs. Consequently `A_k-d delta_k=-sqrt(G-alpha_k)B_k`, which is
(1). Thus no division by `delta_k` or `B_k` and no deletion of their zero
strata is needed.

This proves equivalence to the sagittal equations only. These equations
discard the other component of the final optical position relation.

## 3. A three-by-three rational chart

Choose three sample rows with invertible matrix `M_I(z)` and let

\[
\Delta=\det M_I,\quad
\Delta_D=\det M_I[D\leftarrow r_I],\quad
\Delta_d=\det M_I[d\leftarrow r_I],\quad
\Delta_G=\det M_I[G\leftarrow r_I].
\]

Then

\[
D=\Delta_D/\Delta,\qquad d=\Delta_d/\Delta,\qquad
G=\Delta_G/\Delta.                                         \tag{5}
\]

Keep `Delta != 0`, the distance/index bounds, (4), all other rows, and

\[
\Delta_D\Delta-\Delta_d^2=0.                                \tag{6}
\]

For any other sample, its exact row-consistency polynomial is

\[
\delta_k^2\Delta_D-2A_k\delta_k\Delta_d-B_k^2\Delta_G
+(A_k^2+\alpha_kB_k^2)\Delta=0.                             \tag{7}
\]

These equations reconstruct all sagittal candidates on the chart.
Denominator clearing must retain its sign when checking inequalities.
For example, (4) is equivalently

\[
(A_k\Delta-\delta_k\Delta_d)B_k\Delta\le0.                 \tag{8}
\]

The reconstruction produces sixteen searched coordinates `(x,z)`, compared
with the existing thirteen-coordinate norm/subresultant representation.
Alternatively, for each fixed `x`, solve the three-variable polynomial
system in `z` and reconstruct `d,G` by (5), rather than treating `z` as an
additional outer search. Neither organization is yet shown faster.

### Exact degrees in the three upstream geometry coordinates

With `x` and observations treated as fixed coefficients, the three matrix
columns in (2) have degrees `0,1,2` in `z`, and the right side has degree
at most two. Therefore

\[
\deg_z\Delta\le3,\quad\deg_z\Delta_D\le5,\quad
\deg_z\Delta_d\le4,\quad\deg_z\Delta_G\le3.
\]

Equation (6) has degree at most eight and (7) has degree at most five.
For a selected five-row system, one may therefore use a degree-eight
equation and two degree-at-most-five equations in three variables, plus
the guards. If their complex common zero set is zero-dimensional, ordinary
Bezout gives the conservative bound 200 counted with multiplicity. This
conditional bound is not better than the earlier degree-64 index bound;
the potential benefit is small, sparse expressions and retained real
branches. Degenerate or positive-dimensional systems must remain.

These are degrees **in `z` only**. The coefficients still contain the
nonlinear upstream optical trace and sampled rotors. This does not prove
degree eight in all native coordinates or a low full18 complexity bound.

### Singular charts and conditioning

If a chosen three-row determinant vanishes, try another pivot or retain
the exact affine fiber

\[
\{(D,d,G):M(z)(D,d,G)^T=r(z),\ D=d^2,\text{ bounds and (4)}\}.
\]

Ranks zero, one and two are not rejection conditions. At each fixed `x,z`
they leave an explicitly described affine space intersected with a
quadric, signs, and bounds. Retaining this fiber gives a complete
sagittal representation even when every three-row pivot vanishes.

No claim is made here that a fixed three-row chart is generically valid
on the full physical domain. The existing five-by-five sagittal Jacobian
witness does not by itself prove this different matrix has rank three.
The determinant `Delta` can also be small; stable numerical reconstruction
or interval contraction needs verified pivot bounds. An exact formula
alone supplies no useful conditioning estimate.

## 4. Bounded error: sound affine slabs, not exact substitution

Let each actual screen position be `y_k+e_k`, with
`||e_k||_infinity <= epsilon`. The same physical solution satisfies

\[
|A_k-d\delta_k+H_k B_k|
\le\epsilon\|q_k+H_k u_k\|_1.                            \tag{9}
\]

This follows by taking the single sagittal projection of the actual
two-coordinate error. It preserves the fact that both altered row
coefficients come from one shared two-coordinate error at that sample.

Write `a_k=A_k-d delta_k`, and let

\[
Q_k=a_k^2-(G-\alpha_k)B_k^2.
\]

Factoring `Q_k=(a_k+H_k B_k)(a_k-H_k B_k)` gives the necessary bound

\[
|Q_k|\le
\epsilon\|q_k+H_k u_k\|_1 (|a_k|+H_k|B_k|).              \tag{10}
\]

For fixed `x,z`, put

\[
H_{k,+}=\sqrt{81/25-\alpha_k},\qquad
C_k=\epsilon(\|q_k\|_1+H_{k,+}\|u_k\|_1)
 (|A_k|+200|\delta_k|+H_{k,+}|B_k|).
\]

Every compatible system then satisfies the **affine** slabs

\[
|m_k(z)(D,d,G)^T-r_k(z)|\le C_k.                         \tag{11}
\]

Together with the distance/index bounds and `D=d^2`, these form a
three-variable necessary relaxation. Replacing `D=d^2` by its valid convex
outer bounds gives inexpensive further relaxations. On any interval
`d in [l,u] subset [50,200]`, valid bounds include

\[
D\le(l+u)d-lu,\qquad D\ge 2t d-t^2\quad(t\in[l,u]),
\]

with any finite set of tangent points `t`. Thus an ordinary LP can prove
infeasibility; exact or outward-rounded certificates must validate the
proposed exclusion. Finer distance intervals strengthen the relaxation.
For optical or geometry boxes, all variable coefficients and right sides
must also be enclosed soundly; pointwise infeasibility alone excludes
only that point.

Passing these tests proves neither feasibility nor recovery. In particular,
substituting noisy `y` into (5) and keeping just that value is unsound:
positive-noise feasible distances and indices generally form intervals.
The exact sign condition (4) also cannot simply be imposed on reported
noisy positions. Full noisy candidates use the original shared geometry
and observation inequalities, physical branch, and complete record.

## 5. Intended next use and limits

The immediate implementation target is a conditional last-prism contractor:
use an optical/upstream-geometry box to form sound slabs, contract the
small lifted fiber, and reject only from a verified infeasibility witness.
On exact-data boxes with a protected pivot, use the small determinant
chart and degree-five/eight residuals. Unresolved branches retain the
existing exact graph and complete fallback.

This is a proved representation change with a plausible computational
advantage. Establishing that advantage requires measured coefficient
cost, interval tightness, and subdivision counts on a declared problem.
None have been measured here, and no whole-prior recovery is claimed.
