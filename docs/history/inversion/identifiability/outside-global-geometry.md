> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTSIDE_GLOBAL_GEOMETRY_2026_09_17.md)

# Outside perspective: exact planar fibers and a missing uniform-bound obstruction

September 17, 2026. Symbolic derivation and read-only source inspection only.
No optical forward evaluation, inverse decision, archived-case experiment,
population replay, or new recovery was run. The model is the strict reduced
per-axis map in `risley_lattice/fmodel.py`. All eighteen physical coordinates
remain unknown. Read together with [GLOBAL_INVERSE_DESIGN.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_INVERSE_DESIGN.md),
[GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md), and
[FAILURE_THEORY.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FAILURE_THEORY.md).

Two concrete conclusions follow. First, the four-dimensional compatible affine
fiber admits an exact two-dimensional polygon representation, with both source
coordinates recovered as full intervals. Its deterministic minimax residual has
an explicit formula. Second, the compensated weak-glass mixed derivative cannot
have one finite upper bound on the whole strict physical prior: a downstream
exit approaching total internal reflection makes it diverge. The latter does
not contradict the existing theorem on compact families with uniform positive
branch margins; it explains why that premise cannot simply be dropped.

Neither conclusion supplies the missing global confinement of the fourteen
nonlinear coordinates or classifies another archived failure.

## 1. The source-position coefficient is strictly positive

Fix a time, an axis, and the fourteen nonlinear coordinates q. Let a prism's
exit slope be m, its glass ray slope v, and its outgoing air slope w. Propagating
from one flat plane through this prism to the next flat plane gives

\[
 P_e=\frac{P+3v}{1-mv},\qquad
 P'=P_e+w(g-mP_e)
    =H P+3Hv+gw,
 \qquad H=\frac{1-mw}{1-mv}.                 \tag{1}
\]

For the third prism g denotes the workpiece distance. Write its exit normal as
(s,c), c>0, m=s/c, and outgoing air unit direction as (X,Z). The strict
transmitted root is chi=cZ-sX>0. Consequently

\[
 1-mw=\frac{\chi}{cZ}>0.
\]

The prior-derived denominator bound in GLOBAL_OPTICAL_MARGINS is
1-mv>=7/12. Thus H>0, and the coefficient of the initial source position in a
complete axis trace is

\[
                  h=H_1H_2H_3>0.           \tag{2}
\]

This holds for either sign of a wedge, any speeds and collisions, and every
physical prism order. No positive lower bound for h on the whole strict prior
is claimed. In fact it can tend to zero at an exit critical angle.

There is also an exact optical interpretation. Let x=sin(theta_in), and let
f(x)=sin(theta_out) be the prism's air-to-air angular map. Differentiating Snell
on its strict branch gives H f'(x)=1. Products give h f_stack'(x)=1. This is the
triangular canonical ray map underlying the positivity; equation (1) alone is
enough for all the projection arguments below.

## 2. Exact projection to the shared geometry plane

Write the observation at sample r of axis a in {x,y} as

\[
 F_{ar}=b_{ar}(q)+u_{ar}(q)d+v_{ar}(q)g+h_{ar}(q)p_a,
 \quad h_{ar}(q)>0,                         \tag{3}
\]

where d=d_W, g=gap, and p_x,p_y are the unknown source offsets. Let the original
geometry rectangle be D, the source prior be p_a in [L_a,U_a], and the declared
deterministic observation allowance be eta_ar>=0. Define

\[
 w_{ar}(q,d,g)=y_{ar}-b_{ar}-u_{ar}d-v_{ar}g.
\]

**Theorem 1 (exact polygon and interval fiber).** For fixed physically
admissible q, define K(q) subset D by the following linear inequalities in
(d,g), separately for every axis:

\[
 h_{as}(w_{ar}-\eta_{ar})
       \le h_{ar}(w_{as}+\eta_{as})\quad\text{for all }r,s,       \tag{4}
\]

\[
 w_{ar}-\eta_{ar}\le h_{ar}U_a,\qquad
 h_{ar}L_a\le w_{ar}+\eta_{ar}.                              \tag{5}
\]

The complete compatible affine fiber is exactly

\[
 \{(d,g,p_x,p_y):(d,g)\in K(q),\ p_a\in I_a(q,d,g)\},          \tag{6}
\]

with

\[
 I_a=\left[
 \max\left(L_a,\max_r\frac{w_{ar}-\eta_{ar}}{h_{ar}}\right),
 \min\left(U_a,\min_r\frac{w_{ar}+\eta_{ar}}{h_{ar}}\right)
 \right].                                                     \tag{7}
\]

In particular the affine fiber is nonempty if and only if the planar polygon
K(q) is nonempty. Polygon includes a point, segment, or the empty set here.

**Proof.** A scalar observation is compatible exactly when p_a lies in its
interval in (7). A finite collection of closed intervals has nonempty
intersection exactly when every lower endpoint is below every upper endpoint.
Comparing two observation intervals, and multiplying by the positive h_r h_s,
gives (4). Comparisons with the source-prior interval give (5). The x and y
source intervals have no further coupling once the same (d,g) is fixed. This
proves necessity, sufficiency and the full reconstruction formula. QED.

This is specialized Fourier--Motzkin projection, not a new general elimination
principle. Its optical content is the positive coefficient (2), the separate
source offsets, and the shared two-coordinate geometry. Standard projection
background: [Basu, Martin and Ryan, *Projection: A Unified Approach to
Semi-Infinite Linear Programs and Duality in Convex Programming*](https://arxiv.org/abs/1304.3030).

The theorem includes zero wedges and exact speed collisions without assuming
any affine rank. In the zero-wedge normal-incidence case, K(q) can be the entire
geometry prior, correctly retaining its ambiguity. Source intervals are never
replaced with a convenient fitted point.

## 3. An exact deterministic residual, not a fitted residual

For a common allowance eta and fixed q,d,g, define

\[
 E(q,d,g)=\max\left\{0,
 \max_{a,r,s}\frac{|h_{as}w_{ar}-h_{ar}w_{as}|}{h_{ar}+h_{as}},
 \max_{a,r}(h_{ar}L_a-w_{ar}),
 \max_{a,r}(w_{ar}-h_{ar}U_a)\right\}.                         \tag{8}
\]

**Corollary 1.** The exact uniform-norm residual after optimizing both source
offsets within their priors is E(q,d,g). The exact residual after optimizing
all four affine unknowns is

\[
 R(q)=\min_{(d,g)\in D}E(q,d,g).                              \tag{9}
\]

**Proof.** For eta>=0, equation (4) for both orientations is equivalent to
eta >= |h_s w_r-h_r w_s|/(h_r+h_s). Equations (5) give the last two maxima.
Theorem 1 therefore says source feasibility at eta is equivalent to
eta>=E. Compactness of the geometry rectangle and continuity give (9). QED.

For fixed q, E is convex and piecewise affine in (d,g), so (9) is a planar
convex minimax problem, or an LP in d,g and the residual level. It is exact for
the deterministic infinity norm. The bounded least-squares fiber in
`separable.py` solves a different optimization problem and does not compute (8).

Equation (8) should not be evaluated by dividing by tiny h when a certificate
only asks whether E>eta. Equations (4)-(5) make the same comparison without
those divisions. Nor should a zero h at a non-strict outer branch be divided
out: for h=0 the original row becomes |w|<=eta and has no source dependence.
Keep that row directly, or retain the original affine representation there.

## 4. Sparse certificates, and what they do not prove globally

For fixed q, the polygon is an intersection of closed planar halfplanes.
If it is empty, at most three of its halfplanes already have empty
intersection. This follows from planar Helly, or from a minimal-support Farkas
certificate. A halfplane in (4) involves at most two scalar observations from
one axis; (5) involves one observation and a source bound. Thus an exclusion
has a certificate involving at most six scalar observations, plus prior bounds.
The original four-variable fiber has the separate generic Helly bound of five
original halfspaces. The planar bound is not a smaller observation-count claim;
its advantage is an explicit two-coordinate calculation and projection formula.

Background on certificate size versus certificate search:
[Basu, Chen, Conforti and Jiang, *Helly systems and certificates in
optimization*](https://arxiv.org/abs/2111.05225).

Here is the actual box-wide check needed to connect this geometry to global
confinement. Normalize (d,g)=c+D z with |z|<=1. Write any selected valid
projected inequalities as

\[
             \alpha_i(q)^Tz\le\beta_i(q).
\]

For fixed nonnegative multipliers lambda_i, define

\[
 B(q)=\sum_i\lambda_i\beta_i(q),\qquad
 A(q)=\sum_i\lambda_i\alpha_i(q).
\]

**Corollary 2 (box-wide exclusion).** If a verified enclosure on a nonlinear
region Q proves

\[
          \sup_{q\in Q}\{B(q)+\|A(q)\|_1\}<0,                \tag{10}
\]

then no full18 system with q in Q fits the observations. Indeed any feasible
z would satisfy -||A(q)||_1 <= A(q)^Tz <= B(q), a contradiction.

The projected coefficients must be formed before taking interval absolute
values. Directly enclose the expressions h_s w_r-h_r w_s and the weighted
sums A,B to retain cancellation. This supplies a new input representation for
the already established dual method, not a proof that its interval bounds
will be tighter on every region.

Pointwise three-halfplane certificates may change with q. A certificate at a
single trial q does not certify a surrounding region, and the existence of
short pointwise certificates does not bound how many Q cells cover the prior.
Global q confinement remains the hard nonlinear problem. Enumerating all
O(n^2) pair constraints may itself be wasteful; a separation oracle can generate
only violated interval comparisons, but an omitted inequality cannot be
silently forgotten when claiming exact feasibility.

## 5. A sharp obstruction to one uniform weak-glass derivative bound

The existing weak-glass theorem uses the gain coordinate
u=(n_1-1)tan(a_1), together with exact flat-first-plate source compensation.
Its compact-rectangle and uniform-branch-margin hypotheses are substantive.

**Theorem 2.** Over the original strictly admissible prior, there is no finite
constant K that uniformly bounds the compensated mixed derivative
||partial_u partial_n Psi||_infinity for all such weak-first-prism families.
This remains true with every member strictly transmitted and with all angles,
indices, source offsets and geometry inside the original prior.

The construction is static, so the same argument applies to every sampled time.
It proves no claim about a locally injective archived record.

### An explicit family inside the prior

Set all speeds and phases to zero. Use beam slope b=2/5 on x, zero on y, so

\[
 x_0=\sin\theta_0=2/\sqrt{29},\qquad z_0=5/\sqrt{29}.
\]

The beam angle arctan(2/5) is less than 25 degrees. Let the first index n vary
near 3/2, with a flat first wedge at u=0. Define

\[
 B_1(n)=\sqrt{n^2-x_0^2},\qquad
 p_x(n)=3-6b-3x_0/B_1(n),\qquad p_y(n)=0.                    \tag{11}
\]

For example n in [7/5,8/5] keeps p_x in (-1,1), hence inside its [-5,5]
prior. The first exit position is exactly 3 and its outgoing unit direction is
(x_0,z_0), independently of n. Thus Psi(0,n) is independent of n exactly.

For prism two take index 9/5 and tangent wedge 3/10, below tan(18 degrees).
Put

\[
 B_2=\sqrt{(9/5)^2-x_0^2},\quad
 h_2=x_0+(3/10)B_2,\quad E_2=\sqrt{109/100-h_2^2},
 \quad x_2=\frac{h_2-(3/10)E_2}{109/100}.                    \tag{12}
\]

All roots have their positive physical signs. Pure rational square comparisons
give

\[
 37/100<x_0<3/8,\quad 44/25<B_2<177/100,\quad
 1/2<E_2<27/50,\quad 2/3<x_2<7/10.                         \tag{13}
\]

For prism three fix index 9/5 and vary tangent wedge m. Put
B_3=sqrt((9/5)^2-x_2^2). Its exit root is

\[
 E_3(m)=\sqrt{1+m^2-(x_2+mB_3)^2}.                          \tag{14}
\]

At m=0 the radicand is positive. At m=3/10 it is negative: B_3>33/20 and
x_2>2/3 imply x_2+(3/10)B_3>697/600>sqrt(109/100).
Moreover (x_2+mB_3)/sqrt(1+m^2) is strictly increasing on [0,3/10], since
its derivative has numerator B_3-mx_2>0. Hence there is a unique
m_* in (0,3/10) with E_3(m_*)=0. Choose m increasing to m_* from below.
Every chosen system is strictly transmitted. The limiting outgoing vertical
direction is m_*/sqrt(1+m_*^2)>0. This is a critical Snell root, not a grazing
propagation singularity.

Choose any allowed gap, for example 5. The workpiece distance is chosen below
from the two allowed values 50 and 200. At each fixed m<m_*, a sufficiently
small compact rectangle in (u,n) around (0,3/2) has strictly positive physical
margins. These rectangles may shrink as m approaches m_*.

### Why the gain coordinate does not remove the divergence

At the first flat wedge, differentiating the outgoing air momentum X_1 with
respect to its tangent wedge a gives X_{1,a}=B_1-z_0. Since a=u/(n-1),

\[
 X_{1,u}=\frac{B_1-z_0}{n-1},\qquad
 X_{1,un}
 =-\frac{x_0^2}{B_1\{n-x_0^2+z_0B_1\}}<0.                 \tag{15}
\]

For the second identity, differentiate the first expression and use

\[
 (n-x_0^2)^2-z_0^2B_1^2=x_0^2(n-1)^2.
\]

The nonzero beam angle matters. At normal incidence this first-order gain
derivative vanishes; the construction deliberately avoids that cancellation.

Let G(P,X) be the downstream workpiece coordinate from the second prism's
fixed flat entry plane. Use this flat section, not the first tilted exit,
whose axial height also varies with u. At u=0 this state has
P=3+gap*b and X=x_0, independently of n. Thus P_n and X_n are zero.
The chain rule therefore
reduces the mixed derivative exactly to

\[
               \Psi_{un}=G_P P_{un}+G_X X_{un}.              \tag{16}
\]

The transfer to this second-entry P has bounded P_un, while G_P=H_2H_3
tends to zero.
Prism two's angular derivative is finite and strictly positive. At prism three,
its outgoing slope W has derivative with respect to incoming air momentum

\[
                    W'=\frac1{H_3 Z_3^3},                 \tag{17}
\]

using H_3 f_3'=1 and d(X/Z)/dX=1/Z^3. Here H_3 tends to zero linearly with
E_3, and Z_3 tends to a strictly positive limit. Thus W' diverges like 1/E_3.

The final output has the exact form

\[
       P_e+W(d_W-mP_e).                                    \tag{18}
\]

The third exit position P_e and its upstream derivatives remain finite at
m_*: entry refraction and glass intersection have positive prior-derived
denominators. The only diverging derivative term is therefore W' times
d_W-mP_e, times the finite positive derivative through prism two.
At the limit, one of d_W=50 or d_W=200 satisfies
|d_W-m_*P_e(m_*)|>=75. Choose that distance once for the family. Then |G_X|
diverges, and (15)-(16) imply |Psi_un| diverges. QED.

This rules out one K across all strictly admissible systems. It leaves intact
a useful, instance-dependent or margin-dependent K on regular compact families,
which is exactly the existing theorem's scope. It also leaves open finite
non-derivative bounds based on square-root continuity or reverse optical
coordinates. A blanket global Hessian bound cannot be the route to handling
the entire original prior.

## 6. Research consequence

Use the positive optical transfer to keep affine uncertainty exact and cheap:
two shared geometry coordinates, two full source intervals, explicit minimax
residual, and verified region-wide certificates when (10) closes. Combine this
with a parameterization or enclosure that handles the exit-root boundary,
rather than demanding a uniform forward Hessian bound that cannot exist.

The unresolved claim is still global confinement of q, not the dimensionality
of its affine fiber. A legitimate completion must cover or exclude the entire
allowed nonlinear region and then certify all eighteen native ranges. No
practical runtime, new all-case algorithm, optical certificate closure, or
additional archived-case resolution is claimed by this note.

## Symbolic and synthetic checks

A standard-library exact rational check verified the polynomial identity used
in (15), all the rational root brackets and inequalities in (13)-(14), and the
beam-angle prior comparison: one polynomial identity and nine bound controls.
A separate exact-rational enumeration of all candidate minima of the scalar
piecewise-affine source residual agreed with (8) on 100 synthetic algebraic
systems, including positive source coefficients as small as 10^-12. These
controls imported no optical module and evaluated no optical system.

The first attempted check stopped before executing its assertions because the
optional SymPy package was unavailable. The completed identity check used a
small exact polynomial dictionary and the Python standard library instead.
These checks are supplemental algebra evidence; the proofs above are the
claimed results, and neither the optical asymptotic family nor a recovery was
numerically evaluated.
