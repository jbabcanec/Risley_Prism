> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_OPTICAL_DEGREE_REDUCTION_2026_09_17.md)

# A smaller optical critical-point graph with rotor-free position equations

September 17, 2026. Read the latest HANDOFF.md, DIARY.md and full-power T5
verdict. Symbolic mathematics and exact scalar/polynomial controls only.
No optical evaluation, inverse decision, observation input or archive read.
All previous notes and results remain frozen.

## Result and limits

Replace the nine local homogeneous radicals per scalar axis/time block by
unit ray coordinates, and share the first glass and beam-normalization roots
across times on each axis. The resulting graph has

\[
 R=8b+2a\le148                                             \tag{1}
\]

auxiliary coordinates for `b<=18` selected scalar optical blocks using `a<=2`
axes. The former bound was `9b<=162`. Its observation numerator has total
degree at most 11, denominator degree at most 10, and auxiliary degree at most
10. More significantly, **the position and observation equations contain no
rotor variables explicitly**. All rotor dependence enters the quadratic
direction-alignment equations.

For `K>=1`, a uniform multigroup degree form is

\[
 A=4K(H_1+H_2+H_3)+8Y+10Z,                                \tag{2}
\]

where the speed-chart groups each have dimension one, the other nonlinear
physical group has dimension eleven, and the auxiliary group has dimension
R. This is smaller than substituting all rotor denominators into a generic
degree-28 instantaneous expression.

The squared alignment equations are singular at a zero projected normal.
Those cases are **not removed from the original problem**. A generic-objective
avoidance theorem proves that perturbed candidate minimizers avoid this divisor;
the exact infinitesimal limits restore every original zero/degenerate case.
Explicit saturation also makes the whole complex candidate graph unramified,
not merely its physical points.

Uniform optical margins additionally remove all but the second and third exit
physical-floor rows from the active-support list. There are at most `4m+36`
potentially active base rows for `m` scalar observations, before query cuts:
two observation bands and two critical-root floors per scalar block, plus the
original prior rows. Every omitted guard remains enforced or proved automatic.

These are reductions of the complete theoretical construction, not an optical
implementation or a practical runtime guarantee. T5 remains open. For a single
block the new graph has ten auxiliaries rather than nine; sharing is beneficial
when `b>2a`. No reduction of the generic per-prism algebraic field extension
degree is asserted.

## 1. Exact beam chart and first-root sharing

Use `x_(0,j)=sin(beta_j)` as the two beam-angle chart coordinates. On the
original native interval `[-25,25]` degrees this is analytic and strictly
monotone, with an analytic inverse. Keep the existing speed half-angle,
phase half-angle and wedge-tangent charts. There are still fourteen nonlinear
physical coordinates and four affine unknowns `(d_W,gap,p_x,p_y)`.

For each axis needed by a selected block, introduce just once

\[
 z_{0,j}^2+x_{0,j}^2=1,\quad z_{0,j}>0,
 \qquad B_{1,j}^2+x_{0,j}^2=n_1^2,\quad B_{1,j}>0.         \tag{3}
\]

Both are independent of time. The initial flat-entry position is

\[
 P_1=p_j+6x_{0,j}/z_{0,j}.
\]

The beam chart does not change native accuracy. A native angular face remains
the corresponding exact sine-coordinate face. For an algebraic extremal
chart endpoint `v`, shifting its native angle by `tau` degrees gives the
algebraic constant `v*cos(rho) +/- sqrt(1-v^2)*sin(rho)`, where
`rho=pi*tau/180`. Use these shifted faces;
do not replace native angle error by sine-coordinate error. The square root
here is a coefficient computation, not a new optimization variable.
Original prior clipping, strict/weak face flags and endpoint-attainment rules
remain as in [T5_MINIMAX_ATTACK](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_MINIMAX_ATTACK_2026_09_17.md).

## 2. Three polynomial equations per prism, with no face-normal root

Let `x` be the incoming unit horizontal direction. Retain the glass component
B and outgoing unit components `(u,t)`. Let `V,W` be the primary and secondary
rotor components for the axis; write `q2=1+W^2`. Define

\[
 d=u-x,\quad C=B-t,\quad \sigma=Bt+xu,\quad
 S=\sigma-1,\quad N=n^2-\sigma.
\]

The exact polynomial equations are

\[
 B^2+x^2=n^2,\qquad u^2+t^2=1,\qquad
 P:=q2(u-x)^2-V^2(B-t)^2=0.                               \tag{4}
\]

Retain the physical branch conditions

\[
 B>0,\quad t>0,\quad C>0,\quad S>0,\quad V(u-x)\ge0.     \tag{5}
\]

**Equivalence.** For real inputs, `Q=sqrt(q2)>0`. If `V!=0`, the last
equation and sign in (5), together with C>0, give exactly

\[
 Q(u-x)=V(B-t).                                          \tag{6}
\]

For `V=0`, (4) forces `u=x`; (6) also holds. The positive unit vertical
direction is then the incoming one. Let `m=V/Q=d/C`. In both cases

\[
 S=Ct-du=(C/Q)(Qt-Vu).                                   \tag{7}
\]

Thus S>0 selects exactly the positive transmitted exit root. Equation (6)
is the conserved tangential component, and B>0 selects the original flat-entry
root. This is the same exact prism relation as
[PRISM_ELIMINATION](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PRISM_ELIMINATION.md), including
zero wedges and zero projected components. Physical order is unchanged.

Conversely the canonical prism satisfies (4)-(5): in particular its positive
deflection gain gives C>0. The weak sign in (5) is essential; replacing it by
an arbitrary squared equation admits the opposite face orientation.

The condition `V(u-x)>=0` is kept as **exact intrinsic branch selection**.
It is never independently relaxed or given a positive floor. On the canonical
analytic optical graph it holds identically and is not an application constraint
or a boundary of its physical parameter domain. Original prior/output/query
inequalities and the equivalent strict physical guards are perturbed as in the
finite-kernel construction. This rewrites the physical predicate before defining
its floor sets; the old Q/E floor sets are not claimed literally identical.

## 3. Rotor-free exact position transfer

The identities

\[
 C B-dx=n^2-\sigma=N,\qquad Ct-du=\sigma-1=S
\]

give the exact gain and position update

\[
 A=\frac{BS}{tN},\qquad
 P^+=\frac{S(BP+3x)+G uN}{tN}.                           \tag{8}
\]

No division by V, wedge magnitude or speed occurs. Cauchy--Schwarz applied
to `(x,B)` and `(u,t)` gives `sigma<=n`, hence

\[
 N\ge n(n-1)>0.                                         \tag{9}
\]

All denominators in (8) are positive on the physical branch. Signed internal
propagation remains exactly as in the canonical model and
[RAY_TRANSFER_ELIMINATION](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md).

Set `a_i=B_i S_i`, `b_i=x_(i-1) S_i`, `c_i=u_i N_i`, `d_i=t_i N_i`.
Each has total degree at most three. Using the same three-transfer composition
as EXPLICIT_OPTICAL_RELATION.md, let

\[
 L=d_3d_2d_1,\quad K_0=a_3a_2a_1,
\]
\[
 J_b=a_3a_2b_1+a_3b_2d_1+b_3d_2d_1,
 \quad J_g=a_3a_2c_1+a_3c_2d_1,\quad J_w=c_3d_2d_1.
\]

Every displayed composition has degree at most nine. The final output is
`T/L_0`, where

\[
 L_0=z_0L>0,
\]
\[
 T=K_0(p_jz_0+6x_0)+3z_0J_b+\mathrm{gap}\,z_0J_g
                       +d_Wz_0J_w.                     \tag{10}
\]

Therefore `deg T<=11`, `deg L_0<=10`. The two signed observation bands can
use `T-(y-eta)L_0>=0` and `(y+eta)L_0-T>=0`; squaring is unnecessary.
All four original affine coordinates remain affine. No observation or geometry
coordinate has been supplied from truth.

## 4. Complex Jacobian and safe saturation

Hold incoming x fixed when differentiating one layer in its new auxiliaries.
Put `U=u^2+t^2-1` and

\[
 F=q2(u-x)t-V^2(B-t)u.
\]

For the three equations in (4),

\[
 \det\partial(H_{glass},U,P)/\partial(B,u,t)=-8BF.         \tag{11}
\]

The exact polynomial identity

\[
 F^2-V^2q2\,[Ct-du]^2=(q2t^2-V^2u^2)P                  \tag{12}
\]

implies, on (4),

\[
 (\det J)^2=64B^2V^2q2S^2.                              \tag{13}
\]

Consequently the complex graph is unramified over the physical coordinates
after saturating the product of B, V, q2 and S, as well as the rotor and
position denominators. Saturate `z0` too. For the shared first B, its equation
is placed before the sample blocks; its derivative is `2B1`. Each subsequent
sample's first `(u1,t1)` block has determinant `-4F1`, followed by the glass
and two-direction blocks for prisms two and three. This block-triangular
ordering proves the whole auxiliary Jacobian is invertible on the saturated
complex set. It is not merely a physical-Jacobian argument.

A sufficient saturation product includes the relevant rotor denominator
factors, all `z0,B_i,V_i,q2_i,S_i,t_i,N_i`. Rational rotor factors are cleared
before forming this product. Extra nonphysical sheets remain possible and are
removed by exact branch filters. The independent-level and generic-objective
finite-system proof from T5_GLOBAL_FEASIBILITY_ATTACK applies on this open graph.

## 5. Why saturation at V=0 does not lose original explanations

This is a statement about the infinitesimally perturbed construction, not a
claim that physical projected normals never vanish.

Work first on the original canonical positive-root Nash graph, or equivalently
its analytic physical-coordinate parameterization. Each projected normal V
at a fixed axis/time is a nonzero analytic function on the connected strict
physical prior domain. It is not identically zero: a small nonzero wedge,
stationary speed and a suitable interior phase already show this symbolically.
The same conclusion holds on any open subdomain. The corresponding algebraic
divisor on the old unramified complex root graph is proper on each component,
because that component projects dominantly to physical coordinates.

For a fixed active set I of r inequalities, let Z be this bad divisor. Its
dimension is at most `n-1`. Restrict the active-value map to a finite smooth
stratification of Z. If it is not dominant, independent constraint levels avoid
its image. Otherwise their generic fiber on Z has dimension at most `n-1-r`.
The full active gradients are independent, so covectors normal to the **full
active stratum**, based at such bad points, form an incidence set of dimension
at most `(n-1-r)+r=n-1`. Generic independent objective coefficients avoid its
image in the n-dimensional objective space.

There are finitely many active sets and sampled projected normals. Their bad
objective images form a finite union of lower-dimensional sets. Thus every
global minimizer used for candidate coverage avoids all those V zeros.
Compactness, the strict floors and the larger inactive parameter box are the
same requirements as in the earlier finite-kernel proof. Exact branch selection
is retained throughout; no thin opposite-orientation sheet is admitted by
relaxing its sign convention.

It follows that the saturated smaller graph contains the needed perturbed
minimizer for every nonempty query. After candidate filtering, take objective
and constraint standard parts in the prescribed order. At that stage **remove
the saturation restrictions that merely avoided V=0** and verify the complete
original branch relation. Zero wedges, zero projected normals, speed collisions
and singular original fibers can reappear in the limit. Positive delta
specialization is still required for original strict witnesses; no delta-limit
is substituted for an attained strict point.

This argument would be invalid for an arbitrary disconnected model component
on which V vanished identically, or if saturation were imposed on the final
original compatible set. Neither is done here.

## 6. Shared auxiliary count and prefix refinement

For a complete three-prism block, after the shared B1 is introduced there are
eight local coordinates:

    u1,t1, B2,u2,t2, B3,u3,t3.

Each used axis additionally needs its shared `z0,B1`. This proves (1).
Different indices are not equated; only the same first-prism/axis root is shared
across times. The two axes retain different beam coordinates and separate roots.

A block used only for a second-exit guard needs the prefix
`u1,t1,B2,u2,t2`, hence five locals. If b2 blocks need only that prefix and b3
need all three layers, the exact count is

\[
 R=5b2+8b3+2a.                                          \tag{14}
\]

Multiple active rows at the same axis/time share one block. A support containing
only nonoptical affine/prior rows needs no optical states. Uniformly the ordinary
critical system has at most `18+2*148+18+1=333` variables including multipliers
and saturation. The center-slack case has at most `19+2*148+19+1=335`, because
at least one active row involves slack and is nonoptical. These are upper bounds,
not assertions that every support uses all states.

## 7. Degree ledger with rotor dependence confined to alignment

The new graph's circle/glass equations have total degree two. Its alignment
equations have total degree at most four in instantaneous inputs and states.
Observation equations (10) have auxiliary degree at most ten and degree at
most six in the eleven nonspeed nonlinear physical coordinates. They have no
rotor variables explicitly and remain affine in the geometry/source group.

For one rotor at sample k, write `V=A_V/D_r`, `W=A_W/D_r`, with

\[
 D_r=(1+p^2)(1+h^2)^k,
\]
\[
 A_V=a[(1-p^2)C_k-2pS_k],\quad
 A_W=a[(1-p^2)S_k+2pC_k],\quad C_k+iS_k=(1+ih)^{2k}.
\]

The cleared alignment equation is just

\[
 (D_r^2+A_W^2)(u-x)^2-A_V^2(B-t)^2=0.                    \tag{15}
\]

It has degree at most `4k` in its own speed chart, at most eight in the other
nonlinear physical coordinates, and at most two in auxiliaries. The eight
occurs only at the first layer, where x is the physical beam chart coordinate;
later incoming x is an auxiliary, and six suffices. No denominator from the
other two rotors needs to be multiplied into (15).

All other primitive equations and shifted guard/band/prior/query rows fit (2)
for `K>=1`. Speed prior/query faces are linear; position rows have speed degree
zero. Polynomial differentiation in the Lagrange equations does not increase
these group degrees. The generic-objective and constraint-level quantities
are coefficient-field elements, not degree variables.

Using the same multihomogeneous coefficient argument as the earlier finite
kernel, with l affine coordinates and r active rows, define

\[
 C_l(r,R)=\sum_{i=0}^{\min(r,l)}
 {r\choose i}{14+R\choose l-i}{14+R+i\choose R+r},
\]

where invalid binomial coefficients are zero. The new isolated-candidate bound
for one support is

\[
 M_{r,R}\le C_l(r,R)\frac{(R+14)!}{11!R!}
                  (4K)^3\,8^{11}\,10^R.                 \tag{16}
\]

To see this, replace A in the earlier product
`A^R(A+E)^r(A+E+Lambda)^(14+R)(A+Lambda)^l` by (2), and extract
`H1 H2 H3 Y^11 Z^R E^l Lambda^(R+r)`. The saturation variable again has a
forced degree-one contribution and contributes no multiplicative factor to
this grouped count. An even sharper coefficient calculation may distinguish
the degree-two state equations from the degree-ten observations; (16) does
not claim that refinement.

## 8. Uniformly inactive physical guards

On the original closed transmitted prior relation, the
[existing margin theorems](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_PRIOR_MARGINS_2026_09_17.md) give

\[
 B>4/5,\quad C\ge24/85,\quad z_0>4/5,\quad
 t_1>1/2,\ t_2>1/12,\ t_3>1/440,\quad \chi_1>1/5.
\]

Writing the true unit normal as `(s,c)`, equation (7) gives

\[
 S=C\chi/c,\qquad S_1>24/425.                            \tag{17}
\]

Thus every B,C,z0,t and S1 floor has a positive real margin and cannot be
active at an infinitesimal delta level. This also holds after infinitesimal
prior relaxation. Indeed bounded perturbed canonical states have standard
parts in the original closed transmitted prior; their listed guard standard
parts retain the displayed positive real margins. The guards therefore dominate
delta, even if a relaxed exact-decimal index endpoint is infinitesimally below
13/10. This argument does not assert unchanged literal constants outside their
stated prior.

Only S2 and S3 physical floor rows need occur in active supports. Retain both
observation bands and all prior/query rows. Consequently `s<=4m+36` before query
cuts. Removed rows are still retained as branch/physical filters or discharged
by these uniform certificates; no observed-output condition is needed.

## Evidence and remaining computation

[t5_optical_degree_controls.py](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/t5_optical_degree_controls.py)
and its source-bound
[report](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/experiments/results/t5_optical_degree_2026_09_17/optical_degree_controls.json)
check exact branch, transfer and Jacobian identities; expanded instantaneous
and grouped degree ledgers; bounded rotor-polynomial substitutions; root-count
arithmetic; and prior-only margin products. They contain no optical model call.

The positive branch, intrinsic sign, strict-floor ordering, generic-divisor
avoidance and final original-model rechecks are part of the theorem. Dropping
them would turn a smaller formula into an incomplete inverse. The reduced
bound is still a candidate bound rather than a runtime, and no optical global
confinement has been executed. Full useful T5 computation remains unproved.
