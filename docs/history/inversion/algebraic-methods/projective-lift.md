> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROJECTIVE_LIFT.md)

# A bounded projective outer model for global inverse certificates

September 16, 2026. This construction concerns the declared sampled, reduced
per-axis model. It preserves every system in the original physical prior without
imposing a uniform positive nongrazing margin. Its closed boundary is an **outer
enlargement**, not a claim of physical equivalence or a completed inverse solver.

**Subsequent correction.** [GLOBAL_OPTICAL_MARGINS.md](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_OPTICAL_MARGINS.md)
proves that this fixed three-prism prior already supplies uniform forward and
propagation-denominator bounds. Cartesian states are therefore bounded, and
exact feasible intermediate projective scales are positive. Projective
coordinates remain useful for scaling; they are not necessary for boundedness.

## 1. Why projective positions are useful

The ordinary algebraic graph contains physical ray positions, heights, and signed
propagation lengths. In a general optical prior these could grow near a grazing
intersection, so finite auxiliary bounds require proof. For the actual prior,
the subsequent Snell bounds provide that proof without removing allowed systems.
Their conservative Cartesian bounds can be large; homogeneous coordinates
provide a useful bounded scaling for numerical relaxations.

Instead fix the rational length scale L=256 and represent a ray point by

\[
 r=(p,h,s),\qquad p^2+h^2+s^2=1,\qquad s>0,
 \qquad P=L p/s,\quad H=L h/s.
\]

Every finite physical point has exactly one such representative. The physical
parameter prior has H_base <= 6+3*3+2*15+200=245, so L=256 also keeps surface
height coefficients small. L is a coordinate choice, not a new physical prior.

For the closed outer model replace s>0 by s>=0. Points with s=0 represent an
infinite-position boundary. Their physical P,H coordinates are undefined and
must not be decoded as finite rays.

## 2. Quadratic propagation without unbounded path lengths

Let (X,Z) be the outgoing unit ray direction. The line through the current
homogeneous point has coefficients

\[
 \ell_1=sZ,\qquad \ell_2=-sX,\qquad \ell_3=Xh-Zp.
\]

These are quadratic equations. Moreover ||ell||_2<=1: it is the cross product
of the unit vectors (X,Z,0) and r. No line normalization or reciprocal of a
possibly vanishing quantity is required.

Write the next surface slope as V/Q, with Q>0, and base height H_base. Introduce
the bounded coefficient A=Q H_base/L. The next normalized point r'=(p',h',s')
satisfies

\[
 \ell_1p'+\ell_2h'+\ell_3s'=0,
 \qquad Qh'-Vp'-As'=0,
 \qquad (p')^2+(h')^2+(s')^2=1.
\]

Together with the quadratic defining equations for ell and A, all displayed
constraints have degree at most two. There is no P, H, signed path length,
inverse nongrazing denominator, or inverse projective scale among the unknowns.

**Finite-branch equivalence.** If s,s'>0, decode P,H and P',H'. The first equation
becomes Z(P'-P)-X(H'-H)=0, so the new point lies on the outgoing physical ray line.
The second becomes Q(H'-H_base)=VP', the same surface equation as fmodel. When
QZ-VX != 0 there is exactly one intersection. Thus imposing the original strict
direction, TIR and nongrazing guards and positive point scales recovers precisely
the ordinary trace. Signed motion along the ray line is allowed: no positive
propagation-length constraint has been added.

**Closed outer model.** Retain s,s'>=0, replace chi>0 and Z_out>0 by nonnegative
inequalities, and omit the strict nongrazing exclusion. Every original physical
trace still embeds. For a broader grazing prior, s=0 could make a line degenerate
and lose incidence information. On the present rational prior, however, the
uniform optical margins exclude such exact feasible intermediate states by
induction. The outer model still admits the chi=0 Snell boundary and uses
rational angular outer bounds in its numerical relaxations. It is not asserted
that every chi=0 point is approachable by strict physical traces. Feasibility
alone does not prove existence on the original strict branch.

## 3. All auxiliary coordinates have finite rational bounds

Use the quadratic rotor construction from algebraic_graph.py. On the original
sampling step Delta=1/20, each tangent-transformed angular physical coordinate
has absolute value below one; the same conservative bound applies whenever the
speed half-angle prior stays within [-pi/4,pi/4]. No angular calibration is used.

Safe rational outer bounds are:

- Half-angle coordinates h_i,p_i, wedge tangents a_i, beam tangents: [-1,1].
- Rotor components U,W: [-1,1]; squared half-angle auxiliaries: [0,1].
- Rotor step sine/cosine: [-1,1]; with |h_i|<=1 its cosine is also nonnegative.
- R=sqrt(1+a^2), Q=sqrt(1+secondary^2), initial beam norm: [1,2].
- Surface sine: [-1,1]; surface cosine: [0,1].
- Glass indices: retain the exact stored binary64 LO/HI rationals from model.py;
  their reciprocal is contained in [1/2,1]. This includes both original
  endpoints, unlike silently replacing the upper endpoint by exact 9/5.
- Refraction w, v and horizontal unit direction: [-1,1]. The bound on v follows
  from chi^2+v^2=1; the bound on w follows from the dot product of unit vectors.
- Transmitted positive-root auxiliary chi and forward unit direction Z: [0,1].
- Normalized point coordinates p,h: [-1,1], point scale s: [0,1].
- Homogeneous line coefficients: [-1,1]; A=Q H_base/L: [0,2].
- Physical distances and source positions retain their original finite priors.

The implementation tightens the angular outer bounds to |h|<=2/3, |a|<=1/3,
|p_phase|<=1/6 and |b|<=1/2. These follow using pi<22/7 and
tan(x)<=x/(1-x^2/2) on the relevant positive intervals, with exact rational
comparisons. It follows that R,Q<=17/16 and the beam norm is at most 9/8,
verified by squaring those rational upper bounds.

The source/first-entry homogeneous point can be initialized with a positive
norm. Since |b_pos+6b|<=8, its normalizing factor
sqrt(1+((b_pos+6b)/256)^2+(6/256)^2) is bounded above by
v0=1+(8/256)^2+(6/256)^2. Thus its scale is at least 1/v0=16384/16409,
and |p|<=1/32. These are consequences of the original prior, not new conditions.

**Compactness proposition.** A finite sample graph with these bounds, polynomial
equalities, and only non-strict inequalities is a closed bounded subset of a
finite-dimensional Euclidean space, hence compact. Every compatible original
physical system lifts into it. Consequently, emptiness of this outer set proves
physical incompatibility, and any verified coordinate bound on the outer set
also bounds every original compatible system.

The proof does not require a positive lower bound on any intermediate s, chi,
Z_out, or nongrazing expression. A redundant explicit bounding-ball inequality
may be added to provide an Archimedean quadratic module for a moment/SOS
hierarchy. Compactness of the set alone should not be confused with that
specific algebraic certificate condition. Neither condition establishes
low-order exactness or practical runtime.

## 4. Finite observations exclude infinite output points

For a recorded workpiece coordinate y with hard allowance eta>=0, impose

\[
 (y-\eta)s\le Lp\le(y+\eta)s.
\]

These inequalities are linear when y,eta are fixed. The workpiece is flat, so
its surface equation is h=(H_work/L)s. If s=0, observations force p=0 and the
surface equation forces h=0, contradicting p^2+h^2+s^2=1. Thus every feasible
observed endpoint has s>0 even in the closed outer formulation.

In fact, let Y=|y|+eta and use H_work<=245. Every feasible endpoint obeys

\[
s^2\left(1+(Y/L)^2+(245/L)^2\right)\ge1.
\]

This is a derived data-dependent lower bound, not an imposed hardware margin.
This endpoint argument alone says nothing about intermediate scales; the
separate global optical-margin induction now proves those positive as well.
For exact rational LP bounds, put v=1+(Y/L)^2+(245/L)^2. Since v>=1,
s>=1/sqrt(v)>=1/v. The positive rational lower bound 1/v can therefore be
inserted directly, without evaluating a square root. The finite workpiece-height
range 69<=H_work<=245 also gives 69/(L*v)<=h<=245/L. Observation-dependent
p bounds follow by multiplying [(y-eta)/L,(y+eta)/L] by [1/v,1].

For a time-series sample there are two separate per-axis projective traces.
Their input physical coordinates remain shared exactly as in the original
model; projective normalization does not identify or permute physical prisms.

## 5. What a global relaxation may conclude

A verified LP, SDP, or polynomial positivity certificate operating on this
compact outer graph can safely prove a negative result or bound physical input
coordinates. Apparent feasibility cannot establish an actual trace until the
original strict guards and finite intermediate points are verified separately.
Outer uncertainty may be caused by enlarged angular priors, the chi=0 boundary,
or relaxation moments that represent no single ray system. It cannot be renamed
a physical ambiguity floor.

The construction provides bounded coordinates without restricting the original
prior. The new optical theorem also bounds Cartesian coordinates. Neither
construction removes weak-wedge ambiguity, speed
collisions, finite-noise limits, or the cost of a large global relaxation.

The grid contract remains explicit: an exact rational uniform grid is not
automatically the same as rounded np.arange timestamps. The existing algebraic
note describes their distinction and possible exact rational timestamp lift.
