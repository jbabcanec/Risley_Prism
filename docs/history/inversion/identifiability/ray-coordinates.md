> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_RAY_COORDINATES_2026_09_17.md)

# A regular ray-coordinate chart, and the limit of one reference time

September 17, 2026. Symbolic mathematics only. No optical evaluation or recovery
experiment. This is a fallback formulation motivated by the sharp fourth-root
continuity result in ATTACK_STATE_CONTRACTION_2026_09_17.md. It is not a new
practical global inverse. The positive deflection gap used below was already
established in PRISM_ELIMINATION.md and RAY_TRANSFER_ELIMINATION.md.

## 1. Recover a face from the incoming and outgoing rays

For one axis, let the incoming air horizontal momentum be x, the outgoing air
ray be (u,t), t>0, and n>1 the glass index. Put

    B=sqrt(n^2-x^2),  sigma=x*u+B*t,
    Delta=u-x,       C=B-t,
    L=sqrt(Delta^2+C^2).

The two vectors (x,B) and (u,t) have Euclidean lengths n and 1, respectively.
Thus the reverse triangle inequality gives the uniform bound

    L >= n-1 >= 3/10.

For a physical face with positive c and nonnegative transmitted root, the
previous deflection identity u-x=(s/c)(B-t), together with C>0, implies

    s=Delta/L,                  c=C/L,
    chi=(sigma-1)/L,            d=(n^2-sigma)/L.             (1)

These recover the original face, transmitted root and reverse root. Indeed,

    L^2=n^2+1-2*sigma,
    t*C-u*Delta=sigma-1,
    B*C-x*Delta=n^2-sigma.

Conversely, constructing (s,c) this way, imposing c>0 and chi>=0, and retaining
the original normal/wedge priors gives the same closed transmitted Snell
relation. Strict physical rays require chi>0. Arbitrarily prescribed incoming
and outgoing rays need not satisfy these guards or the shared two-axis normal
constraints; (1) alone does not make them physically realizable.

Cauchy--Schwarz gives sigma<=n. In particular,

    n^2-sigma >= n*(n-1) >= 39/100.

Critical transmission is the equality sigma=1 in this chart. No critical
square root is evaluated when constructing the face from two rays.

## 2. Smooth affine propagation in these coordinates

The exact transfer to the next flat reference plane is

    p_next=A*p+3*H+G*q,

where the two-prism gap or final workpiece distance G remains unknown. Formula
(1) and the existing transfer identities give

    A=(B/t)*(sigma-1)/(n^2-sigma),
    H=(x/t)*(sigma-1)/(n^2-sigma),
    q=u/t.                                                   (2)

All denominators are uniformly positive on the allowed closed branch:
t>=delta_i from ATTACK_PRIOR_MARGINS_2026_09_17.md and n^2-sigma>=39/100.
The transfer gains vanish smoothly at critical transmission. They do not
require dividing by a source-position gain that may vanish.

This is an equivalent use of the earlier affine-transfer algebra, rather than
a new physical model. Applying (2) preserves the complete unknown geometry
and source-position fiber.

## 3. Uniform regularity of face reconstruction

Write x=sin(psi_in), (u,t)=(sin(psi_out),cos(psi_out)). The scaled glass vector
(x,B) has angle derivative norm at most sqrt(41)/4 and index derivative norm
at most 181/80, using B>=4/5 and n<=181/100. Hence for two admissible inputs,

    ||Delta v||_2 <= |Delta psi_out|
                 +(sqrt(41)/4)|Delta psi_in|
                 +(181/80)|Delta n|,

where v=(u-x,B-t). Angles in this inequality are radians. Normalization obeys

    ||v/||v||-v'/||v'||||_2 <= (20/3)||v-v'||_2,

since both vector lengths are at least 3/10. Thus recovering either face
component from the two rays is uniformly Lipschitz through critical
transmission. The bound is a finite-difference statement and does not assume
the straight segment between two physical states is physical.

## 4. Six reference ray angles can replace six physical angles

At the actual sample time t_ref=0, take as coordinates the outgoing x/y ray
angles of each of the three prisms. Together with the two incoming beam
angles, three indices and three speeds, this gives fourteen nonlinear
coordinates. The four affine physical parameters remain separate unknowns.

The incoming angles at each subsequent prism are the preceding outgoing
angles. Formula (1) recovers both face components s_x,s_y. On each nonzero
wedge stratum the original physical angle/phase pair is recovered exactly as

    r=sqrt(s_x^2+s_y^2),
    ax=(180/pi)*sign(s_x)*asin(r),
    ay=(180/pi)*atan(s_y/s_x).                               (3)

The narrow original phase prior [-18,18] degrees makes this branch unique:
cos(ay)>0, so sign(s_x)=sign(ax). Conditions r<=sin(18 degrees), the phase
bound, all index/beam/speed priors, and the optical branch guards remain
constraints on the new coordinates. In particular the new domain is not a
free rectangular set of six ray angles. Native accuracy must be checked
after reconstruction in the original coordinates.

At a zero wedge, both normal components vanish and the phase remains a free
compatible coordinate. Formula (3) must not divide by zero or replace that
phase fiber with zero. The zero-wedge strata require their own representation.

This is a change of coordinates on the nonzero-wedge part of the full18
relation. It does not use measured outgoing directions, which are unavailable:
the six reference ray angles are alternative unknown search coordinates.

## 5. Why this is not yet a cure for the global fourth-root rate

At other sample times, the reconstructed physical wedges and phases must obey
the same shared rotors. The corresponding ray directions can still approach
critical transmission. Choosing a regular reference sample does not remove
those singular projections.

More specifically, where the reference trace is strictly regular and all
wedges are nonzero, this reference-ray chart is a smooth local change of
physical coordinates with nonsingular Jacobian. The per-prism angular maps
are strictly increasing in their faces; the map from (ax,ay) to (s_x,s_y)
has nonzero Jacobian away from ax=0. The ordered cascade is triangular in
these pairs, and the remaining eight nonlinear coordinates are retained.
Therefore a smooth change at that reference cannot improve a sharp
fourth-root dependence caused by a different sample's double critical exit.

To turn this into a global acceleration requires a further theorem: an
adaptive finite collection of ray-coordinate charts covering the relevant
critical configurations, together with bounds on their cross-sample
constraints and native-coordinate reconstruction. No such covering or cost
bound has been proved here. The concrete gains are formulas (1)--(3) and the
uniformly regular face/transfer expressions; the unproved atlas is a research
direction, not a completed solver.
