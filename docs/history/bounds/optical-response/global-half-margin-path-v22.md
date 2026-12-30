> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/GLOBAL_HALF_MARGIN_PATH_V22_2026_09_27.md)

# A vanishing global row cost on the fifteen-degree half-margin domain

September 27, 2026. New v22 work; all v1-v21 artifacts remain unchanged.
Only free symbolic identities, exact scalar envelopes and unrelated generic
controls are used. No optical state, rotor, observation, numerical source
expression, derivative box or forward/inverse evaluation is executed.

Fix one candidate's native glass, beam, source, common gap and distance,
but do not supply their values. Let x,y be two effective-face sine triples
of the same axis, with physical wedges at most fifteen degrees and all
three original exit-root squares at least1/2 at BOTH endpoints. Write
delta_j=|y_j-x_j|, k=1525/1308. There is a path joining x to y that stays
in this same half-margin domain, with coordinate variations bounded by

    TV(s1)=delta1, TV(s2)=delta2,
    TV(s3)<=max(delta3,k*((3/2)*delta1+delta2)).          (1)

Combining (1) with the separately proved v22 original half-margin response
caps |F_sj|<d*(18,11,6)_j gives the GLOBAL necessary comparison

    |F(y)-F(x)| <= d*[18*delta1+11*delta2
                     +6*max(delta3,k*((3/2)*delta1+delta2))]
                 <= d*[(57/2)*delta1+18*delta2+6*delta3]. (2)

There is no small-tube premise. The cost vanishes when the endpoints agree.
The path is an analytic comparison in effective face coordinates; it need
not be the trajectory followed by the physical rotors. The raw straight
segment is not asserted admissible, and the full feasible domain is not
asserted convex. All eighteen physical unknowns and their native priors
remain; only the endpoint half-margin qualification is imposed.

## 1. Prior work and the new step

The September17 domain-topology result and September23 quantitative chart
already prove reverse flattening and a triangular feasible domain.
WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27 proves prefix clipping is nonexpansive
in a very unequal weighted norm for the delta=.01 amplitude/rotor chart.
V17 proves order rectangles for comparable half-margin anchors; v18/v19
give the safe staircase and common-baseline gain cones. V20/v21 give local
vanishing row costs on explicitly admitted tubes.

This result uses the same conditional clipping idea directly in the three
independent effective-face coordinates, so it has no division by small
rotor factors. The new cancellation at a moving margin boundary prevents
clipping from amplifying the propagated direction. A monotonicity argument
then removes all excess variation of the second coordinate. Together
these yield an explicit global cost for arbitrary qualified endpoint pairs.
The half-region response constants in (2) are a separate v22 improvement;
this note does not re-prove or claim their contact-envelope calculation.

## 2. Conditional intervals and positive branches

Use the original single-axis notation

    B=sqrt(n^2-a^2), c=sqrt(1-s^2), q=a*c+B*s, T=B*c-a*s,
    R=sqrt(1-q^2), b=q*c-R*s, v=q*s+R*c,
    Delta=T-R, b_a=v*T/(B*R)=1/M, b_s=v*Delta/(c*R).

Let Q=1/sqrt2 and H=sin15degrees. Native stored-binary glass endpoints are
enclosed by13/10<=n<29/16; both native beam angles give |a0|<7/16.
For |a|<=Q, define I_n(a) as the native face interval [-H,H] intersected
with |q(a,s)|<=Q. The native small-face rectangle has T>127/250 before
assuming transmission, so q_s=T/c>0. Since q(a,0)=a, I_n(a) is nonempty
and contains zero.

Its untruncated endpoints, with K=sqrt(n^2-Q^2), are

    s_-(a)=(-Q*B-a*K)/n^2,
    s_+(a)=( Q*B-a*K)/n^2.                             (3)

The associated positive cosines are (K*B-Q*a)/n^2 and
(K*B+Q*a)/n^2. Indeed K^2*B^2-Q^2*a^2
=n^2*(n^2-Q^2-a^2)>=n^2*(n^2-1)>0. Thus there is no hidden sine-fold
branch in (3). Intersecting with the face cap preserves the exact interval.
Every active moving endpoint obeys

    ds_±/da=-c_±/B,   |ds_±/da|<100/109=:L.             (4)

Both truncated endpoints are nonincreasing, globally L-Lipschitz functions
of a. A fixed native face cap has derivative zero. The same conclusions
hold if [-H,H] is replaced by any fixed smaller symmetric face cap,
including the singleton zero. In particular a same-system comparison may
retain the actual unknown cap |sin(ax_j)| for each prism.

On |q|<=Q the branch is forward: if q*s>=0 this is direct; otherwise q is
strictly between a*c and zero, so c^2-q^2>0 and R*c>|q*s|. Therefore v>0.
Since T^2-R^2=n^2-1>0, Delta>0. The prior convex identity

    b=(w*a+Delta*q)/(w+Delta), w=(R+v)/(1+c)>0

propagates the strict native input |a0|<Q to |b|<Q after every prism.
All subsequent conditional intervals are therefore well defined, and
every position/transfer denominator used by F stays positive.

The frozen half-margin scalar bounds imply

    0<b_s<f=61/48, 0<b_a<u=3/2, B>109/100.             (5)

For completeness, Delta<1, c>24/25 and |q|/R<=1 give f.
Also |a|/B<13/20, so
`1/M=(c-a*s/B)*(c+q*s/R)<(1169/1000)*(63/50)<3/2`.
No source position or geometry is fixed in these direction bounds.

## 3. A global clipped path and the boundary cancellation

Let r_j(t)=x_j+t*(y_j-x_j), 0<=t<=1. Define successively

    s1(t)=r1(t), a1(t)=b1(a0,s1(t)),
    s2(t)=clip(r2(t),I_2(a1(t))), a2(t)=b2(a1(t),s2(t)),
    s3(t)=clip(r3(t),I_3(a2(t))).                       (6)

The first interval is fixed, so endpoint feasibility makes s1 safe. Each
later clip puts its local q in [-Q,Q], and the preceding argument gives
the strict incoming slack needed for the next stage. At t=0 and t=1,
the original endpoints are feasible, hence clipping fixes them. This
constructs a global half-margin path between the actual endpoints.

All maps in (6) are Lipschitz, hence absolutely continuous. At almost every
time a clipped face is either the raw face, a fixed cap, or a moving margin
endpoint. At a moving endpoint q is constant, and the exact identity is

    b_a+b_s*(-c/B)=v/B.                                (7)

This must be applied BEFORE independent absolute bounds. On the other
two pieces the ordinary bounds (5) apply. At ties, equal Lipschitz
functions have equal derivatives almost everywhere on their equality set;
the same alternatives and bounds therefore suffice. In the singleton
zero-cap case the face is constant and no division by its amplitude occurs.

Since a1'=b_s1*(y1-x1),

    |a1'|<=f*delta1,
    |s2'|<=max(delta2,L*f*delta1),
    |a2'|<=f*(u*delta1+delta2),
    |s3'|<=max(delta3,L*f*(u*delta1+delta2)).             (8)

For the a2 bound, (7) gives |a2'|<L*|a1'| on a moving margin; this is
less than u*|a1'|. On a fixed cap the bound is u*|a1'|. On the raw-face
piece it is u*|a1'|+f*delta2. Thus upstream clipping does not introduce a
second independent copy of the large face-motion bound.

The improvement TV(s2)=delta2 follows from monotonicity. The function a1
is monotone. Both endpoints of I_2(a1(t)) move in the opposite direction.
If r2 moves with a1, feasibility at both ends implies it stays inside its
moving interval throughout: each endpoint difference is monotone with its
limiting extreme at an original feasible endpoint. If r2 moves oppositely
to a1, r2 and both interval endpoints all move in the same direction, and
their clamp is monotone. Zero increments are included. Therefore s2 is
always monotone with the prescribed endpoints. Integrating (8) now proves
(1), since L*f=1525/1308. No monotonicity of a2 or s3 is assumed.

## 4. Observable rows and retained products

The chain rule and the half-region derivative caps yield (2). Its linear
relaxation is exact rational arithmetic:

    18+9*k=12423/436<57/2,
    11+6*k=3923/218<18.                                (9)

For two actual same-axis rows, delta_j=|sin(ax_j)|*|u_lj-u_kj|.
Thus every compatible candidate satisfies

    |F_l-F_k| <= sum_j C_j*r_j*|u_lj-u_kj|,
    C=(57/2,18,6), r_j=d*|sin(ax_j)|.                   (10)

The same positive distance occurs in every product and every row. Zero
wedges, zero speeds, collisions and duplicate states are retained. A zero
complete effective-state difference forces equal outputs without the
independent-gain false-fit freedom. Equation(10) concerns the original
physical frame, not independently translated or scaled data.

The v16 gate can supply the endpoint premise on the same data-compatible
candidate subset: for d>=d_min, each selected row whose error-adjusted
absolute model cap is at most d_min/14-17501/25984 has all three
half-margins. Both endpoints must qualify, directly or through a complete
previously proved order-hull witness. Large unqualified rows remain outside
this theorem; one qualified endpoint alone is insufficient for (6).

Necessary row inequalities may be combined by the existing flow/dual
machinery, retaining the same unknown products and using one original
separate-axis RMS support AFTER row coefficients have been combined.
Coordinate qualification allowances are consequences of that same error
ball, not fresh independent noise allocations. The path is not conditioned
on hypothetical intermediate observations or an interior output band.

The frozen v21 output-affine theorem also applies along (6), if desired.
For its constant-rate endpoint comparison, use the POINTWISE bounds
`(delta1,max(delta2,k*delta1),max(delta3,k*(u*delta1+delta2)))` from(8).
Do not replace that pointwise second component by its smaller total
variation without proving a suitable variable-coefficient comparison.

This supplies a global necessary row constraint on the qualified set, not
global hardware identifiability or a physical reconstruction. Positive
upper/lower envelope constraints alone still admit nonphysical surrogate
families; no strict whole-record confinement gap follows automatically.
