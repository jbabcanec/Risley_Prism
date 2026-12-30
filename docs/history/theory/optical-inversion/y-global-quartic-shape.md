> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Y_global_quartic_shape.md)

# Y. Global three-prism shape inversion from coupled fourth-order jets

2026-09-30. Exact algebra and computer-assisted inequalities over complete
parameter boxes. This result concerns the normalized optical response,
not derivatives of the time trace. It does not establish a 200-sample
inverse, a useful raw-noise allowance, or a Lean theorem.

The change from T and V is structural. The two upstream prisms supply
independent variations of the ray entering the last prism. A curvature
of this two-dimensional response determines the last glass without its
isolated fifth coefficient. Once that glass is recovered, position-to-ray
derivative ratios determine the upstream geometry and materials without
repeated interpolation on small upstream intervals.

The normal-incidence specialization is exactly twice the mixed cubic
invariant in ../GLOBAL_NORMAL_CUBIC_2026_09_22.md. The result here extends
that invariant to unknown incidence and source position, and supplies two
global contractions. The chain rule and contraction principle are standard;
the optical expressions and their box inequalities are the content proved.

## 1. The regime and the finite algebraic data

Use the R5 family of R and S:

    n_i in [1.3,1.4], 0<|A_i|<=sin(18 degrees),
    d in [50,200], g in [2,15],
    |sin(beta_x)|,|sin(beta_y)|<=.02, |p_x|,|p_y|<=1.

All of these quantities are unknown. A_i=sin(ax_i) is signed. The branch
and monotonicity results for the whole independent-tilt cube are inherited
from R5. The physical order is unknown. This is the same restricted glass
and beam family as T--X, not the full native [1.3,1.8] glass prior.

Write the normalized responses as X(u1,u2,u3) and Y(u1,u2,u3). For X, obtain:

* all 20 Taylor coefficients C_abc with a+b+c<=3;
* the six fourth-order coefficients C_220,C_202,C_022,C_211,C_121,C_112.

For Y, obtain its constant and the three pure quadratic coefficients.
Taylor coefficients include factorial denominators. These are 30 scalar
quantities altogether. They are not 30 timestamps, and are not asserted
to be independently observable from the native time record.

**Theorem Y1 (global finite-jet shape inverse).** These 30 quantities
uniquely determine all twelve shape parameters and the physical order
within R5. There is a constructive inverse comprising rational arithmetic,
positive square roots, two three-variable contractions from arbitrary
points in explicit boxes, and one strictly monotone scalar inversion.
The contraction factors are 9/10 and 2/3, uniformly over the stated family.
No fifth-order coefficient, small-tilt asymptotic approximation, nominal
hardware value, or truth-initialized iteration is used.

The six rotor speed/phase coordinates are not inputs to this shape map.
They must be recovered separately to make normalized response information
available from a moving scan. Equal rotor speeds do not invalidate this
shape theorem, but can prevent the required normalized data being read
from that scan.

The proof is given below. U determines the physical order from the cubic
coefficients. Relabel the data according to that recovered order, so prism
3 is last. This is a relabelling of the observations, not a claim that
permuting the physical hardware is a symmetry.

## 2. Three last-prism coefficients as a surface

Put u=(u1,u2), v=u3, and write

    X(u,v)=z(u)+a(u)v+b(u)v^2+c(u)v^3+O(v^4).

All unadorned values, gradients and Hessians in this note are evaluated
at u=0. In particular z=C_000, a=C_001, b=C_002, c=C_003.
The available derivatives are

    grad z=(C_100,C_010),     Hz=[[2C_200,C_110],[C_110,2C_020]],
    grad a=(C_101,C_011),     Ha=[[2C_201,C_111],[C_111,2C_021]],
    grad b=(C_102,C_012),     Hb=[[2C_202,C_112],[C_112,2C_022]].

Let T be the tangent of the ray entering prism 3. Along the two-variable
upstream family, let q be its last-exit reference position, including the
flat glass displacement. Set

    F=sqrt(n_3^2+(n_3^2-1)T^2)-1, H=1+T^2,
    r=z/d=T+q/d, tau=T/(F+1).

The exact last-prism position formula from T gives

    z=d r, a=d A_3 f1(F,T,r), b=d A_3^2 f2(F,T,r),
    c=d A_3^3 f3(F,T,r),

where

    f1=F[(F+1)+(F+2)T^2-Tr]/(F+1),
    H0=1+T^2+T^2/(F+1)^2,
    C=H(3F+4)/2+T^2/(F+1)^2,
    f2=F(T C-r H0).

A compact explicit expression for f3 is

    e3=F H [F^2+F+1+(5F^2+7F+2)T^2]/2,
    ell3=-F T [(F+1)^2(3F^2+5F+5)
                  +T^2(3F^4+11F^3+17F^2+13F+6)]/[2(F+1)^3],
    f3=e3+(r-T)ell3.

These are exact coefficients of the unsquared transmitted Snell branch.
They are not a truncation used in place of the complete forward model.

For differentiation in T at fixed glass and fixed r, use

    D = partial_T + F(F+2)T/[(F+1)(1+T^2)] partial_F.        (Y1)

In particular D is not partial_T at fixed F.

## 3. An observable curvature that cancels upstream hardware

Form

    J=[[z_1,z_2],[b_1,b_2]], Delta=det J,
    w=J^(-1)(0,1)^T,
    (k_z,k_b)=(grad a) J^(-1),
    kappa=w^T(Ha-k_z Hz-k_b Hb)w.                           (Y2)

The subscripts 1,2 here denote upstream partial derivatives. Section 5
proves Delta is nonzero on the whole family. Both Hessian correction
terms in (Y2) are necessary at nonzero incidence or source position.

**Lemma Y2 (curvature identity).** The dimensionless observable

    K=c kappa

satisfies exactly

    K=f3[(D^2 f1)(D f2)-(D f1)(D^2 f2)]/(D f2)^3.           (Y3)

Thus K depends only on F,T,r. Neither upstream wedge, neither upstream
glass, the gap, the upstream coordinate speeds, nor A_3,d appear in it.

**Proof.** Use z,b as local upstream coordinates. Along the curve on which
z is constant and b is its parameter, the upstream velocity is w. The
constraints on its acceleration v are

    (grad z)v=-w^T Hz w, (grad b)v=-w^T Hb w.

The second derivative of a is consequently (Y2). Since d is constant,
holding z fixed holds r fixed. Therefore

    dT/db=1/(d A_3^2 D f2),
    d^2T/db^2=-(D^2 f2)/(d^2 A_3^4(D f2)^3).

Apply the scalar chain rule to a=d A_3 f1 and multiply by c. This proves
(Y3), including for negative A_3. The script independently checks the
free-jet chain rule with symbolic, unrelated Hessians. QED.

At T=r=0,

    K=6(n_3^3+1)/[n_3(3n_3+1)^2].                         (Y4)

Here grad a and Hz vanish, and (Y2) reduces to twice the previous normal
cubic invariant. The fourth-order terms are the correction needed to
remove curvature of the upstream parametrization away from that case.

## 4. Uniform last-prism inversion

Since f1,f3>0, a and c have the same nonzero sign. Define

    U=z sqrt(|c|)/|a|^(3/2), V=b/sqrt(a c), y=(K,V,U).

Let G(F,T,r) be the right side of (Y3), f2/sqrt(f1 f3), and
r sqrt(f3)/f1^(3/2), in that order. Use

    B=[.3,.401] x [-.021,.021] x [-.061,.061],
    weights=(1,.15,.3),
    P=[[-250363143/52667200,0,0],[0,1/3,1/6],[0,0,2/5]].

The weighted norm is max_i |x_i|/weights_i.

**Lemma Y3 (computer-assisted global inequality).** Throughout B,

    ||I-P DG||_weights < .9,  .7 <= D f2 <= 1.1.            (Y5)

The interval certificate proves the first bound below
0.8996212341496354 (decimal display only). It covers B by 393 dyadic cells;
each cell is checked again, and complete prefix-tree coverage is verified
exactly. All bounds use integer outward rounding with scale 2^70, rational
derivatives, and integer square roots. The exact upper endpoint is stored
in the report. This is a computer-assisted proof, not a Lean proof.

**Proof of the inverse assertion.** B is convex. Integrating (Y5) along
segments and applying coordinatewise clipping shows that

    x_(k+1)=clip_B[x_k+P(y-G(x_k))]                         (Y6)

is a contraction of B into itself. For compatible data, the physical
point is a fixed point, hence is the unique fixed point reached from
every x_0 in B. R5 is inside B by the bounds established in T. Restore

    A_3=sign(a) sqrt(c f1/(a f3)), d=a/(A_3 f1),
    n_3=sqrt(1+F(F+2)/(1+T^2)), q=z-dT.                   (Y7)

These are the unique compatible last-prism and incoming-ray quantities.
For incompatible input y, the clipped fixed point need not solve G(x)=y;
the residual must be checked. No compatibility is inferred from clipping.
QED.

## 5. Nonsingularity supplied by the two unknown upstream prisms

At the all-flat state write

    F_i=sqrt(n_i^2+(n_i^2-1)T^2)-1, tau_i=T/(F_i+1),
    Q1=q-2gT-3tau_2-3tau_3, Q2=q-gT-3tau_3.

Primes on tau denote differentiation in its tangent argument with n_i
fixed. Let T_i=partial_(u_i)T_entering_last at u=0. Exact differentiation
of the prism transfer and subsequent flat plates gives

    T_i=A_i H F_i,
    R1=z_1/T_1=d+2g+3tau_2'+3tau_3'-T Q1/[H(F_1+1)],
    R2=z_2/T_2=d+g+3tau_3'-T Q2/[H(F_2+1)].               (Y8)

The q of R5 obeys |q|<=2416279/1300000<2. On the larger independent box

    F_i in [.3,.401], |T|<=.021, |q|<=2,
    d in [50,200], g in [2,15],

one has

    4 < R1-R2 < 18.                                      (Y9)

For completeness, tau_i'=[(F_i+1)^2+T^2]/[H(F_i+1)^3]
lies between .7 and .77. Bound |Q1| by 2+30(.021)+6(.021)/1.3
and |Q2| by 2+15(.021)+3(.021)/1.3. Insert these bounds into

    R1-R2=g+3tau_2'+T[Q2/(F_2+1)-Q1/(F_1+1)]/H.

The lower bound exceeds 4 and the upper is below 18 by exact rational
arithmetic. These inequalities also give R1,R2>0.

Differentiating b=d A_3^2 f2 at fixed last hardware gives

    b_i=d A_3^2(D f2)T_i+A_3^2(partial_r f2)z_i.

It follows that

    Delta=d A_3^2(D f2)T_1 T_2(R1-R2).                    (Y10)

Every factor on the right is nonzero. This proves the nonsingularity
used in section 3, without knowing either upstream glass or wedge.
If |A_i|>=a0, then the explicit separation is

    |Delta| > (63/5) a0^4.                              (Y11)

Indeed d>=50, D f2>=.7, |T_i|>=.3a0, and R1-R2>4.
This is a bound for this jet-coordinate determinant, not a singular-value
bound for the 200-sample physical forward map.

## 6. Recovering all upstream hardware without third ray derivatives

After (Y7), the measured gradients give the entering tangent derivatives:

    T_i=[b_i/A_3^2-(partial_r f2)z_i]/[d D f2], i=1,2.    (Y12)

They determine the two R_i in (Y8). No upstream third derivative is
required. Use the already available pure cubic position coefficient to form

    Wobs=2 C_300/(T_1^3 R1)-1.

For fixed recovered (F_3,T,q,d), let x=(F_1,F_2,g) and define the following
exact forward functions. For first-prism face sine s, write its outgoing
tangent as T+e1 s+e2 s^2+e3 s^3+..., and its position gain as
1+ell1 s+...+ell3 s^3+.... Then

    e1=H F_1, e2=H T F_1(3F_1+2)/2,
    e3=F_1 H [F_1^2+F_1+1+(5F_1^2+7F_1+2)T^2]/2,
    ell1=-F_1 T/(F_1+1),

and ell3 is the expression in section 2 with F=F_1. Put

    L=d+2g+3tau_2'+3tau_3',
    B3=Q1 ell3+L e3+3(tau_2''+tau_3'')e1 e2
                                 +(tau_2'''+tau_3''')e1^3/2,
    W(x)=2 B3/(e1^3 R1)-1,
    Gup(x)=( W(x),
             3tau_2'+T[2Q2/(F_2+1)-Q1/(F_1+1)]/H,
             g-T Q2/[H(F_2+1)] ).                        (Y13)

The target is

    yup=(Wobs, R1-2R2+d+3tau_3', R2-d-3tau_3').

To verify (Y13), when only prism 1 is active the exact screen position is

    Q1 ell(s)+(d+2g)t(s)+3tau_2(t(s))+3tau_3(t(s)).

Its cubic coefficient in s is B3. Since T_1=A_1 e1 and
C_300=A_1^3 B3, the signed wedge cancels from Wobs. The other two
components follow by subtracting (Y8). This also proves that neither
glass nor the gap was silently fixed in the construction.

**Lemma Y4 (computer-assisted global upstream inequality).** Let

    Bup=[.3,.401] x [.3,.401] x [2,15],
    weights_up=(1,1,50),
    Pup=diag(-343/18800,-243/400,1).

Uniformly for every x in Bup and every independent context
F_3 in [.3,.401], |T|<=.021, |q|<=2, d in [50,200],

    ||I-Pup D_x Gup||_weights_up < 2/3.                  (Y14)

One integer interval evaluation of the entire seven-dimensional box
gives an upper bound below 0.6372354294326613 (display only). No box
subdivision is needed for this inequality.

The representation used in that evaluation preserves an exact cancellation:

    W=2e3/e1^3-1+
      [2Q1(ell3-ell1 e3/e1)/e1^3
          +6(tau_2''+tau_3'')e2/e1^2+tau_2'''+tau_3''']/R1.   (Y15)

Expanding the large geometry terms independently before dividing by R1
loses this cancellation. The script symbolically verifies (Y15) against
(Y13) before bounding its derivatives. At T=0 it also verifies

    W=(F_1+1)/F_1^2+
       3[(F_2+1)^(-3)-(F_2+1)^(-1)
          +(F_3+1)^(-3)-(F_3+1)^(-1)]/R1,
    Gup_2=3/(F_2+1), Gup_3=g.

The same contraction argument as section 4 now recovers F_1,F_2,g from
any point in Bup. Restore

    n_i=sqrt(1+F_i(F_i+2)/H), A_i=T_i/(H F_i), i=1,2,
    p_x=q-(6+2g)T-3(tau_1+tau_2+tau_3), beta_x=atan T.     (Y16)

Convert beta and asin(A_i) to degrees for the native coordinates.

## 7. The other source axis, data count, and proof of Y1

Let z_y and b_y be the constant and last-prism pure quadratic coefficient
of Y. With A_3,n_3,d now known, solve

    f2(F_3(T_y),T_y,z_y/d)=b_y/(d A_3^2)                 (Y17)

on [-.021,.021]. The derivative is D f2>=.7, so there is exactly one
compatible solution. Then q_y=z_y-d T_y and (Y16) recovers p_y,beta_y.
Any computed root must satisfy the original prior and data constraints.

U uses only the 20 X coefficients through degree three to identify all
pairwise physical orders. Its single-rotor linear coefficients are
nonzero here; a competitor with a zero wedge cannot have the same jets.
The remaining construction uses the second upstream derivatives of b,
which are the three fourth-order coefficients C_202,C_112,C_022 in
the recovered ordering. The six listed fourth-order coefficients include
these for every possible choice of last prism. Everything else on X is
cubic or lower. Only two of the four listed Y coefficients are selected
after the last prism is known.

Sections 2--6 recover ten shape coordinates from X. Equation (Y17)
recovers the remaining two. Every step is unique for compatible data over
the full declared boxes, proving Theorem Y1. QED.

## 8. Deterministic stability and iteration counts

The contractions give error bounds directly in the new invariant
coordinates. For any two compatible last-prism invariant triples,

    ||x-x'||_weights <= 10 ||P(y-y')||_weights.            (Y18)

For the upstream inverse at the same context,

    ||x-x'||_weights_up <= 3 ||Pup(yup-yup')||_weights_up. (Y19)

The context need not be treated as exact in propagation. The same full-box
interval computation proves, in the preconditioned weighted norm, context
derivative bounds .001,1.988,.012,.001 for F_3,T,q,d respectively. Thus

    ||x-x'||_weights_up <= 3[||Pup(yup-yup')||_weights_up
          +.001|Delta F_3|+1.988|Delta T|+.012|Delta q|+.001|Delta d|]. (Y20)

Proof: add and subtract Gup at the other context, use (Y14) for the
x difference, and integrate the certified context derivatives along
the context segment. That segment lies in the independent context box.

From arbitrary starting points, exact compatible iterations have bounds

    last: (.122/.3)(.9)^k,
    upstream: (13/50)(2/3)^k

in their respective weighted coordinates. These are computational bounds
for the two algebraic inversions once their inputs are supplied. They are
not a runtime or accuracy bound for blind full18 recovery.

For finite-precision jet data, enclose the operations (Y2), U,V, (Y7),
(Y12)--(Y13) by outward intervals and propagate (Y18)--(Y20). Certified
denominator margins include |Delta|>(63/5)a0^4,
|a|>=14.5a0, |c|>=10a0^3, and |T_i|>=.3a0 when |A_i|>=a0.
The a,c bounds use T's already certified f1>=.29,f3>=.20 and d>=50.
Order stability retains U's explicit margin. These formulas give a
deterministic error procedure on the coupled jet input. No particular
jet-error allowance or raw-scan precision is claimed in this note.

## 9. What this changes, and the remaining finite-record problem

The shape inverse no longer needs V's 35049 normalized evaluations,
an isolated fifth coefficient, or repeated high-order numerical
differentiation on small upstream intervals. It uses a fixed collection
of coupled optical coefficients and two small global contractions.
The optical response is still the exact nonparaxial model, including all
higher-order terms.

**Open.** Prove a useful short-record readout that retains the physical
dependence among these coefficients and the six unknown rotor coordinates.
Thirty scalar coefficients fitting inside 400 recorded scalar positions
is not such a proof. Existing free-polynomial rank and noise obstructions
still apply to an unrestricted coefficient readout. Replacing all higher
optical terms by independent nuisance errors can recreate the old loss.
The fast near-coherent obstruction X also continues to apply to the full
200-sample inverse; no manipulation of these invariants removes it.

A useful next theorem must control exact physical differences on the
finite time grid, with explicit relative-motion/conditioning conditions.
Neither a local Jacobian rank nor ideal normalized-response access may be
substituted for that step. The present result solves a lower-dimensional
global algebraic subproblem; it does not label the original task solved.

## 10. Reproduction

    python experiments/p2_theory_2026_09_28/Y_mixed_curvature_inverse.py
    python experiments/p2_theory_2026_09_28/Y_upstream_geometry_inverse.py

Reports are in experiments/results/p3_broad_2026_09_30/:
mixed_curvature_inverse.json and upstream_geometry_inverse.json.
The first script derives the optical coefficients from the same unsquared
Snell identities as T, independently verifies the corrected curvature
chain rule, and replays its complete three-dimensional cover. The second
verifies the normal limits and cancellation identities, then checks the
whole seven-dimensional box and the context derivative bounds. Only
symbolic algebra, rational arithmetic, and outward integer intervals
enter the proof. Decimal displays and elapsed times are not proof inputs.
