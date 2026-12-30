> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_STATE_INVERSE.md)

# Inversion through sampled ray states

This is a formulation of the full unknown three-prism inverse, followed by a
concrete sparse local solution routine. It is not a global convergence or
unique-recovery theorem. The ray/face identities and affine position transfer
are prior results in [the ray-coordinate note](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/ATTACK_RAY_COORDINATES_2026_09_17.md)
and [the transfer elimination](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/RAY_TRANSFER_ELIMINATION.md). Here they are
applied at **every retained time**, and tied together by the exact physical
rotor equations. No optical numerical evaluation is used in this derivation.

The associated [inverse routine](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/ray_state_inverse.py) and
[initialization module](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/risley_lattice/ray_state_initialization.py) are
under development and have not been executed. The linear-time direct
factorization specified below is distinct from an implementation using SciPy
sparse iterative trust-region least squares; that library choice alone does
not establish the direct-factorization cost or the equality-constrained step.

All statements concern the exact mathematical forward model on its strict
transmitted, forward branch, with the original physical prism order. They do
not assert bitwise equality with the floating-point clipping and small-angle
branches of `core.py`.

## 1. Recover a face from two unknown air rays

For one prism on one axis, let the incoming horizontal air component be `a`
and the outgoing component be `b`, with `|a|,|b|<1`. Write

```
v = sqrt(1-b*b)                 # outgoing positive vertical component
B = sqrt(n*n-a*a)               # scaled internal glass component
Z = a*b+B*v
Delta = b-a
C = B-v
L = sqrt(Delta*Delta+C*C)
s = Delta/L
c = C/L
```

The index satisfies `n>1`. The vectors `(a,B)` and `(b,v)` have lengths `n`
and `1`, so, before imposing any face condition,

```
L >= n-1 > 0,
Z <= n,
n*n-Z >= n*(n-1) > 0.
```

Impose the two branch guards `C>0` and `Z>1`. Then `c>0`, and direct algebra
gives

```
q = a*c+B*s = b*c+v*s,
R = v*c-b*s = (Z-1)/L > 0,
T = B*c-a*s = (n*n-Z)/L > 0,
q*q+R*R = 1,
q*q+T*T = n*n.
```

Thus `R` is precisely the positive transmitted exit root. Rotating `(q,R)`
back by the face gives the outgoing unit air direction `(b,v)`. This proves
the converse as well: these formulas and guards specify the ordinary
positive-root Snell prism, not a squared equation with an extra root.

For an original strict prism in the native domain, its positive face cosine
and positive incoming face-normal component give
`B-v=c*(T-R)>0`, since `T*T-R*R=n*n-1>0`. Its ray states therefore satisfy
the guards above. The zero-wedge case is regular: `b=a`, `s=0`, `c=1` and
`L=B-v>0`. No formula divides by a wedge, a speed, or an outgoing deflection.

The exact position transfer is

```
M = B*(Z-1)/(v*(n*n-Z))
H = a*(Z-1)/(v*(n*n-Z))
tau = b/v
P_next = M*P + 3*H + G*tau
```

Here `G=gap` after prisms one and two and `G=d_W` after prism three. Every
denominator is positive on the declared branch. In particular `M>0`. Signed
propagation is retained as in the mathematical model; no aperture or new
positive-travel condition is added.

## 2. Unknowns and the exact rotating-face constraints

Let the actual supplied timestamps be `t_0,...,t_(K-1)`, in increasing order.
At sample `k`, introduce the six outgoing horizontal air components

```
u_k = (b_1x,k,b_1y,k,b_2x,k,b_2y,k,b_3x,k,b_3y,k).
```

Keep twelve global unknowns

```
g = (N1,N2,N3, n1,n2,n3, beta_x,beta_y, d_W,gap,p_x,p_y).
```

The beam angles `beta` are in radians here; convert the native degree bounds
exactly. For prism one, the incoming component is `sin(beta_axis)`; for each
later prism it is the preceding prism's component at that same sample.
Section 1 gives the two face components of every prism. Pair them as

```
z_i,k = s_ix,k + i*s_iy,k.
```

The physical consistency equations are the six real equations per edge

```
z_i,k+1 = exp(2*pi*i*N_i*(t_k+1-t_k))*z_i,k,
i=1,2,3; k=0,...,K-2.                                  (1)
```

Use the supplied increments literally. Replacing stored timestamps by `k/20`
would define a different contract. The complex exponential in (1) is simply
a real two-by-two rotation; no complex optical propagation is involved.

The amplitude and phase priors belong at the original phase origin. Set

```
w_i = exp(-2*pi*i*N_i*t_0)*z_i,0.
```

Let `Amax` be the permitted wedge magnitude (18 degrees for the native full
prior, or 7 degrees for an explicitly declared narrower problem), and let
`Phi=18 degrees` be the native phase bound. Require, for one sign
`sigma_i in {-1,+1}`,

```
|w_i| <= sin(Amax),
sigma_i*Re(w_i) >= 0,
|Im(w_i)| <= tan(Phi)*sigma_i*Re(w_i).                   (2)
```

These are the two opposite disk sectors, including their common origin.
They impose the actual coupled x/y face-normal prior. Separate component
bounds would not impose a common rotating prism. Equation (1) preserves the
amplitude at every later sample, so no further amplitude variables are needed.

For `w_i != 0`, (2) gives a unique sign, and the recovered native coordinates
are

```
ax_i = sigma_i*asin(|w_i|),
ay_i = Arg(sigma_i*w_i).                                (3)
```

For `w_i=0`, return `ax_i=0` and the **entire native phase interval**. The
phase is unobservable there. The speed remains the corresponding free global
coordinate; the equations must not replace it by an arbitrary recovered value.

## 3. Data equations and exact correspondence

At every sample, on each axis start at

```
P = p_axis + 6*tan(beta_axis).
```

Apply the three transfers from Section 1 in their physical order. Call the
result `f_axis,k(u_k,g)`. It depends only on one six-state block and the
twelve globals. Both positions, both geometry distances, all glasses and all
speeds remain unknown. Internal ray positions are computed, not independent
optimization variables.

**Correspondence.** Original strictly admissible physical specifications
whose exact predictions equal the supplied record correspond exactly to
assignments of `(u_0,...,u_(K-1),g)` satisfying the native global bounds,
the branch guards, (1), (2), and

```
f_axis,k(u_k,g) = y_axis,k.                             (4)
```

The correspondence is one-to-one on the nonzero-wedge strata. On a zero-wedge
stratum, it is one-to-one only after attaching the phase fibers described
above, or after identifying physical specifications that differ only in those
invisible phases.

Proof in the forward direction: the original ray states satisfy Section 1;
their paired normals are
`sin(ax_i)*exp(i*(ay_i+2*pi*N_i*t_k))`, which satisfy (1) and (2). Exact affine
transfer gives (4). In the reverse direction, repeated use of (1) yields this
same normal formula with parameters (3), or its zero-wedge alternative.
Section 1 then selects the unique original Snell output at the first prism.
Induction through the three prisms selects exactly the supplied ray states.
The three position transfers consequently reproduce (4). No interpolation
between samples, known frequencies, ordering permutation, or inferred finite
Fourier truncation is used.

For noisy data, replace only (4) by the original two constraints

```
sum_k (f_x,k-y_x,k)^2 <= K*eta_x^2,
sum_k (f_y,k-y_y,k)^2 <= K*eta_y^2.                      (5)
```

In the standard contract `K=200`. Rotations and physical branch conditions
remain exact. A small **penalized sum** of data and rotation residuals is not
equivalent to (5); rotation error cannot consume the measurement allowance.
The same correspondence proof applies with (5) replacing exact data equality.

## 4. A sparse multiple-shooting routine

This lift exchanges eighteen tightly coupled physical variables for `6K+12`
unknowns with local observation factors and nearest-neighbor consistency.
There are `6(K-1)` real rotation equations. Away from inactive phase fibers,
their feasible dimension is still eighteen. This is a computational
formulation of the same problem, not additional information or a dimension
reduction.

At a current branch-admissible iterate, form the observation residuals and
the edge defects from (1). Linearize them with respect to `delta u_k` and
`delta g`. Solve a damped Gauss--Newton or SQP subproblem, take a step that
retains the explicit branch and prior guards, and repeat. An equality-
constrained SQP step imposes the linearized rotation equations exactly; a
penalty or augmented-Lagrangian implementation may instead reduce their
defects during iteration. In either case, reconstruction requires consistency
with (1), separately from the data fit. A stationary point or a failed local
iteration is not evidence of global absence, uniqueness or recovery.

There is a useful regularity fact for the constrained step. At fixed incoming
ray and index, angular Snell differentiation gives

```
d theta_out / d s = (T-R)/(c*R),
d s / d b = c*R/(v*(T-R)) > 0.                         (6)
```

Consequently the map `u_k -> (s_1x,s_1y,...,s_3y)` is triangular by prism,
with positive diagonal, and is locally invertible, even when a wedge vanishes.
Each edge equation's derivative in its **right** state block is this
invertible map. Hence the complete `6(K-1)`-row constraint Jacobian in the
`6K` ray states has full row rank. Explicitly, write `D_k` for the invertible
six-by-six face Jacobian and `U_k` for the block-diagonal three-rotor
rotation. The edge Jacobian is `[-U_k*D_k, D_k+1]`. If edge multipliers
annihilate all state columns, the last column block gives
`D_K-1' * lambda_K-2 = 0`, so the last multiplier vanishes. Backward induction
then makes every multiplier zero. This proves full row rank without a
nonzero-wedge, speed-separation or rank-of-observations premise.
A positive-definite damped quadratic
objective therefore gives a nonsingular equality-constrained KKT system.
Physical parameter identifiability does not follow: zero wedges still erase
phase and speed information from the observations.

For a penalized least-squares step, its damped normal matrix has the form

```
[ T   B ] [delta u] = -[r_u]
[ B'  G ] [delta g]    [r_g],                           (7)
```

where `T` is block tridiagonal with six-by-six blocks, `B` has twelve columns,
and `G` is twelve by twelve. Observation terms are local; an edge term
couples only adjacent state blocks; global variables form the dense border.
Initial sector conditions are local to `u_0` and `g`. Local barrier terms
preserve this pattern.

With positive damping, factor `T` by block Cholesky/LDL, solve for
`T^{-1}r_u` and the twelve columns of `T^{-1}B`, and solve

```
(G-B'*T^{-1}B)*delta g = -r_g+B'*T^{-1}r_u.
```

Back-substitution gives every `delta u_k`. Factorization, right-hand sides,
Schur assembly and storage are all `O(K)` for these fixed block sizes; the
border solve is fixed twelve-dimensional work. This is the cost of **one
local linear step**, not an iteration count or a global inverse cost.

For exact linearized rotation constraints, their invertible right blocks
permit the recurrence

```
delta u_k+1 = A_k*delta u_k + E_k*delta g + h_k.
```

It leaves the eighteen variables `(delta u_0,delta g)`, and produces an
eighteen-dimensional damped quadratic problem by a linear pass through the
record. Alternatively retain edge multipliers and use fixed-size block KKT
or Riccati elimination to avoid explicitly propagating sensitivities. Both
have linear arithmetic cost in `K` at fixed block size. Condensing can still
amplify conditioning; the recurrence is not a numerical-stability guarantee.

## 5. What changes in the frequency derivatives

In forward parameterization,

```
d z_i,k / d N_i = 2*pi*i*t_k*z_i,k.
```

Holding the independent ray states fixed, the corresponding derivative of an
edge defect is

```
-2*pi*i*(t_k+1-t_k)*exp(2*pi*i*N_i*(t_k+1-t_k))*z_i,k.
```

Thus the local factor has a time-increment scale instead of the full time
scale. This can improve the organization and scaling of the nonlinear solve.
On the feasible manifold, however, eliminating the state increments
accumulates those increments and recovers the full-time sensitivity. The
physical inverse may remain badly conditioned or ambiguous. This formulation
does not prove a wider initialization basin, a positive uniform singular
value, or blind recovery through five to seven degrees.

## 6. An exact speed update on a uniform clock

An optional block update is available when the **actual** timestamps satisfy
`t_k=t_0+k*h` exactly, with `h>0`. Hold the ray states and the other globals
fixed, so the reconstructed complex normals `z_k` of one prism are fixed.
Its rotation-defect objective is

```
E(N) = sum_k |z_k+1-exp(2*pi*i*N*h)*z_k|^2
     = C0-2*Re(C*exp(-2*pi*i*N*h)),
C = sum_k z_k+1*conj(z_k),
C0 = sum_k (|z_k+1|^2+|z_k|^2).                        (8)
```

For `C!=0`, the complete candidate list on a closed speed interval consists
of its two endpoints and every

```
N_l = (Arg(C)+2*pi*l)/(2*pi*h), l an integer,
```

that lies in that interval. Retain the candidates attaining the smallest
value of (8). This follows by writing the variable part as
`-2*|C|*cos(Arg(C)-2*pi*N*h)`: its other stationary points are maxima.
For `C=0`, the objective is constant and the entire feasible speed set
minimizes it. A vanished correlation must not be converted to an identified
zero speed.

At the exact native clock `h=1/20`, the speed prior `[-7/2,7/2]` has phase
width `7*pi/10<2*pi`. There is at most one interior aligned-angle minimum,
plus the two endpoint candidates. This gives three independent inexpensive
global minimizations of the **fixed-state scalar blocks**. It is not an
extraction of physical speeds directly from the observed position spectrum.

For the augmented-Lagrangian convention

```
sum_k Re(conj(lambda_k)*e_k) + (mu/2)*sum_k |e_k|^2,
e_k = z_k+1-exp(2*pi*i*N*h)*z_k, mu>0,
```

complete the square as `(mu/2)*sum_k |e_k+lambda_k/mu|^2`, up to a constant
independent of `N`. The same minimization applies with

```
C = sum_k (z_k+1+lambda_k/mu)*conj(z_k).                 (9)
```

The multiplier sign in (9) belongs to the displayed Lagrangian convention;
reversing the residual or multiplier convention changes it accordingly.

There are two scope qualifications. First, when `t_0!=0`, the initial native
phase prior acts on `exp(-2*pi*i*N*t_0)*z_0` and can further restrict the
speed interval. For nonzero `z_0`, write `beta=Arg(z_0)`. Its exact admissible
set consists of the native speeds satisfying

```
beta-2*pi*N*t_0-j*pi in [-Phi,Phi] for some integer j,
```

where the integer parity allows the signed wedge. This is a finite union of
closed intervals within the bounded speed prior. Include their endpoints
and aligned-angle candidates, then compare objective values. For `z_0=0`
this phase restriction is absent. When `t_0=0`, a fixed admissible initial
sector imposes no additional speed restriction.

Second, unequal actual increments give instead

```
E(N)=C0-2*Re(sum_k z_k+1*conj(z_k)
                         *exp(-2*pi*i*N*(t_k+1-t_k))).
```

This cannot generally be replaced by one correlation and a nominal common
step. The exact block then remains a scalar optimization using the actual
increments. The uniform-clock formula may propose a step for another clock,
but is not its exact minimizer. Neither block update proves convergence of
the coupled ray-state inverse.

## 7. A noise obstruction with every wedge exactly six degrees

Angle size alone cannot give uniform full18 recovery on the native speed
prior. The following family keeps all three wedges away from zero and removes
both continuous and sampled rational-resonance explanations.

Put `alpha=pi/30`, take phases and beam angles zero, and take the first two
wedges `+alpha` with `n1=n2=4/3`. Initially set the speeds to zero. Let `theta2`
be the outgoing air angle after those two prisms, and set

```
r = sin(theta2)/sin(alpha),
n3 = sqrt(1+2*r*cos(alpha)+r*r),
ax3 = -alpha.
```

These are symbolic physical definitions, not evaluated optical states. To
bound the new index, for `0<=theta<=alpha` and `0<=phi<=alpha` the tangential
quantity obeys

```
q = sin(theta)*cos(phi)+sqrt((4/3)^2-sin(theta)^2)*sin(phi)
  <= (7/3)*alpha < 11/45.
```

The outgoing-angle derivative in `phi` is
`sqrt((4/3)^2-q^2)/sqrt(1-q^2)-1`, between `1/3` and `7/18` because
`sqrt(1-q^2)>24/25`. Applying this to both prisms gives
`2*alpha/3 < theta2 < 7*alpha/9`. Concavity of sine and
`sin(alpha)>alpha*(66029/66150)` then give

```
2/3 < r < 51450/66029 < 4/5.
```

Also `cos(alpha)>99/100`, so `622/225<n3*n3<81/25` and, in particular,
`8/5<n3<9/5`. The third glass is strictly inside the native index interval.
Its internal component is `B3=1+r*cos(alpha)`, and

```
sin(theta2)*cos(alpha)-B3*sin(alpha) = -sin(alpha).
```

The `-alpha` face therefore produces zero outgoing horizontal component and
positive transmitted root `cos(alpha)`. The y axis is flat at phase zero and
also has zero outgoing direction. Consequently changing **only** `d_W` from
50 to 200 leaves both stationary outputs unchanged. Choose any common native
gap and source positions.

Now use speeds `(pi/M)*(1,sqrt(2),sqrt(3))`, with a positive integer `M`
tending to infinity. They are nonzero, distinct and, together with the 20 Hz
sampling rate, rationally independent: a relation would either contradict
the independence of `1,sqrt(2),sqrt(3)` or make `pi` algebraic. They are native
for all sufficiently large `M`. The [full seven-degree transmission result](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_RESEARCH_2026_09_27.md)
keeps the family on the strict branch. On the fixed time interval `[0,10]`,
both traces converge uniformly to their identical stationary trace.

For **every** positive per-axis allowance `eta`, sufficiently large `M`
makes the two traces differ by less than `2*eta` on each axis throughout
the window. Their midpoint record then satisfies the original RMS allowance
for both specifications. Every estimator has absolute distance error at
least 75 on one of them, half the entire native distance range. This is an
information obstruction for positive noise on the declared family, not
failure of a particular optimizer. The positive-speed noiseless traces are
not asserted equal, and this construction does not say that ordinary
nonstationary records cannot be recovered.
