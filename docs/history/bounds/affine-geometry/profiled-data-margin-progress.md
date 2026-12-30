> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/PROFILED_DATA_MARGIN_PROGRESS_2026_09_27.md)

# Data-required exit margins give a fourteen-dimensional Lipschitz profile

Date: 2026-09-27. This is an optional acceleration of
`PROFILED_PHYSICAL_FIBER_PROGRESS_2026_09_27.md`. It retains the universal
quarter-power fallback. No observations, optical states, forward values,
extension values or optical graph contractions were evaluated.

Prior-art scope: `ATTACK_OPTICAL_SEPARATORS_2026_09_17.md` already proves
`|Y|<=50 => chi2>3/3250, chi3>1/25`, and
`ATTACK_OBSERVATION_CONTRACTION_2026_09_17.md` already derives linear
coefficient contraction and fourteen-dimensional covering from those margins.
`ATTACK_GLOBAL_EXCLUSION_2026_09_17.md` already supplies the full affine
profile and zero-K fallback. Bounded-scan regularity, the fourteen-coordinate
reduction and the improved covering exponent are therefore prior results.
The present work supplies graph-ready polynomial cuts, updated constants,
an explicit center extension on its declared prior, and an interface to the
new source-checked exact affine LP backend.

## 1. Independently checked output-to-exit implications

The new output-margin theorem uses the source-checked canonical transfer
equations, the prior-wide direction bounds, and the independently proved
all-prism gain `0<=A<g0=11/8`. Its constants are

```
c0=237/250,
Lcap=g0*8+3*g0*(3/8)+15*(17/10)+3*(9/10)=13039/320,
Csource=g0*(1000/63)*Lcap=3585725/4032,
C45=Csource+125*c0=4063517/4032,
Umin=c0*18/19=2133/2375,
Astar=51+48*c0/25=165063/3125,
C2=C45+18/Umin+48*c0/25=1024942546639/995400000,
Pcap=g0*Lcap+15*(166/15)+3*(6/5)=115521/512,
M=(5/3)*Pcap=192535/512.
```

The global inequalities at each axis/sample are

```
|Y|+C2*E2 >= Astar,
(150+4*M)*E3+3*|Y|*E3+|Y|-150 >= 0.                    (1)
```

The refined second-exit proof was independently checked as follows. If E2<=1/19,
put U=|u2|. The normal equation and unit norm give
`1<=sqrt(10)*U/3+E2`, hence `U>=c0*(1-E2)`. The glass prior then gives
`B3<=25/16`. After reflecting the horizontal sign, the tangential equation
implies `u3-t3/3>=U-B3/3>0`, so the signed final slope T is positive and

```
f(T)=(T-1/3)/sqrt(1+T^2) >= c0-25/48-c0*E2.
```

On `[0,9/10]`, f'>=2/5, while `f(9/10)<c0-25/48`. Therefore
`T>=9/10-(5*c0/2)*E2`. The exact output grouping is

```
Y=A3*A2*L+A3*(gap*T2+3*u2/B3)+d*T3,
L=A1*(source+6*beam)+3*Bg1+gap*T1+3*u1/B2.
```

The middle bracket has the sign of u2. Also `|L|<=Lcap` and
`A2<=(1000/63)*E2`, because B2/D2<=10/7 and t2>9/100.
Initially this gives the valid weaker bound `|Y|>=45-C45*E2`.
The refinement retains the positive middle term. The second slope satisfies
`T2>=3-9*E2/Umin`, and `3*u2/B3>=48*c0*(1-E2)/25` after sign reflection.
If the reflected last-face slope is negative, the exact gain formula gives
`A3>=1`, so that middle term is at least
`6+48*c0/25-(18/Umin+48*c0/25)*E2`. This proves the displayed refined cut.
If the last-face slope is nonnegative, `T3>=T2` instead gives
`|Y|>=150-(450/Umin+Csource)*E2`, which dominates the refined cut throughout
`[0,1/19]`. For E2>=1/19 the refined inequality is trivial since C2/19>Astar.

The full sign proof and exact endpoint slacks are independently recorded in
`OUTPUT_MARGIN_REFINEMENT_INDEPENDENT_AUDIT_2026_09_27.md`; the root-owned
source implementation/proof is `OUTPUT_TRANSMISSION_REFINEMENT_2026_09_27.md`.
The original 45-threshold theorem remains valid as a weaker variant. The
refinement improves the older margins at 50 and extends their usable range;
it does not replace the older 50 result by a worse 45 restriction.

For the terminal inequality, use
`Y*t3=d*u3+(B3/D3)*E3*P`, `|P|<=Pcap`, `B3/D3<=5/3`,
`t3<=|u3|/3+E3` and `1<=|u3|+t3`. If R=|Y|<150, the multiplier
`50-R/3` is nonnegative, allowing the lower bound
`|u3|>=3*(1-E3)/4` to be substituted. Rearrangement gives
`150-R<=(150+3R+4M)*E3`. For R>=150 the stated polynomial inequality
is immediately nonnegative. Thus no invalid multiplication by a negative
coefficient is used in its global assertion.

This checks the theorem's mathematics. The separate root-owned
output-margin implementations supply their actual graph source binding and
are independently audited elsewhere; this note does not replace those checkers.

## 2. A data-required subset without fixing hardware

Suppose a deterministic observation contract supplies a rational absolute
model-output cap `0<=R<Astar` for every compatible full18 system, at every axis
and sample. For coordinatewise noise eta, a sufficient choice is
`R>=max_i |Yobs_i|+eta`. This is a symbolic condition; no record is supplied
here. Per-axis RMS noise instead needs a pointwise allowance such as
`sqrt(200)*eta`, rounded outward, before using this cap.

Let chi_i denote the normalized tilted-exit root. Since
`chi_i=E_i/sqrt(1+a_i^2)>=200*E_i/211`, every compatible nonlinear q obeys

```
chi2 >= m2=(200/211)*(Astar-R)/C2 > 0,
chi3 >= m3=(200/211)*(150-R)/(150+3R+4M) > 0.              (2)
```

Both are rational and less than one. These conclusions preserve every
eta-compatible full18 system; no glass, wedge, speed, geometry or source
coordinate has been calibrated. They apply simultaneously to all rows
because each row is bounded by the same R. The range R<Astar, approximately
52.82, belongs to this particular sufficient cut, not a fundamental boundary
for observation-conditioned regularity. At R=50, the new second margin is
`561437452800/216262877340829>3/3250`; the terminal margin exceeds 1/25.
Thus the earlier 50 theorem is strengthened. Outside every applicable
data-margin gate, the universal quarter-power theorem remains available.

## 3. A globally defined data-dependent extension

Use the previous raw-unit propagation construction, but at prism i=2,3
project its raw normalized tangent onto

```
[-sqrt(1-mi^2), sqrt(1-mi^2)],
```

before forming the exit root and raw rotated unit pair. This keeps the
root at least mi. Propagate raw u to the next prism and use the raw pair
for E. Only transfer-denominator copies of t,D and the stated transfer
coefficients are clamped. The first exit retains its prior-wide root floor
213/1000. The cutoff endpoints are algebraic; a future implementation must
enclose them rigorously. No evaluator is claimed implemented or executed.

Call the resulting affine-in-z map G_R(q,z). It is defined on the entire
rational outer q prior and agrees with the exact physical map on the
subset of native transmitted q satisfying all margins (2). In particular
it agrees at every eta-compatible full18 point. It need not agree at other
physically transmitted q with smaller roots. This distinction is essential
for the candidate gate below.
Likewise, interval coefficients extracted from the exact physical graph
need not enclose this extension at an unphysical center. Such a fiber oracle
can certify its stated physical-solution domain directly, but using it as
a center G_R certificate requires a separate extension-coefficient enclosure.

## 4. Explicit rational Lipschitz recurrences

All constants below are exact functions of the rational m2,m3. Differences
are in the infinity norm of the fourteen transformed nonlinear coordinates.
Let Ui,Ti bound the horizontal/vertical direction Lipschitz constants.

```
U1=1200, T1=2200,
Q2=2720,                 R2=Q2/m2,
U2=Q2+R2/3+182,          T2=Q2/3+R2+182,
Q3=2*U2+320,             R3=Q3/m3,
U3=Q3+R3/3+182,          T3=Q3/3+R3+182.
```

Here Q2,Q3 denote change bounds, not normal coordinates. The square-root
estimate is now `|Delta root_i|<=|Delta tangent_i|/mi`. Set

```
Xi=(1,U1,U2),
tau=(51/100,9/100,27/10000),
S=(17/10,166/15,10000/27),
G=(33/64,99/80,33/20),    g0=11/8.
```

S is the air-slope cap; G follows from the all-stage gain bound and the
incoming glass-slope caps `(3/8,9/10,6/5)`. Define, for i=1,2,3,

```
N_i = 3*T_i+U_i+3*X_i+364,
D_i = 2*T_i+3*X_i+230,
LA_i  = (N_i+g0*D_i)/[(83/100)*tau_i],
LBG_i = (5/4)*LA_i+g0*(5*X_i+5),
LT_i  = (U_i+S_i*T_i)/tau_i.
```

These use the proved clipped-quotient inequality with cap g0, the raw-unit
bound B>=4/5, and `Bg=A*x/B` on the agreement subset. The extension defines
Bg by that latter formula followed by its cap, so the same estimate holds
throughout the outer q prior. Every constant is finite and nonnegative.

The exact affine coefficient recurrences yield

```
LK = g0^2*(LA1+LA2+LA3),
H2cap=g0*G1+G2,
LH2=g0*LBG1+G1*LA2+LBG2,
LH=g0*LH2+H2cap*LA3+LBG3,
J2cap=g0*S1+S2,
LJ2=g0*LT1+S1*LA2+LT2,
LJ=g0*LJ2+J2cap*LA3,
L14(R)=8*LK+6*g0^3+3*LH+15*LJ+200*LT3.                 (3)
```

Consequently, for all q,q' in the rational outer prior,

```
sup_{z in Z} ||G_R(q,z)-G_R(q',z)||_infinity
 <= L14(R)*||q-q'||_infinity.
```

The profiled extended residual
`W_R(q)=min_{z in Z} ||G_R(q,z)-Yobs||_infinity` inherits the SAME constant
by the same-minimizer comparison. This does not require nonzero K, an
invertible affine matrix, or a continuous fitted geometry.

## 5. Progress gates and the stronger candidate obligation

For a q-cell inside the outer prior of radius r around c, put
`Omega=L14(R)*r`, rounded outward if needed. A verified rational center
fiber bracket [L,U], an arithmetic allowance alpha uniform over the full
native z box, and a certified affine witness z_c give

```
max(0,L-alpha-Omega) <= W_R(q) <= U+alpha+Omega.
```

If `L-alpha-Omega>eta`, the entire cell times Z has no original physical
eta-compatible point: every such point would be in the agreement subset
(2). This lower gate is valid even at an unphysical center.

For an upper/candidate claim, native membership and ordinary transmission
alone are insufficient. The chosen q must additionally have all data-required
root margins (2) certified, or its residual must be independently checked on
the original physical map. Otherwise a small G_R residual is only a relaxed
candidate. In the agreement subset, the same z_c obeys the center or whole-cell
upper bounds from the universal profile theorem.

With a finite LP gap delta and a proved profile-separation gamma, the sufficient
spatial/arithmetic condition is now `L14(R)*r+2*alpha+delta<gamma`.
Thus this center-extension version retains the earlier covering improvement:
dependence on an error budget through exponent fourteen instead of the
universal quarter-power exponent fifty-six. Constants can
still be large, diverge as R approaches Astar, and supply no practical runtime,
parameter accuracy, uniqueness or unconditional recovery guarantee. The
calculation quantifies the previously proved benefit of bounded observed scan extent;
it does not replace observation-driven contraction of the fourteen unknowns.

The scalar controls in
`experiments/profiled_data_margin_progress_2026_09_27_control.py` verify the
output-margin constants/inequalities and exact recurrence arithmetic at free
cap parameters. These cap parameters are not observations or optical states.
