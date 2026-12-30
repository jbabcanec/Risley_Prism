> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SEVEN_DEGREE_BRANCH_INDEPENDENT_AUDIT_2026_09_27.md)

# Independent audit of the seven-degree transmission bound

September 27, 2026. The proposed scalar induction is valid for the exact
axiswise mathematical model, with all three signed physical wedge angles
in [-7,7] degrees, both original beam-axis angles in [-25,25] degrees,
and the full continuous native glass intervals. No rotor speed, phase,
source position or geometry parameter is fixed. It holds at every real
time. No optical state, record, expression program, forward call or inverse
trial was evaluated.

The result proves strict transmission and positive vertical directions,
with explicit denominator margins. It does not prove inversion, robustness
to a seven-degree parameter error, positive signed propagation-leg lengths,
an aperture bound or a new noise tolerance.

## Coordinate and source mapping

The incoming quantity a is the horizontal component of a UNIT air
direction: a=sin(theta), with positive vertical component. It is not the
beam slope tan(theta), nor the reduced graph's transformed beam coordinate.
The outgoing b below is another unit-direction component, not a slope.

For physical wedge alpha and arbitrary rotor angle psi, the canonical core
forms the normalized normal components

    s_x=tan(alpha)cos(psi)/sqrt(1+tan(alpha)^2)
       =sin(alpha)cos(psi),
    s_y=sin(alpha)sin(psi).

The equality uses cos(alpha)>0 on this native restricted wedge interval.
The separate axis trace takes the effective face sine s to be the matching
component, with c=sqrt(1-s^2)>0. Consequently |s|<=sin(7 degrees), without
assuming that the two axis components or the three rotor states are
independent. Bounding their larger independent signed cube is sufficient
for all actual shared rotor states and all times.

The initial direction satisfies |a0|<=sin(25 degrees). Using pi<22/7 and
sin(x)<x for positive x gives the strict rational caps

    |a0| < 55/126 < 7/16,
    |s_i| < 11/90 < 1/8.

The native glass endpoints are the stored binary64 values in
`risley_lattice/model.py`, not decimal replacements:

    13/10 < Fraction(float(LO[9])) <= n
          <= Fraction(float(HI[9])) < 29/16.

The audit script reads and checks these literal declarations through the
Python AST without importing or executing any optical code.

## Reconstruct the original direction transfer

At a flat air-to-glass entry and tilted glass-to-air exit put

    B=sqrt(n^2-a^2),  q=a*c+B*s,  T=B*c-a*s,
    R=sqrt(1-q^2),    b=q*c-R*s,  v=q*s+R*c.

The graph square root R here is the normalized exit root, often called
chi in previous notes. It is unrelated to a screen radius or the earlier
unnormalized wedge-normal length also sometimes denoted R.

The independent algebra checks verify

    q^2+T^2=n^2,            b^2+v^2=1,
    b-a=s(T-R),             c*v-s*b=R,
    c(b-a)=s(B-v),          T^2-R^2=n^2-1.

These identities agree with the canonical axiswise refraction equations.
They describe the exact mathematical branch, not a guarantee that the
floating implementation's clipping and tiny normalization regularizers
return exact values.

Whenever |a|<=3/4, the complete signed input rectangle has

    B^2 > (13/10)^2-(3/4)^2 = 451/400 > 1,
    c^2 > 1-(1/8)^2 = 63/64 > (7/8)^2,
    T > 7/8-(3/4)(1/8) = 25/32 > 0.

Orthogonality gives T<=n. After establishing |q|<1, the nonnegative root
R exists. Since T>0 and T^2-R^2=n^2-1>0, also T-R>0. Thus

    |q| <= |a|+n|s|,
    |b| <= |a|+|s|(T-R) <= |a|+|s|(n-R).

The strict outward caps in the next paragraph make these bounds strict.
No slope estimate or same-sign rotor assumption is hidden in this step.

## Exact three-stage induction

First stage:

    |q1| < 7/16+29/128 = 85/128 < 2/3,
    R1 > 11/15,
    |b1| < 7/16+(1/8)(29/16-11/15)
          =1099/1920 < 7/12.

Here 1-(2/3)^2>(11/15)^2 verifies the root bound. At the second stage,

    |q2| < 7/12+29/128 = 311/384 < 13/16,
    R2 > 9/16,
    |b2| < 7/12+(1/8)(29/16-9/16)
          =71/96 < 3/4.

The root comparison is 1-(13/16)^2>(9/16)^2. The third stage then gives

    |q3| < 3/4+29/128 = 125/128 < 1,
    R3^2 > 1-(125/128)^2 = 759/16384 > 1/25.

Both earlier q caps are smaller than the third cap. Therefore all three
normalized exit roots exceed 1/5, and all outgoing vertical components obey

    v_i >= R_i*c_i-|q_i||s_i|
         > (1/5)(7/8)-1/8 = 1/20.

This forward bound can be applied immediately at each stage, before using
its output as the next input; the induction never assumes transmission or
forwardness before proving it. The initial beam vertical component is
positive from the original beam angle range. Flat entry refraction is
strictly valid because n>1. Moreover its vertical root B/n>16/29, the
unit-normal glass-to-exit intersection denominator T/n>25/58, and its
slope-form version T/(B*c)>25/58. Air propagation to the next flat face
has unit-normal denominator v_i>1/20. These positivity statements do not
assert the sign of the distance traveled to an intersection plane.

## Rational transformed outer box

The same proof holds on a useful rational outer box: every transformed wedge
tangent has magnitude at most 1/8, each transformed beam tangent at most
15/32, the glass remains in its native interval, and the rotor speed/phase
coordinates remain arbitrary in their original ranges. These are tangent
coordinates, in contrast to the unit-direction variables a and b above.

This box implies |s|^2<=1/65<1/64 and initial direction square
|a0|^2<=225/1249<49/256. It also contains every original seven-degree wedge
and twenty-five-degree beam. For the wedge, with w=11/90,

    tan(7 degrees) < w/(1-w^2/2)=1980/16079<1/8.

For the beam use t=55/126, the upper polynomial
S=t-t^3/6+t^5/120 and lower polynomial C=1-t^2/2+t^4/24-t^6/720.
Alternating Taylor bounds on [0,t] give C>0 and tan(25 degrees)<S/C.
Exact rational cross multiplication proves 32*S<15*C. No numerical
trigonometric or optical point evaluation is needed.

This is a direction-domain outer-box statement. It does not certify native
angle membership of every point in the larger rational box or silently
modify any frozen graph's declared source bounds.

## Prior result and claim boundary

`EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md` already proves full-beam
five-degree branch safety using scalar angular envelopes. Its ten-degree
obstruction shows that unrestricted full-beam transmission cannot be
claimed at every larger angle. `FIFTEEN_DEGREE_SCOPE_2026_09_23.md` already
uses the same q,T,R identities and proves larger-angle transmitted
families with reduced beam or glass ranges. `REGULAR_SIGNED_CONE_2026_09_17.md`
also supplies an all-time regularity induction for a restricted small-beam
family. The method and the distinction between transmission and inversion
are therefore established prior work.

The newly explicit statement checked here is the full native beam/glass
seven-degree cube with simple uniform rational margins. It fills a
branch-safety check; it does not transfer the five-degree inverse's
contraction constants, supplied outer hardware/rotor assumptions, execution
allowances or conditioning bounds to seven degrees. The general full18
seven-degree inverse remains open.

The independent control is
`experiments/seven_degree_branch_independent_audit_2026_09_27.py`, with
source-bound report
`experiments/results/universal_attack_2026_09_27/seven_degree_branch_independent_audit.json`.
It checks symbolic identities, strict rational inequalities, literal native
endpoint semantics and canonical source formulas. It constructs no sampled
ray or optical graph. This is an independently reviewed mathematical and
exact-arithmetic proof, not a new Lean formalization.

The final author note `SEVEN_DEGREE_RESEARCH_2026_09_27.md` was read before
freezing this audit. Its Sections 2 and 3 agree with the independently
checked definitions, induction, strict margins and transformed-box
inclusions above. Its proposed strong-monotonicity and interval-Taylor
routes remain proposed sufficient tests; neither is claimed to hold for
the optical inverse. Those methodological discussions do not enlarge the
branch theorem. The final independent report passes 35 checks and binds
the actual author note's SHA-256, with no optional missing-source omission.
