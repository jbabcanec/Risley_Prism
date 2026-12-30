> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/AA_two_screen_angular_inverse.md)

# AA. Glass and signed wedge from a quadratic at ordinary phase states

2026-10-01. An exact analytic inverse for a changed calibration protocol.
This result uses a second screen at a known additional axial distance and
independent control of the prism phases. Those are extra measurements and
controls, not features assumed available in the original 200-point scan.

## 1. Protocol and statement

Two screen coordinates x,x' at axial separation L>0 give the outgoing
tangent and horizontal sine

    t=(x'-x)/L,                 b=t/sqrt(1+t^2).             (AA1)

The screens can be read sequentially at a parked configuration. No optical
component may move between their readings. A simultaneous splitter-based
arrangement would need its own calibrated forward model.

Park the other prisms at their x-axis plate state, `cos(gamma_i)=0`.
Flat parallel plates preserve outgoing direction, so one active prism sees
the original incoming sine a, regardless of its position in the chain.
The all-plate configuration supplies a by (AA1). For the active prism use

    u=cos(gamma) in {1,1/2,-1,-1/2},
    s=A u,       A=sin(ax).

The source angle a, glass n and signed nonzero wedge A remain unknown.
Assume R5's real branch conditions, `|a|<=.02`, `1.3<=n<=1.4`, and
`0<|A|<=sin(18 degrees)`. The exact result does not require a wedge floor.

**Theorem AA1.** The all-plate direction and these four ordinary isolated
phase directions determine n and signed A uniquely. They are recovered
using a polynomial of degree at most two, square roots, and direct checks
of the unsquared optical equations. No Taylor derivatives, Fourier
coefficients, iterative optical fit, or contraction is required.

The same operation calibrates each of the three prisms independently.
Position measurements from the same states can then recover geometry and
source positions; that additional calculation is separate from this theorem.

## 2. A common quadratic, including zero incidence

Let b_j be the output sines at `u_1=1`, `u_2=1/2`. Put

    d_j=b_j-a,       v_j=sqrt(1-b_j^2),
    p_j=d_j^2/u_j^2, B=sqrt(n^2-a^2), U=1/A^2.

The exact face-from-two-rays formula, with its physical sign, is

    d_j sqrt(1-A^2u_j^2)=A u_j(B-v_j).                 (AA2)

Its squared form is

    p_j U=B^2+1+a^2-2a b_j-2B v_j.                   (AA3)

Eliminating U between the two equations gives

    (p1-p2)B^2-2(p1 v2-p2 v1)B
       +(p1-p2)(1+a^2)-2a(p1 b2-p2 b1)=0.            (AA4)

For each real candidate root retain only

    sqrt(1.3^2-a^2)<=B<=sqrt(1.4^2-a^2).

Restore without squaring its sign:

    n=sqrt(B^2+a^2),
    A=d1/sqrt(d1^2+(B-v1)^2).                         (AA5)

Then check the wedge prior and all four equations (AA2), including the
negative phase states. These checks remove any root introduced by
squaring or elimination.

**Lemma AA2.** The polynomial (AA4) is never identically zero for compatible
data in the declared domain. Thus it always presents at most two candidate
roots before branch verification.

**Proof.** The physical branch is strictly increasing in tilt s, so
`b1!=b2`; and `d1,d2` are nonzero since the tilts are nonzero. If every
coefficient in (AA4) vanished, then `p1=p2>0`, `v1=v2` and
`a(b2-b1)=0`. Therefore a=0. At zero incidence the two tilts have the same
sign, so the two output sines have the same sign. The equality v1=v2 would
then force b1=b2, a contradiction. QED.

If the quadratic coefficient vanishes, the nonzero linear equation is
used. If it is quadratic, the ordinary quadratic formula gives its two
possible roots. This is one formula across normal and nonnormal incidence;
it does not divide by the beam angle.

## 3. Why exactly one candidate passes the checks

Write b_+,b_- for the outputs at opposite unit phases, and
`v_+=sqrt(1-b_+^2)`, `v_-=sqrt(1-b_-^2)`.

If a is nonzero, set

    k=(b_++b_--2a)/(v_--v_+).

The unsquared equations (AA2) give explicitly

    A=k/sqrt(1+k^2),
    B=v_++(b_+-a)/k,          n=sqrt(B^2+a^2).        (AA6)

There is no hidden denominator exception in (AA6) when a and A are
nonzero. Indeed the physical transmitted direction is strictly increasing
in incoming sine a and tilt s. Simultaneous reflection gives
`b(-a,-s)=-b(a,s)`. Thus `b(a,A)+b(a,-A)` has the nonzero sign of a,
whereas `b(a,A)-b(a,-A)` is nonzero. Consequently

    v_--v_+ = (b_+-b_-)(b_++b_-)/(v_-+v_+) != 0.

Also k is the tangent of the nonzero face tilt and cannot vanish.

For completeness, the direction monotonicity follows directly from

    theta_out=asin(n sin(asin(a/n)+phi))-phi,
    phi=asin(s).

On the R5 forward branch all relevant cosines are positive. Differentiation
in a therefore gives a positive derivative. Differentiation in phi gives
`n cos(asin(a/n)+phi)/sqrt(1-n^2 sin^2(asin(a/n)+phi))-1`, which is positive:
the difference of the squares of its positive numerator and denominator
is `n^2-1>0`.

If a=0, the two unequal positive magnitudes give a different explicit
formula with no zero denominator. Equation (AA3) becomes

    p_j=A^2(n^2+1)-2A^2n v_j.

Define

    M=(p1-p2)/(v2-v1),       C=p1+M v1,
    R=C/M.

Then `M=2A^2n>0`, `R=(n+1/n)/2>1`, and

    n=R+sqrt(R^2-1),
    A=sign(b1)*sqrt(M/(2n)).                           (AA7)

The other index root is 1/n<1 and violates the physical prior. Strict tilt
monotonicity and normal reflection give `|b1|>|b2|`, hence `v2>v1`.

Equations (AA6)--(AA7) prove unique compatibility in every incidence case.
The true point is among (AA4)'s candidates by its derivation. Therefore
exactly one candidate passes all unsquared checks, proving AA1. The
case split is needed only for this short uniqueness proof; candidate
generation uses (AA4) across both cases.

## 4. A deterministic finite-input accuracy bound

If each recorded screen coordinate has hard error eta and L is exact,
then

    |t_measured-t_true|<=2eta/L,
    |b_measured-b_true|<=2eta/L,                         (AA8)

because the derivative of `t/sqrt(1+t^2)` is at most one. Thus increasing
the known screen separation improves angular information directly. This
is measurement geometry, not an increase in arithmetic precision.

**Theorem AA3 (fixed input precision).** In the same family, additionally
assume `|A|>=1/10`, exact commanded phase states and exact screen separation
`L=50`. Give every screen coordinate the hard allowance `eta=1e-8`.
Any two physical specifications compatible with all the supplied screen
coordinates obey

    |n-n'| < .000026401,
    |ax-ax'| < .000565 degrees.                         (AA9)

Their source-angle difference is below `58 delta` degrees, where
`delta=4eta/L=8e-10`. Thus this calibration achieves the native .001
diameter target for every glass and wedge throughout this declared domain.
These are deterministic diameter bounds, not statistical error bars.

**Proof.** Equation (AA8) and the triangle inequality show that the two
specifications' a values, and each b value, differ by at most delta.
Write `h=|A|` for the first specification. Of the two recorded sign choices,
select the one whose tilt has the same sign as its incident a. Reflect the
axis if necessary, so `0<=a<=.02` and the selected tilts are `h,h/2`.
At a=0 either appropriately oriented sign works. This is a proof choice
among already recorded states, not an assumption that the unknown signs
were supplied.

For this true pair set `B0=sqrt(n^2-a^2)`, `q_j=B0-v_j`, and
`w_j=sqrt(1-h^2 u_j^2)`. The unsquared face identity gives
`d_j=h u_j q_j/w_j`. Monotonicity gives `v2>=v1` and `q1>=q2`.
On R5, elementary rational bounds give

    .1<=h<.31, B0>=1.29, .29<=q_j<=.42, w_j>.95,
    0<=d_j<.45h u_j, 0<=b_j<.02+.45h u_j<.18,
    v_j>.98.

One way to obtain the b bound without assuming it is to use the unsquared
Snell recurrence: its pre-exit sine is at most `.02+1.4*.31=.454`, so its
positive square root is greater than .89. Thus
`b<=.02+(1.4-.89)*.31<.18`. This gives `v>.98`, and then
`d_j=h u_j(B0-v_j)/w_j<.45h u_j` as stated.

The leading coefficient of the quadratic P in (AA4) satisfies

    Delta=p1-p2
      =h^2(q1^2/w1^2-q2^2/w2^2)
      >=(3/4)h^4(.29)^2.                               (AA10)

Its vertex is

    Bv=v2+p2(v2-v1)/Delta <=(B0+v2)/2<=1.2.             (AA11)

For `v2>v1`, the inequality follows from
`Delta>=2h^2q2(v2-v1)/w2^2`. For `v2=v1`, the second term is zero.
Every physical candidate B is at least 1.29, so throughout the entire
candidate interval

    P'(B)>=.18 Delta>=.0113535 h^4.                    (AA12)

This proves a globally monotone physical root for the selected sign pair.

We next bound the effect of the input differences directly. Use the
factored polynomial

    P(B)=p1[(B-v2)^2+d2^2]-p2[(B-v1)^2+d1^2].          (AA13)

Along the straight segment between the two specifications' data, with any
fixed candidate B in its native interval, the following bounds hold:

    |d_j|<.46h u_j, |a|<.021, |b_j|<.18, v_j>.98,
    .29<=B-v_j<=.42,
    (B-v_j)^2+d_j^2<.2.

The delta perturbations fit within these strict margins since
`delta=8e-10` and `h u_j>=.05`. Differentiating (AA13) in its three data
variables a,b1,b2 and summing absolute values gives

    |P_a|+|P_b1|+|P_b2|
      <=1.104h+.0076176h^2+.710976h^3 <1.2h.           (AA14)

For example, `p_j<=.46^2 h^2`, and the derivative of
`(B-v_j)^2+d_j^2` in b_j is bounded by
`.018+1.32h u_j`; its a derivative is `-2d_j`.
These inequalities give (AA14) by the product rule.

The other physical candidate B' is a zero of its own data polynomial.
Consequently the true-data residual satisfies `|P(B')|<=1.2h delta`.
Combining (AA12) with the mean value theorem first gives

    |B'-B0|<=1.2 delta/(.0113535h^3)<1e-4.             (AA15)

At the true point the sharper identity is

    P'(B0)=2h^2q1q2(q1/w1^2-q2/w2^2)
       >=(3/2)h^4(.29)^3=.0365835h^4.

Because P' is affine and `B0-Bv>=.09`, localization (AA15) reduces this
bound by at most the factor `1-(1e-4)/.09=899/900`. Hence on the intervening
segment `P'>.0365h^4`, and

    |B'-B0|<=33 delta/h^3.                              (AA16)

For the restoration `A=d/sqrt(d^2+(B-v)^2)`, follow the same data and B
segment. Its denominator is at least .29. By (AA16) the change in
`B-v` is below `.000027`, and the change in d is at most `2delta`.
The denominator therefore remains above .9999 times its true value;
`d/d_true<1+1e-7`. Thus the restored intermediate A has magnitude below
`1.001h`. Its absolute B derivative is below `3.5h`, and each of its a
and b derivatives is below 4. It follows that

    |A'-A|<=8delta+(231/2)delta/h^2.                    (AA17)

The native wedge-angle derivative is below 61 degrees per unit sine on
`|A|<=sin(18 degrees)<.31`. At `h>=.1`, (AA17) gives
`61|A'-A|<.000565` degrees. Finally, in `n=sqrt(B^2+a^2)` the absolute B
derivative is at most one and the absolute a derivative is below 1/50.
Equation (AA16) gives the glass bound in (AA9). The derivative of
`asin(a)` in degrees is below 58, proving the source-angle statement.
All displayed budget comparisons are checked by exact rational arithmetic
in the accompanying script. QED.

For uncertain inputs, an exact candidate check must be replaced by
compatibility with their intervals. Equations (AA2)--(AA5) describe this
low-degree compatibility problem; rounding (AA6) near a=0 would be an
unstable implementation. Any returned compatible point inherits the
diameter bound above. The theorem presumes exact phase states and exact L.
**Open:** include finite actuator-phase and screen-separation errors with
explicit budgets. Rotor speeds and unknown actuator phase offsets are not
identified by this parked-phase experiment.

The original single-screen moving-scan input supplies neither these
independent phase states nor outgoing ray directions. The theorem does
not claim otherwise. It establishes a finite ordinary-measurement route
to an exact low-degree inverse when that calibration protocol is allowed.

Exact symbolic check:

    python experiments/p2_theory_2026_09_28/AA_two_screen_angular_inverse.py

The script checks the elimination and unsquared identities symbolically.
No optical trajectories or inverse recovery trials are used.
