> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OUTPUT_FORCED_FIFTEEN_MARGIN_V16_2026_09_27.md)

# A measured-output condition forces the fifteen-degree inverse margin

September 27, 2026. New v16 work, preserving v1-v15. For every strictly
transmitted row of the original model, with all three physical wedge angles
in `[-15,15]` degrees and every other coordinate in its full native prior,

    |F| <= Bstar := 10757/3712
       implies R_i^2>=1/2 for i=1,2,3.                    (1)

Retaining the unknown native distance gives the stronger sufficient band
`|F|<=B(d)=Bstar+(d-50)/14=d/14-17501/25984`. Section4 proves both forms.

F is one exact screen coordinate in the original physical coordinate system.
The threshold is about 2.898 position units, not degrees. There is no
calibrated glass, geometry, source, beam, speed or phase in this implication.
The condition concerns the compatible model output; validated measurement
and arithmetic error must be included when obtaining its bound from data.
An arbitrary recentering of the scan is not permitted.

Consequently the all-three response and conditional inverse theorem of
`FIFTEEN_DEGREE_RESPONSE_V15_2026_09_27.md` applies wherever (1) holds,
without assuming an independent transmission margin. In particular

    F_p>1/5,               F_sj/(d*F_p)>1/625,  j=1,2,3.   (2)

The pointwise inequalities retain all18 unknown coordinates. Comparing two
inner points for uniqueness still requires identical supplied13 outer
coordinates and a rotor sign-coverage premise. Neither all transmitted
fifteen-degree configurations nor blind full18 recovery are solved.
No optical point, record, expression, derivative box, contractor or forward
call is evaluated. Every calculation below is a free identity or an exact
whole-domain scalar envelope comparison.

## 1. What is new, and the unchanged model

The September17 optical-separator result and the September27
`OUTPUT_TRANSMISSION_MARGINS` / `OUTPUT_TRANSMISSION_REFINEMENT` already
show that moderate absolute outputs keep the later exit roots strictly
positive. The latter has second-exit threshold 165063/3125. Those results
are credited, remain stronger in output range, and are not replaced here.
Their small positive root floors do not supply the half-margin used by v15.
The present stronger root conclusion uses a smaller output band and a new
first-failing-stage comparison. Its purpose is to make the actual fifteen-
degree derivative and inner-inverse premise follow from data.

Use the prior canonical notation, separately in either output axis:

    a = incoming air direction sine, s = effective face sine,
    c=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, v=q*s+R*c, Delta=T-R,
    M=B*R/(v*T), Q=P+3*a/B,
    Pnext=M*Q+ell*b/v,      ell=(g,g,d), P0=p+6*t0.       (3)

All source coordinates p are in `[-5,5]`, both beam angles are in
`[-25,25]` degrees, `d in[50,200]`, and the same `g in[2,15]` occurs twice.
The original binary64 glass endpoints lie strictly inside

    13/10 <= n < nu=1801/1000 <29/16.

The physical wedge cap gives

    h=sin(15 degrees),  1/4<h<13/50,
    cos(15 degrees)>193/200,
    |s|<=h,  |a0|<7/16, |t0|<15/32.                     (4)

The known full-prior gain bound is `0<M<11/8`. The free identities used
below are

    b-a=s*Delta,       0<Delta<sqrt(n^2-1)<3/2,
    M-1=-q*s*Delta/(v*T).                                (5)

The last follows directly from `B=q*s+T*c` and `v=q*s+R*c`.
In particular `q*s>=0` gives `M<=1`. Also `B>4/5` everywhere and
`B1>6/5` for native initial beams. All these are original-model statements,
including the possibly signed remaining intersection length in (3).

The common-margin propagation from
`QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md` is retained: if the incoming
air sine has magnitude below `1/sqrt(2)` and `|q|<=1/sqrt(2)`, then the
outgoing air sine has magnitude strictly below `1/sqrt(2)`.

## 2. The first prism that fails the half-margin

Suppose a row has some `R_i^2<1/2`, and choose the earliest such stage.
Reflect all lateral signs in this one-axis calculation if necessary, so
that its q is positive and larger than `1/sqrt(2)`. This is an algebraic
symmetry of (3), taking F to sigma*F. It does not discard a rotor or source
branch or require a separately realizable reflected two-axis record.

Earlier stages have the half-margin. Since the native initial beam has it,
the incoming sine at this first failing stage is strictly below
`1/sqrt(2)`. Its s must therefore be positive: if s<=0, a positive q would
satisfy `q=a*c+B*s<=a*c<=a<1/sqrt(2)`. Thus `M<=1` at the failing stage.

Inverse rotation and the monotonicity in q,s give

    a=q*c-T*s
      > (70/99)*(193/200)-(83/50)*(13/50)
      =31027/123750 >1/4.                                (6)

Here `1/sqrt(2)>70/99` and `T^2=n^2-q^2<nu^2-1/2<(83/50)^2`.
Similarly b increases with q and decreases with positive s at fixed q, so

    b > [cos(15)-sin(15)]/sqrt(2)=1/2.                    (7)

The exact half-angle identity gives the final equality. Hence its positive
outgoing air slope is greater than `1/sqrt(3)>4/7`. No margin is assumed
at or after the failing stage; these inequalities follow from its failure.

## 3. Downstream wedges cannot undo this direction entirely

For any transmitted native fifteen-degree prism the following implications
hold:

    incoming a>=1/2  implies outgoing b>2/7,
    incoming a>=2/7  implies outgoing b>1/14.             (8)

These are whole-domain scalar comparisons. Their proof uses the monotone
direction map, not an evaluated optical state. To minimize b for a lower
incoming cap a_*, first lower a to a_*, then lower s to -h, then increase
n to its outward upper bound nu. The exact derivatives are

    b_a=v*T/(B*R)>0,
    b_s=v*Delta/(c*R)>0,
    b_n=v*n*s/(B*R),

so the last step is decreasing after s has become negative. All comparison
segments remain transmitted: q is increasing in a and s, and at s=-h
decreases with n; the lower endpoint estimates below are above -1 while the
original upper endpoint is below 1. The global native face rectangle has
T>0. Its v is positive once R>0, by the branch argument of v15. Thus this
ordering does not presuppose unproved intermediate admissibility.

At the first formal envelope corner `a_*=1/2, s=-h, n=nu`,

    B>17/10,
    89/6250 < q <3/40,
    R>997/1000,  Delta<nu-997/1000=201/250,
    b>1/2-(13/50)*(201/250)=3637/12500>2/7.              (9)

These bounds use only (4), `B<nu`, and exact square comparisons.
At the second formal envelope corner `a_*=2/7, s=-h, n=nu`,

    B>7/4,
    -39/200 < -67391/350000 < q <-17/112<0,
    R>49/50,  Delta<nu-49/50=821/1000,
    b>2/7-(13/50)*(821/1000)>1/14.                       (10)

In (10), the middle lower number is a lower bound on q; the complete chain
records `-39/200 < -67391/350000 < q`. Every root comparison is squared
between positive rational numbers in the companion control. The corners
are bounding devices for a scalar monotone theorem, with no numerical
optical evaluation, observation or parameter trial.

## 4. Native source and geometry cannot cancel the final coordinate

Put `U=11/8`. The useful signed-product rule is elementary: if
`0<M<=U` and `Q>=qlo` with `qlo<0`, then `M*Q>=U*qlo`, including the case
Q>=0. At the failing prism replace U by one using (5). All lower contact
position bounds used below are negative; their signs are checked exactly.

For the first two cases, every outgoing direction is positive. The exact
coefficient of g in F is `M3*(M2*t1+t2)>0`, and the coefficient of d is
`t3>0`. Their smallest values occur at g=2,d=50. This keeps the shared gap
correlation, rather than optimizing two unrelated copies.

**First failure at prism1.** Equations (6)-(8) give incoming a0>1/4 and
outgoing directions `a1>1/2, a2>2/7, a3>1/14`. Starting with p>=-5,
use `P0>-7/2`, positive glass increments bounded by `3*a/(29/16)`, and
the signed-product rule to obtain successively at the geometry minimum:

    Q1> -7/2+12/29                 =-179/58,
    P1> (-179/58)+8/7              =-789/406,
    Q2> -789/406+24/29             =-453/406,
    P2> U*(-453/406)+4/7           =-3127/3248,
    Q3> -3127/3248+96/203          =-1591/3248,
    F > U*(-1591/3248)+50/14       =10757/3712.           (11)

The second line applies M1<=1 to the displayed negative lower bound on Q1;
it does not assert M1*Q1>=Q1 for an unknown positive Q1. This distinction is
essential to signed interval bounds.

**First failure at prism2.** Its incoming a1>1/4, outgoing a2>1/2 and final
a3>2/7. From (5), `a0>a1-(13/50)*(3/2)>-7/50`.
The unit-direction relation then gives `t0>-1/7`; if a0 is negative use
its vertical component greater than49/50, and otherwise the bound is
immediate. Also `3*a0/B1>-21/40`. With g=2,d=50,

    Q1> -5-6/7-21/40              =-1787/280,
    P1> U*(-1787/280)+1/2          =-18537/2240,
    Q2> -18537/2240+12/29          =-510693/64960,
    P2> (-510693/64960)+8/7        =-436453/64960,
    Q3> -436453/64960+24/29        =-382693/64960,
    F > U*(-382693/64960)+100/7    =3214377/519680.        (12)

The failing second prism has gain at most one. Both the source and beam
can have adverse signs in this case; they have not been set to zero.

**First failure at prism3.** Its incoming a2>1/4 and outgoing a3>1/2.
Equation (5) gives a1>-7/50, hence `t1>-1/7` and `3*a1/B2>-21/40`.
The complete native initial source/beam bound is `Q1>-285/32`. Therefore

    Q2> -U*(285/32)-21/40-g/7,
    P2> -U*[U*(285/32)+21/40] + g*(1/4-U/7),
    1/4-U/7=3/56>0.

Use g>=2 before applying the final gain, and add the positive third glass
increment. This gives a negative uniform bound and then

    Q3> -U*[U*(285/32)+21/40]+2*(3/56)+12/29
        =-35419971/2078720,
    F > -35419971/2078720+200/7
        =23972029/2078720.                               (13)

The final gain is at most one and its air slope exceeds4/7. This case
allows a negative earlier air slope; the shared-gap coefficient is proved
positive before minimizing it.

The floors (12)-(13) exceed the floor in (11). Restoring the lateral sign,
every failure of a half-margin implies

    sigma*F>Bstar,                 hence |F|>Bstar.

Contraposition proves (1), including its nonstrict output boundary. The
theorem is stated for the strict original transmitted branch. No boundary-
only closed-graph witness is relabeled a strict physical solution.

Retaining d rather than minimizing it at50 changes the three lower floors
to

    Bstar+(d-50)/14,
    3214377/519680+(2/7)*(d-50),
    23972029/2078720+(4/7)*(d-50).

Their initial values and slopes show that the first is the smallest for
every native d>=50. Therefore the same proof gives

    |F|<=B(d):=Bstar+(d-50)/14=d/14-17501/25984
        implies all three R_i^2>=1/2.                     (13a)

Equivalently, any failed half-margin forces the strict alternative

    d<14*|F|+17501/1856.                                  (13b)

This is an unknown-distance branch condition, not a geometry readout.

## 5. A data-derived inverse premise, including selected rows

Let y_k denote symbolic measured coordinates and epsilon_k a validated
coordinate allowance, including all model/evaluation errors being charged.
For any compatible physical candidate,

    |y_k|+epsilon_k<=Bstar
        implies |F_k|<=Bstar and every R_ik^2>=1/2.       (14)

No y_k is instantiated by this note or its controls. An RMS error allowance
must first be converted to a valid coordinate allowance, for example
sqrt(N) times per-axis RMS. The earlier larger-output positive-margin cuts
remain available where (14) fails. Failure of this sufficient gate excludes
no physical candidate.

For a candidate cell with a justified distance lower bound d_min, replace
Bstar in (14) by the larger B(d_min). Without fixing distance, any valid
model-output cap r gives the full18 necessary disjunction

    [all three row half-margins hold]
        OR [d<14*r+17501/1856].                            (14a)

Both branches must be retained unless another proof excludes one. Shared d
is the original unknown distance; its appearance here is not recovery of
that coordinate. This implication preserves the full native distance prior.

It is not necessary that the entire observed scan fit inside the small
band. Keep any rows satisfying the left side of (14). If their rotor
factors, at a fixed candidate set of thirteen outer coordinates, satisfy
the v15 sign-coverage condition with margin tau, then every compatible
inner point has the required margin at those witness rows. The ordered-row
proof of v15 applies using just those rows. Other rows may have larger
outputs and must remain in the full compatibility problem.

For two such same-outer compatible points,

    ||Delta F_axis||_infinity_on_selected_rows
      >= (1/5)*[|Delta p_axis|+(d*tau/625)*||Delta A||_1]. (15)

Both-axis coverage gives the corresponding joint source bound; X coverage
alone and any Y equality give exact five-coordinate uniqueness. Noisy
compatible sets have the deterministic diameter from v15 and need not be
singletons. The existing native sign-design family has tau=1/8, but it is
not claimed that its selected small-output rows automatically retain sign
coverage. That is a separate conditional design/data premise.

In a full18 necessary test, (14) can justify adding the half-margin to each
selected compatible row of every candidate hardware/rotor cell. It fixes no
outer coordinate. Recovering or excluding the outer cell still needs its
separate source-bound proof. The result gives neither an executed solver,
a feasible candidate, nor blind global identifiability.

## 6. Exact elimination identities for extending the output band

The following additional identities expose the remaining analytic problem.
Let `G_i=product_(r<=i) M_r`, `G0=1`, `t_i=a_i/v_i`. The full output obeys

    F/G3=p+6*t0+sum_i 3*a_(i-1)/(B_i*G_(i-1))
                    +sum_i ell_i*t_i/G_i.                (16)

Thus for any effective wedge coordinate s_j, with all outer coordinates
and the source fixed,

    F_sj = G3*partial_sj[the two sums in (16)]
                         +F*partial_sj log(G3).           (17)

The nuisance source is eliminated exactly; the remaining coefficient of F
and intercept depend only on directions, geometry and indices. The sum
derivative is not asserted positive without further proof. Independently
bounding its summands would lose correlations when an earlier exit is close
to criticality.

There is a useful single-stage incoming-direction counterpart of the v15
last-wedge identity. With the old contact `D=-M*M_a*v^3`,

    1+(b/v)*D/M=(v/R)*J_D,
    J_D=c-b*s*n^2*R^2/(B*T^2)>127/200.                   (18)

The floor follows from `T^2>=n^2*R^2`, `c>24/25`, `B>4/5`, `|s|<13/50`.
Formula (18) is checked directly from the free transfer derivative. It
prevents a spurious sign loss in the final incoming-angle contribution.
Neither (17) nor (18) alone proves all-three positivity on every transmitted
fifteen-degree ray. The proved all-three conclusion here is obtained from
the observable band through (1)-(2). Enlarging Bstar or bypassing the
half-margin altogether remains a quantitative problem.

## 7. Controls and retained limits

`experiments/output_forced_fifteen_margin_v16_2026_09_27.py` checks the free
identities, exact scalar envelope inequalities, all signed-product and
shared-geometry chains, rational output floors, and generic data-gate logic.
Its report is
`experiments/results/universal_attack_2026_09_27/output_forced_fifteen_margin_v16.json`.
It imports no optical forward, graph, derivative or contractor API. All18
native priors are retained in the theorem; the only new restriction in the
conditional conclusion is the explicit, error-adjusted output premise.
