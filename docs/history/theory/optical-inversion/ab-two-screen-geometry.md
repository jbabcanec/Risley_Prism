> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/AB_two_screen_geometry.md)

# AB. Physical order, geometry and beam from isolated prism measurements

2026-10-01. Exact finite-measurement inverse for a changed calibration
protocol. This uses the angular inverse in AA_two_screen_angular_inverse.md.
It does not assume that the original passive 200-point record contains
these additional measurements. No optimizer or optical recovery trial is
used. The algebraic identities and rational bounds are checked symbolically.

## 1. Measurement contract and result

Two screen planes have known separation L>0. For one static optical
configuration their positions X and X' determine the exiting tangent
(X'-X)/L, hence the outgoing horizontal direction component b. The
distance d from the last prism to the first screen is unknown.
Both positions must refer to the same exiting ray state: either the
two planes are read simultaneously, or the state is reproduced for
the second reading. This same requirement applies to the timed runs.

Each rotor can be parked at known orientations. For the x-axis all
other prisms can therefore be made plates, by setting their effective
tilt s_x to zero. The controls may be labelled without knowing their
physical order. Four isolated states with normalized tilts
u in {1,-1,1/2,-1/2} for each rotor, together with the all-plate x
state, supply AA's angular inverse. This identifies the glass and
signed wedge attached to each control. One additional all-plate y
state supplies the other source direction and position. The x-axis
measurements in each isolated state are retained on the first screen.

All-plate x and y states mean different configurations: phases pi/2
make the x projections flat, and phases zero make the y projections
flat. No nonzero three-dimensional wedge is assumed to become a plate
on both axes at once.

**Theorem AB1.** Suppose the hardware is in R5, with |A_i|>=1/10.
Given the exact angular inverse supplied by AA and the measurements
above, the formulas below recover physical prism order, d, g, both
source angles and both source positions uniquely. There is no initial
parameter guess, iterative fit, or matrix-rank hypothesis. The complete
shape protocol uses fourteen static configurations, each measured on
two screens. Twelve of these configurations are the angular measurements
already needed by AA; the geometry requires no extra isolated state.

These are the twelve shape coordinates and physical order. Unknown
free-running speeds and initial phases are not recovered by a collection
of static parked configurations. Section 6 states a separate finite
timed readout that supplies them if repeatable phase-synchronized
isolation is available. This additional capability is part of that
expanded protocol, not an implication of the passive record.

## 2. Exact cancellation of upstream position and geometry

Work on x. The all-plate direction gives a=sin(beta_x); put

    v_a=sqrt(1-a^2), tau_a=a/v_a,
    B_n(z)=sqrt(n^2-z^2), r_n(z)=z/B_n(z).

Let X0 be the first-screen position with every x projection flat.
It obeys

    X0=p_x+6*tau_a+3*sum_i r_{n_i}(a)+(2g+d)*tau_a.     (AB1)

Isolate rotor i at positive sine tilt s=|A_i|. One of the already
measured states u=+1 or -1 has this tilt. Its outgoing air component b
is measured by the two screens, and remains b through every downstream
plate. The exact prism position gain, obtained from the angular data, is

    B=B_{n_i}(a), v=sqrt(1-b^2), Z=a*b+B*v,
    M=B*(Z-1)/(v*(n_i^2-Z)),
    tau_b=b/v, delta_i=tau_b-M*tau_a.                  (AB2)

Let S_i be the set of downstream prisms, and m_i its cardinality.
Composition of the exact affine transfer gives

    Xi=M*X0
       +3*sum_(j in S_i) [r_{n_j}(b)-M*r_{n_j}(a)]
       +(d+m_i*g)*delta_i.                            (AB3)

Proof. If P is the position at the active prism's entry, then its
outgoing position followed by a downstream gap is
M*(P+3*a/B)+G*tau_b. All upstream plates retain direction a and all
downstream plates retain direction b. Subtract M times the all-plate
baseline AB1. Every upstream displacement cancels, including the source
position, the distance six, the upstream plate thicknesses and gaps,
and the active prism's internal displacement. The downstream plate
terms and their free-space lengths are exactly AB3. QED.

## 3. A uniform denominator and an order test

**Lemma AB2.** In every selected positive-tilt state,

    b-a>=3/100, b>0, |b|<1/6, 0<M<1,
    delta_i>1/100.                                    (AB4)

Proof. The face-from-two-rays identity gives b-a=s*ell with
ell>=n_i-1>=3/10. Since s>=1/10 and |a|<=1/50, b>=1/100.
The isolated prism sees the original source incidence, so R5's first
prism bound gives |b|<1/6. Put m=s/sqrt(1-s^2)>0. The equivalent gain
formula is

    M=(1-m*tau_b)/(1-m*a/B).

Its numerator and denominator are positive on the strict branch. If
a<=0, the denominator is at least one and the numerator is less than
one. If a>0, then b>a>0 and B>v, so tau_b>a/B and the numerator is
strictly smaller than the denominator. Hence 0<M<1. If a<=0,
delta_i>=tau_b>1/100. If a>=0, then
delta_i>=tau_b-tau_a>=b-a>=3/100, since the derivative of
z/sqrt(1-z^2) is at least one. QED.

For any downstream glass define

    K_n(a,b,M)=[r_n(b)-M*r_n(a)]/[tau_b-M*tau_a].       (AB5)

**Lemma AB3.** Uniformly over the selected states and all downstream
indices n in [1.3,1.4],

    2/3<K_n(a,b,M)<4/5.                               (AB6)

Proof. Write q_n(z)=sqrt(1-z^2)/sqrt(n^2-z^2), so
r_n(z)=tau_z*q_n(z). For |z|<=1/6 and n in [1.3,1.4],

    7/10<q_n(z)<4/5,
    |q_n'(z)|=|z|*(n^2-1)
       /[sqrt(1-z^2)*(n^2-z^2)^(3/2)]<1/10.           (AB7)

For the lower bound use sqrt(1-z^2)>49/50 and n<=7/5.
For the upper bound use sqrt(n^2-z^2)>5/4. The same two root bounds
and n^2-1<=24/25 prove the derivative bound by rational arithmetic.

If a<=0, K_n is a positive weighted average of q_n(b) and q_n(a).
If a>=0, then b>a>=0, q_n(b)<=q_n(a), and

    K_n=q_n(b)-[M*tau_a/delta_i]*(q_n(a)-q_n(b)).

Since delta_i>=b-a, M<1 and tau_a<1/49, the subtracted term is less
than 1/490. Therefore K_n>7/10-1/490>2/3, while K_n<4/5. QED.

Now calculate directly from each isolated first-screen measurement

    R_i=(Xi-M_i*X0)/delta_i.                           (AB8)

AB3 becomes

    R_i=d+m_i*g+3*sum_(j in S_i) K_{n_j}.              (AB9)

The last prism has R=d. The middle prism exceeds d by more than
g+2>=4. The first prism exceeds the middle by more than

    g+6*(2/3)-3*(4/5)>=18/5.                          (AB10)

Consequently sorting the measured R_i in descending order gives the
physical upstream-to-downstream order. The bound allows different
isolated output directions at the three rotors. No permutation symmetry
of the non-paraxial system is asserted.

## 4. Direct restoration formulas

After the order has been identified, label its last and middle controls
3 and 2. Reuse their selected positive-tilt states. Then

    d=R_3,
    g=R_2-d-3*K_{n_3}(a,b_2,M_2).                     (AB11)

Restore the source position by

    p_x=X0-6*tau_a-3*sum_i r_{n_i}(a)-(2g+d)*tau_a.    (AB12)

The all-plate y state provides a_y=sin(beta_y) from its two-screen
direction, and Y0 from its first screen. With tau_y=a_y/sqrt(1-a_y^2),

    p_y=Y0-6*tau_y-3*sum_i r_{n_i}(a_y)-(2g+d)*tau_y.  (AB13)

Finally beta_x=arcsin(a), beta_y=arcsin(a_y), with the native branches
and conversion to degrees. These identities prove Theorem AB1.

## 5. Finite input error: what is bounded here

If each screen coordinate has hard error eta, differencing across
known separation L gives tangent error at most 2eta/L. The map
tau->tau/sqrt(1+tau^2) is 1-Lipschitz, so this is also a bound on
the measured direction component. For eta=10^(-8) and L=50, this
direction allowance is 4*10^(-10), including both screen errors.

**Proposition AB4 (position-readout component).** Conditional on exact
angular quantities a,b_i,n_i,M_i, let every first-screen position have
error at most eta. Then

    |Rhat_i-R_i|<=200eta,
    |dhat-d|<=200eta, |ghat-g|<=400eta,
    |phat_axis-p_axis|<22eta.                         (AB14)

The order is unchanged if 400eta<18/5. The first estimate follows from
M<1 and delta>.01. The next two use AB11. The source bound follows
from AB12 or AB13, since |tau_axis|<1/49 and
eta+(2*400eta+200eta)/49<22eta. At eta=10^(-8), the position-only
contributions to d and g error are at most 2*10^(-6) and 4*10^(-6).

Proposition AB4 isolates the position contribution; angular uncertainty
is included next. Screen separation and the parked orientations are
known exactly in this theorem. Their calibration errors, if present,
are additional inputs and are not included in the following allowance.

**Theorem AB5 (bounded-error shape confinement).** Use L=50 and hard
per-screen, per-axis position allowance eta=10^(-8), with all rounding
included. Any two R5 shape specifications with |A_i|>=.1 compatible
with the fourteen configurations have the same physical order and
differ by less than .001 in each of the twelve native shape coordinates.
More explicitly, their differences are bounded as follows:

| Coordinate | Upper bound on the compatible-pair difference |
| --- | --- |
| Glass index | .000026401 |
| Wedge angle, degrees | .000565 |
| Workpiece distance | .000186344 |
| Common gap | .000437146 |
| Either source position | .000026803 |
| Either source angle, degrees | .0000000464 |

The angular entries use AA's uniform angular bounds. The rest follow
from the rational estimates proved below. This is a deterministic
compatible-set diameter statement at the measurement level. It uses
the changed controlled protocol, not additional digits in the original
passive record.

Write e=4eta/L=8*10^(-10). AA bounds the pairwise differences of each
measured a and b by e, and gives

    eB=33e/(.1)^3=.0000264,
    en=eB+e/50,
    eA=8e+(231/2)e/(.1)^2=.0000092464.                (AB16)

The wedge conversion is less than 61eA degrees. Define

    eR=(621/100)eB+26000e+160eta,
    eK=(4/5)en+(3/200)[(3/5)eB+6e]+160e,
    eg=2eR+3eK,
    ep=2eta+472e+9e+(9/50)en+(2eg+eR)/49.            (AB17)

Exact rational evaluation gives

    eR=.000186344,
    eK=.0000214856848,
    eg=.0004371450544,
    ep<.000026803.                                    (AB18)

Here is a proof of each propagated coefficient. In this paragraph
D=b-a, C=B-v and E=BC-aD; E is unrelated to the data allowance e.
The face and gain formulas imply

    M=B*(vC-bD)/(vE),
    partial M/partial B
      =D*[aC^2+D(B^2+ab)]/(vE^2).                    (AB19)

Throughout the selected physical states, B>=1.29, v>.98,
C>=.29, C<.42, E>.37 and D<=14/75. The face tangent is less than
31/95. Across the comparison paths used below B changes by at most
eB<.00003 and a,b by at most e. Since C>=.29 and D/C<31/95 at the
physical endpoint, the hybrid tangent still remains less than 1/3.
Both the numerator and denominator of M are positive, and

    9/10<M<=1,
    delta_i>=.9D>1/40,
    |M_B|/delta_i<31/10,
    |M_B|<3/5, |M_a|<2, |M_b|<4.                    (AB20)

For the first inequality insert m<1/3, tau_b<25/147 and
|a|/B<=2/129 in M=(1-m*tau_b)/(1-m*a/B). If a>=0,
delta_i>=D; if a<=0, delta_i>=M*(tau_b-tau_a)>=.9D.
The possible mixed-data change in D is below 2e, so delta_i>1/40.
For the B derivative use AB19 and D/delta_i<=10/9:

    |M_B|/delta_i
      <=(10/9)*[(1/50)(21/50)^2
           +(14/75)((7/5)^2+1/300)]/[(49/50)(37/100)^2]
      <31/10.

Moreover M_B>0 on these paths, since the bracket in AB19 is bounded
below by

    -(1/50)(21/50)^2+(299/10000)[(129/100)^2-1/300]>0.

Also delta_i<tau_b+|tau_a|<4/21, giving |M_B|<3/5.
The remaining two derivative bounds follow by differentiating the
first expression in AB19. With N=B(vC-bD) and H=vE,

    |N_a|<=B|b|, |H_a|<=|2a-b|,
    |N_b|<=B[|v_b|*|C-v|+D+|b|],
    |H_b|<=|v_b|E+B|v_b|+|a|.

Use H>(49/50)(37/100), |v_b|<25/147, |C-v|<1,
E<3/5 and M<=1 in M_j=(N_j-M H_j)/H. This proves AB20.

The key geometry factor has a cancellation independent of d. At a
physical endpoint, AB1 and AB9 give

    |R_i*tau_a-X0|
      <1+36/49+6/43+24/245<2.                        (AB21)

When only B changes, let x=|M'-M| and delta'=tau_b-M'*tau_a.
The positivity of M_B makes every intermediate gain lie between the
endpoint gains. AB20 and |tau_a|<1/49 therefore imply

    x<=3.1eB*(delta'+x/49),
    x/delta'<=3.1eB/(1-3.1eB/49)<(621/200)eB.

The exact fractional difference identity

    R'-R=(M'-M)(R*tau_a-X0)/delta'

therefore bounds this contribution by (621/100)eB. This use of the
shared gain avoids multiplying unrelated numerator and denominator
errors by the full workpiece distance.

Next vary a,b while keeping B and the screen positions fixed. AB20,
delta>1/40, |X0|<6, |R|<240 and |tau'|<11/10 give

    |R_a|<13000, |R_b|<13000.

Indeed R_a=M_a(R*tau_a-X0)/delta+R*M*tau_a'/delta,
and R_b=M_b(R*tau_a-X0)/delta-R*tau_b'/delta. The
bound |R|<240 is self-consistent along these paths: it starts below
235, the preceding B change is below .001, and the derivative estimate
allows less than 26000e<.001 further change. Finally varying X0,Xi
by at most 2eta each contributes at most 160eta. This proves eR.

For the downstream plate coefficient AB5, direct differentiation gives

    |K_n|_index_derivative<4/5,
    |K_M|<3/200,
    |K_a|<80, |K_b|<80.                               (AB22)

To verify the first bound, q_n(z)=sqrt(1-z^2)/sqrt(n^2-z^2) has
|partial_n q_n|<3/4 and |partial_z partial_n q_n|<1/8 on the
same rectangle. For a<=0, K_n is a positive weighted average; for
a>=0 the correction to the endpoint derivative is below 1/392.
Thus its magnitude is below 3/4+1/392<4/5. The gain derivative is

    K_M=tau_a*tau_b*[q_n(b)-q_n(a)]/delta^2.

Use |q_n(b)-q_n(a)|<D/10, delta>=.9D and
D>.0299 to obtain |K_M|<3/200. At fixed M the a and b derivatives
are bounded by [|r_n'|+(4/5)|tau'|]/delta<80; the same bounds persist
across the stated small comparison paths. Since
|Delta M|<(.6)eB+6e, AB22 proves eK. Formula AB11 then gives
eg=2eR+3eK. Since 2eR<18/5, the physical order is unchanged.

Finally |tau_a-tau_a'|<2e, |partial_a r_n|<1 and
|partial_n r_n|<1/50 for source incidences |a|<=.02.
Apply these to AB12 and AB13, using 6+2g+d<=236 and
|tau_a|<1/49. The result is exactly ep in AB17. This proves AB5.

## 6. A finite timed rotor readout under an additional repeatability condition

Suppose, after shape calibration, each rotor can be observed in two
phase-synchronized isolated runs: all other x projections are flat in
one run, and all other y projections are flat in the other. The target
rotor has the same free phase gamma_i(t) in both runs, at the same
original time origin. The two-screen directions and the now known
incident components and n_i give its face components explicitly:

    s_axis(t)=[b_axis(t)-a_axis]
       /sqrt([b_axis(t)-a_axis]^2
               +[sqrt(n_i^2-a_axis^2)-sqrt(1-b_axis(t)^2)]^2).

Thus z_i(t)=s_x(t)+i*s_y(t)=A_i*exp(i*gamma_i(t)). Two retained
times t=0 and t=Delta=1/20 give

    N_i=Arg(z_i(Delta)*conjugate(z_i(0)))/(2*pi*Delta),
    ay_i=Arg(z_i(0)/A_i),                              (AB15)

with phase converted to native degrees. Since |N_i|<=3.5,
|2*pi*N_i*Delta|<=7*pi/20<pi, so the principal argument in the first
formula has no alias ambiguity. The native initial phase interval
[-18,18] degrees selects the second argument directly. The sign of
A_i is the one recovered in the calibrated orientation convention.

This adds two directional samples for each axis and rotor, twelve
directional observations or six synchronized isolated runs retaining
two times apiece. The ability to reproduce the original rotor phase
while parking the other rotors is substantive. Ordinary passive
two-screen observations alone do not establish that capability or the
isolated ray directions. Under this expanded protocol AB15 restores
the remaining six native rotor coordinates exactly.

**Theorem AB6 (bounded-error full18 confinement for the expanded
protocol).** Retain the same R5 family, active-wedge floor, L=50 and
eta=10^(-8) per screen coordinate as AB5. Add the six synchronized
isolated runs, retaining the two times specified in AB15. Any two full
physical specifications compatible with all these measurements differ
by less than .001 in every native coordinate, and have the same physical
order. In addition to AB5's shape bounds, their differences satisfy

    |Delta ay_i|<.000641 degrees,
    |Delta N_i|<.000089 Hz.                            (AB23)

The complete protocol uses fourteen static configurations and twelve
timed optical states. Measuring each state on two screens gives 52
two-dimensional screen positions. Exact parked orientations, exact
screen separation and repeatable target-rotor phases across all
axis-isolation and screen-reading repetitions are assumptions. The
theorem does not replace
these controls by unmeasured information from the passive scan.

Proof. Continue to use e, en from AB16. For an isolated axis, write
D=b-a, C=B-v, ell=sqrt(D^2+C^2), c=C/ell, s=D/ell, with
B=sqrt(n^2-a^2), v=sqrt(1-b^2). At fixed incident and outgoing rays,

    partial_n log|s|=-n*c/(B*ell).                    (AB24)

At s=0 the ordinary derivative partial_n s is zero and the ensuing
vector formulas extend continuously. The isolated incidence and
output satisfy |a|<=.02 and |b|<1/6, on both axes. Along a common-glass
comparison path n remains in [1.3,1.4], n/B<1001/1000, and ell>=n-1.
The face cosine stays above 19/20: its absolute physical face tangent is below
31/95, while |Delta B|<(1001/1000)en<.000027 and C>=.29. Therefore
even the absolute hybrid face tangent is less than

    (31/95)*(.29)/(.29-.000027),

whose square is below (20/19)^2-1. Also
ell=C/c<(7/5-49/50)/(19/20)=42/95. Hence the positive magnitude
of AB24 belongs to the common interval

    361/168<n*c/(B*ell)<1001/300,
    1001/300-361/168<6/5.                             (AB25)

Pair the two faces as z=s_x+i*s_y. The common glass changes its phase
by

    partial_n Arg(z)
      =[s_x*s_y/(s_x^2+s_y^2)]
          *[partial_n log|s_y|-partial_n log|s_x|].    (AB26)

The factor in brackets has magnitude at most one half, so the phase
derivative is less than 3/5 everywhere. At the initial time the native
phase bound improves this to 2/5. Indeed the physical initial ratio
|s_y/s_x| is less than 31/95, and AB25 bounds its multiplicative
change along the glass path by

    exp((6/5)en)<=1/[1-(6/5)en].

The resulting ratio remains below 1/3. In AB26 this bounds the first
factor by 1/3, giving the asserted 2/5. The sign of the calibrated
wedge is common to the two explanations; dividing z by that sign
puts the initial argument on the native phase branch.

It remains to change the four measured rays a_x,b_x,a_y,b_y. At
fixed n direct differentiation gives

    s_a=-C^2/ell^3+D*C*a/(B*ell^3),
    s_b= C^2/ell^3-D*C*b/(v*ell^3),
    |s_a|<4, |s_b|<4.                                (AB27)

For example ell>=.3, |a/B|<2/129 and |b/v|<25/147 suffice for
these last bounds, which remain valid along the short data paths.
Thus the two-dimensional face-vector path length from these four ray
errors is less than 12e. Along the glass path AB24 has magnitude
less than four, so each nonzero component loses at most the factor
exp(-4en)>=1-4en. The original norm is |A_i|>=.1; consequently the
intermediate norm exceeds .099 before the data change, and .09
throughout the data path. Integrating the argument gradient, whose
norm is 1/|z|, bounds the additional phase error by 150e.

The compatible-pair phase errors at the two times are therefore

    ephi0=(2/5)en+150e,
    ephi1=(3/5)en+150e.                               (AB28)

Since pi>3, conversion of the first bound to degrees is less than
60ephi0=.000640800384<.000641. The true speed increment has
magnitude at most 7*pi/20, so the small phase perturbations stay
strictly away from the argument cut. AB15 and pi>3 give

    |Delta N_i|< (10/3)*(en+300e)
                  <.000088801<.000089.                (AB29)

Together with AB5 these bounds prove AB6. No independent-noise or
statistical premise is used.

Reproducer:

    python experiments/p2_theory_2026_09_28/AB_two_screen_geometry.py

Report: experiments/results/p3_broad_2026_10_01/two_screen_geometry.json.
