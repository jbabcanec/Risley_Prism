> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/X_short_record_obstruction.md)

# X. A 200-sample obstruction with fast, active, independent rotors

2026-09-30. Mathematical counterexample with an exact interval proof of
one whole-curve inequality. No synthetic trajectory, optical fitting,
sampled success rate or statistical noise argument is used. The speeds
can satisfy the complete finite nonresonance test in W and can be
rationally independent. This is not a Lean formalization.

**Theorem X1.** In the R5 hardware family with truth wedge-sine floor .1,
there exist two three-prism systems with all three speeds between .9 and
1.1 Hz, nonzero rationally independent speeds, and W's finite truth speed
guard, such that:

* their workpiece distances are 100 and 100.003;
* every other physical coordinate is the same;
* the same 200 observations at 20 Hz are compatible with BOTH systems
  at per-axis allowance eta=10^(-6).

Consequently no deterministic estimator can guarantee error <=.001 in
workpiece distance on that whole declared class at this noise allowance.
For at least one of the two explanations its error is >=.0015. This is
an impossibility of the proposed uniform noisy guarantee, not merely a
failure of a solver, a Fourier approximation, or a proof technique.

This does not contradict W: W uses much longer records and much smaller
noise. Nor does it say that all fast systems are ambiguous or that every
smaller noise allowance fails. The counterexample identifies a condition
that a useful short-record theorem must exclude or account for.

## 1. Exact all-active hardware

Fix n1=n2=n3=4/3, gap g=5, both source angles and positions zero, and
all three initial phases zero. Put A1=A2=1/10. Propagate the x-axis air
component a from zero through the first two faces at sine tilt 1/10:

    w=sqrt(1-s^2), B=sqrt(n^2-a^2), q=a w+B s,
    R=sqrt(1-q^2), a_next=q w-R s, n=4/3, s=1/10.        (X1)

Let a be the resulting incident component at the last prism, and define

    B3=sqrt((4/3)^2-a^2),
    A3=-a/sqrt(a^2+(B3-1)^2).                           (X2)

All radicals are the positive physical branches. Exact integer interval
arithmetic proves B3>1 and

    -1/4 < A3 < -1/10,
    A3 approximately -0.198720705061032.

Thus all three wedges meet the .1 lower sine floor and the signed
18-degree upper bound: 1/4<sin(18 degrees)=(sqrt(5)-1)/4. These are
active, ordinary allowed prisms, not zero-wedge plates.

The face-from-two-rays identity in RAY_STATE_INVERSE, Section 1, with
desired outgoing air component b=0, gives exactly X2. Its guards are
B3-1>0 and Z=B3>1. Hence the exiting x direction is exactly zero at
time zero. The y faces all have zero tilt at phase zero, so the y exit
direction is zero too. Both systems with different d therefore agree
exactly at time zero.

## 2. A whole-curve near-cancellation bound

For a common normalized input u in [-1,1], propagate all three prisms
with sine tilts (A1 u,A2 u,A3 u), using the exact recursion X1. Write
t_coh(u) for the final outgoing tangent.

**Lemma X2 (validated continuum inequality).** For EVERY u in [-1,1],

    |t_coh(u)| <1/4000.                                 (X3)

Proof certificate. At zero incident direction, simultaneous reversal of
all tilt sines negates every horizontal ray component and preserves the
positive vertical components. Thus t_coh is odd; it suffices to cover
[0,1]. The checker encloses X2 by outward-rounded integer intervals at
scale 2^70, propagates the exact unsquared Snell equations on closed
dyadic u intervals, and proves X3 on each. The completed cover has 5628
leaves. It then replays every interval and verifies prefix-free paths
with Kraft sum one, establishing coverage of the ENTIRE interval.
All root/denominator operations enclose their mathematical values;
displayed decimals are not proof inputs. QED.

For the exactly coherent clock N1=N2=N3=1 Hz, both axis directions obey
X3 at every time: use u=cos(2pi t) on x and u=sin(2pi t) on y. Exact
coincidence of speeds is NOT used in Theorem X1; Section 4 perturbs to
an open set of speeds satisfying W's guard and then to rationally
independent speeds.

## 3. A derivative bound for perturbing the clock

Let a_in,a_out be incoming/outgoing air components, v_out the outgoing
positive vertical component, and use the face quantities B,R,hface,w
from R. Direct differentiation of the unsquared Snell equations gives

    partial a_out/partial a_in = v_out hface/(B R),
    partial a_out/partial s
       =v_out(n^2-1)/[w R(hface+R)].                     (X4)

The identity hface^2-R^2=n^2-1 supplies the second expression. The R5
uniform lower bounds in S give, at stages 1,2,3 respectively,

    B >= (1.29,1.28,1.25),
    R >= (.88,.79,.66),
    hface >= (1.21,1.16,1.08),
    w>=.95, final v>=.86, n<=1.4.

Put

    I_j=1.4/(Bmin_j Rmin_j),
    J_j=.96/[.95 Rmin_j(hmin_j+Rmin_j)],
    G_j=(.31/.86^3) J_j product_(k>j) I_k.               (X5)

Since |ds_j/dgamma_j|<=.31 and dt/da=1/v^3, these are bounds for the
three phase derivatives of either final outgoing tangent. Exact rational
arithmetic proves

    G1+G2+G3 <2
      (the rational sum is approximately 1.600542435702177). (X6)

This holds throughout the real phase torus on R5, so it can be integrated
along the straight phase path from a common clock to perturbed clocks.
If |N_i-1|<=b and t in [0,T], then

    |t_exit,axis(t)| <=1/4000+2pi b T sum_j G_j.          (X7)

All indices remain within the native speed interval when b is chosen
below. Only directions enter X7; source position and workpiece distance
do not affect the final direction.

## 4. The fast speeds still satisfy the declared nonresonance guard

Take the actual integer Q from W's budget,

    Q=3003436130752, delta=1/(10000Q^3), b=1/(100Q).       (X8)

Consider the whole speed cube N=(1,1,1)+[-b,b]^3. For any integer v with
0<|v|_1<=Q, the central value v.(1,1,1) is an integer and the perturbation
has modulus <=Qb=.01. If that integer is not a multiple of 20, its
alias distance is at least .99>delta, so it passes the test automatically.
Otherwise the failing subset is a slab |v.(N-(1,1,1))|<=delta.

If |v|_infinity=h, slicing in a coordinate of magnitude h bounds the
slab's relative volume in the cube by delta/(b h). There are 24h^2+2
integer vectors with maximum norm h. Overcounting the permitted vectors
by all h<=Q gives

    rejected fraction <= (delta/b) sum_(h=1)^Q(24h+2/h)
                      <=26delta Q^2/b =13/50 <1.        (X9)

Therefore a nonempty open subset of this cube satisfies EVERY guard
dist(v.N,20Z)>delta. This is a deterministic geometric volume estimate,
not a probability statement. A rational point in that open set can be
found by finite enumeration of rational points and exact tests. Perturb
it by a sufficiently small nonzero rational multiple of
(sqrt(2),sqrt(3),sqrt(5)). Openness preserves all finite guards and cube
membership; independence of 1,sqrt(2),sqrt(3),sqrt(5) over the rationals
makes the resulting three speeds rationally independent.

Thus the example does not rely on exact collisions, zero speeds, a single
chosen speed triple, or violation of W's stated nonresonance condition.
All three speeds are between .9 and 1.1 Hz. Their RELATIVE phase motion
over the short observation interval is extremely small, which W's very
small finite-separation floor permits.

## 5. Two compatible observations and the minimax contradiction

The exact final position has the affine form

    X_axis(t;d)=P_exit_reference,axis(t)+d t_exit,axis(t).

Choose d=100 and d'=100.003, keeping every other parameter identical.
Both complete systems lie in R5, meet the .1 wedge floor, and share
the speeds constructed in Section 4. Define observations to be the
componentwise midpoint of their two exact records.

For T=199/20 and every sample, the noise relative to either system is
bounded by

    (.003/2)[1/4000+2pi b T sum_j G_j]
      <3.7500000051*10^(-7) <10^(-6).                   (X10)

The first inequality is checked with exact fractions and pi<22/7.
Both systems are therefore compatible with the same data at allowance
10^(-6). The strict slack also permits rational observations by rounding
the midpoint values sufficiently finely. For any reported distance d_hat,

    max(|d_hat-100|, |d_hat-100.003|) >= .003/2=.0015.

This proves Theorem X1. The bound holds throughout [0,199/20], not only
at the 200 timestamps: increasing sampling density on the same interval
does not remove this bounded-noise ambiguity. The perturbations of the
record used as noise are continuous and analytic as well. QED.

The pair differs only in d. The ambiguity therefore persists even if an
estimator is told every other hardware coordinate exactly.

## 6. A second obstruction: arbitrarily little absolute rotation

The same slab argument on [-b,b]^3 gives a nonempty open set of very slow
speeds satisfying W8; select rationally independent speeds as above.
At time zero X2 gives exactly zero outgoing directions, so X6 implies
|t_exit,axis(t)|<=2pi b T sum G_j. Taking distances 100 and 101, their
midpoint records have errors at most pi b T sum G_j<1/Q, approximately
3.33*10^(-13). Yet any estimator errs by at least .5 in distance for one
explanation. The checker records this separate result too.

The fast near-coherent example is stronger as a response to simply adding
a minimum individual rotation speed: such a floor alone cannot exclude
Theorem X1's systems, which already complete almost ten turns.

## 7. Consequence for the research target

The existing whole-range finite-record theorem remains true at its stated
record length and noise allowance. What is now ruled out is a uniform
200-sample, .001-accuracy theorem at noise 10^(-6) over that same class.
This is an explicit obstruction of the kind permitted by the original
brief, not an assertion that the general inverse problem is impossible.

A useful short-record regime must change at least one premise: tighter
noise, longer observation of relative rotor motion, or hardware/speed
conditions excluding the demonstrated near-cancellation family. A floor
on each |N_i| or merely requiring distinct/rationally independent speeds
does not suffice. A quantitative restriction on relative motion is a
possible way to exclude this example; it has not yet been proved sufficient
for all remaining shape ambiguities. No unproved replacement condition is
silently substituted for R5/W8 here.

Reproducer:

    python experiments/p2_theory_2026_09_28/X_short_record_obstruction.py

Report: experiments/results/p3_broad_2026_09_30/short_record_obstruction.json.
It includes the algebraic cancellation enclosure, all derivative bounds,
the complete coherent-curve cover and replay, the exact speed-cube volume
calculation, and both observation-error inequalities. No actual optical
record was generated, and no recovery trial supplies any premise.
