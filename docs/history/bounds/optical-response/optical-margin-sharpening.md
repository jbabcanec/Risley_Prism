> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/OPTICAL_MARGIN_SHARPENING_2026_09_27.md)

# Sharper prior-wide optical direction and transfer bounds

The existing rational angular outer graph admits much smaller uniform bounds
without fixing any physical coordinate or adding a transmission-margin
assumption. Its final air slope is bounded by 10000/27, approximately 370.37,
instead of approximately 20901.63. Its screen-coordinate enclosure becomes
32216945/432, approximately 74576.26, instead of the builder's approximately
84361307.12. These are factors 56.4 and 1131.2, respectively.

The exact native wedge/beam angle limits give a separate stronger theorem:
with wedges at most 18 degrees and beam-axis angles at most 25 degrees, the
final slope is bounded by 46875/256, approximately 183.11, and the screen
coordinate by 5920027/160, approximately 37000.17. **Those native angular
constants are not applied to the larger rational angular outer graph.**

All three continuous native glass indices, geometries, sources and rotors
remain unknown. The theorems apply pointwise to every transmitted forward
branch in the declared prior. No optical observation, physical state, sampled
rotor sequence, forward call, inverse trial or optical-graph contractor run
was used. The executable checks perform scalar symbolic algebra, exact
whole-domain inequalities, and source inspection of the symbolic graph.

## 1. Retain the incoming/outgoing direction correlation

Use the notation of `GLOBAL_OPTICAL_MARGINS.md` and
`RAY_TRANSFER_ELIMINATION.md`. The incoming air direction is (x,z), the
outgoing direction is (u,t), and

    x²+z² = u²+t² = 1,       z>0, t>=0,
    B² = n²-x²,             B>0,
    C=B-t>0,                E=Qt-Vu>=0,
    Q(u-x)=VC,              Q>0.

The source graph's positive denominator/normal-gap bounds already supply the
required branches, including C>0. The exact identity

    E*C = Q*(B*t+u*x-1)

therefore gives the necessary quadratic inequality

    B*t+u*x >= 1.                                      (1)

This identity appears in the earlier forward-margin proof. Applying
2ux<=u²+x² too early loses useful directional correlation. Instead put
X=|x| and kappa=n²-1. Since u*x<=X*sqrt(1-t²), (1) implies

    sqrt(n²-X²)*t + X*sqrt(1-t²) >= 1.

The smaller root of this unit-circle support condition is

    psi_n(X) = [sqrt(n²-X²)-X*sqrt(n²-1)]/n²
             = (1-X²)/[sqrt(n²-X²)+X*sqrt(n²-1)].        (2)

Consequently t>=psi_n(X). To check the smaller-root qualification explicitly,
put B=sqrt(n²-X²). The components

    t0=(B-X*sqrt(kappa))/n²,
    u0=(X+B*sqrt(kappa))/n²

have unit norm, satisfy B*t0+X*u0=1, and obey
B*u0-X*t0=sqrt(kappa)>0. The support expression increases up to this first
intersection; it is below 1 for 0<=t<t0. No exit-root division is involved.

All native stored-binary glass upper endpoints are strictly below
nu=1801/1000, and nu²<13/4. For 0<=X<=1,

    sqrt(n²-X²)+X*sqrt(n²-1)
      < sqrt(13/4-X²)+(3/2)*X <= 3.

The final inequality follows by squaring its positive right-hand side:

    [3-(3/2)*X]²-[13/4-X²] = (1-X)*(23-13*X)/4 >= 0.

Thus every prism on the stated branch satisfies the new simple uniform bound

    3*t + x² >= 1,       equivalently t >= z²/3.         (3)

It uses the actual native glass interval, including its binary endpoint, and
does not impose a new common positive exit-root margin. For the first two
stages below we retain the stronger support condition (1), rather than merely
iterating (3).

Two further useful quadratic correlations follow without additional
hypotheses:

    2*B*t-t²+x²-1 >= 0,
    2*n*t-t²+x²-1 >= 0.                                (4)

Indeed the first left side equals
2(Bt+ux-1)+(u-x)²-(u²+t²-1). The second exceeds it by
2t(n-B)>=0. The n-version was already implicit in the earlier margin proof;
the overlay now retains both versions as graph constraints.

## 2. The first prism has a uniform exit-root margin

For a face sine s, c=sqrt(1-s²), write

    q=x*c+sqrt(n²-x²)*s,
    T=sqrt(n²-x²)*c-x*s,      R=sqrt(1-q²),
    u=q*c-R*s,               t=q*s+R*c.

The rational outer graph retains the exact correlations

    |x_initial| <= 1/sqrt(5) < 4473/10000,
    |s| <= 1/sqrt(10) < 3163/10000.

They follow from b/sqrt(1+b²), |b|<=1/2, and the normalized rotor face
component with wedge tangent magnitude at most 1/3. Replacing these by
independent bounds |x|<=1/2 and |s|<=1/3 loses this useful first-stage slack.

For a complete rectangle |x|<=X, |s|<=H with
(13/10)²(1-H²)>X², both q_x=T/B and q_s=T/c are positive. Odd reflection
then bounds |q| by its all-positive endpoint, and q_n=n*s/B is positive at
that endpoint. The following exact rational majorants apply there:

    X=4473/10000, H=3163/10000,
    c<9487/10000, B<349/200,
    q<977/1000, R>213/1000.

This proves admissibility over the entire first-stage rectangle. Its forward
component is positive: if qs>=0 this is immediate; if qs<0 then |q|<=|x|,
and X²+H²<1 gives t>0. On this rectangle the exact derivatives

    u_x=t*T/(B*R),
    u_s=t*(T-R)/(c*R),
    u_n=t*n*s/(B*R)

establish the required monotonicity of u (use the last derivative only at
the positive-s endpoint). Here T>R because T²-R²=n²-1>0. Therefore

    |u1| < (977/1000)*(9487/10000)-(213/1000)*(3163/10000)
         = 214877/250000 < 43/50,
    t1 > 51/100.                                      (5)

The first tilted-exit square root is uniformly greater than 213/1000.
The later tilted exits are still allowed to have zero exit root in the
closed outer graph. No such positivity constraint is imposed on them.

For the exact native 25-degree beam and 18-degree wedge limits, certified
trigonometric intervals instead give X=423/1000 and H=31/100 as outer sine
caps. With c<951/1000 and B<1751/1000 one obtains

    |q1|<473/500, R1>81/250,
    |u1|<399603/500000<4/5, t1>3/5.                    (6)

This is a separate original-angular-prior statement.

## 3. Subsequent whole-prior margins

Increasing the index to nu raises the left side of the support condition,
so it suffices to use psi_nu in (2). That function is strictly decreasing
in X. To prove psi_nu(X)>r, it suffices to check

    Bbar*r + X*cbar < 1,
    Bbar² > nu²-X²,       cbar² > 1-r²,

on the increasing part 0<=r<=1/2 of the support expression. All the following
inequalities are exact rational comparisons.

For the rational angular outer graph use

    X=43/50, r=9/100, Bbar=1583/1000, cbar=249/250.

The support upper bound is 99903/100000<1. Hence (5) and (3) yield

    t2>9/100,      t3>27/10000.                       (7)

For the original native angular limits use

    X=4/5, r=16/125, Bbar=16137/10000, cbar=4959/5000.

The support upper bound is 9999936/10000000<1. Hence (6) and (3) give

    t2>16/125,     t3>256/46875.                      (8)

These are pointwise bounds for all admitted indices, beam settings and rotor
states. They do not assert that the later prisms are transmitted at every
state; they apply whenever the selected transmitted branch exists.

## 4. Root, slope and affine-transfer enclosures

The existing gain proof remains unchanged:
A1<=11/8 and A2,A3<=2. The improvement here comes from the direction bounds,
their correlations, and the resulting shift and slope bounds.

The rational outer incoming horizontal squares at the three prisms are
bounded by 1/5, (43/50)², and 1-(9/100)², respectively. With n>=13/10,
the ratios |x/B| are bounded by 3/8, 9/10, 6/5. Thus the transfer shifts
|Bg_i|=|A_i*x_i/B_i| have caps 33/64, 9/5, 12/5. Here x_i is the
INCOMING horizontal component of prism i.

The corresponding outgoing air-slope caps are

    |T1|<=17/10,    |T2|<=166/15,    |T3|<=10000/27.

The composed affine transfer therefore obeys

    K<=11/2,  |H2|<=453/160,  |H|<=129/16,
    |J2|<=217/15,             |J|<=434/15.

Because |source+6*beam_tangent|<=8, gap<=15, and d_W<=200,

    |Y| <= 8*(11/2)+3*(129/16)+15*(434/15)+200*(10000/27)
         = 32216945/432.                              (9)

The native angular version uses glass-slope caps 7/20, 4/5, 6/5 and
air-slope caps 4/3, 31/4, 46875/256. It gives |H|<=301/40,
|J|<=125/6 and |Y|<=5920027/160. All geometry and source intervals remain
free; signed propagation is allowed exactly as in the canonical model.

Additional root and denominator bounds used by the outer overlay are:

- B lower bounds 61/50, 97/100, 167/200, and common upper bound nu.
- Q and E upper bounds 211/200, from R²=1+a²<=10/9.
- D>83/100, since D>0 and D²-E²=(1+a²)(n²-1)>=69/100.
- D<19/10, since D²<=(1+a²)n²<=(10/9)*nu²<(19/10)².
- E1>213/1000, since E1=R*sqrt(1-q1²), with R>=1.
- C>=711/2500, since C>=c(n-1), c>=3/sqrt(10)>237/250.
- C<min(3/2,nu-t_lower), since C<=sqrt(n²-1)<3/2 and C=B-t.
- tD has lower bound (83/100)*t_lower and upper bound 19/10.

These follow from exact source identities. In particular, a positive bound
on D does not assert a positive bound on the later exit root E.

## 5. Source-checked overlay and scope

`risley_lattice/optical_margin_sharpening_2026_09_27.py` implements an overlay
for the rational angular outer graph. It constructs the symbolic reference
graph, checks every required original equality and guard, and requires the
original variable order, outer bounds and exact stored-binary native priors.
Additional constraints may strengthen the source graph. Missing or changed
source equations, branch guards or priors are rejected as unresolved.

The overlay leaves the graph unchanged, intersects only justified bounds,
and returns the four necessary quadratic inequalities (1), (3), (4) at each
prism, axis and sample. At 200 samples it retains all 17243 coordinates,
including the same eighteen physical coordinates, and supplies 4800 new
quadratic inequalities. Its native18/25-degree descriptor is deliberately
separate and is not an outer-graph bound update.

`experiments/optical_margin_sharpening_2026_09_27.py` passes 73 exact algebra,
whole-domain bound and source-validation checks. Its source-hashed report is
`experiments/results/constructive_turbo_2026_09_27/optical_margin_sharpening.json`.

A caller's narrower cell still needs valid provenance. Original optical and
branch constraints remain obligations; these cuts and bounds do not replace
them. A nonempty tightened cell is not a physical solution or a full18 inverse
result. Later tilted-exit roots may still approach zero, so these value bounds
do not establish uniform derivative bounds or universal inverse convergence.
