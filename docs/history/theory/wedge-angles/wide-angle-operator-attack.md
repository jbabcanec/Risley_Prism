> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27.md)

# A nonexpansive fifteen-degree feasibility retraction in a certified metric

The prefix clipping map for the common-margin wedge domain **is globally
nonexpansive in an explicit weighted maximum norm**. This removes one
previously unproved premise of a projected inverse at fifteen degrees. It
does not prove that an observation-driven update contracts in that norm.
The weights are very unequal; the existing five-degree Euclidean contraction
cannot be transferred. A second result below proves that this same clipping
is genuinely expansive in the Euclidean norm on an allowed native family.

All continuous native glass, geometry, source, beam and rotor priors remain
available. Candidate glass, beam and rotor values are fixed inputs to this
feasibility operation; their selection from observed coordinates remains
open. No optical observation, sampled rotor-state sequence, inverse iteration
or case search was evaluated. The controls use symbolic identities and
complete effective-state/parameter envelopes.

## 1. The local direction domain is convex

Use the notation and branch proof of
[the common-margin chart](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/QUANTITATIVE_ADMISSIBILITY_CHART_2026_09_23.md).
For one prism fix its continuous index n, let a denote incoming air sine,
s the effective face sine, B=sqrt(n^2-a^2), c=sqrt(1-s^2), and

    q=a*c+B*s, T=B*c-a*s, R=sqrt(1-q^2),
    b=q*c-R*s, V=q*s+R*c.

Set delta=1/100, Q=sqrt(1-delta), and h=sin(15 degrees). For |a|<=Q,
the local native domain is the intersection of |s|<=h with

    s_minus(a) <= s <= s_plus(a),
    s_plus/minus(a) = [plus/minus Q*sqrt(n^2-a^2)
                       - a*sqrt(n^2-Q^2)]/n^2.

The existing small-face branch/clipping argument makes these inequalities
equivalent to |q|<=Q. Explicitly, a formal boundary-angle fold beyond pi/2
has sine magnitude at least sin(2*asin(10/13))=20*sqrt(69)/169>9/10;
it cannot activate any native face cap <=1/3. The symmetric lower fold obeys
the same magnitude bound. Thus folded endpoints introduce no additional
branch or false restriction after clipping. Exact derivatives are

    s_plus''(a)  = -Q/(n^2-a^2)^(3/2),
    s_minus''(a) =  Q/(n^2-a^2)^(3/2).

Thus the epigraph of s_minus and the hypograph of s_plus are convex.
Intersection with the native a/s rectangle preserves convexity. This is a
local two-variable convexity theorem; it makes no assertion that the
three-amplitude prefix domain is convex.

On this local domain the branch is forward and

    b_a=V*T/(B*R)>0,
    b_s=V*(T-R)/(c*R)>0.

The native index range 1.3..Fraction(1.8) gives the uniform bounds

    b_a <= 10*n/sqrt(n^2-Q^2) < 16,
    b_s <= (n-.1)/(.1*c) < 18.

For the first bound, n/sqrt(n^2-Q^2) decreases with n and its lower-index
endpoint square gives 100*(1.3)^2/((1.3)^2-.99)<16^2. For the second,
c>24/25 and n<1.81 suffice. Also B>4/5, hence every active face endpoint
has |ds_endpoint/da|=c_endpoint/B<5/4.

**The convexity is essential.** For two arbitrary admissible (a,s) pairs
at fixed n, their straight segment remains in this local domain. Integrating
the derivative bounds therefore gives a global two-point inequality

    |b(a,s)-b(a',s')| <= 16*|a-a'| + 18*|s-s'|.       (1)

No straight segment in the possibly nonconvex physical wedge domain is
assumed. Equation (1) can instead be applied separately at each prism.

## 2. Uniform endpoint Lipschitz bounds over the entire wedge domain

Let I1, I2(A1), I3(A1,A2) be the exact conditional amplitude intervals
formed from both axes and every retained time, as in the common-margin chart.
Write endpoints ell_j,r_j. The known quantitative slack theorem supplies
universally safe effective face halfwidths

    w1=9/50, w2=9/1000, w3=9/20000.                  (2)

The intervals in (2) are used only to control derivatives; the actual wedge
cap remains fifteen degrees. Every retained rotor component u is fixed when
this operation is invoked. If |u|*h<=w_j, that row leaves both native amplitude
endpoints unchanged throughout the feasible prefix domain, so its endpoint
map is constant. Otherwise 1/|u|<h/w_j<= (13/50)/w_j. Combining this with the
face endpoint derivative gives

    endpoint row Lipschitz factor in its incoming sine <= (5/4)*(13/50)/w_j.

This handles arbitrarily small and zero rotor factors without dividing by
an uncontrolled number. Clipping to the native endpoints does not increase
the scalar Lipschitz factor; maximum/minimum over the retained rows preserves
a common bound. The incoming slack interval is convex, so integrating the
scalar endpoint derivative between two such incoming sines is valid.

Applying (1) successively to two arbitrary feasible prefixes yields

    |a1(A1)-a1(A1')| <= 18*|A1-A1'|,
    |a2(A1,A2)-a2(A1',A2')|
        <= 288*|A1-A1'| + 18*|A2-A2'|.

These hold for each axis/time separately. Therefore BOTH lower and upper
conditional endpoints obey the global bounds

    |endpoint_2(A1)-endpoint_2(A1')| <= 650*|A1-A1'|,
    |endpoint_3(A1,A2)-endpoint_3(A1',A2')|
        <= 208000*|A1-A1'| + 13000*|A2-A2'|.          (3)

The constants are deliberately conservative. No separated-frequency
assumption, special phase choice, or sample Gram estimate is used in (1)-(3).
They apply to every fixed candidate rotor setting and finite retained record.

## 3. Global nonexpansiveness of prefix clipping

For arbitrary proposed amplitudes x in R^3 define P recursively:

    P1(x)=clip(x1,I1),
    P2(x)=clip(x2,I2(P1(x))),
    P3(x)=clip(x3,I3(P1(x),P2(x))).

This is the already constructed feasible retraction: it maps into D_delta
and fixes every point of D_delta. Introduce coordinate scales

    W1=1, W2=650, W3=8658000,
    ||v||_W=max(|v1|/W1,|v2|/W2,|v3|/W3).           (4)

For intervals [ell,r], scalar clipping is the median of x,ell,r. The median
is 1-Lipschitz in the maximum norm, giving

    |clip(x,[ell,r])-clip(x',[ell',r'])|
        <= max(|x-x'|,|ell-ell'|,|r-r'|).

Let d=||x-x'||_W. The first output differs by at most W1*d. Equation (3)
and the median inequality then bound the second output by
max(W2,650*W1)*d=W2*d, and the third by

    max(W3,208000*W1+13000*W2)*d=W3*d.

Consequently, for ALL x,x' in R^3,

    ||P(x)-P(x')||_W <= ||x-x'||_W.                  (5)

This proves a global nonexpansive feasibility retraction at fifteen degrees
on the declared .01 common-margin class, throughout the native continuous
candidate hardware ranges. For another positive margin, the same argument
gives finite constants from its corresponding slack and derivative bounds;
the numerical constants in (4) are asserted only for delta=.01.

If an observation-driven map G is proved q-contractive in (4), q<1, then
P composed with G is also q-contractive. D_delta is compact and hence
complete in this norm, so the usual Banach fixed-point theorem applies.
That is a precise sufficient condition, not evidence that the present data
map satisfies it. Weighted data contraction, full-record agreement, finite
update arithmetic, and selection of the remaining unknown parameters remain
unproved. The factor 8,658,000 between coordinate scales makes a naive norm
conversion from the old Euclidean q entirely uninformative.

## 3a. The entire native eighteen-degree prior and every positive margin

The construction extends without another physical cover. Let delta=d^2,
0<d<=1/10, and use any face-sine cap h<=1/3, which includes sin(18 degrees).
With native n<2, B>4/5 and c>9/10, valid global derivative bounds are

    b_a < 5/(2*d), b_s < 20/(9*d).

The incoming sine slack starts above 2/5 and contracts by at worst d/2
per prism. Thus safe face halfwidths are

    w1=9/50, w2=9*d/100, w3=9*d^2/200.

Repeating the active-rotor cutoff with h<=1/3 gives

    L21=2500/(243*d^2),
    L32=5000/(243*d^3),
    L31=12500/(243*d^4).

The scales (1,L21,L31+L32*L21) give (5) over this entire native cap.
Every finite strictly transmitted native record belongs to some such
common-margin class after choosing delta no larger than its minimum face
margin and .01. This covers all strict finite records as a union of classes;
it does not assert a common positive margin for that union, bounded weights
as d approaches zero, or a uniformly conditioned full-hardware inverse.
The sharper numerical scales in (4) remain the fifteen-degree/.01 result.

## 4. Euclidean expansion is real, not just an absent proof

A complete analytic parameter subbox demonstrates why a metric qualification
is necessary. Let all three independent continuous indices belong to
[1.799,1.8], the X incoming sine a0 to [.399,.401], the Y incoming sine have
absolute value at most .398, and the first two positive wedge sines A1,A2
to [.199,.201]. These values all lie in the native priors and below the
fifteen-degree cap. Choose all initial phases zero and any native speeds
with the desired distinct-magnitude separation, for example (.5,1.5,2.5).
Only the symbolic identity cos(0)=1 is used; no time sequence is evaluated.

Let a2 be the all-positive-state outgoing air sine after the first two
prisms. At the third prism define the exact amplitude boundary

    r(A1,A2)=[Q*sqrt(n3^2-a2^2)-a2*sqrt(n3^2-Q^2)]/n3^2.

Whole-box outward arithmetic proves first and second face quantities <Q,
.10<r<.12, and

    -partial r/partial A1
       = [sqrt(1-r^2)/sqrt(n3^2-a2^2)]
         * [V2*T2/(B2*R2)]
         * [V1*(T1-R1)/(c1*R1)] > .89.              (6)

Monotonicity in a and s and odd reflection bound every independent rotor
state by the all-positive state: induction gives q_j in [-q_j^+,q_j^+]
and b_j in [-b_j^+,b_j^+]. Thus every actual retained X/Y state satisfies
the same margin when A3<=r. At X time zero all three components are +1;
therefore A3>r violates that retained constraint. The conditional interval
upper endpoint is exactly r on this whole subbox.

Take two proposed vectors differing only in A1, with common A2 and proposed
A3=.12. Their first two coordinates are already feasible. Both third
coordinates clip to r; integrating (6) across the A1 interval yields

    ||P(x)-P(x')||_2 / ||x-x'||_2
        > sqrt(1+.89^2) > 4/3.

Hence P is not Euclidean nonexpansive even with ordinary native indices,
well-separated speeds, and positive physical margins. This does not exclude
other feasible retractions or disprove contraction of a particular composed
data operator, whose derivative could have compensating directions. It
does rule out treating prefix clipping as a Euclidean projection.

## Reproduction and scope

Run `python experiments/wide_angle_operator_control_2026_09_27.py` from
the repository root. The source-hashed report is
`experiments/results/constructive_turbo_2026_09_27/wide_angle_operator.json`.
Exact symbolic derivative/curvature identities, all rational metric constants,
and the entire expansion subbox are checked with outward dyadic arithmetic.

This result changes the status of one feasibility primitive: nonexpansiveness
now has a proved metric and a proved Euclidean limitation. It does not solve
the fifteen-degree scan inverse or full eighteen-parameter reconstruction.
