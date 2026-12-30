> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/WIDE_ANGLE_RESEARCH_2026_09_27.md)

# Primary-source checks on the wide-angle operator route

Sources were retrieved on 2026-09-27 from the authors' arXiv paper and
publisher pages. The useful external theorem supports the new feasibility
metric. Generic global-convergence results for nonconvex descent do not
supply global optical fitting; an exact native critical-point construction
below makes that distinction concrete.

## A directly applicable nonexpansive-retraction theorem

Dominic Descombes and Mael Pavon, **Injective Subsets of l_infinity(I)**,
[arXiv:1511.04761](https://arxiv.org/abs/1511.04761), Theorem 1.1 and
Proposition 3.3. The
[full primary text](https://ar5iv.labs.arxiv.org/html/1511.04761) was read.

Theorem 1.1 characterizes a nonempty injective subset of l_infinity by
coordinate bounds that are 1-Lipschitz functions of the remaining
coordinates (allowing omitted bounds). Proposition 3.3 proves sufficiency
and explicitly uses coordinate clipping maps. An injective metric space
is equivalently an absolute 1-Lipschitz retract; the paper also recalls its
equivalence with hyperconvexity.

The optical endpoint functions are initially defined only on feasible
prefixes, so the theorem must not be applied by pretending they are already
global functions on all remaining coordinates. Our
[explicit triangular construction](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/WIDE_ANGLE_OPERATOR_ATTACK_2026_09_27.md)
avoids that issue: each prefix is clipped before the next endpoint is used.
It directly supplies a 1-Lipschitz retraction of the full weighted maximum
norm space. Consequently the fixed-candidate common-margin amplitude domain
is itself injective and hyperconvex in that metric: extend a map into the
ambient injective l_infinity space and compose with our retraction.

This gives a literature-supported geometric interpretation and an actual
global feasible-map theorem. Hyperconvexity does not make the native
observation residual convex or guarantee that a data-fitting fixed point
exists. In particular, inverse images of residual balls under an arbitrary
nonlinear forward map need not be metric balls in this domain.

## Why a convex local direction domain is not yet a convex optical lift

Chambolle and Pock, **A First-Order Primal-Dual Algorithm for Convex Problems
with Applications to Imaging**, Journal of Mathematical Imaging and Vision
40, 120-145 (2011),
[DOI:10.1007/s10851-010-0251-1](https://link.springer.com/article/10.1007/s10851-010-0251-1).
The primary publisher abstract explicitly assumes nonsmooth convex
optimization with a known saddle-point structure and states an O(1/N)
saddle-point convergence rate. That scope can apply to a rigorously derived
convex relaxation or an already available affine geometry/source fiber.

The new local set of allowed (incoming sine a, face sine s) is convex at
fixed n. Adding the exact outgoing sine creates a nonconvex equality graph
already for one prism. At a=0, fixed n>1, write

    b(s)=s*g(s),
    g(s)=n*sqrt(1-s^2)-sqrt(1-n^2*s^2).

For every 0<s<=sin(15 degrees), n in the full native index interval,

    g'(s)=n*s*[n/sqrt(1-n^2*s^2)-1/sqrt(1-s^2)] > 0,

because n^2*(1-s^2)-(1-n^2*s^2)=n^2-1>0. Therefore
b(s)/2 > b(s/2): the midpoint of two exact graph points (0,0) and
(s,b(s)) is not on the graph. All these points are comfortably transmitted,
since n*sin(15 degrees)<1/2. Equivalently b'''(0)=3*n*(n-1)>0.

Thus lifting introduces convex admissibility inequalities **and nonconvex
optical equalities**. Shared rotor equations with unknown speeds/phases and
shared hardware must also be retained. Replacing those equalities by a
convex hull is a relaxation requiring a separate exactness proof; none is
currently available. Standard convex primal-dual theory therefore cannot
be applied to the full native inverse just from the local convexity result.

## What published nonconvex global convergence actually promises

Bolte, Sabach and Teboulle, **Proximal alternating linearized minimization
for nonconvex and nonsmooth problems**, Mathematical Programming 146,
459-494 (2014),
[DOI:10.1007/s10107-013-0701-9](https://link.springer.com/article/10.1007/s10107-013-0701-9).
The publisher's primary abstract states that each bounded PALM sequence
globally converges **to a critical point**, under its Kurdyka-Lojasiewicz
framework. It does not assert global minimization or a zero residual.

Attouch, Bolte and Svaiter, **Convergence of descent methods for
semi-algebraic and tame problems**, Mathematical Programming 137,
91-129 (2013),
[DOI:10.1007/s10107-011-0484-9](https://link.springer.com/article/10.1007/s10107-011-0484-9).
The primary abstract gives bounded-sequence convergence under sufficient
decrease, relative-error and Kurdyka-Lojasiewicz hypotheses. Applying such a
theorem would require checking its hypotheses for a specific algorithm and
handling the physical domain. Even then, convergence alone does not prove
the native full-record fitting milestone.

### Exact nonfit critical points inside the native full18 prior

This is a symbolic family, not a generated optical record or fitted case.
Use the native 200 times t_k=k/20. A true system has zero source/beam,
first two wedges flat, and a last wedge A=sin(ax3) with 0<ax3<=15 degrees.
Its last rotor speed is 1 Hz and phase zero. Its other two rotor speeds
can be 3 and 2 Hz, respectively, retaining separated speed magnitudes.
All three indices remain continuous native unknowns and all geometry
ranges remain available. Only the last index and screen distance enter the
following exact coordinate formula:

    Y_x(k)=H(A*cos(2*pi*k/20)),
    Y_y(k)=H(A*sin(2*pi*k/20)),
    H(s)=d*b(s)/sqrt(1-b(s)^2).

The upstream flat normal prisms keep position and air direction zero, so
this is the exact full-system formula. H is odd, the target is 20-sample
periodic, and shifting ten samples negates it. Its exact sample mean is
zero. It is nonzero because H(A)>0. Its exit face margin exceeds 3/4 for
the whole native index/fifteen-degree range. No values of this sequence
are evaluated.

Now consider an interior candidate with all wedges zero, beam/source zero,
and separated speeds (.5,1.5,2.5) Hz, retaining arbitrary native continuous
indices and geometry. Its exact record F is zero. At this candidate:

* Speeds, phases, indices, screen distance and gap have zero record
  derivatives because a normal ray through flat faces remains at zero.
* Beam/source derivatives are constant sequences.
* Each wedge derivative is a fixed gain times its rotor cosine in X and
  rotor sine in Y, with an additional constant degree-to-sine factor in
  native angle coordinates.

Each of those half-integer-Hz cosine/sine columns changes sign under a
20-sample shift, whereas the target repeats. The 200 samples comprise ten
20-sample blocks, and sum_{j=0}^9(-1)^j=0. Hence every wedge Jacobian column
is exactly orthogonal to the target. The constant columns are orthogonal
because the target mean is zero. Therefore for the exact full18 least
squares objective

    J(theta)=1/2*sum_k ||F(theta)_k-Y_k||^2,

all eighteen derivatives vanish at the candidate, while J>0 and the true
parameter vector has J=0. This respects the same native sampling, ordinary
glass, and well-separated candidate and true rotor speed magnitudes.
At the fifteen-degree endpoint H(A)>50*(.3)*(1/4)=15/4, so the nonfit is
not merely an infinitesimal residual discrepancy.

This proves that a guarantee of convergence to an arbitrary critical point
cannot establish universal compatible reconstruction. Exact gradient descent
started at this candidate does not move; a minimum-norm Gauss-Newton step
is also zero. The Hessian analysis below shows these are generically strict
saddles, so curvature-aware escape remains possible. Nor does this impose
flat wedges on the requested solver scope: a universal method has to account
for these allowed candidate points, while retaining the full target family.

### The stationary family is generically a strict saddle

Let Z_r=Y_x(r)+i*Y_y(r), r=0,...,19, be symbolic coordinates of one target
period. For a half-integer candidate speed N define

    W_N=sum_{r=0}^{19} Z_r*exp(-2*pi*i*N*r/20).

This sum is not evaluated. Reflection of the target gives
Z_{20-r}=conjugate(Z_r), while exp(-2*pi*i*N)=-1. Pairing r and 20-r
therefore contributes a purely imaginary number to W_N. The r=10 term
is also purely imaginary, and r=0 contributes H(A). Thus

    Re W_N=H(A)>0.                                  (7)

Let alpha_j be the jth native wedge angle in degrees and phi_j its rotor
phase in radians. Its flat linear gain K_j is positive; explicitly

    K_j=(n_j-1)*[d+(3-j)*g+3*sum_{m>j}(1/n_m)].

Since sum_{b=0}^9 b*(-1)^b=-5, differentiating the wedge column with
respect to speed gives the exact mixed Hessian entry

    J_{alpha_j,N_j}=10*pi*(pi/180)*K_j
                     * Im[exp(-i*phi_j)*W_{N_j}].    (8)

The entire speed-speed Hessian block is zero at zero wedges. Equation (7)
shows the right side of (8) vanishes at at most one phase in the native
[-18,18]-degree interval. In particular, among phase choices +9 and -9
degrees at least one has absolute imaginary part at least H(A)*sin(9 degrees).
For any nonzero entry (8), the corresponding two-dimensional Hessian minor
has determinant

    det [[J_alpha_alpha,J_alpha_N],[J_alpha_N,0]]
       = -J_alpha_N^2 < 0.

Therefore the full Hessian has a negative direction. The candidates are
interior in these speed/wedge/phase coordinates and strictly transmitted,
so sufficiently small steps along that direction remain feasible. This is
a strict-saddle theorem for every phase except a possible exceptional choice
per rotor; it is not a no-escape or local-minimum result. It points toward
testing whether a future algorithm can detect and exploit correlated
wedge-speed curvature. No global strict-saddle property of the complete
full18 objective has been proved.

There is a quantitative escape bound at the actual fifteen-degree target.
At the zero-beam/source candidate F is odd under simultaneous reversal of
all wedges, so F_{alpha_j,alpha_j}=0 at zero wedges. Hence the diagonal of
that two-dimensional Hessian is exactly

    a=J_{alpha_j,alpha_j}=200*(pi/180)^2*K_j^2.

Choose the better of the phase pair +/-9 degrees by the magnitude of (8).
Then |b|>=B*K_j*H(A), with B=10*pi*(pi/180)*sin(9 degrees). The negative
eigenvalue has magnitude at least b^2/(a+|b|). This lower bound increases
with |b| and, after substituting its proved lower bound, increases with
both K_j and H(A). Native geometry/glass give K_j>=15, while the
fifteen-degree target gives H(A)>15/4. Substitution simplifies to

    |lambda_negative|
      > [225*pi^2*sin(9 degrees)^2/32]
         /[1+(9/4)*sin(9 degrees)]
      > 18225/17408 > 1.

The final rational inequality uses pi>3 and .15<sin(9 degrees)<.16.
This is for the explicitly defined summed least-squares objective and
native degree/Hz coordinates; dividing that objective by 200 divides the
eigenvalue bound by 200. At zero wedge changing its phase costs no residual.
Thus a two-phase mixed-curvature check supplies a uniform strict descent
direction on this complete symbolic family. A valid finite step would still
need a Taylor remainder/line-search guarantee; no physical iteration was run.

### All three target wedges can be active, with separated target speeds

The flat-target prisms are not needed for either the critical-point or
strict-saddle conclusion. Take target speeds (.6,1.8,3) Hz, zero phases,
zero beam/source, and all three positive wedge angles in (0,15] degrees.
All indices still vary independently throughout 1.3..Fraction(1.8), and
all native geometry ranges are retained. The target now has a 100-sample
period and changes sign after 50 samples: 5*N_i are odd integers. The same
candidate speeds (.5,1.5,2.5) change sign after 100 samples because 10*N_j
are odd integers. There are two target periods in the 200-sample record,
so every target/Jacobian pairing again cancels exactly. Mean zero follows
from the 50-sample sign reversal.

This entire target family is transmitted at every rotor state. A simple
rational envelope uses the outer face cap s0=13/50, upper index n0=1.801,
and sqrt(1-s0^2)<.966. At a positive state the outgoing sine increases with
incoming sine, face sine and index; the last derivative is V*n*s/(B*R)>0.
The all-positive envelope gives successively

    q1 < .469, R1 > .88, b1 < .225,
    q2 < .686, R2 > .727, b2 < .474,
    q3 < .927.

For example q2<.225*.966+1.801*.26<.686 and
b2<.686*.966-.727*.26<.474. Thus all three exit-normal squares exceed
1-.927^2>.14. Monotonicity in incoming/face sine and odd reflection extend
the envelope to all independent signed rotor components, so this is a
whole-family/all-state bound, not a sampled optical example.

At time zero all effective wedges are positive. Both the direction and
the transverse coordinate are positive as rays pass through the system.
In particular, a positive prism-entry coordinate propagates inside glass as

    p_exit=[p_entry+3*a/B]/[1-(s/c)*a/B],

with positive denominator T/(c*B). Propagation from an exit to the next
flat plane, at nominal separation L>0, gives

    p_next=p_exit*[1-(s/c)*(b/V)]+L*(b/V),

whose first coefficient is R/(c*V)>0. Therefore the initial X coordinate
of the target is positive. If its last wedge equals fifteen degrees,

    X(0) >= d*b3/V3 >= d*(n3-1)*sin(15 degrees) > 15/4,

using monotonicity of b3 in its nonnegative incoming sine and the exact
normal-input bound already proved above.

Reflection still gives Z_{100-r}=conjugate(Z_r), so the proof of (7) now
uses a 100-entry symbolic period and gives Re W_N=X(0)>0. The period is
five seconds and the weighted two-block sum is 5*(0-1)=-5, exactly the
same time factor as before. Thus (8), the phase-pair strict-saddle test,
and the uniform native Hessian bound greater than 18225/17408 all carry
over unchanged. This extension has three nonzero target wedges, no speed
collision in either target or candidate, full continuous ordinary glass,
and a fifteen-degree last prism. No optical coordinate is evaluated.

The exact algebra and abstract block-sign cancellations are checked by
`experiments/wide_angle_research_control_2026_09_27.py`; the source-hashed
report is `constructive_turbo_2026_09_27/wide_angle_research.json`.

## What this changes

The weighted feasibility retraction is a proved tool with a direct
connection to injective metric-space theory. Convex relaxations remain
useful candidates for exclusions, but their optical equalities still require
exactness or global search. A successful data operator needs a proved
residual/compatibility conclusion or a way to escape nonfit critical points;
invoking an established nonconvex convergence theorem does not supply one.
