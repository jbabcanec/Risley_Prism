> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/R_broad_three_prism_theorem.md)

# R. Broad three-prism recovery with explicit finite-record constants

2026-09-29. Mathematical theorem and proof, with exact arithmetic checks of
the finite inequalities and polynomial bounds. This is not a Lean theorem.
No optical recovery experiment or archived success rate is used as proof.

All eighteen native coordinates are unknown. No nominal configuration,
localization box, estimated speed, known glass index, or initialization near
the answer is supplied. The result is uniform on a declared class defined by
physical branch and position-monotonicity inequalities. Section 3 proves
that this class contains a product of broad parameter intervals, including
the entire signed wedge range. The record and precision bounds are very
conservative; this is not a 200-sample or practical-runtime guarantee.

Follow-up: S_research_sharper_bounds.md proves alternative quantitative
constants using exponential hard-cutoff tails and a fixed finite algebraic
design followed by a positive-polynomial-minimum bound. Its Corollary S8
retains this theorem's hardware and competitor scope. The original proof
and constants below are preserved; neither route gives a practical K=200
guarantee or a Lean formalization.

Further follow-up, 2026-09-30: T_scale_invariant_inverse.md,
U_three_prism_order.md and V_constructive_three_prism_shape.md replace
the generic algebraic bound for the normalized shape/order step by a
constructive inverse and ordinary explicit error budgets when BOTH truth
and competitors lie in R5. This is a stronger quantitative result on that
product family; it does not replace the constants for all of C_b or make
the original moving-record bridge practical. See V for its finite design,
wedge-floor dependence and precise twelve-coordinate scope.

W_two_window_record.md subsequently composes that R5 shape result with
two-centre convolution windows, giving improved explicit full-record
constants and a linear speed/phase bound. X_short_record_obstruction.md
proves a fast near-coherent ambiguity at K=200, eta=1e-6, within W's
declared speed class. The broad finite-record theorem below and W's
actual much smaller allowances are not contradicted by that obstruction.

The competitor class is explicit: competitors must satisfy the same declared
branch and monotonicity margins. They need not satisfy the truth's wedge
floor or frequency-separation test. Unlike J1 for P=2, this result does not
cover every native competitor that is physical only at the sampled times.

## 1. Hardware condition and conclusion

Use BRIEF's native prior and ordered three-prism model. Write

    A_i = sin(ax_i), sigma_x = sin(beta_x), sigma_y = sin(beta_y).

At one axis and one state of the independent sine tilts s_i, the exact
positive-branch recursion is

    a_0 = sigma, c_0 = sqrt(1-sigma^2), t_0 = sigma/c_0,
    P_0 = p + 6 t_0,
    w_j = sqrt(1-s_j^2), B_j = sqrt(n_j^2-a_(j-1)^2),
    q_j = a_(j-1) w_j + B_j s_j, R_j = sqrt(1-q_j^2),
    a_j = q_j w_j - R_j s_j, v_j = R_j w_j + q_j s_j,
    h_j = B_j w_j - a_(j-1) s_j,
    t_j = a_j/v_j, lambda_j = B_j R_j/(v_j h_j),
    P_j = lambda_j (P_(j-1)+3 a_(j-1)/B_j) + D_j t_j,
    D_1=D_2=g, D_3=d.

Here P_j is the position on the following entry/workpiece reference plane;
the position p_j on the tilted exit face is a different quantity used in
Section 3. In particular H(s)=P_3. The equations agree with PrismChain's
strict model; no prism permutation is a model symmetry.

For an integer b>=2, define C_b to be all native hardware for which, on BOTH
axes and at EVERY s in product_i [-|A_i|,|A_i|],

    c_0, w_j, B_j, R_j, v_j, h_j >= 1/b,
    partial H / partial s_i >= 1/b, i=1,2,3.             (R1)

The partial derivative is with respect to the physical sine tilt, also
when A_i=0. Positive root and denominator margins make it well defined.
These are explicit optical inequalities, not an assumption that the inverse
is injective, not a lower bound on an inverse Jacobian, and not proximity to
an unknown answer. They can be expressed as a finite first-order formula
over the real algebraic graph, including its differentiated equations.

Fix integers a>=10, b>=2 and rational target 0<t<=1. Sections 4--7 specify
positive constants epsilon, q0,q1,q2, Q, delta, eta0 and integer K0 by finite
arithmetic recurrences. A rational delta can instead be independently
declared if the frequency test below is known to be nonempty.

**Theorem R1.** Suppose the true native hardware belongs to C_b and

    |A_i| >= 1/a, i=1,2,3,
    dist(v.N,20 Z) >= delta for all integer 0<|v|_1<=Q. (R2)

Take K>=K0 samples at k/20 and per-axis observation error at most eta<=eta0.
Every native hardware in C_b compatible with those observations within eta
has the same matched physical rotor order and differs from the truth by at
most t/2 in each of its eighteen native coordinates. In particular t=1/1000
gives the requested accuracy, with room for coordinate rounding.

For rational observations and allowance, a finite exact procedure selects
a compatible hardware in C_b satisfying (R2). Every compatible hardware in
C_b is within t/2 of that representative. Approximating its native coordinates
within another t/2 gives an enclosing radius t. An approximate output need
not itself fit within eta; residual feasibility of a rounded point is a
separate claim.

This is one theorem for an entire class. The initial hardware is not an
input to the recovery procedure. Conditions (R1)--(R2) are prior operating
conditions on the class of possible hardware.

## 2. Bounds on the entire declared class

The following integer recurrences depend only on b. Start

    r_0=5+6b, z_0=0, l_0=0.

For j=1,2,3, put

    qd_j=(b+1)z_(j-1)+b+2,
    z_j=(b+1)qd_j+b+1,
    hd_j=(b+1)z_(j-1)+2b+1,
    gd_j=b^2 [b z_(j-1)+2b qd_j]
                    +2b^4 [3z_j+hd_j],
    l_j=gd_j [r_(j-1)+3b]
          +2b^2 [l_(j-1)+3(b+b^3)z_(j-1)]
          +200(b+b^2)z_j,
    r_j=2b^2 [r_(j-1)+3b]+200b.

Define

    Lambda=l_3, M=2r_3, C_A=2Lambda,
    L_q=(2q+1)^3, tau(q)=1000Lambda/sqrt(q+1).         (R3)

**Lemma R2.** Every member of C_b satisfies |P_j|<=r_j and
|partial P_j/partial s_i|<=l_j. Its intrinsic complex torus response

    Z(gamma)=H_x(A_i cos gamma_i)+i H_y(A_i sin gamma_i)

has |Z|<=M and tensor Fejer approximation error at most tau(q).

Proof. The positive branches imply |a_j|,|q_j|,R_j,w_j,v_j<=1, B_j<=2,
|h_j|<=3, |t_j|<=b and |lambda_j|<=2b^2. Differentiation in any s_i gives
|B_j'|<=b z_(j-1), |w_j'|<=b, |q_j'|<=qd_j, |R_j'|<=b qd_j,
|a_j'|,|v_j'|<=z_j and |h_j'|<=hd_j. Quotient differentiation then gives
|lambda_j'|<=gd_j, |t_j'|<=(b+b^2)z_j. Differentiating P_j proves l_j;
absolute values prove r_j. Initial derivatives in s_i vanish.

Along a shortest coordinatewise phase path the complex response has
Lipschitz constant at most 6Lambda in the geodesic maximum metric. That
metric is at most pi<4, so a square-root modulus is 12Lambda sqrt(distance).
L's one-dimensional Fejer-kernel estimate gives a sqrt-distance moment
at most 5/sqrt(q+1). Three-coordinate convolution therefore costs at most
180Lambda/sqrt(q+1), below (R3). Positive convolution bounds every filtered
coefficient by M. QED.

**Lemma R3.** For every i with A_i!=0,

    |zeta_ei| >= |A_i|/b,
    |zeta_ei|-|zeta_m| >= |A_i|/(4b)
                         when m_i!=0 and m!=e_i,
    |zeta_m| <= C_A |A_i| when m_i!=0.               (R4)

The generator coefficient is real and has sign A_i. The first two bounds
for filtered coefficients hold with their right sides divided by two.

Proof. Use the integration-by-parts proof of Lemma D in
IDENTIFIABILITY_THEORY_2026_09_18.md, with the lower derivative 1/b on
each axis. The generator average is at least |A_i|/b. For |m_i|>=2,
Cauchy--Schwarz gives an average gap at least 1/4 on each axis. For
|m_i|=1 and some other nonzero entry, the gap on each axis is
(1-2/pi)/2>1/8. For m=-e_i, the gap is twice the smaller axis contribution,
at least |A_i|/b. All cases imply the weaker bound (R4). Subtracting the
response at s_i=0 before taking a nonzero i-frequency coefficient gives
the bound 2Lambda|A_i|. The Fejer generator weight is q/(q+1)>=1/2;
every coefficient involving rotor i has weight no greater than this one.
The stated gap therefore persists under filtering. QED.

## 3. A broad product family, including all signed wedge angles

**Lemma R4 (nonempty hardware class).** C_2 contains every native hardware
with

    1.3 <= n_1,n_2,n_3 <= 1.4,
    |sin(beta_x)|,|sin(beta_y)| <= 1/50,
    |p_x|,|p_y| <= 1,
    2<=g<=15, 50<=d<=200,
    -18<=ax_i<=18, -18<=ay_i<=18.                  (R5)

There is no closeness condition between these unknown coordinates. Each
glass index ranges over an interval of width 0.1; both distances range
over their full native intervals. The beam-angle interval is approximately
[-1.146,1.146] degrees. Speeds may range throughout their native interval,
subject to (R2). In particular all three wedge magnitudes may independently
reach 18 degrees, with any signs.

Proof. Enlarge the sine-tilt range to |s_i|<=31/100. Direction monotonicity
in incoming direction and tilt, reflection, and monotonicity in n at the
positive tilt endpoint reduce upper direction bounds to three scalar
endpoint inequalities. With n=7/5 and s=31/100 they give successively

    |a_0|<=1/50, |a_1|<1/6, |a_2|<1/3, |a_3|<1/2,
    |q_j|<3/4, |m_j|<1/3, w_j>19/20.               (R6)

For clarity, each endpoint uses exactly

    q=a sqrt(1-s^2)+s sqrt(n^2-a^2),
    a_out=q sqrt(1-s^2)-s sqrt(1-q^2),

with a=1/50,1/6,1/3 respectively. The companion script proves these
inequalities with rational square-root enclosures, not sampled optics.
The maximum in n is at n=7/5 after taking the positive incoming/tilt
endpoints. Consequently B_j>1, R_j>1/2, v_j>1/2, h_j>1 and c_0>1/2.

Internal tangents obey |tau_1|<1/60, |tau_2|<2/15, |tau_3|<4/15;
outgoing tangents obey |t_1|<1/5, |t_2|<3/8, |t_3|<3/5. Position transfer
using p_j=(P_(j-1)+3tau_j)/(1-m_j tau_j) and
P_j=p_j+(D_j-m_j p_j)t_j gives

    |P_0|<9/8, |p_1|<6/5, |P_1|<43/10,
    |p_2|<5, |P_2|<45/4, |p_3|<27/2.              (R7)

These follow from the explicit upper fractions
(47/40)/(179/180)<6/5, (47/10)/(43/45)<5 and
(241/20)/(41/45)<27/2, together with the preceding tangent bounds.

Use Theorem T's exact lever recursion. Write x_j=m_j p_j. Then
|x_1|<2/5, |x_2|<5/3, |x_3|<9/2. The direction/position gain ratio is

    T_j'/lambda_j >= cos(theta_in,j)^3.

It exceeds 4/5 for prism 3 and 9/10 for prism 2. Also
0<tau_j'<=10/13. Possible negative glass length at prism 3 is retained:

    E_3 > -(10/13)(3/2)+(50-9/2)(4/5)>35,
    E_2 > (2-5/3+35)(9/10)>31.

Using |tan b_j| cos c_j<47/100, all three monotonicity margins satisfy

    (D_i-x_i+E_(i+1))w_i
                      -p_i tan b_i cos c_i cos theta_i >30.

Indeed lower bounds are respectively
(2-2/5+31)(19/20)-(6/5)(47/100),
(2-5/3+35)(19/20)-5(47/100), and
(50-9/2)(19/20)-(27/2)(47/100), all greater than 30.

Furthermore lambda_j>(4/5)/(49/45)>7/10 and
dt_j/dm_j >= w_j^2(n_j-1)>1/4. Factoring Theorem T's derivative as
the downstream lambda product times dt_i/dm_i times the margin divided
by w_i gives

    partial H/partial s_i > (7/10)^2 (1/4)30 >1/2,

because dm_i/ds_i>=1. This proves every condition of (R1) with b=2.
The argument applies to both axes and every tilt in the whole box. QED.

The union over a>=10 of the nonzero-wedge parts of (R5) covers every
nonzero angle triple in [-18,18]^3. It does not give one positive noise
allowance uniform as a wedge tends to zero. A zero wedge hides its own
speed and phase, so that exclusion is necessary for full-coordinate recovery.

## 4. Global shape and order from the normalized response

Let the twelve shape coordinates be

    h=(A_1,A_2,A_3,n_1,n_2,n_3,d,g,sigma_x,sigma_y,p_x,p_y).

For this section enlarge the native sine bounds to |A_i|<=31/100 and
|sigma_axis|<=423/1000; keep all other native bounds. Denote this rational
box by B. On U=[-1/1000,1/1000]^3, the response H_axis(A_i u_i) is physical
and analytic for every h in B, whether or not h belongs to C_b.

Explicit uniform bounds are |a_j|<43/100, w_j>99/100, B_j>1,
R_j>4/5, v_j>4/5, h_j>1 and |P_j|<1000. To check them, |s_j|<=31/100000,
|a_j|<=|a_(j-1)|+3|s_j|, hence |a_j|<.426<.43. The other root bounds
follow directly; |lambda_j|<5/2, |t_j|<43/80 and the first two distances
are at most 15, the last at most 200. The initial position is below 8.
These inequalities establish all graph guards uniformly on the cube.

**Lemma R5 (exact global shape and order).** Suppose h,h' belong to B,
every A_i of h is nonzero, and pi is any permutation matching rotor labels
between the two physical chains. If both normalized axis responses agree
on U after that matching, then pi is the identity and h=h'. The competitor
is not assumed to have nonzero wedges or to be close to h.

Proof. First every truth single-rotor flat slice is nonconstant. Its
minimal polynomial over the squared normalized tilt has degree 4 for the
last rotor and degree 8 or 16 for an upstream rotor, by
CHAIN_POSITION_ALGEBRAIC_2026_09_22.md, Sections 1--5. Its conditions hold:
D_i=d+(3-i)g>=50>6/1.3 and n_i^2>|sigma|+2sigma^2. The flat offset
obeys |Q_i|<27<D_i. A zero competing wedge gives a constant slice and
cannot agree. Thus all competing wedges are nonzero.

The last label is now intrinsically the unique label of degree 4. Equality
of analytic germs on U suffices to compare these algebraic degrees; no
noisy polynomial-rank decision is asserted. Once that label is aligned,
the exact last-prism inverse of LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md,
including its Section 8 zero-offset case, determines A_3,n_3,d and the
entering ray on both axes. Wedge sign is determined by the first derivative,
as in E4 Section 2. The same exact inverse applies at all sufficiently
small upstream states: |Q|<d and n^2>|sigma|+2sigma^2 have strict slack
at the flat state, and therefore on an open neighborhood of it.

Consequently the whole ray entering prism 3 agrees as an analytic function
of the other two normalized tilts. For its position, the middle rotor has
degree 4; the first has degree 8, by the recursive ordering argument in
CHAIN_POSITION_ALGEBRAIC_2026_09_22.md, Section 6. The required free distances
are g and 2g, and 2g>=4>3/1.3. Thus these two labels also have the same
physical order.

Set u_2=0 in the entering direction of prism 3. A zero-tilt plate preserves
direction, giving the entire outgoing direction of prism 1. F, Theorem F2,
recovers A_1,n_1 and the incident beam direction from its value, first and
third Taylor coefficients, including normal incidence. Set u_1=0 instead
to recover A_2,n_2 from prism 2's angular response in the same way.

Finally at u_1=0 the known position entering prism 3 is

    X(u_2)=lambda_2(u_2) Q_2+g t_2(u_2),
    Q_2=p+(6+g)T+3tau_1+3tau_2, T=tan(beta).

Its value X0 and first coefficient X1 determine Q_2,g. In the notation
F=n_2 cos(alpha_2)/cos(beta)-1>0, the determinant after division by A_2 is

    (1+T^2)F-T(tau_2-T)>0,

since tau_2=T/(F+1). Thus g is unique and then so is p. Apply this on each
axis. This determines all twelve shape coordinates and proves the lemma.
QED.

## 5. An explicit global separation bound, with no unknown inverse norm

Fix integers a>=10,m>=1. Use two copies of the following polynomial graph,
one per h. Each axis has three initial variables c0,t0,P0 and ten variables
w,B,q,R,a,v,hface,t,lambda,P per prism. Its equations are

    c0^2+sigma^2=1, c0 t0=sigma, P0=p+6t0,
    w^2+(A_j u_j)^2=1, B^2+a_previous^2=n_j^2,
    q=a_previous w+B A_j u_j, R^2+q^2=1,
    a=q w-R A_j u_j, v=R w+q A_j u_j,
    hface=B w-a_previous A_j u_j,
    v t=a, v hface lambda=B R,
    B P=lambda(B P_previous+3a_previous)+D_j B t.    (R8)

Keep the closed guards of Section 4, positive c0>=9/10, and bounded state
variables. For definiteness |t|<=2, |lambda|<=3, |q|,|a|<=1,
0<=w,R,v<=1, 1<=B<=2, 1<=hface<=3, |P|<=1000 suffice, with the stronger
lower guards from Section 4. The graph uniquely represents the physical
response for all h in B and u in U. In the second graph permute u according
to the chosen pi; the physical chain itself is never reordered.

Define Bad(epsilon) by: there exist h,h' in B with a^2 A_i^2>=1 on the truth
and either pi nonidentity or max_j |h_j-h_j'|>=1/m, such that for EVERY u in U
the two graphs exist and both output differences are at most epsilon.
Take the union over the six permutations, with 0<=epsilon<=2000.
The permutation is fixed for an entire response comparison: this union
is outside the universal u quantifier, and cannot vary with the tilt state.

This is a first-order formula over the reals, not an optimization oracle.
There are 160 real variables: 24 shape coordinates, 132 graph variables,
three u variables and epsilon. Quantifier order is existential shapes,
universal u, existential graph states. A sign-invariant cylindrical
decomposition handles this quantifier order just as it handles projection.
The two graphs can use the same variable names across the six disjuncts.
Equivalently, apply the same projection bound to each fixed-permutation
formula separately and then take the finite union of its bad epsilon sets.
There are fewer than 4096 distinct sign polynomials, degree at most 6,
with integer coefficient norm bounded by

    S_0=4096, D_0=6, H_0=2^50(a+1)^2(m+1).          (R9)

Rational denominators are cleared with positive integers. The companion
symbolic script checks the graph equations for all six permutations and
the guards; the large power of two is deliberate slack.

Apply E4's complete projection recurrence EXACTLY 159 times:

    d_j=S_j D_j,
    S_(j+1)=2^(S_j+1)(d_j+1)^3,
    D_(j+1)=2d_j^2,
    H_(j+1)=(2d_j)! d_j^(2d_j) H_j^(2d_j S_j).     (R10)

**Lemma R6.** If both normalized responses on U differ by at most

    epsilon_shape(a,m)=1/[4(H_159+1)],              (R11)

then the physical label matching is the identity and max_j |h_j-h_j'|<1/m.

Proof. The finite union of bad shape pairs is compact. The response depends
continuously on h,h',u on the common guarded cube. Its sup discrepancy is
therefore continuous in the pair. By Lemma R5 it is strictly positive on
the bad-pair set. If that set is empty the conclusion is immediate.
Otherwise Bad is a closed upper interval whose positive left endpoint is
a boundary point of the quantified semialgebraic formula. E4's complete
sign-invariant projection construction bounds that endpoint below by
1/(H_159+1). Universal quantifiers do not change the projection polynomial
bounds: the truth value at each base cell is obtained by the prescribed
quantifier operations on its stacks. This proves (R11).

Compactness establishes positivity, and (R9)--(R10) give its explicit
arithmetic lower bound. There is no unspecified minimum or singular value
in the definition of the sufficient tolerance. QED.

For native target t, choose m=ceil(134/t). The degree conversion from A
or sigma to its native angle has derivative less than 67 throughout B.
Thus Lemma R6 bounds every nonspeed/nonphase native coordinate by t/2.

## 6. Three-dimensional finite-record rotor matching

Use the bounds in Section 2. Set

    a0=1/a, aT=a0/(2b), ac=aT/(4C_A),
    s0=min(a0,ac)/(2b), mu0=min(a0,ac)/(8b).        (R12)

For a degree q>=2, impose on the truth only

    dist(v.N,20Z)>=delta for 0<|v|_1<=64q^3.

Put

    r=delta/(256q^3),
    e=3eta+2tau(q)+40L_q M/(K r).                  (R13)

**Lemma R7.** If K>=2 and e<=min(mu0/4,s0/32), every compatible competitor
in C_b has nonzero wedges |A_i'|>=ac. There is a positive permutation of
the rotor labels such that corresponding wedge signs agree and

    |N_i'-N_i|<=20alpha/K,
    |ay_i'-ay_i|_radians<=4alpha,
    alpha=sqrt(2e/s0)<=1/4.                        (R14)

Proof. The normalized centered window kernel obeys
|W_K(f)|<=min(1,20/[2K dist(f,20Z)]). Use degree-q Fejer polynomials for
truth and competitor. Each has L_q coefficients bounded by M and error
at most tau(q). If a truth generator had no candidate line within r,
averaging against it would bound its modulus by e<aT, a contradiction.
Choose a matrix U with rows in [-q,q]^3 such that

    N=U N'+20z+epsilon_vector, |epsilon_vector|_infinity<=r.

If rank(U)<3, it has a nonzero integer left-null vector of length at most
6q^2. For rank two use a nonzero column of cofactors; rank one uses a
two-row relation of length at most 2q; a zero row is even simpler. Its
truth frequency lies within 6q^2 r<delta of an alias, a contradiction.

For nonzero d in [-2q,2q]^3, the integer vector v=d adj(U) is nonzero,
|v|_1<=36q^3, and |det U|<=6q^3. Therefore

    dist(d.N',20Z)>=delta_c=delta/(24q^3)>4r.

Otherwise the truth frequency v.N would lie within
6q^3 delta_c+36q^3 r=(1/4+9/64)delta<delta of an alias. This contradiction
proves separation of all candidate lines in the retained polynomial.
Consequently the matched line is unique and its coefficient has modulus
at least aT-e>=aT/4. Every column of U is nonzero, so (R4) forces every
candidate wedge to have modulus at least ac.

Repeat in the reverse direction, obtaining V with rows in [-q,q]^3.
Each row of I-UV has integer length <=1+9q^2<=64q^3 and frequency within
(3q+1)r<delta of an alias. Hence UV=I. For any row i of U that is not a
positive unit vector, choose j with U_ij V_ji!=0. Row j of V cannot be e_i,
since VU=I would then force row i of U to be e_j. Generator dominance
and the two matched-coefficient inequalities give

    truth_generator_i <= candidate_generator_j-mu0+e,
    candidate_generator_j <= truth_generator_i-mu0+e,

which is impossible. Negative unit vectors are covered by the opposite-
handed generator gap. Thus U,V are positive permutation matrices.
Matched native speeds differ by less than r modulo 20; since each speed
lies in [-3.5,3.5] and r<1, this is an ordinary speed difference.

For the refined bounds, the two centered averaging equations are
|c-W_K(Delta)d|<=e and |d-W_K(Delta)c|<=e, where both generator magnitudes
are at least s0. They imply (1-|W_K|)|c|,(1-|W_K|)|d|<=e, hence
|W_K|>1/2 and |Delta|<20/K. The kernel is nonnegative in this interval,
and

    1-W_K(Delta)>=(2/3)(K^2-1)(Delta/20)^2.

This proves the speed bound and |c-d|<=2e. Centered phase error is at most
4e/s0; removing the window-center phase adds at most pi alpha. Thus the
initial generator phase error is less than 4alpha. Opposite wedge signs
would require a phase jump of pi; the two native phase arcs [-pi/10,pi/10]
and its pi translate are separated by 4pi/5>1. Signs therefore agree,
and the phase bound is an ordinary native-coordinate bound. QED.

**Lemma R8 (torus comparison).** Choose 1<=q0<=q1/2 and q2>=q1, use Lemma
R7 at q=q2 with alpha<=z<=1/4, and suppose K>=40/delta. After matching,

    ||Z-Z'||_infinity <= 2tau(q0)
      +16sqrt(L_q0)[3eta+2tau(q1)+24q1 L_q1 M z]
      +16q0 L_q0 M z.                             (R15)

Proof. At degree q1, replacing a candidate frequency by its matched truth
frequency changes its phase by at most 6pi q1 z<24q1 z over the record.
The two polynomial records thus differ by at most the bracketed quantity.
B's large-sieve bound gives minimum singular value at least sqrt(K/2)
for the truth frequency matrix: its frequency differences have integer
length at most 6q1<=64q2^3. The coefficient-vector discrepancy is at most
sqrt(2) times the bracket. At frequencies in [-q0,q0]^3 the q1 Fejer weight
is at least 1/8. Converting to q0 weights and summing costs at most
8sqrt(2L_q0), bounded by the displayed 16sqrt(L_q0). Removing initial
phases costs at most 12q0 L_q0 M z, bounded by the displayed 16 term.
Both q0 remainders cost tau(q0). QED.

## 7. Acyclic constants, nonempty speed class, and exact selection

Set m=ceil(134/t), epsilon=epsilon_shape(a,m) from Section 5. Use the
following finite choices, in order:

1. q0>=1 with tau(q0)<=epsilon/8.
2. q1>=max(2,2q0) with tau(q1)<=epsilon/[256sqrt(L_q0)].
3. z=min(1/4,t/480,
          epsilon/[1536sqrt(L_q0)q1 L_q1 M],
          epsilon/[64q0 L_q0 M]),
   de=min(s0 z^2/2,mu0/4).
4. q2>=q1 with tau(q2)<=de/6. Put Q=64q2^3.
5. Declare any rational 0<delta<=1 with nonempty truth test (R2), or use
   delta=1/[2(16Q)^7]. Put r=delta/(256q2^3).
6. eta0=min(de/18,epsilon/[384sqrt(L_q0)]),
   K0=ceil max(2,40/delta,240L_q2 M/(r de)).         (R16)

For any tail target x>0, the explicit choice

    q=max(q_min,ceil((1000Lambda/x)^2))

suffices. All constants precede observation data and are independent of
the true parameter values inside the declared class.

The record error e in (R13) is at most de/6+de/3+de/6<=de. Therefore
alpha<=z and Lemma R7 applies. The five contributions in (R15) are at most
epsilon/4,epsilon/8,epsilon/8,epsilon/4,epsilon/4. Lemma R6 fixes the
physical order and gives shape error at most t/2 in native coordinates:
coordinatewise cosines, and separately coordinatewise sines, cover the full
normalized cube, so the torus comparison supplies both axis comparisons
on U with the same rotor-label matching.
Phase error in degrees is less than 240z<=t/2; speed error is at most
20z/K<=10z<t/2. This proves the confinement assertion of Theorem R1.

**Lemma R9 (speed conditions have broad, nonempty coverage).** The fixed
speed triple (sqrt(2),sqrt(3),sqrt(5)) satisfies the test for the delta in
(R16), at every Q>=1. An open neighborhood of it also satisfies the test.
More generally, the volume of the rejected speed subset of [-3.5,3.5]^3
is at most 11000 delta Q^3. Its fraction of the speed cube is less than
33delta Q^3, hence less than 10^(-7) for the specified delta.

Proof. For 0<|v|_1<=Q, choose the nearest alias and put
x=v1 sqrt(2)+v2 sqrt(3)+v3 sqrt(5)-20l. The eight conjugates in
Q(sqrt(2),sqrt(3),sqrt(5)) are nonzero by linear independence of
1,sqrt(2),sqrt(3),sqrt(5). Their product is a nonzero integer. Since
|x|<=10, |20l|<3Q+10<=13Q and each other conjugate has modulus <16Q.
Thus |x|>(16Q)^(-7)>delta. Only finitely many tests are imposed, so
strict slack gives an open neighborhood.

For the volume bound, fix v and choose its coordinate of maximum modulus
h>=1. Each failing alias strip has thickness at most 2delta/h in that
coordinate, so volume at most 98delta/h. The aliases intersecting the
cube, allowing delta<=1, number at most .35|v|_1+3<=4.05h. Thus each v
excludes volume at most 397delta. There are at most (2Q+1)^3<=27Q^3
vectors. The union bound gives less than 11000delta Q^3. Dividing by
343 gives the stated fraction. This is a deterministic volume statement,
not a probability or a statistical accuracy guarantee. QED.

Exact construction uses the same algebraic clock representation as N3:
z_i=exp(2pi i N_i/20) on its one-to-one native arc, with unit-circle initial
phases and polynomial powers at integer k. All native angle arc endpoints
are algebraic. Sample compatibility and positive optical branches are
semialgebraic. Membership in C_b is a quantified semialgebraic condition:
differentiate the displayed rational/root equations, keep nonzero positive
denominators, and quantify over the compact tilt box. Conditions (R2) are
also semialgebraic, using a^2 A_i^2>=1 and

    Re(product_i z_i^v_i)<=cos(pi delta/10).

For rational delta the right side is a specified algebraic number. A
complete real-algebraic decision and selection procedure therefore returns
a compatible representative in the declared truth class whenever one
exists. The unknown truth guarantees existence. Apply the proved pairwise
confinement theorem with this representative in the truth role. Computable
inverse trigonometric functions give native coordinates and the prescribed
rounding accuracy. This proves the constructive assertion of Theorem R1.

## 8. What this establishes and what it leaves open

This proves a broad conditional three-prism inverse theorem: all eighteen
coordinates are unknown; physical order is determined; the error target,
hard noise bound and finite record length are explicit; and the algorithm
does not receive an approximate answer. The product family (R5) shows that
the conditions are not a disguised small calibration box. All nonzero
signed wedge angles up to 18 degrees are included, with constants depending
on their declared lower scale.

The additional restriction relative to P2's J1 is C_b on competitors.
Extending the result to arbitrary native competitors physical only at the
recorded times would require a replacement for P2's global saturated
extension L. It is not supplied here. Neither are a practical 200-sample
noise guarantee, an efficient implementation of the algebraic selector,
or a Lean formalization of this new broad theorem.

The earlier narrow P3Native Lean result remains a separate, proved local
execution theorem. Its nominal centers and its 2.9-second runtime play no
role in R1 and cannot be used as a speed claim for this broad construction.

Exact checks: `experiments/p2_theory_2026_09_28/R_broad_three_prism_checks.py`.
The checked graph has maximum polynomial degree 4 and maximum cleared
integer coefficient norm 1423; a conservative all-permutation sign count
is 1613. These are below (R9). The proof uses all 159 specified projection
steps; their enormous integers are defined by recurrence, not expanded
or computed by the check script.
