> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/S_research_sharper_bounds.md)

# S. Stronger analytic and algebraic bounds for broad three-prism recovery

2026-09-29. Research and mathematical proofs, with exact supporting
arithmetic. Not Lean formalized. No optical recovery trials were run.

This note keeps R's eighteen unknown coordinates, physical order, hardware
classes and native accuracy target. It supplies two replacements in R's
proof: exponential Fourier truncation bounds, and a finite algebraic
determining design followed by a published bound for polynomial minima.
Neither replacement establishes practical noise tolerance or K=200.

Follow-up, 2026-09-30: T_scale_invariant_inverse.md and
U_three_prism_order.md prove direct global inverse/order inequalities on
R5. V_constructive_three_prism_shape.md composes them into a finite
twelve-coordinate shape bound without the generic positive-minimum
estimate on that family. It retains broad unknown hardware and makes all
intermediate error constants ordinary computable quantities. Both models
must belong to R5; the moving-record and speed/phase noise budgets still
need separate treatment before claiming a practical full inverse.

## 1. Literature examined and the mathematical choices

The following primary texts were retrieved and their relevant statements
and proofs inspected. The cited results are established methods; no
novelty is claimed for them.

| Source | Result used or evaluated | Consequence here |
| --- | --- | --- |
| Trefethen and Weideman, [The Exponentially Convergent Trapezoidal Rule](https://doi.org/10.1137/130932132), Theorem 4.2 and its Fourier proof; [author manuscript](https://ora.ox.ac.uk/objects/uuid:b82a6442-da54-4595-a3e9-688b4048facc/files/mf03c9ffe689ca2ea64ad29f57c89fbde), pp. 14-15 | A bounded periodic analytic continuation gives exponential Fourier coefficient decay by contour displacement. | Use the exact branch margins to prove a strip, then truncate coefficients without Fejer damping. |
| Jeronimo, Perrucci and Tsigaridas, [On the Minimum of a Polynomial Function on a Basic Closed Semialgebraic Set and Applications](https://doi.org/10.1137/110857751); [primary preprint](https://arxiv.org/abs/1112.0544), Theorem 1, pp. 2, 10-11 | An explicit positive-minimum bound using deformation and resultants, including degenerate constraint sets. | Replace complete repeated projection when the comparison can be written as minimization on a compact polynomial graph. |
| Sontag, [For differential equations with r parameters, 2r+1 experiments are enough for identification](https://arxiv.org/abs/math/0111135), Theorem 2 and Lemma 2.1, pp. 7-9 | Parameter-pair dimension bounds the number of generic distinguishing evaluations. | A possible 25-state shape design; Section 6 gives a deterministic algebraic formulation and states the unconstructed part. |
| Nie and Schweighofer, [On the complexity of Putinar's Positivstellensatz](https://arxiv.org/abs/0812.2657), Theorems 4 and 6, pp. 2-5 | Positive polynomials have sum-of-squares representations under an Archimedean condition; the quantitative degree bound depends on positivity and a description-dependent constant. | Search for specific exact positivity certificates; the existence theorem alone supplies no useful optical noise number. |
| O'Leary and Rust, [Variable Projection for Nonlinear Least Squares Problems](https://www.cs.umd.edu/~oleary/software/varpro/varpro.pdf), Sections 2-2.2, pp. 4-5 | Eliminate affine coordinates; active bounds complicate the reduced derivative. | Already present in `risley_lattice/separable.py` and the later exact affine-fiber work. It does not itself exclude distant nonlinear competitors. |

The repository's earlier primary-source reviews of Moitra, Aubel--Bolcskei,
Batenkov--Goldman--Yomdin, interval contractors and affine fibers were also
checked. See `FINITE_RECORD_RESEARCH_2026_09_27.md`,
`GLOBAL_INVERSION_RESEARCH_2026_09_27.md`, and
`AFFINE_FIBER_EXTERNAL_RESEARCH_2026_09_27.md`. In particular, a finite
Prony theorem needs a certified optical tail, actual frequency separation
and the appropriate measurements. It does not turn the nonlinear scan into
three exact sinusoids. Sontag's generic sampling argument was already used
for 37 arbitrary timestamps on September 17; Section 6 specializes the
dimension argument to the twelve-dimensional normalized shape response.

Archive guidance is also retained: the saved audit has 669,574 retained
cases and overlapping failure classifications for frequency relations,
weak prisms and other causes. The later local-identifiability audit does
not establish global recovery. These records motivate preserving weak
directions and correlations; they are not premises of any proof below.

## 2. Exponential tails can replace R's Fejer estimate

Write the intrinsic response as in R:

    Z(gamma) = H_x(A_i cos gamma_i) + i H_y(A_i sin gamma_i).

**Lemma S1 (cube truncation).** Suppose Z extends holomorphically to an
open neighborhood of the closed polystrip |Im gamma_i|<=sigma, i=1,2,3,
and |Z|<=M_c there. Let x=exp(-sigma), and let P_q retain the actual
Fourier coefficients with |m|_infinity<=q. Then

    |zeta_m| <= M_c x^|m|_1,
    ||Z-P_q||_infinity <= 6 M_c x^(q+1)(1+x)^2/(1-x)^3.       (S1)

Proof. Move the ith Fourier integration contour by
-i sigma sign(m_i). Periodicity cancels its sides and gives the coefficient
bound. A coefficient outside the cube has some |m_i|>=q+1. Sum the three
corresponding tails, allowing overlaps. Each sum equals
2 x^(q+1)/(1-x) times [(1+x)/(1-x)]^2. Absolute convergence justifies
termwise summation and proves (S1). QED.

**Corollary S2 (same C_b competitor class).** R1 remains valid if its
Fejer polynomials are replaced throughout by P_q and tau(q) by (S1),
using C_analyticity_tail.md with

    delta_t=1/b^2, delta_v=1/b, P=3.

All the other conservative budgets in R12--R16 can remain unchanged.
Use C's strip sigma and bound M_c for the tail, and R's real response
bound M for individual retained coefficients.

Proof. R1 supplies the whole-torus hypotheses of C, for both truth and
competitor. Each retained coefficient has modulus <=M by its real Fourier
integral. The unfiltered generator lower bounds and dominance gaps in R4
are stronger than the divided-by-two bounds used in R12--R14. A constant
rotor coordinate still has no Fourier coefficients involving that rotor.
Thus the matching proof R7, which uses finite support, coefficient bounds,
dominance and uniform remainder, applies unchanged. In R8 the q0
coefficients are now exactly a subset of the q1 coefficients. No division
by a Fejer weight is needed; its factor eight can simply be retained as
slack. The large-sieve and phase-transport bounds then imply the same R15.
R16's allocation of each tail/error term is unchanged. QED.

The replacement must include the polynomial approximation itself. Even
for the analytic function exp(i gamma), degree-q Fejer error is 1/(q+1).
Analyticity does not make that Fejer error exponential. The hard cutoff
avoids this low-frequency bias and preserves generator dominance.

For C's rational r_star, x=(31/100)/(31/100+r_star) is rational. Thus one
can choose each cutoff by exact rational inequalities. The required
cutoff grows logarithmically with inverse tail tolerance, instead of R3's
inverse-square sufficient choice. This does not remove small generator
amplitudes, close spectral lines, or poor shape separation.

## 3. A numerical strip proved over the whole broad product family

Use exactly R5, on BOTH truth and competitor:

    n_i in [1.3,1.4], |sin beta_x|,|sin beta_y|<=1/50,
    |p_x|,|p_y|<=1, g in [2,15], d in [50,200],
    every signed wedge and phase in [-18,18] degrees.

There is no nominal center or calibration. Speeds do not enter this
intrinsic-response estimate. A wedge floor is needed later for inversion,
but not for the strip theorem. The following constants are not asserted
for the larger C_2 class outside R5; S2 supplies that class's bound.

**Theorem S3.** Every response in this product family is holomorphic
past |Im gamma_i|<=1/20 and satisfies |Z|<800 there. Consequently

    tau(q) <= 169444800 (20/21)^(q+1).                        (S2)

Proof. The real bounds R6 give |a_previous| bounded by
1/50,1/6,1/3 and |a_out| by 1/6,1/3,1/2. They also give the following
strict real margins, with w>19/20 and B<=7/5:

| Stage | B lower | v lower | hface lower | |q| upper | R lower |
| --- | --- | --- | --- | --- | --- |
| 1 | 129/100 | 98/100 | 121/100 | 46/100 | 88/100 |
| 2 | 128/100 | 94/100 | 116/100 | 61/100 | 79/100 |
| 3 | 5/4 | 86/100 | 108/100 | 3/4 | 33/50 |

For B and v, square and use n>=1.3 and the a bounds. For hface use
B(19/20)-|a_previous|(31/100). The first two q bounds follow from
|a_previous|+(7/5)(31/100); the third is R6's endpoint bound. Squaring
then proves the R bounds. The companion script checks these rational
inequalities exactly.

Here is a reusable square-root estimate. If real z0>=c^2>0 and
|z-z0|<3c^2/4, then Re z>c^2/4. The principal root has real part >c/2,
and rationalization yields

    |sqrt(z)-sqrt(z0)| <= |z-z0|/[(3/2)c].                   (S3)

Set Amax=31/100, W=19/20, sigma=1/20 and

    e=Amax sigma/(1-sigma)=31/1900.

For sine or cosine, vertical integration gives a tilt perturbation at
most Amax(exp(sigma)-1)<=e. At stage j let da bound the perturbation in
the incoming horizontal ray component. Use the corresponding table entries
B0,V0,H0,Q0,R0 and real incoming/outgoing bounds aI,aO. Define

    rw=e(2Amax+e),                    dw=rw/[(3/2)W],
    rb=da(2aI+da),                    dB=rb/[(3/2)B0],
    dq=da+aI dw+da dw+(7/5)e+Amax dB+dB e,
    rr=dq(2Q0+dq),                    dR=rr/[(3/2)R0],
    da_next=dq+Q0 dw+dq dw+e+Amax dR+dR e,
    dv=dR+dw+dR dw+Q0 e+Amax dq+dq e,
    dh=dB+(7/5)dw+dB dw+aI e+Amax da+da e.                    (S4)

These follow by expanding the exact products about their real values;
rw,rb,rr bound the changes of the three square-root arguments. Starting
with da=0, all three stages satisfy

    rw<3W^2/4, rb<3B0^2/4, rr<3R0^2/4,
    dB<B0, dv<V0, dh<H0.                                    (S5)

For the position start Pbound=9/8 and use Dmax=15,15,200:

    gain=(7/5+dB)(1+dR)/[(V0-dv)(H0-dh)],
    Pbound_next=gain[Pbound+3(aI+da)/(B0-dB)]
                    +Dmax(aO+da_next)/(V0-dv).               (S6)

The exact rational recurrence gives the following outward-rounded upper
bounds; the displayed decimals are not the inputs to subsequent stages:

| Stage | dq | dR | da_next | dv | dh | Pbound |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | .02298782 | .01642215 | .04818128 | .03883396 | .01052617 | 4.90087511 |
| 2 | .07571279 | .08278652 | .12403897 | .12533419 | .03828510 | 17.45416140 |
| 3 | .16728237 | .28172419 | .28221217 | .35788605 | .10880385 | 382.56661393 |

S3--S6 prove the complex continuation by induction. The strict inequalities
leave an open neighborhood of the closed strip. The positive-real-part
roots agree with the real physical branch and agree on overlapping
neighborhoods. Each axis has modulus <400, hence |Z|<800. Finally
exp(-1/20)<20/21; substitution in S1 gives exactly
6*800*21*41^2=169444800. QED.

For orientation, exact rational powers in S2 give these sufficient cutoffs:

| Uniform response tail | q | Cube lattice points (2q+1)^3 |
| --- | --- | --- |
| 1e-3 | 529 | 1,187,648,379 |
| 1e-5 | 624 | 1,948,441,249 |
| 1e-8 | 765 | 3,588,604,291 |
| 1e-12 | 954 | 6,956,932,429 |

These are approximation bounds, not sample requirements or parameter-error
guarantees. Counting the entire cube still demonstrates considerable waste.
Sparse or anisotropic approximation needs an additional uniform remainder
proof; an observed small coefficient cannot silently be discarded.

## 4. Replace E4's height recurrence by a critical-value bound

Use the notation and 33 fixed nodes of E4. No range is narrowed.

**External theorem (Jeronimo--Perrucci--Tsigaridas, Theorem 1).** Let a
basic closed set in R^N be defined by s integer polynomials of degree at
most an even d and coefficient magnitude at most H. On a compact connected
component, a nonzero minimum of an integer polynomial of degree <=d and
coefficient magnitude <=H has absolute value at least

    [2^(4-N/2) Htilde d^N]^(-N 2^N d^N),
    Htilde=max(H,2N+2s).                                     (S7)

This theorem uses deformation to handle singular constraints and positive
dimensional minimizer sets. A nonsingular KKT system is not a hypothesis.

**Theorem S4 (global last-prism modulus).** Set

    H=2^26(a+1)^2(m+1), N=211, E=211*12^211,
    eta_JPT(a,m)=(16 H 6^211)^(-E)/2.                         (S8)

On E4's entire physical box, with |A|>=1/a imposed on the truth only,
response discrepancy <=eta_JPT at its 33 nodes implies parameter
discrepancy <1/m in (A,n,d,sigma,Q).

Proof. Split E4.6's coordinate-separation disjunction into ten basic closed
sets. In each set retain the two positive-branch physical graphs, epsilon
in [0,800], and the 66 discrepancy inequalities. There are 211 variables,
fewer than 1024 polynomials, even degree bound 6, and coefficient bound H.
All variables are bounded. E4's exact 33-value uniqueness excludes epsilon=0
on every nonempty bad set, so its minimum epsilon is strictly positive.
Apply S7 to each compact connected component. H exceeds 2N+2s, and replacing
2^(4-N/2) by 16 weakens the lower bound. Thus every bad minimum is at least
(16 H 6^211)^(-E), proving S8. Empty sets cause no exception. QED.

This removes E4's 210 repeated projection steps, using a result that
already treats degenerate components. It remains unusably conservative:
for a=10,m=134000, exact integer comparisons prove

    10^232 < log10(1/eta_JPT) < 2*10^232.

This is the size of a sufficient bound, not a lower limit on instrumental
precision. Generic algebraic height bounds alone do not capture optical
conditioning well enough.

## 5. An explicit finite algebraic design for all three-prism shapes

R's global shape proof used every u in U=[-1/1000,1/1000]^3. Here those
inputs are replaced by a fixed finite design. These are values of the
normalized response after rotor matching and torus reconstruction, not
15361 timestamps or independently commanded hardware measurements.

Define three rational node sets in [0,1/1000]:

    T193={5j/960000: j=0,...,192},
    T81 ={12j/960000: j=0,...,80},
    T33 ={30j/960000: j=0,...,32}.

Let D contain every single-coordinate state u_i in T193, and, for every
ordered pair i!=j, every state with u_i in T81, u_j in T33 and the third
coordinate zero. Duplicate states are included only once. This construction
is invariant under all six rotor-label permutations and has 15361 states.

**Lemma S5 (uniform entering-ray guards).** For every shape in R's full
rational outer box B and every u in U, the ray entering the last prism
has |sigma_in|<43/100 and its zero-tilt exit coordinate has |Q|<27<d.
Moreover n_3^2>|sigma_in|+2sigma_in^2.

Proof. R's small-cube bound gives |a_j|<.43. Therefore v>.9, B>6/5,
|tau|<9/25, |t|<12/25 and |m|<1/3000. In particular |m tau|<1/8000.
Starting with |P0|<8, bound the first two transfers by

    p_exit_bound=(Pbound+27/25)*8000/7999,
    Pbound_next=(1+(12/25)/3000)*p_exit_bound+15*(12/25).

Successive upper bounds are 82/5 and 25. Thus
|Q|=|P2+3tau_3|<25+27/25<27. Finally
(13/10)^2>43/100+2(43/100)^2. All inequalities are rational. QED.

**Theorem S6 (fixed determining design).** Suppose h,h' belong to B,
all three wedges of h are nonzero, and a fixed permutation pi matches
rotor labels. If both normalized axis responses agree at every state in D,
after that matching, then pi is the identity and h=h'.

Proof. Use the following finite steps, all on the positive physical branch.

1. No competing wedge can vanish. Its single-rotor slice would be constant.
   The truth's primitive single-rotor polynomial F(v,X) has v-degree <=32
   and X-degree 4,8 or 16, by CHAIN_POSITION_ALGEBRAIC, Sections 1--5.
   For any constant c, F(v,c) is nonzero: otherwise irreducibility would
   force a factor X-c. Such a polynomial cannot vanish at 193 distinct
   squared tilts. Thus a constant competing slice cannot match.
2. The 193 values in each single-coordinate slice determine which label
   is last. Its 25-column monomial evaluation matrix has rank <25, whereas
   each upstream slice has rank 25. This is exactly the finite resultant
   test of CHAIN_POSITION_ALGEBRAIC, Section 5, including equal glasses,
   normal incidence and zero offset. Identical data give identical tests.
3. For each upstream label and each u_i in T81, vary the now-matched last
   label through T33. S5 permits the exact 33-value last-prism uniqueness
   argument used in E4 Section 2 and LAST_PRISM_IMPLICIT_INVERSE, including
   Q=0. Its hypotheses |Q|<d and n^2>|sigma|+2sigma^2 hold uniformly here.
   That argument works for any 33 distinct squared nodes in the common
   analytic interval, not only j/128. It forces equal last hardware and
   equal entering direction and Q at that upstream state. Wedge sign is
   fixed by the nonzero first derivative and analytic branch, as in E4.
   Subtracting 3tau_3 from Q gives the actual last-entry position P2.
4. The recovered entry positions along the two upstream single-rotor
   slices now have 81 matching values. CHAIN_POSITION_ALGEBRAIC, Section 6,
   identifies the middle rotor by degrees 4 versus 8. Its required first
   rotor distance is 2g>=4>3/1.3. This fixes the entire physical order.
5. The matching entering directions give the angular response of prism 1
   with prism 2 flat, and of prism 2 with prism 1 flat. Their zero values
   give the source direction. At nonzero incidence, three distinct nonzero
   tilts recover A^2,n by the nonsingular circle-point linear system in
   CHAIN_POSITION_ALGEBRAIC, Section 6. At zero incidence, two distinct
   positive tilt magnitudes give distinct outgoing cosines and the stated
   quadratic inverse, with n>1 selecting the physical root. Direction is
   strictly monotone in signed tilt, fixing each wedge sign. The many
   available T81 values include all these finite readouts.
6. It remains to determine g and each source position. With the first
   prism flat, write the known entry position as

       X(u)=lambda_2(u) Q2+g t_2(u),
       Q2=p+(6+g)T+3tau_1+3tau_2,  T=tan beta.

   Equality at zero gives Delta Q2=-T Delta g. At other nodes it gives
   Delta g [t_2(u)-T lambda_2(u)]=0. The bracket is a one-prism response
   with effective distance 1 and offset -T. Since |T|<1, its first
   coefficient divided by A_2 is

       F[1+T^2+T^2/(F+1)]>0.

   Its primitive polynomial has v-degree <=4. Its value-zero polynomial
   is nonzero, because the response is nonconstant. Therefore the bracket
   vanishes at at most four distinct squared nodes. It cannot vanish at
   all 81 nodes, so Delta g=0. Then Q2 and p agree. Apply to both axes.

All twelve shape coordinates and the permutation are fixed. QED.

The rank and implicit-polynomial arguments here establish exact
injectivity. No noisy free-coefficient fit or floating-point rank threshold
is proposed. The quantitative bound below instead uses the physical graph.

**Theorem S7 (explicit three-prism shape modulus without R10).** Put

    N=24+132*15361+1=2027677,
    H=2^50 * 960000^2 * (a+1)^2 * (m+1),
    Delta_3(a,m)=(16 H 6^N)^(-N*12^N),
    epsilon_S(a,m)=Delta_3(a,m)/4.                            (S9)

For truth h in B with |A_i|>=1/a, every h' in B whose two responses
disagree by at most epsilon_S at D, after one fixed label permutation,
has that permutation equal to the identity and ||h-h'||_infinity<1/m.

Proof. At each node use two copies of R8, with both axes. They have 132
graph variables per node. Together with the two shapes and epsilon this
gives N variables. Take epsilon in [0,2000], keep R's closed branch/state
guards, and impose the four per-node output discrepancy inequalities.
There are fewer than 10^7 polynomials. Clearing each equation's positive
rational denominator gives degree <=6 and coefficient magnitude <=H:
the node denominator is 960000, appears at most squared, and R8's other
fixed coefficients/guards are covered by 2^50. Truth wedge floors and
coordinate-separation tests are covered by the displayed a,m factors.
Also H>2N+2*10^7.

Split the bad set into 24 identity-permutation coordinate/sign branches
and five nonidentity-permutation branches. Each is basic closed and
compact. S6 excludes zero discrepancy on every nonempty branch. Apply
the external bound (S7) to the objective epsilon on each compact
connected component, with degree bound 6 and the above N,H. Every positive
minimum is at least Delta_3, proving (S9). QED.

**Corollary S8 (assembled broad recovery).** Replace R11 by epsilon_S
in R16, choose m=ceil(134/t), and use S2's exponential tail construction.
Then the conclusion and competitor scope of R1 hold with those fully
specified alternative constants. For the R5 product family imposed on
both truth and competitor, S3's explicit tail can be used instead.

Proof. R15 gives a bound on the full intrinsic torus response, hence on
each axis throughout U and at D, with the same label permutation. S7
then supplies exactly the shape/order conclusion needed in R16. The native
angle conversion and remaining speed/phase budgets are unchanged. QED.

The formula has a fixed explicit power in place of R's 159-stage height
recurrence. Its lift still has over two million variables. Neither the
polynomial minimum nor a large elimination was executed; the published
bound and S6 prove the stated sufficient constant. Its size remains far
from a practical guarantee. R is preserved as the earlier proof route.

## 6. A smaller algebraic design: what is proved and what is not

**Theorem S9 (25 states suffice for a certified target-scale design).**
Fix a,m. There is an open dense subset of U^25 whose state tuples exclude
all shape/order bad pairs of S7 at zero discrepancy. It contains rational
tuples. A terminating exact symbolic search can construct such a tuple.

Proof. Fix a bad pair and permutation. R5's exact uniqueness implies that
at least one axis response difference is a nonzero analytic function of
u. The simultaneous zero set is semialgebraic and has dimension at most
2. For 25 independent states its product has dimension at most 50. Bad
pairs have dimension at most 24, so the pair/state incidence set has
dimension at most 74. Its projection into the 75-dimensional state-tuple
space cannot contain an open subset. It is also closed: the bad-pair
domain is compact and the response continuous. The finite union over
permutations remains closed and has dimension at most 74. Its complement
is open dense and contains rational tuples with distinct states.

Enumerate dyadic tuples inside U. For each, exact real-algebraic feasibility
of the lifted zero-discrepancy bad-pair graphs is decidable. Accept only
when every branch is infeasible. A good rational tuple exists, so this
procedure terminates. No probability or selected nominal hardware enters.
QED.

Once a certified tuple with common denominator D has been produced, S7's
proof applies with N=3325, constraint budget 100000, and
H=2^50 D^2(a+1)^2(m+1). This is a smaller formulation, still conservative.
The dimension argument is the semialgebraic version of Sontag's
parameter-pair proof, not a claim that arbitrary 25 points suffice.

**Open.** A concrete certified 25-state tuple and a useful noise modulus
for it have not been constructed. The deterministic search is a proof of
constructibility, not a proposed efficient numerical routine. S5--S8 use
the explicit 15361-state design and do not depend on this unfinished step.

## 7. The next quantitative obstacle, with a checkable certificate target

Generic height estimates discard nearly all physical structure. A useful
next bound should come from the actual constrained response difference,
preserving shared glasses, directions and geometry. Affine geometry can
be eliminated exactly, but the remaining nonlinear pair comparison still
needs a global lower bound.

**Proposition S10 (certificate interface).** On any basic closed bad-pair
graph with equalities e_j=0 and inequalities g_i>=0, an exact identity

    epsilon-c = sigma_0 + sum_i sigma_i g_i + sum_j t_j e_j,   (S10)

where c>0 and every sigma_i is a sum of polynomial squares, proves
epsilon>=c for every bad pair in that graph. A finite covering of all
bad-pair branches with such certificates proves the minimum of their c's
as a global separation bound.

Proof. Evaluate the identity at a feasible point. Equality terms vanish;
each remaining term is nonnegative. Every point in the global bad set is
in at least one certified covering member. QED.

This is the concrete target for polynomial optimization, Bernstein bounds
or sums of squares. A redundant rational ball constraint may be added
using the existing state bounds to make the quadratic module Archimedean.
Putinar then supplies existence for strictly positive polynomials, after
representing equalities by both signs if needed. This does not certify a
floating-point SDP output, supply a low degree, or prove that a particular
sparsity relaxation preserves the needed correlations. Exact polynomial
identities and positivity checks are the acceptance criterion. The
Nie--Schweighofer quantitative theorem itself leaves a constant depending
on the constraint description; it cannot be quoted as our numerical c.

For close pairs, a scaled difference formulation and validated Jacobian/
Hessian bounds can preserve cancellation. For distant pairs and different
orders, S10 must exclude entire physical cells. Local nonsingularity,
generic identifiability, homotopy roots without completeness, and optimizer
convergence to a stationary point do not discharge that obligation.

**Open.** No useful uniform value of c for the broad three-prism pair
domain, no useful fixed-record K=200 guarantee, and no new Lean theorem
are established in this note. The new completed results are S1--S8 and
the design-reduction theorem S9; the practical global certificate remains
the research target.

## 8. Reproducibility and source records

Run from the repository root:

    python experiments/p2_theory_2026_09_28/S_sharper_bounds_checks.py

It checks the strip majorants with rational arithmetic, cutoff powers,
E4 polynomial degrees/heights, small-cube entering-ray bounds, the explicit
design and permutation invariance, and graph counts. It does not prove
the cited external theorems, execute an optical recovery, or run the
25-state certificate search. Its report is
`experiments/results/p3_broad_2026_09_29/sharper_bounds_checks.json`.

Primary PDF retrievals are cached under `tmp/pdfs/prism_research_2026_09_29/`.
Relevant theorem pages were extracted; the JPT theorem page was also rendered
to verify its exponents. SHA-256 of the retrieved files:

    Trefethen--Weideman: ab895c2d2ff29f19db22c4da6cd9f1df3eed01ab47716e6bf951ee7e1557a1b5
    Jeronimo--Perrucci--Tsigaridas: 641625b9025e75cfc9b07171154edab93d7dc550883fd9657d1053a5c05b9da8
    Sontag: 6a7fb7b3f4a44afda8f7bb27356bfe74af9f55bde0dc20de4995be7a1cb71145
    Nie--Schweighofer: ef481454d9ef02838f3ab141a5dd609e86318cc9a883872a8b9590f645a5b16a
    O'Leary--Rust: 395b2685b915c62ba801fcd2f314f0813663ab1a845133d22cbdf61d3f735886
