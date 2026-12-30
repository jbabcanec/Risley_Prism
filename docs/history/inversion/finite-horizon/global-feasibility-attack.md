> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/T5_GLOBAL_FEASIBILITY_ATTACK_2026_09_17.md)

# Finite algebraic witness generation from active optical blocks

September 17, 2026. Symbolic mathematics and exact synthetic algebra only.
No optical evaluation, inverse decision, observation input, archive read or
campaign. HANDOFF.md, the latest DIARY.md and the previous T5 verdict were read.
All eighteen original physical parameters and their full priors remain unknown.

The previous extremum atlas did not compute its nonlinear feasible points.
This note gives a terminating candidate-generation and checking construction:
independently perturb constraint levels, solve finite saturated algebraic
critical-point systems, check every remaining constraint, and extract exact
algebraic limits. An individual system uses at most eighteen active scalar
constraints and eighteen scalar optical blocks, regardless of record length.
The five-affine-variable center-slack version uses nineteen active constraints,
but at most eighteen optical blocks because one active row must involve slack.

This specializes classical critical-point methods; it is not a new general
decidability theorem. The new concrete content is the active-block bound, the
full-branch saturation argument, the optical degree ledger, a replayable
finite-algebra certificate contract, and a singular nonrational synthetic
witness calculation. The worst-case bound remains enormous. No optical backend
implementing this construction, optical answer, or useful runtime is claimed.

## 1. Input and exact chart

Use the existing tangent/half-angle chart on the original prior:

    h_i=tan(pi*Delta*N_i), a_i=tan(pi*ax_i/180),
    p_i=tan(pi*ay_i/360), b_axis=tan(pi*beam_angle/180).

Glass, geometry and source coordinates keep their native linear coordinates.
For the standard exact grid Delta=1/20, each chart is single valued and
monotone on its complete original interval. The declared exact prior endpoints,
observations, allowances and any query cut constants belong to a specified
effective real algebraic coefficient field. Literal dyadic and intended decimal
prior endpoints are distinct contracts. Rational timestamp reduction is allowed,
but the degree bound depends on its largest integer exponent K, not merely the
number of timestamps. No equivalence with a floating optical simulator is used.

Let x=(q,ell), with fourteen nonlinear chart coordinates q and four affine
coordinates ell=(d_W,gap,p_x,p_y). On the strict physical branch every scalar
observation is beta(q)+A(q)ell. Native coordinate extrema are equivalent to
extrema of their monotone chart coordinates. The native 0.001 comparisons use
the existing exact angle-shift predicates; replacing native error by tangent
error would be invalid.

The nine-radical homogeneous formula in EXPLICIT_OPTICAL_RELATION.md is used
literally. Per scalar axis/time block it has only Q_i,B_i,E_i, i=1,2,3.
There is no additional beam-normalization or wedge-normal-length radical:
X_0=b, Z_0=1, H_0=1+b^2 and r_i=1+V_i^2+W_i^2 are retained without taking
their square roots. This is the same tangent chart used for the exact priors.

On the original prior, physical validity can retain the strict guards

    Q_i>0, B_i>0, E_i>0, Z_i>0, D_i=Q_i B_i-V_i X_(i-1)>0.       (1)

There are at most fifteen per scalar block. Prior proofs justify the positive
D_i convention here; it is not asserted for arbitrary unrelated instantaneous
inputs. Signed propagation remains permitted. No positive path-length rule is
added. The observation bands and all thirty-six prior inequalities stay present.

## 2. Three levels of infinitesimals, with different purposes

Write the desired existential query as closed inequalities f_j(x)>=0 and
strict inequalities g_j(x)>0 on the appropriate physical graph. Include every
strict query cut as well as the physical guards in this distinction.

First introduce a positive infinitesimal delta. Replace each strict constraint
by g_j>=delta; leave closed constraints closed. Denote the resulting set by
S_delta. A real strict witness belongs to its extension: its finitely many
strict margins exceed delta. Conversely, a constructed algebraic witness in
S_delta can be specialized at a sufficiently small positive real delta, as
proved in Section 6. One must not replace that witness by its delta-limit.

Next relax every resulting scalar inequality independently:

    f_j>=-epsilon_j, or g_j>=delta-epsilon_j,
    0<epsilon_s << ... << epsilon_1 << delta.                    (2)

The epsilons are algebraically independent over the field containing delta.
They are formal ordered infinitesimals, not sampled random numbers. Opposite
zero-noise bands receive different epsilons. One common perturbation parameter
does not provide the generic-level argument below.

Keep one fixed, slightly larger compact Cartesian box for the chart parameters.
The original prior bounds are among (2), so this external box is inactive on
every feasible infinitesimally relaxed point. For example, a fixed enlargement
of each finite chart-prior interval by one suffices. Positive-root, forward and
intersection guards in (2) remain at least delta/2. Consequently the selected
optical expressions are analytic algebraic functions on a neighborhood of the
feasible set. Their exact root graph is closed and bounded there. No all-time
regularity or observation-magnitude condition is needed for this delta device.

Finally use the objective

    H_c(x)=c.x,
    c_j=c_j^0+xi_j, 0<xi_n << ... << xi_1 << epsilon_s,          (3)

where the xi_j are algebraically independent over the preceding field.
For feasibility take c^0=0; for a selected coordinate extremum use c^0=+e_j
or -e_j. For center-slack maximization use its slack coordinate. Minimization
and maximization are interchangeable by sign. The objective remains affine
in every affine coordinate.

Standard parts are taken in the xi variables first (smallest first), then in
the epsilons from epsilon_s through epsilon_1,
while retaining delta. On the compact set this gives an exact S_delta witness;
for c^0=e_j it also gives the corresponding S_delta extremal value. Neither
an infinitesimal residual nor a positive perturbed objective is an exact
original answer. For example, v^2=0 relaxed to v^2<=epsilon has positive
maximum sqrt(epsilon), but its original maximum is zero.

## 3. Why the active systems are finite, including complex branches

Consider n physical/chart variables: n=18 normally, or n=19 after adding the
center slack as a fifth affine variable. All constraints are affine in the
four or five affine variables; physical guards depend only on q.

For a selected set I of r constraints, retain only the scalar optical blocks
needed to express those constraints. Let b<=r be their number. Introduce the
nine positive-root variables per selected block, giving R=9b root variables z.
After rotor denominator clearing, write the triangular root equations as
H(x,z)=0. On the open set where all roots and cleared denominators are nonzero,
the z-Jacobian of H is triangular with nonzero diagonal. Thus this complex
algebraic graph is smooth of dimension n and its projection to x is locally
an isomorphism. The argument applies to every complex sign branch on this
open set, not just the physical real sheet.

Write the active shifted rational functions as G_i(x,z)=0, clearing only
their nonzero denominators. Before clearing, their levels are the independent
-epsilon_i. If the map to these r function values is not dominant, its image
satisfies a nonzero polynomial relation, which independent epsilons cannot
satisfy. Otherwise characteristic-zero generic smoothness gives a smooth
fiber of codimension r. Its exceptional values also lie in a proper algebraic
set and are avoided by those same independent levels. Consequently:

* more than n constraints cannot be active simultaneously;
* every nonempty active stratum with r<=n has independent constraint gradients.

This includes repeated constraints, opposite equality bands, singular original
fibers and every observational rank loss. Genericity is imposed on auxiliary
perturbations, never on the unknown physical system or the measured data.

For each nonempty active stratum, the conormal pairs (point,c), where c
annihilates its tangent directions in physical x-coordinates, have dimension n:
the stratum has dimension n-r and its normal covector space has dimension r.
Its projection to the n objective coefficients therefore has either a
proper algebraic image or a zero-dimensional generic fiber. The independent
xi coefficients avoid the proper image and all exceptional fibers. Hence
the saturated complex Lagrange system below is zero dimensional or empty:

    H=0, G_i=0 (i in I),
    (c,0)=sum_a mu_a grad_(x,z) H_a
                 +sum_(i in I) lambda_i grad_(x,z) G_i.        (4)

Saturate the product of roots, rotor denominator factors and selected position
denominators by adding vP-1=0. Do not differentiate this extra equation as a
constraint in (4); it only represents the required open algebraic set. In
particular, singular components at a vanished radical or denominator cannot
inflate the candidate system. Lagrange multipliers are unique on each regular
active stratum. Nonphysical roots are kept until exact branch filtering.

The independent-level and conormal arguments establish finiteness of the
entire saturated complex system. Merely observing isolated physical critical
points would not justify a zero-dimensional algebraic solver.

## 4. Coverage and the affine reduction

The relaxed feasible set is compact over its ordered real closed field.
If nonempty, a global minimizer of (3) exists. At fixed q its affine fiber is
a bounded polytope. A minimizing vertex of that fiber is still a global
minimizer. It has four independent active affine normals, or five in the
center-slack version. All active gradients at that point are independent by
Section 3, and the ordinary Lagrange condition holds. Therefore the point
appears in (4) for one active set with

    4<=r<=18, or 5<=r<=19.                                  (5)

For that point, the four/five affine equations can be solved by signed Cramer
formulas; their determinant is nonzero over the infinitesimal field. There
are at most fourteen remaining nonlinear active boundaries. The prior atlas
proves that no original affine rank stratum is lost. If a determinant tends
to zero during standard-part extraction, take the limit of the bounded full
affine coordinates, not an unguarded 0/0 substitution.

Implementation may eliminate the affine coordinates and the corresponding
stationarity equations on these charts. The conservative size bound below
uses the unreduced Lagrange system, avoiding an unjustified degree bound after
Cramer substitution. It still uses only active optical blocks, not all sample
auxiliaries. Every remaining sample and prior is then an exact filter with its
prescribed relaxed right-hand side; every physical branch is retained. The
original closed inequalities and delta floors are checked after standard parts.

Completeness does not require each original connected component to survive
as a distinct limiting candidate. For existential feasibility, one accepted
candidate suffices; if the set is nonempty, its global minimizer supplies one.
For coordinate extremization, use the relevant primary objective c^0 and
retain the extremal accepted candidate before taking the prescribed limits.

## 5. An explicit optical size and degree bound

Count total polynomial degree in instantaneous inputs and the nine named
roots, before substituting rotors. The homogeneous recurrence gives

    degree H_i = 2+4i,  degree X_i=degree Z_i=1+2i.

For prism i=1,2,3, Q_i's equation has degree2; B_i's and E_i's equations have
degrees at most4i. Thus every triangular root equation has degree at most12.
For the exact transfer coefficients of EXPLICIT_OPTICAL_RELATION.md:

    deg D_i<=2i, deg a_i<=4, deg b_i<=2i+2,
    deg c_i,deg d_i<=4i+1,
    deg L<=27, deg K<=12, deg J_b<=22,
    deg J_g<=18, deg J_w<=27, deg T<=28.                     (6)

The observation numerator T-yL and all active guards therefore have degree
at most28. The shifts in (2) add scalar multiples of the same denominators.

At index k<=K the exact rotor numerator degree is 2k+3 and denominator
degree2k+2. For an instantaneous polynomial of degree d, multiplying by
the three positive rotor denominators to power d gives degree at most
d(6K+7): its other-variable degree plus total rotor exponent is at most d.
Consequently one common bound is

    D=28(6K+7).                                             (7)

This is a syntactic upper bound, not an expanded optical degree measurement.
All coefficients, including infinitesimals, are treated as coefficient-field
elements. Their representation and bit complexity remain additional costs.

System (4) has n+2R+r<=n+19r variables and equations, before saturation,
each of degree at most D. The saturation product can be chosen as

    P=(product selected roots)
      *product_(i=1)^3 [(1+p_i^2)(1+h_i^2)]
      *product_(selected blocks) L_tilde.

Here L_tilde is a positively cleared version of L, of degree at most D.
Thus deg(P)<=r(D+9)+12 and the extra equation has degree at most
E_r=r(D+9)+13. Bezout gives the explicit candidate bound

    M_r <= E_r D^(n+19r).                                  (8)

This bound counts isolated complex candidates, with multiplicity, for one
active support. The full bound is

    sum_(r=l)^n binomial(s,r) E_r D^(n+19r),                 (9)

where l=4 or5 and s is the number of scalar inequalities, including all
prior, domain and query cuts. A basic record with m scalar observations has
s<=17m+36 using the deliberately redundant guard list (1). Query cuts add to
s. The generic kernel dimensions are at most361 for n18 and381 for n19,
including saturation. For the actual center-slack query, rank five in the
affine columns requires an active row with a nonzero slack coefficient.
Every optical row has zero slack coefficient; such a row is therefore a
center/slack cut requiring no optical block. Hence b<=r-1<=18 and the center
kernel sharpens to at most19+2*162+19+1=363 variables. These bounds do not grow
with the number of retained samples;
the support list and its filtering cost do grow.

### Grouped degrees retain the fourteen nonlinear coordinates

The total-degree bound (8) throws away most of the affine structure. Partition
variables into q (dimension14), ell (dimension l), selected roots (dimension R),
Lagrange multipliers (dimension R+r), and the saturation variable (dimension1).
Rotational denominator clearing increases only the q-degree. The root-degree
of every primitive expression remains at most28. The root equations have no
ell dependence, and each active equation is affine in ell. Set A=D X+28 Z.
Multihomogeneous Bezout therefore bounds the number of isolated candidates
by the coefficient of X^14 E^l Z^R Lambda^(R+r) in

    A^R (A+E)^r (A+E+Lambda)^(14+R) (A+Lambda)^l.            (MB1)

The last factor comes from differentiating in the affine coordinates: these
stationarity equations have no ell dependence. The saturation variable occurs
only in vP-1. Its degree-one contribution is forced when extracting its
required exponent1, so its possibly large P-degree drops out of this bound.
Equivalently, on P!=0 every surviving candidate is already an isolated point
of the unsaturated equations, and v is uniquely determined. Components on
P=0 do not invalidate the isolated-root bound.

Writing M=14+R, coefficient extraction gives the explicit expression

    M_(r,R) <= C_l(r,R)*binomial(14+R,14)*D^14*28^R,
    C_l(r,R)=sum_(i=0)^min(r,l)
       binomial(r,i)*binomial(14+R,l-i)*binomial(14+R+i,R+r), (MB2)

with an invalid binomial taken as zero. To derive it, choose i powers of E
from (A+E)^r, then l-i from the next factor; the two remaining A+Lambda
factors combine, and selecting Lambda^(R+r) gives the last binomial.
The residual power is A^(14+R). At maximal support r=14+l only i=l survives,
so C_l=binomial(14+l,l). This bound uses the same polynomial system as (8),
not eighteen unlifted variables incorrectly assigned optical degree28.

For all supports, use R=9r in (MB2), or R=9(r-1) for the center-slack query,
and sum binomial(s,r)*M_(r,R). The expression is nondecreasing in R. This
gives K-growth exponent14 in the geometric candidate bound while retaining
all optical root branches and all affine uncertainties.

At K199,m400, D33628, the exact conservative sums in the controls are about
5.967e374 candidates for s6836,l4, and9.042e377 for s6874,l5 with the center
block saving. The preceding total-degree sums are about4.026e1688 and
5.795e1781 respectively. This is a substantial bound improvement, while
still providing no practical execution guarantee. The support lists alone
have upper counts about1.627e53 and6.490e55. These are upper bounds, not
required work or computational lower bounds.

The multihomogeneous isolated-root theorem is stated in
[Verschelde, lecture7, slide15](https://homepages.math.uic.edu/~jan/mcs563s14/multihomogenization.pdf).
The application here uses the already proved local isolatedness on P!=0;
it does not assume the whole multiprojective zero set is finite.

Neither the total nor grouped candidate bound is a runtime or a lower bound. Groebner computation,
coefficient growth, algebraic-field degree, many infinitesimals and limit
extraction can cost much more than the number of geometric candidates.
The scalar controls record the large magnitude at K199,m400. No practical
claim is based on this conservative bound.

Each individual kernel depends on at most r right-hand-side infinitesimals,
n objective infinitesimals and delta. The inactive right-hand-side parameters
enter its filters, not its polynomial system. This does not make coefficient-
field arithmetic or full-record checking independent of the record length.

## 6. A finite certificate engine, not another existential oracle

For every support in (5), the following algebraic operations are constructive.

1. Build (4) and vP-1. Compute a Groebner basis over the rational function
   field in the declared algebraic constants and infinitesimals. Buchberger
   reduction terminates. Record ideal-containment identities in both
   directions and S-polynomial reductions. A unit ideal certifies no roots;
   otherwise pure-power leading monomials certify zero dimensionality.
2. Construct the finite quotient algebra and its coordinate multiplication
   matrices. If it is not reduced, quotient by the kernel of the trace pairing
   (a,b)->Tr(M_a M_b). In characteristic zero this kernel is its nilradical.
   This is exact linear algebra and handles multiplicities.
3. Find a separating linear form in the physical and selected-root variables.
   Multipliers and the saturation variable are uniquely determined by these
   coordinates, so no extra separating coordinates are needed. If there are
   nu geometric points in k such coordinates, test the integer forms
   t=x_1+u*x_2+...+u^(k-1)*x_k for
   0<=u<=floor((k-1)nu(nu-1)/2). At most that many integer choices can collide
   on a pair. A square-free characteristic polynomial of M_t verifies a
   successful choice. Express each coordinate matrix as a polynomial in M_t.
4. This supplies a rational univariate representation (RUR) of every complex
   point. Verify its matrix identities. Enumerate real roots by Thom encodings
   and exact univariate sign determination. Rational interval endpoints alone
   need not separate infinitesimally close roots; derivative-sign encodings
   avoid that assumption. Signs in the ordered rational-function coefficient
   field are decided by the first nonzero ordered monomial and the sign of its
   algebraic coefficient.
5. At every real candidate, construct missing positive optical roots by exact
   algebraic root selection and test all the relaxed inequalities and all
   original branch conventions. This is finite algebraic sign evaluation,
   not a nonlinear feasibility query. Retain the fixed compact-box candidates.
6. If none survives any support, the coverage theorem certifies S_delta empty.
   Otherwise take the ordered standard parts in xi and epsilon of an accepted
   physical point, retaining delta. For extrema first select the optimal
   objective value. Algebraic Puiseux expansion/limit algorithms compute these
   standard parts; bounded physical coordinates are used, not potentially
   divergent multipliers. A denominator that vanishes in a raw RUR at the
   limit requires algebraic limit computation, not direct substitution.
   Recheck every original closed band/prior and every delta-floor inequality
   on the resulting point; no outer-relaxation allowance survives this step.
7. For a strict witness, re-encode the resulting coordinates over K(delta).
   Specialize delta successively at positive dyadics, skipping zero coefficient
   denominators/discriminants. Isolate the finite RUR roots at that value and
   verify the original, unrelaxed query exactly. Eventually this succeeds:
   finitely many algebraic branches and their polynomial sign conditions have
   constant behavior for all sufficiently small positive delta. Identically
   zero relations are retained as equalities. This specialization performs
   only univariate algebra and verification of finitely many points.

Thus no unspecified multivariate feasibility oracle remains inside this
construction. An empty answer carries exhaustive support/root accounting; a
nonempty answer carries an exact algebraic point and every original sign test.
The construction has not been implemented for the optical system in this
sprint. Only the synthetic replay below is executed.

### Endpoint values and the final native-accuracy decision

For the complete strict physical set S, coordinate infima and suprema are the
delta-standard-parts of the corresponding S_delta extrema. This follows from
boundedness, inclusion S_delta subset the extension of S, and the fact that
every fixed strict witness lies in S_delta for infinitesimal delta. Attainment
is a separate original-strict existential query with that endpoint equality.
It uses the preceding witness construction, not a closed-limit assertion.

Only after these full-S values and attainment flags are fixed may they be used
in the exact accurate-center rectangle. Computing accuracy against S_delta
alone can give a false answer: S=(0,1], tau=1/2 has no accurate center, whereas
each [delta,1] does. The center-slack query must floor every original strict
condition, including a positive slack requirement, before any smaller
perturbations. The companion T5 center/equality analysis owns that final
reduction. Native tolerances stay strictly0.001; no infinitesimal error is
accepted as an original-data tolerance.

## 7. Singular nonrational replay

Consider a synthetic full four-affine fiber with centered variables
(d_W-125,gap-17/2,p_x,p_y), determined at zero by the positive-source-gain rows

    (1,0,1,0), (0,1,1,0), (0,0,1,0), (0,0,0,1).

After this exact nonsingular affine elimination, let two remaining coordinates
u in[1,2], v in[-1,1] obey

    (u^2-2)^2=0, v^2=0.                                    (10)

Their only real compatible point is (sqrt(2),0), and both displayed residual
gradients vanish there. This is deliberately synthetic, not an optical scan.
The relevant outer active boundaries are

    (u^2-2)^2=e, v^2=zeta, e>0,zeta>0.                       (11)

A generic linear objective has its extrema among these finite corner points.
With primitive coordinate t=u+v put

    B=t^2+zeta-2, C=B^2+4t^2*zeta-e, D0=4tB,
    f(t)=C^2-zeta*D0^2,
    u=(tD0-C)/D0, v=C/D0.                                  (12)

For independent e,zeta, f has degree eight and D0 is coprime to it. The two
equations (11) hold identically modulo f after clearing D0. Exact Sturm root
counts and rational sign filters verify all eight roots at selected rational
positive perturbations; four obey u in[1,2]. No numerical optimizer proposes
the point. Their bounded algebraic limits satisfy u=sqrt(2),v=0. Indeed
|u^2-2|=sqrt(e), |v|=sqrt(zeta), and u>=1 select that limit exactly.

At e=zeta=0 the RUR polynomial becomes (t^2-2)^4 and D0 vanishes at its roots.
Direct 0/0 substitution would fail. The limiting univariate polynomial is its
square-free part t^2-2 with the positive-root Thom encoding. This example tests
the very singular/equality step the preceding atlas did not supply.

The controls also test a strict-empty example q=0,q>0: after flooring q>=delta,
an equality tube |q|<=epsilon is empty when epsilon<<delta. The reversed scale
would incorrectly retain a point. A strict-feasible interval illustrates why
positive delta specialization, rather than a delta-limit witness, is required.

## 8. Attribution and present scope

Infinitesimal critical-point sampling and real univariate representations are
classical; see [Basu, Sections2.2 and2.5](https://www.math.purdue.edu/~sbasu/raag_survey2011_final-sep4-2014.pdf).
The conormal dimension argument is the linear-optimization framework reviewed
by [Maxim, Rodriguez, Wang and Wu](https://people.math.wisc.edu/~lmaxim/LOdeg.pdf).
Finite quotient-algebra/RUR solving is described directly by
[Moroz and Rouillier, slides13-16](https://www-sop.inria.fr/members/Jean-Pierre.Merlet/presentation_rouillier_moroz.pdf).
No efficient bound requiring smooth projective closure is imported here.

The contribution is a full-prior active-block specialization with explicit
degree and saturation bookkeeping, preserving four-affine reconstruction,
original singular fibers and strict branch signs. It replaces the previous
global witness oracle by a specified terminating algebraic construction in
theory. Useful computation remains unproved, and the optical construction has
not been executed or independently implemented. Those limitations must remain
visible in the sprint's unchanged T5 completion verdict.
