> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/SIGN_INJECTIVITY_RESEARCH_2026_09_27.md)

# Sign-vector injectivity: primary-source connection and exact scope

September 27, 2026. New research follow-up; no frozen files are changed.
No optical values, observations, derivatives or scans are evaluated. The
new seven-degree optical sign-design proof is direct and does not depend
on applying a generalized-polynomial theorem to the optical map.

## Primary source actually read

Stefan Müller, Elisenda Feliu, Georg Regensburger, Carsten Conradi, Anne
Shiu and Alicia Dickenstein, *Sign Conditions for Injectivity of Generalized
Polynomial Maps with Applications to Chemical Reaction Networks and Real
Algebraic Geometry*, Foundations of Computational Mathematics **16**
(2016), 69–97, [DOI10.1007/s10208-014-9239-3](https://doi.org/10.1007/s10208-014-9239-3).
The author manuscript's [full HTML, arXiv1311.5493v2](https://arxiv.org/html/1311.5493v2)
was fetched and read, particularly Theorem1.4, Lemma2.1, Propositions2.2
and2.6, Lemmas2.3/2.4/2.7, and Section4. The publication year is2016;
online publication was January6,2015. Full text, extracted text, metadata
and a hash index are retained in `tmp/primary_sign_injectivity_2026_09_27/`.

Their Theorem1.4 concerns the ENTIRE positive-parameter family

    f_kappa(x)=A diag(kappa) x^B, x>0, kappa>0.

For a prescribed difference set S, injectivity for every kappa is equivalent
to a sign-vector disjointness condition between ker(A) and B applied to the
union of orthants met by S without zero. It is also equivalent to no kernel
intersection for every A diag(kappa) B diag(lambda), with kappa,lambda>0.
The positive orthant, fixed coefficient/exponent matrices, monomial map
and quantification over every positive parameter are essential hypotheses.
The canonical radical/trigonometric optical response has not been put in
that form. Theorem1.4 therefore supplies related structure, not an optical
injectivity theorem or an excuse to equate pointwise rank and injectivity.

Section4 gives a useful exact-certificate connection: the relevant sign
conditions reduce to homogeneous linear equalities/strict inequalities.
Homogeneity allows strict signs to be normalized to >=1 or <=-1, and exact
LP/Farkas certificates verify infeasibility. This is related to the repo's
existing rational LP machinery; that machinery and sign-vector methods
are prior art, not new algorithms claimed here.

## A direct qualitative-rank lemma for the optical secants

For a sign matrix S in {-1,0,1}^{m by n}, let Q(S) be all real matrices
with exactly that entrywise sign pattern. Then the following are equivalent:

1. Every matrix in Q(S) has trivial kernel.
2. For every nonzero direction sign e in {-1,0,1}^n, some row i has the
   nonzero products S_ij e_j all of one sign, with at least one nonzero.

Proof: such a row cannot annihilate any vector with sign e, whatever the
positive magnitudes. Conversely, if no row has this property, each row's
products are either all zero or contain both signs. In a mixed row assign
positive entry magnitudes so that the sum of positive products equals the
absolute sum of negative products; rows can be assigned independently.
This constructs a matrix in Q(S) annihilating the nonzero vector e. Entries
whose product is zero may have any positive magnitude consistent with S.
This elementary proof handles zero columns and zero direction coordinates.

For a continuously differentiable map on a convex region whose Jacobian
always lies in Q(S), the integrated Jacobian along any segment also lies
in Q(S): positive entries average to positive entries, negatives to
negatives, and exact zeros stay zero. Condition2 therefore proves global
injectivity on the region. Mere pointwise full rank is insufficient;
the whole sign class is what remains closed under the required averaging.

In the actual fixed-hardware/rotor seven-degree inner problem, a normalized
sample secant has row

    [u_k1*rbar_k1, u_k2*rbar_k2, u_k3*rbar_k3, 1],
    rbar_kj>1/50,

with a separate positive source-gain multiplier d*Gbar_k. This is the
precise connection to the sign-class lemma. It does not require a polynomial
map, an inverse of a square Jacobian, or a positive compressed covariance.
The optical proof still needs its independently proved uniform branch and
response bounds. Unknown outer hardware/rotors are not recovered by this
fixed-fiber theorem.

## All eight orthants are sharp for a strict-row signs-only class

Suppose all three wedge entries of EVERY retained row are nonzero and the
source entry is positive. If the wedge-row signs contain all eight strict
orthants, Condition2 holds: choose the row matching the wedge-direction
signs when the source direction is nonnegative, and the opposite row when
it is negative; extend zero wedge-direction coordinates arbitrarily.

Conversely, suppose the strict orthant epsilon is missing. Take the nonzero
direction (epsilon_1,epsilon_2,epsilon_3,1). Every row has a positive source
product and at least one negative wedge product. In a row let p and q be
the numbers of positive and negative WEDGE products. Give the positive
wedge products magnitude1 and each negative one magnitude(1+p)/q; give
the source entry magnitude1. The row then annihilates the direction.
This works simultaneously for every row and proves failure of robust
rank for the arbitrary-positive-magnitude qualitative class.

This necessity is NOT a necessity theorem for the actual optical map:
physical magnitudes are bounded and correlated. It also is NOT valid when
additional rows contain exact zero wedge entries. For example, the four
patterns (+,0,0,+), (0,+,0,+), (0,0,+,+), (0,0,0,+) force full rank without
any strict wedge orthant. The last row fixes the source component, and
then the first three fix the wedge components. The general ternary criterion
above, rather than deleting or perturbing these zeros, handles such cases.

## Why the compressed-feature obstruction does not refute full records

The frozen v9 source-covariance note gives an exact generic smooth family
with all eight rows u=(7/10)epsilon, source gain G=1, and

    beta_k=sum_j[s_j+7 I_kj*s_j/(1+(s_j/L)^2)],
    s_j=u_kj*v_j, L=1/100, I_kj in {0,1}.

Its selected source-eliminated atan-moment Jacobian changes determinant
sign, obstructing the proposed fixed-metric strong-monotonicity proof for
that compressed feature. Yet every effective-coordinate derivative obeys
beta_sj>=1/8. For I=1 this follows exactly from

    (1-t^2)/(1+t^2)^2 + 1/8
      = (t^2-3)^2/[8(1+t^2)^2] >=0.

The full generic record F_k=z+beta_k is therefore globally injective, with

    ||Delta F||_infinity >= |Delta z|+(7/80)||Delta v||_1.

Choose the aligned or opposite sign row and integrate the scalar derivative
floor to prove the bound. No generic response is numerically evaluated in
the new control; it checks the free polynomial identity and exact constant.
This is a nonoptical example distinguishing loss in a compressed readout
from failure of injectivity of the full response. It does not contradict or
edit the frozen countermodel's correctly limited conclusion.

## A concrete bounded-magnitude extension to test next

All eight strict orthants are sufficient for arbitrary positive magnitudes,
but interval magnitude constraints can prove more. For fixed rotor design
let a_kj=u_kj*rbar_kj have rigorously supplied rational intervals [L_kj,U_kj].
After negating a nonzero secant if necessary, normalize its source difference
and wedge magnitudes as s>=0, t_j>=0, s+sum_j t_j=1. For each of the eight
wedge sign choices epsilon introduce v_kj with

    L_kj*t_j <= v_kj <= U_kj*t_j,
    -rho <= s+sum_j epsilon_j*v_kj <= rho, rho>=0.      (1)

Minimize rho. These are exact LPs, including t_j=0 and zero rotor components.
The substitution is exact for independently bounded row coefficients:
v_kj=a_kj*t_j, with no division required when t_j=0. If every LP has a
verified lower bound gamma>0, then every normalized secant has sup norm
at least gamma and the original record difference is at least

    d*G_min*gamma*(|Delta z|+||Delta A||_1).

This is a falsifiable next test for designs missing strict orthants; failure
only means the interval secant relaxation permits a kernel. It does not
certify a physical ambiguity. Zero-width coefficients, correlated optical
ratios and full18 variation require their own source-bound treatment.
No such optical LP is executed here, and no claim is made that the current
global ratio intervals will be sufficiently narrow. The existing affine
LP backend can provide exact witnesses; a new backend is not required.

Evidence: the accompanying `experiments/sign_injectivity_research_2026_09_27.py`
checks the qualitative criterion on all80 nonzero four-coordinate sign
directions, constructs an exact null matrix for each missing strict
orthant, retains the zero-entry counterexample to overbroad necessity,
and verifies the free derivative-floor identity. Its report binds this
note and the actually downloaded primary text and metadata.
