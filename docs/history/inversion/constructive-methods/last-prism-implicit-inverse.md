> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md)

# Last prism: a finite algebraic inverse from its full response

September 22, 2026. Research note. T5's criterion is unchanged and T5 is
not closed. This is a new exact inverse for the last-prism slice used in
the layer-stripping argument. It replaces the continuation to complex
singularities by a linear coefficient readout and one strictly monotone
scalar equation. The input remains a response at frozen upstream states;
the actual 200 time samples do not directly supply that input.

The algebra below has an independent symbolic control in
`experiments/last_prism_implicit_control.py`. That control verifies
identities on an exactly rational instance; the all-parameter proofs are
given here. The polynomial is for the **full optical response**, not its
five-term Taylor truncation. Its inverse therefore does not inherit the
degree-284 eliminant of the truncated problem.

**Numerical limitation established the same day.** A high-precision
control found that this unrestricted polynomial-coefficient readout is
catastrophically ill-conditioned even for a regular prism away from
TIR. The exact inversion theorem is a structural result, not a useful
numerical replacement at the intended noise allowance. Section 7 gives
the control and separates this failure from physical identifiability.

## 1. Variables and precise scope

Fix one axis and one upstream state. Write

    sigma = sin(theta_in),  kappa = sqrt(n^2 - sigma^2),
    tau = sigma/kappa,  a = A^2,  h = sigma^2,  k = kappa^2,
    d = d_W,  Q = position on the last exit plane at zero tilt.

Here the last tilt sine is `s = A u`; the sign of A is supplied by the
rotor/phase convention. Set

    w = sqrt(1 - A^2 u^2),  m = A u/w.

The exact last-prism position, with the guarded transmitted branch, is

    X(u) = d t(m) + Q (1 - m t(m))/(1 - m tau),
    sin(theta_out) + m cos(theta_out) = sigma + kappa m,
    t = tan(theta_out).

The theorem below assumes

    0 < |A| < 1,  n > 1,  |sigma| < 1,  d > 0,
    0 < |Q| < d,

and the model's positive axial incoming-ray branch
`theta_in=arcsin(sigma)`; the chosen real response interval must be
physically guarded. For
the simplest distinguished-factor readout also assume

    n^2 > |sigma| + 2 sigma^2.                         (S)

Condition (S) holds at the flat upstream configuration throughout the
original prior: `|theta_in| <= 25 degrees`, `n >= 1.3`. The flat-state
bound from the beam, air-distance and glass priors is
`|Q| <= 5+36 tan(25 degrees)+9 tan(arcsin(sin(25 degrees)/1.3)) < 25 mm`,
while d is at least 50 mm. Thus `|Q| < d` holds with room to spare
there. Q may be exactly zero. That is a genuine algebraic degeneracy of
this particular readout, discussed in Section 8, not an extra physical
ambiguity.

These extra regularity conditions are imposed on the slice being
inverted. Section 8 shows that the exact uniqueness statement excludes
all physical competitors with `n>1`, `|sigma|<1` and `d>0`, including
competitors with Q=0; the competitors need not separately satisfy the
regularity conditions.

Section 8 also supplies a separate primitive-polynomial inverse for
Q=0, so that state no longer needs an existence exception or a nonzero
upstream wedge for exact last-prism inversion.

No positive lower bound on |A|, |Q|, or a measurement matrix's smallest
singular value is assumed for exact inversion. Useful uniform error
bounds require such quantitative margins or measured replacements.

## 2. A polynomial with only 25 possible coefficients

Define

    N = 1 - m tau,
    R = d - m(d tau + Q),
    S = N X - Q.

The geometric relation gives `t = S/R`. Squaring the tangential Snell
equation gives the exact polynomial identity

    P(m,X) = (S + m R)^2
             - kappa^2(tau + m)^2 (R^2 + S^2) = 0.     (1)

It has degree at most four in m and two in X. Write

    P(m,X) = sum_{j=0}^4 p_j(X) m^j.

With `b = A u` and `W = 1 - a u^2`, form

    E = p_0 W^2 + p_2 b^2 W + p_4 b^4,
    O = p_1 b W + p_3 b^3,
    H(u,X) = E^2 - W O^2.                              (2)

Indeed `w^4 P(b/w,X) = E + w O`; multiplication by its w-conjugate
proves (2). The physical response satisfies `H(u,X(u)) = 0` exactly.
Squaring has added branches, which are retained in this algebraic
relation; the physical branch is selected by the observations and the
Snell guards.

H is even in u. In the variable `v = u^2` it has bidegree at most (4,4),
so its coefficient vector has only the 25 entries

    H(v,X) = sum_{i=0}^4 sum_{j=0}^4 H_ij v^i X^j.      (3)

This is a linear identification problem once the response values are
available. In particular, it is not a polynomial approximation in u.

## 3. Why the polynomial is minimal in the stated regime

This section closes the otherwise necessary generic-rank assumption.

First regard P as a polynomial in X over the rational function field
`R(m)`. Its discriminant is

    4 N^2 R^2 kappa^2(tau+m)^2 g(m),
    g(m) = 1 + m^2 - kappa^2(tau+m)^2.

The discriminant of the quadratic g is `4(n^2-1)>0`. If `kappa^2=1`,
g is a nonconstant linear polynomial instead. Consequently g is not a
square in R(m), and P is irreducible of degree two in X over R(m).

Next P(m,X) and P(-m,X) are not associates over R(m). If sigma is nonzero,
the two roots at m=0 are distinct:

    Q + d tan(theta_in),  Q - d tan(theta_in).

Association would force each analytic root near zero to be even in m.
The physical root has derivative

    X_m(0) = d (kappa-c)/c^3 + Q(sigma/kappa-sigma/c),
    c = sqrt(1-sigma^2).

This derivative is positive under `|Q|<d`. For sigma nonzero, the ratio
of the positive first derivative factor to the magnitude of the lateral
factor is

    [(kappa-c)/c^3] / |sigma/kappa-sigma/c|
       = kappa/(|sigma| c^2) > 1.

The last inequality follows from
`kappa^2 - sigma^2(1-sigma^2)^2 > n^2-1 > 0`; here
`2h-2h^2+h^3 < 1` for `0 <= h < 1`. Thus the physical root is not even.
If sigma is zero, the two slopes at zero are
`d(n-1)` and `-d(n+1)`. Their set differs from the two slopes of P(-m,X),
namely `-d(n-1)` and `d(n+1)`. This proves nonassociation also at normal
incidence.

The quadratic field extension `R(m)/R(m^2)` interchanges these two
irreducible, nonassociate factors. Their product is therefore
irreducible of degree four in X over R(m^2): any proper factor defined
over the base field would give a proper conjugation-invariant subset of
the two factors, which does not exist. The rational substitution

    m^2 = a v/(1-a v)

identifies R(m^2) with R(v).

It remains to check polynomial content introduced by clearing
denominators. The leading coefficient of P in X is

    N^2 [1-kappa^2(tau+m)^2].

At a zero of N, the polynomial becomes
`Q^2(1+m^2)^2(1-n^2)`, which is nonzero when Q is nonzero. At another
possible content zero, all coefficients can vanish only if

    R=0,  kappa(tau+m)=epsilon,  epsilon in {-1,1}.

These equations imply

    Q/d = (n^2-epsilon sigma)/(kappa(epsilon-sigma)).

Its absolute value is strictly larger than one because

    (n^2-epsilon sigma)^2-kappa^2(epsilon-sigma)^2
      = (n^2-1)(n^2-sigma^2)
        + sigma^2(1-epsilon sigma)^2 > 0.

This contradicts `|Q|<d`, so there is no finite m content. At `v=1/a`,
the cleared polynomial has value `p_4(X)^2`, with

    p_4(X) = (1-k)(d tau+Q)^2 - h X^2.

It is not the zero polynomial: if h is zero it is `(1-n^2)Q^2`, and if h
is positive its X^2 coefficient is nonzero. Therefore clearing the
denominator has not introduced a factor `1-av` either.

It follows that H is a primitive, irreducible polynomial in R[v,X] of
bidegree exactly (4,4). Its coefficient of v^4 is
`a^4 P(i,X)P(-i,X)`, which is nonzero: a zero polynomial P(i,X) would
give polynomial content, already excluded. It is the unique relation within the 25-monomial
rectangle (3), up to multiplication by a nonzero constant.

## 4. Any 33 distinct squared tilts determine that relation

Take 33 physically valid response values `(u_l,X_l)` with distinct
`v_l=u_l^2`. Form the 33 by 25 matrix

    M[l,(i,j)] = v_l^i X_l^j,  0 <= i,j <= 4.

Its exact rank is 24 under the hypotheses above. To prove this, suppose
a second polynomial J with the same monomial rectangle vanishes at all
33 points. If J is not a scalar multiple of H, irreducibility gives a
nonzero resultant `Res_X(H,J)`. Its degree in v is at most

    deg_X(H) deg_v(J) + deg_X(J) deg_v(H) <= 32.

Each observed common root makes the resultant vanish at v_l, including
points where an X-leading coefficient drops degree. A nonzero degree-32
polynomial cannot have those 33 distinct roots. Thus J is a scalar
multiple of H and the nullspace has dimension one.

This is a guaranteed finite sample count for an already available
frozen-state response. It says nothing about conditioning. Twenty-four
generic nodes also suffice, but are unnecessary for the theorem.

A convenient normalization, available everywhere in the stated regime,
is

    H_04 = (1-h)^2 > 0;  divide H by H_04.              (4)

After (4), the 24 remaining coefficients are read by linear algebra.
No search over physical parameters and no analytic continuation occurs.
The companion note `TARGETED_FINITE_SCAN_READOUT_2026_09_22.md` addresses
finite-noise coefficient bounds and the acquisition of the required
values from the actual scan.

## 5. The leading X coefficient determines the nonlinear shape

For normalized H, its leading coefficient in X factors as

    L(v) = (1-r v)^2 (1-2p v+q v^2),                  (5)

where

    r = a(1+h/k),
    p = a[1+k(1+h)/(1-h)^2],
    q = a^2[1+2k(1+h)/(1-h)^2+k^2/(1-h)^2].          (6)

Directly, before normalization, the factorization is

    [1-a(1+tau^2)v]^2
      * {[(1-h)(1-av)-k a v]^2-4h k a v(1-av)}.

Thus d and Q have disappeared from the nonlinear readout. Set

    D = p^2-q = 4a^2 k^2 h/(1-h)^4 >= 0,
    lambda_minus = p-sqrt(D),
    lambda_plus  = p+sqrt(D).

The inverse roots of L are r (double), lambda_minus and lambda_plus,
with

    lambda_minus = a[1+k/(1+|sigma|)^2],
    lambda_plus  = a[1+k/(1-|sigma|)^2].

Condition (S) implies `r < lambda_minus <= lambda_plus`. Indeed the sign
of `lambda_minus-r` is the sign of
`k-|sigma|(1+|sigma|) = n^2-|sigma|-2sigma^2`.
Therefore r is intrinsically the smallest root of the monic polynomial
`z^4 L(1/z)`. This prescription also works at h=0, when both different
roots are double. Once r is known, division in (5) gives p and q.

For stable computation, r should be read as a simple root of the
derivative, not fitted as a repeated root of the quartic. Write the
reciprocal monic quartic as

    J(z) = z^4 + b_3 z^3 + b_2 z^2 + b_1 z + b_0.

Then r is the smallest real root of the cubic

    J'(z)=4z^3+3b_3 z^2+2b_2 z+b_1,

and

    J''(r)=2(r-lambda_minus)(r-lambda_plus)>0.

Rolle's theorem places the other two critical points strictly to its
right. At normal incidence they are `(r+p)/2` and p, so the cubic root r
stays simple even when both quartic factors are double. This supplies a
locally Lipschitz coefficient readout, including at normal incidence.
With `lambda_minus-r>=g`, its root derivative at r is at least `2g^2`.
Certified cubic root isolation and a lower bound for J'' on the isolated
interval turn this into an explicit error enclosure.

For nonzero incidence there is also a rational cross-check.
Its degree-one subresultant with its derivative has coefficients

    L_1 = 6 b_3^3 b_1 - 2 b_3^2 b_2^2 + 12 b_3^2 b_0
          - 28 b_3 b_2 b_1 + 8 b_2^3 - 32 b_2 b_0 + 36 b_1^2,
    L_0 = 9 b_3^3 b_0 - b_3^2 b_2 b_1 - 32 b_3 b_2 b_0
          - 3 b_3 b_1^2 + 4 b_2^2 b_1 + 48 b_1 b_0.

On the physical factorization (5), direct substitution gives

    L_1 z+L_0 = -8D(2pr-q-r^2)^2 (z-r).

Consequently, for h>0 and separated factors,

    r=-L_0/L_1,  p=-b_3/2-r,  q=b_2-r^2-4rp.        (6a)

These are rational functions of the coefficients. Their interval
denominators supply a directly checkable finite-noise bound. At h=0 both
subresultant coefficients vanish; use the two separated double factors
in (5) and formula (11). If an interval for L_1 contains zero, retain
factor enclosures rather than dividing.

The following scalar inverse is global on the physical range; a large
elimination in several variables is unnecessary. For `D>=0`, define

    V(x) = q-2px+x^2 = (p-x)^2-D,
    Rcal(x) = x + x^2 D/[2 V(x)(p-x+sqrt(V(x)))],
    0 < x < lambda_minus.                            (7)

Then a is the unique solution of

    Rcal(a) = r.                                     (8)

Proof of the identity. From (6),

    sqrt(V(a)) = a k/(1-h),
    p-a-sqrt(V(a)) = 2a k h/(1-h)^2,
    r-a = a h/k.

Hence

    p-a = sqrt(V(a)) + 2(r-a)V(a)/a^2.               (9)

Rationalizing `p-a-sqrt(V(a))` in (9) gives (7)-(8).

Proof of uniqueness. Throughout the interval in (7), x^2 increases
strictly, while both positive factors V(x) and
`p-x+sqrt(V(x))` decrease strictly. Thus `Rcal'(x)>1` when D>0.
For D>0 its limits at the two endpoints are zero and positive infinity. Equation
(8) consequently has exactly one solution, and it lies below r.
When D=0, the same formula is simply `Rcal(x)=x` on `(0,p)`;
the separated physical regime has `r<p`, so its unique solution is
a=r. Thus the scalar readout remains regular at normal incidence.

The remaining parameters are explicit. Put

    z = (r-a)sqrt(V(a))/a^2,
    h = z/(1+z),
    k = (1-h)sqrt(V(a))/a,
    n = sqrt(k+h),  |A| = sqrt(a).                   (10)

Here z equals `h/(1-h)`. An equivalent index formula is
`k=(p-a)(1-h)^2/[a(1+h)]`. Both formulas stay regular at h=0;
the alternative `k=a h/(r-a)` must not be used there.

At normal incidence, D=0, set

    a=r,  h=0,  k=p/r-1.                            (11)

These are automatic specializations of the same inversion in the separated
regime `r<lambda_minus`. For exact algebraic computation, equation (9)
can instead be squared once to give the quintic

    [(p-a)a^2-2(r-a)V(a)]^2-a^4 V(a)=0.              (12)

The unsquared equation and `0<a<lambda_minus` select its unique physical
root. Equation (12) is optional: interval bisection of the strictly
monotone function (7) is simpler.

## 6. Incidence sign, distance and lateral coordinate, uniformly

The constant-v part of normalized H is especially simple:

    H(0,X) = [(X-Q)^2-B]^2,
    B = d^2 h/(1-h).                                (13)

Consequently

    Q = -H_03/4,
    B = (6Q^2-H_02)/2.

When h>0, one simple readout is

    d = sqrt(B(1-h)/h),
    sign(sigma) = sign(X(0)-Q),
    sigma = sign(X(0)-Q) sqrt(h).                    (14)

The observed zero-tilt value is `X(0)=Q+d tan(theta_in)`, proving its sign
rule. The following coefficient formulas are stronger: they work at and
near normal incidence, and need no additional zero-tilt value,
derivative, or sign decision.

Shift the polynomial variable by its recovered Q: `x=X-Q`, and let

    C_3 = [v x^3] H(v,x+Q),
    C_2 = [v x^2] H(v,x+Q).

These are explicit linear combinations of the coefficients at i=1 with
known powers of Q. Put

    U = {C_3(1-h)^2/(4a)
         + Q(1-h)[1+(1-h)h/k]}/(2k),

    G = k(1+2h)+1-3h+4h^2-2h^2(1-h)/k,

    d^2 = {-C_2(1-h)^2/(2a)
            - 2 Q U(h^2-2k-1)
            - Q^2(h/k)(1-h)(1+k-h)}/G,

    d = positive sqrt(d^2),  sigma = sqrt(k) U/d.    (15)

Expanding (2) at v=0 proves `U=d tau`, the d^2 identity, and the signed
sigma identity. The identities were also checked independently by
symbolic substitution. G is strictly positive on the entire physical
index/incidence domain: it is increasing in k, and `k=n^2-h>1-h` gives

    G(k,h)>G(1-h,h)=2(1-h)>0.

Thus (15) is regular at h=0, where U=0 and

    d^2 = -[v(X-Q)^2]H/[2a(1+k)].

The positive distance root removes the mirror branch. The same formula
supplies the incidence sign, so the square-root loss from independently
estimating |sigma| is unnecessary here. The sign of A still belongs to
the rotor/phase convention because H is even in u.

An optional alternative distance readout uses two measured values.
Let `T=tan(theta_in)` and `ell(u)=(1-m t(u))/(1-m tau)`. Then

    d = [X(u)-X(0)ell(u)]/[t(u)-T ell(u)],
    Q = X(0)-d T.                                   (16)

Its denominator has derivative at zero
`A[t_m(0)-T(tau-T)]`, which is nonzero because
`t_m(0)>0` and `T(tau-T)<=0`. Thus sufficiently small nonzero tilts always
give an invertible two by two readout; its actual determinant supplies
the explicit conditioning constant. If the sign of sigma is not yet
resolved by noisy data, retain both signs and apply (16) and the
remaining observed values with their deterministic error bounds.
Formula (15) itself needs neither that branch split nor an extra value.

The entering ray is then recovered exactly as in the existing layer
stripping: its direction is theta_in and its entry position is
`Q-3 tau` on this axis. Both axes must return the same A, n and d.

## 7. Explicit error control: what is now finite, and what can diverge

The independent control in `experiments/last_prism_conditioning_control.py`
and `experiments/results/last_prism_implicit_2026_09_22/conditioning.json`
uses the exactly specified regular instance
`A=1/5`, `sigma=3/13`, `n=sqrt(409)/13`, `d=100`, `Q=2`.
Eighty- and 110-digit calculations agree to 24 reported digits. Even
with a Chebyshev basis, centered/scaled output and normalized columns,
the smallest nonzero singular value of the 25-column readout is
approximately `7.32117e-34` at 33 positive nodes and `7.58588e-27` at
66 signed nodes. The latter has data-to-normalized-coefficient infinity
gain approximately `8.62693e25`.

Those constants cannot support the intended `1e-5` allowance. They do
not imply a comparable physical ambiguity: on the same 66-node case
the five-parameter physical map has range/output-normalized condition
number approximately `8.27e4`, while the unrestricted coefficient map's
reported normalized condition number is approximately `3.2057e26`.
These are condition numbers under the stated separate normalizations;
their singular values must not be compared as if they had identical
units. The failed route is recovery of every unconstrained polynomial
coefficient. Whether the five-dimensional physical constraints yield a
useful global bound remains open. The formulas below give explicit
conditional enclosures, not evidence that their constants are useful.

The inverse has four finite operations: a normalized linear solve,
factoring a quartic with a distinguished double root, monotone scalar
inversion, and explicit square roots/linear solves. Each accepts interval
input. The scalar equation no longer requires a compactness argument to
bound its inverse: `Rcal'(a)>=1`, so error in r alone changes a by at most
that error when p and q are fixed.

There is also a direct interval implementation. The equivalent formula

    Rcal(a;p,q)=a+(a^2/2)[(p-a)/V-1/sqrt(V)]

has

    Rcal_p=(a^2/2)[1/V+2a(p-a)/V^2-a/V^(3/2)]>0,
    Rcal_q=(a^2/2)[-(p-a)/V^2+1/(2V^(3/2))]<0.

The signs follow from `p-a>sqrt(V)>0`. Thus a increases with r and q
and decreases with p. For coefficient intervals on a common admissible
domain, its lower endpoint is enclosed by the monotone solve at
`(r_low,p_high,q_low)` and its upper endpoint by the solve at
`(r_high,p_low,q_high)`. The corner domains must themselves satisfy
`p^2>=q>0` and contain the same allowable a interval. If they do not,
retain the coupled coefficient constraints or subdivide; inadmissible
corners must not be treated as physical data.

For joint changes of r,p,q, differentiate the explicit expression (7).
On any certified region with

    0<a_min<=a<=a_max,
    0<=D<=D_max,
    lambda_minus-r>=g>0,

the factors V and `p-a+sqrt(V)` are at least g^2 and g, respectively,
throughout `0<a<=r`. Therefore the derivatives with respect to p and q
are bounded by explicit rational expressions in these constants. For
example, if `|p|<=p_max`, valid coarse bounds are

    |Rcal_p| <= (a_max^2/2)
      [2p_max/g^3 + D_max(2a_max/g^5+(1+a_max/g)/g^4)],
    |Rcal_q| <= (a_max^2/2)[1/g^3+3D_max/(2g^5)].

Together with `Rcal_a>=1`, these give a Lipschitz estimate for a along
any connecting parameter path that stays in the declared region.
Interval evaluation of (7) usually gives substantially better bounds.
Formulas (10), (13) and (16) then give their own explicit interval
enclosures. No statistical interpretation is involved.

The preferred r readout isolates the smallest real root of the cubic
J'. If an interval I contains that root for every compatible coefficient
vector and `J''>=mu>0` throughout I and the coefficient box, a uniform
evaluation error epsilon in J' gives root error at most epsilon/mu by
the mean value theorem. Sign changes at I's ends and cubic root counts
certify that it is the required root. At exact physical coefficients
`J''(r)>=2g^2`, including h=0, so sufficiently small explicit coefficient
boxes admit such a certification. This is a Lipschitz readout on the
physical coefficient family despite the root's multiplicity in J.
For h>0, the rational formula (6a) is an alternative wherever L_1 is
bounded away from zero. These are conditional coefficient enclosures,
not a claim that the coefficients have already been tightly bounded
from the actual scan.

Signed incidence and distance have the regular readout (15), including
h=0. Near A=0, Q=0, grazing/TIR boundaries, or a poorly conditioned
33-value matrix, useful constants can diverge. The method must retain
the compatible intervals and signs if the input precision does not
resolve them. An exact inverse is not by itself a useful 0.001 guarantee.

## 8. Competitor coverage and direct treatment of Q=0

The 33-value uniqueness theorem does not need to restrict competitors
to the regular regime of Section 1. Every physical competitor has the
constructed relation (2) in the same 25-monomial rectangle and a
nonzero normalizing coefficient `(1-h)^2`. If it matches all 33 values,
the rank theorem forces its normalized H to equal the truth's H.

For h>0 truth, the leading coefficient has one double root and two
different simple roots. Thus a competitor cannot have h=0 (two double
roots) or a factor collision (a triple root), and its distinguished r
is the same double root. It has the same p and q. The strictly monotone
inverse (7) is unique for any positive r; it does not require (S) for
the competitor, since its physical a is always below lambda_minus.
Hence its a,h,k agree. Formula (15) then gives the same signed sigma,
d and Q. For h=0 truth, the two-double-root pattern forces competitor
h=0 as well; `n>1` identifies the smaller inverse root as a, and (11)
and (15) again give equality. A competitor with A=0 has constant leading
coefficient and cannot match. A competitor with Q=0 has a nontrivial
content factor and cannot equal the primitive truth polynomial. Thus
the exact slice result supplies global exclusion within the physical
one-prism model, with regularity required only of the observed slice.

### 8.1 The Q=0 primitive relation has an explicit inverse too

When Q=0, divide the constructed H by its content `(1-rv)^2`. The
resulting normalized primitive polynomial F has bidegree (2,4). It is
the norm of the angular relation

    P_ang(m,X)=(X+m d)^2-k(tau+m)^2(d^2+X^2).

The same nonsquare discriminant and m-reflection argument as Section 3
prove irreducibility. There is no remaining content: at a zero of its
X-leading coefficient, its X-linear coefficient `2md` is nonzero
because `|sigma|<1`; the coefficient at m=infinity is
`d^2(1-k)-kX^2`, not the zero polynomial. Thus F is exactly the minimal
relation, normalized by `F_04=1`.

Seventeen values at distinct squared tilts determine F if Q=0 is already
known: any two relations of bidegree at most (2,4) have a resultant of
v degree at most 16 unless they share a factor. The corresponding
17-by-15 monomial matrix therefore has rank 14. For a uniform protocol
with Q initially unknown, the same 33 values used above suffice: a
regular Q!=0 truth cannot satisfy a nonzero (2,4) relation at 33 points,
since its resultant with H has degree at most 24. The 15-column matrix
then has full rank. This distinguishes the two cases exactly.

The parameters of a Q=0 slice can all be recovered from F, even when
A,n,d were not previously known. Set

    B=-F_02/2=d^2 h/(1-h),
    p=-F_14/2,  q=F_24,  C_j=F_1j.

The leading coefficient remains `1-2pv+qv^2`, with p,q as in (6).
Direct expansion of the angular norm gives

    C_1=d^2 C_3,
    C_2=-2p d^2+C_0/d^2.                            (20)

At nonzero incidence C_3 is nonzero, so `Y=d^2=C_1/C_3`.
At normal incidence C_3=0 and h=0, so `Y=-C_2/(2p)`.
For a readout that remains regular near normal incidence in regime (S),
Y is the larger positive root of

    2p Y^2+C_2 Y-C_0=0.                             (21)

The ratio of the other root to the physical d^2 is

    h(1+n^2)/[(1-h)^2+k(1+h)] < 1.

The inequality follows from `k+1-3h>0`, which is implied by (S), since
`k>|sigma|+h` and `1+sqrt(h)-2h>0` for h<1. At h=0 the other root is
zero, so the positive root stays simple.

Now `h=B/(Y+B)`. If h>0, put

    b=ak=sqrt(p^2-q)(1-h)^2/(2sqrt(h)),
    a=p-b(1+h)/(1-h)^2,  k=b/a,
    d=sqrt(Y),  sigma=C_3(1-h)^2/(8a sqrt(k) d).      (22)

If h=0 instead, put

    z=sqrt(F_20)/Y=a(k-1),
    a=(p-z)/2,  k=(p+z)/(p-z),
    d=sqrt(Y),  sigma=0.                            (23)

Here k=n^2>1 selects the displayed positive z and removes the index
reciprocity branch. In both cases n=sqrt(k+h), the sign of A comes from
the established rotor convention, and the entering lateral coordinate
is `-3 sigma/sqrt(k)`. Formulas (20)-(23) were checked symbolically.

There is also a coefficient inverse without division by sqrt(h), valid
uniformly through normal incidence in the flat-prior regime. After the
larger distance root (21), put

    e=F_20/Y^2,  L=1-h+2h^2.

The identity `q-e=4a^2(k-h)/(1-h)^2` gives

    L a^2-p(1-h)^2 a
          +(q-e)(1+h)(1-h)^2/4=0.                  (24)

The physical a is the smaller positive root whenever
`(1+h)(k-h)>L`: the other root divided by a is exactly
`(1+h)(k-h)/L`. This condition holds throughout
`0<=h<=1/5`, `k>=149/100`, a region containing the flat prior and the
small shifts below. Then

    k=(p/a-1)(1-h)^2/(1+h),
    sigma=C_3(1-h)^2/(8a sqrt(k) sqrt(Y)).

Both quadratic roots are simple in this declared regime, including
h=0. Thus this branch of the physical inverse does not introduce a
normal-incidence singularity; the coefficient matrix can still be
poorly conditioned. Outside this regime retain (22)-(23), or verify
the actual root-ordering inequality before using (24).
Equation (24), its other-root ratio and the signed-incidence formula
were independently verified by exact symbolic substitution.

Once global A,n,d have already been recovered, a Q=0 target state's
incoming ray is particularly simple: `h=B/(d^2+B)`, `k=n^2-h`, and the
same C_3 formula gives signed sigma. There is no appeal to continuity
through the Q=0 state and no need to repeat the unknown-shape inversion.

For completeness, exact uniqueness also covers competitors not declared
to have Q=0. At 25 distinct squared tilts, the resultant of the truth's
(2,4) F and any competitor's universal (4,4) H has degree at most 24.
Agreement forces F to divide H. Since their X degrees are both four,
`H=J(v)F`; their normalizations give `J(0)=1`. The coefficient at
`v^0 X^3` is therefore zero, and its universal formula `-4Q` forces the
competitor's Q to be zero too. Its primitive relation is the same F.
If C_3 is nonzero, (20) forces the same d^2 for every competitor,
independent of (S); if C_3 is zero, it forces zero incidence, and the
normal formulas apply. Equations (22)-(23) then give identical physical
parameters. Consequently **33 slice values suffice in both the Q=0 and
Q!=0 truth cases**, with their respective matrix rank and inverse
formulas. No upstream shift is needed for this exact conclusion.

### 8.2 Optional finite shifts to use only the full 25-coefficient chart

Q=0 remains an algebraic exception to the full 25-coefficient readout at a
particular fixed upstream state. Then P has the factor `(1-m tau)^2` and H has the factor
`[1-a(1+tau^2)v]^2` as polynomial content. The primitive relation has
lower v-degree; the monomial matrix therefore has a larger nullspace.
The argument must not reconstruct the discarded factor from that
matrix. For a nonzero middle wedge, a fixed finite protocol guarantees
an upstream state with Q nonzero, without a parameter search or a
nonzero beam-offset assumption.

Keep rotor 1 flat. At zero tilt of rotor 3, vary rotor 2 through its
normalized tilt u_2. The last-prism lateral coordinate has the form

    Q_3(u_2) = Q_2(1-m_2 t_2)/(1-m_2 tau_2)
                 + g t_2 + 3 t_2/sqrt(n_3^2+(n_3^2-1)t_2^2).       (17)

The first two terms belong to the angular function field
`E=R(t_2,sqrt(1+t_2^2))`. The last plate radical is nonsquare in E:
its two simple zeros in t_2 differ from the circle branch values
`t_2=+/-i`. Thus its reciprocal times the nonzero function t_2 does not
belong to E, and Q_3 cannot be identically zero or constant. This argument
requires only `A_2!=0` and `n_3>1`; it does not use a lever-arm dominance
assumption for the short distance g.

The unconditional one-plate elimination in
`CHAIN_POSITION_ALGEBRAIC_2026_09_22.md`, Section 5, gives a nonzero
polynomial relation in `(v_2,Q_3)`, `v_2=u_2^2`, with v_2 degree at most
12. Its primitive irreducible factor F describing the observed branch
has that same degree bound. Moreover `F(v_2,0)` is not the zero
polynomial: otherwise X divides F, irreducibility forces F to be a
multiple of X, and the branch Q_3 would be identically zero. Consequently
Q_3 can vanish at no more than 12 distinct squared tilts. **Any 13
distinct squared tilts in a guarded interval therefore contain a state
with Q_3 nonzero.** This first statement labels the physical middle
prism; the protocol for unknown upstream order is given below.

An explicit common interval is available throughout the original prior.
Choose the fixed states

    u_2=j/1300,  j=1,...,13.                         (18)

They all lie in `(0,0.01]`. The prior gives
`|A_2|<0.31`, `|sigma_beam|<0.423`, `kappa_2<=1.8` and
`|tau_2|<0.35`. Hence

    |s_2|<0.0031,  |m_2|<0.0032,
    |sin c_2|<0.423+1.8(0.0031)=0.42858,
    |sigma_3|=|sin(theta_out,2)|<0.42858+0.0031<0.432,
    |t_2|<0.49,  |tau_3|<0.36.

These conservative decimal bounds are strict rational inequalities;
the elementary prior bounds `sin(25 degrees)<0.423` and
`sin(18 degrees)<0.31` suffice. In particular, (S) has the explicit margin

    n_3^2-|sigma_3|-2sigma_3^2
      >1.69-0.432-2(0.432)^2>0.884.

Using the flat middle-prism bound `|Q_2|<25` and `g<=15` in (17) gives

    |Q_3| < 25(1+0.0032*0.49)/(1-0.0032*0.35)
                +15*0.49+3*0.36 < 34 < d_min=50.     (19)

The small middle-tilt states are TIR-free and have positive axial ray
directions by the same displayed sine bounds. At each of the 13 states,
the 33 required last-prism values may, for a fully explicit exact
protocol, be taken at `u_3=l/3300`, `l=1,...,33`. They too lie in
`(0,0.01]`, and their last-exit Snell sine is less than
`0.432+1.8(0.0031)<0.438`. The exit-plane denominator exceeds
`1-0.0032*0.36`, and the remaining distance exceeds
`50-0.0032*34/(1-0.0032*0.36)>49.89`. Thus these values stay on the
guarded branch. Their squared tilts are distinct.

At least one of the 13 resulting 33-by-25 matrices has exact rank 24
and yields the inverse proved above. A Q=0 state has a lower-degree
primitive relation and a larger nullspace; exact rank distinguishes it.
If only the last label has been identified and the two upstream labels
are not yet ordered, perform (18) separately for **each** upstream label,
keeping the other one flat. This gives 26 candidate upstream states,
one 13-state group of which is exactly the physical-middle construction
proved above. It avoids presuming the ordering that layer stripping is
supposed to recover.

The other group is safe too. Its Q_3 formula has two flat-plate terms
and the air coefficient 2g instead of g, giving the conservative bound

    |Q_3| < 25(1+0.0032*0.49)/(1-0.0032*0.35)
                 +30*0.49+6*0.36 < 42 < 50.

The same incidence bounds apply because the flat middle prism preserves
direction. At the small last tilts above the remaining distance is then
greater than `50-0.0032*42/(1-0.0032*0.36)>49.86`. Thus both groups are
guarded, and at least one of the 26 matrices has rank 24. No choice of
which upstream label is middle is required to find that matrix.

This finite protocol eliminates the Q=0 **existence** exception for a
nonzero middle wedge. It does not give a useful uniform lower bound on
|Q_3| or on the matrix's singular value. The chosen very small tilt
interval is deliberately a conservative exact construction and may be
poorly conditioned. Deterministic finite-noise work must use the measured
matrix bounds, and may use a larger certified tilt interval when useful.

At h=0 and Q nonzero the full polynomial stays primitive and irreducible;
normal incidence is handled by (11) and (15). It is not an exception
to the theorem. Outside condition (S), the quartic factorization still
holds, and r is the repeated factor when h>0 unless factors collide, but
the simple smallest-root prescription and its displayed separation
bound should not be used without checking the actual ordering.

The result establishes a finite, constructive, globally unique inverse
for one guarded last-prism slice in the stated regime, including Q=0
through (20)-(23). The finite upstream-shift protocol is an optional way
to use a single coefficient chart. It removes the
old seven-variable/two-axis algebraic obstacle for that slice: one axis
and any 33 exact values at distinct squared tilts suffice. Its conditioning
is expressed through concrete matrices and low-degree formulas.

What remains for T5 is material: bind those required frozen-state values
to the actual finite noisy scan with certified error; propagate rotor
uncertainty; cover the competitors and exceptional/boundary states
outside the declared regime; and show that the resulting constants meet
the native 0.001 target where possible. This note supplies the previously
missing last-prism algebraic inverse. It does not claim those further
obligations have been met.
