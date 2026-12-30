> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/G3_global_order_curvature.md)

# G3. Global physical-order separation at arbitrary incidence

2026-09-29. **Computer-assisted theorem.** This note gives an explicit
positive separation from every freely changed wrong-order native
two-prism specification. Both beam angles and both offsets may be
arbitrary in their native intervals. The truth needs nonzero wedges.

The input is a rotor-labelled torus response, or a bound on its small
flat-state neighborhood. This does not prove that every competitor
of a finite moving record admits that reconstruction. No optical
record, forward-model sample, or recovery experiment is used here.

## 1. Observable coefficients and statement

On one axis expand the response in the normalized tilts u1,u2 at zero.
Write L1,L2 for its linear coefficients and Cij for [u1^i u2^j]G.
Define the polynomial expression

    J=L1 C12-L2 C21,
    W=J L1 L2-C11(L1^2 C02-L2^2 C20),
    S=W L1 L2.                                     (G3.1)

**Theorem G3.1.** In the native two-prism prior, S has the sign of
physical order: positive for label 1 followed by label 2, negative
for label 2 followed by label 1. It vanishes if a wedge vanishes.
For |A1|,|A2|>=a0>0,

    |S| >= 2 a0^8.                                 (G3.2)

The inequality uses the native distances measured in the model's
position units. It is a bound on this specified coefficient
expression, not a dimensionless comparison of differently scaled
data. Its proof combines the exact identities in sections 2 and 3
with the interval proof of one rational inequality in section 4.

Since exchanging the two labels negates S, (G3.2) separates an order
from every other shape in the opposite order. There is no matching
of wedge sizes, glass indices, distances or beam parameters between
the two specifications.

## 2. Coordinate correction and reduction to one rational inequality

The correction involving C11,C20,C02 removes the dependence on how
the first outgoing direction is parametrized. More precisely, under
independent changes of input coordinates whose derivatives at the
base point are a and b, W changes by the factor a^3 b^3. Terms
involving their second derivatives cancel. This follows by the
chain rule. For example, changing only the first coordinate with
linear coefficient a and quadratic coefficient c gives

    L1 -> a L1, C20 -> c L1+a^2 C20,
    C11 -> a C11, C12 -> a C12,
    C21 -> c C11+a^2 C21.

Substitution into (G3.1) gives W -> a^3 W identically. The second
coordinate follows by exchange of labels. This polynomial identity
is verified symbolically in EG_global_symbolic.py.

Use the tangent x of the ray leaving the first prism as its local
coordinate, and the last face tangent m as the second coordinate.
At flat tilts x=T=tan(beta). Write the last response as

    G(x,m)=Q(x) ell(x,m)+d t(x,m),
    Q(x)=P_entry,2(x)+3 tau2(x).

Put q=Q(T)/d, v=Q'(T)/d, w=Q''(T)/d. For the last prism define

    h=sqrt(n2^2+(n2^2-1)T^2)-1, H=1+T^2,
    tau=T/(h+1),
    b=H h, c=H T h(3h+2)/2,
    e=tau-T, ell2=-h[H+T^2/(h+1)^2].

Here b,c are the first two coefficients of t in m, and e,ell2 are
the corresponding coefficients of ell. Primes below mean derivative
with respect to x, evaluated at x=T, with n2 fixed. They are
rational functions because

    h'=h(h+2)T/[(h+1)H],
    n2^2=[(h+1)^2+T^2]/H,
    tau'=n2^2/(h+1)^3,
    tau''=-3 n2^2(n2^2-1)T/(h+1)^5.

Set

    K=q e+b, E=q ell2+c,
    K1=v e+q e'+b',
    E1=v ell2+q ell2'+c',
    K2=w e+2v e'+q e''+b''.

The normalized response G/d has coefficients

    L1=1+v, L2=K, C20=w/2, C02=E,
    C11=K1, C12=E1, C21=K2/2.

Consequently its corrected expression is

    h^2 R=[(1+v)E1-K K2/2](1+v)K
                    -K1[(1+v)^2 E-K^2 w/2].         (G3.3)

Section 4 proves the uniform inequality R>1/100000 on a box
containing every native specification.

## 3. Upstream position, with shared geometry retained

All three quantities q,v,w in (G3.3) have explicit expressions in
the actual hardware; they are not independent interval variables.
Let

    f=sqrt(n1^2+(n1^2-1)T^2)-1, r=1/d,
    q1=r[p+(6+3/(f+1))T].

The chain transfer and its first two derivatives give

    q=q1+r g T+3r tau,
    v=r g+3r tau'-q1 T/[(f+1)H],
    w=q1[-2+T^2(f+2)(f-1)/(f+1)^2]/(f H^2)
                                              +3r tau''.       (G3.4)

For verification, at fixed first incident tangent T the first
outgoing tangent has sine-tilt coefficients

    a=H f, a2=H T f(3f+2)/2,

and the first geometric factor has coefficients

    e1=-T f/(f+1), e2=-f[H+T^2/(f+1)^2].

Parametrizing its exit position by the outgoing tangent therefore
gives derivative g+Q1 e1/a and second derivative
2Q1(e2/a^2-e1 a2/a^3). The latter simplifies to the q1 term in
(G3.4). The downstream plate supplies 3 tau,3 tau',3 tau''.
These identities are checked exactly in EG_global_symbolic.py.

The same r multiplies g, p and every thickness term. Replacing
g/d and p/d by unrelated intervals weakens the proof substantially;
the final checker preserves their common distance throughout.

## 4. The computer-assisted inequality

**Lemma G3.2 (validated interval proof).** Substitute (G3.4) into
(G3.3). On the rectangular domain

    0<=T<=1/2, 3/10<=f,h<=1,
    1/200<=r<=1/50, 2<=g<=15, -5<=p<=5,

the resulting rational function satisfies

    R>1/100000.                                    (G3.5)

Every native specification with nonnegative T lies in this domain:
f,h>=3/10 and f,h<sqrt(3.8)-1<1. The reflection
(T,p)->(-T,-p) leaves R unchanged, as follows either from the ray
reflection or directly from (G3.3),(G3.4). Thus the lemma covers
both signs of incidence. No conic constraint tying f,h to native
indices is needed in the interval proof; the box is an enlargement.

The reproducer is

    python experiments/p2_theory_2026_09_28/G_general_orientation_interval.py --bernstein --max-boxes 50000

The completed run returned the outward lower bound
0.000015231554579386929, which exceeds the rational floor 1/100000.
The program checks the rational comparison before reporting that
floor. A work limit reached with pending boxes returns INCONCLUSIVE,
never PROVED.

Proof method. For a box in T,f,h, retain exact polynomial dependence
on the three unit-cube variables parametrizing r,g,p. Their power
coefficients are enclosing intervals. Convert to tensor Bernstein
coefficients using the nonnegative rational weights
binom(i,k)/binom(n,k). A polynomial's range on the unit cube is
contained in the convex hull of those coefficients. De Casteljau
subdivision at one half refines this bound without discarding any
geometry. If positivity is not yet established, subdivide T,f,h
and repeat. Every subdivision replaces a closed box by two closed
boxes with exactly the same union. Success requires exhausting the
entire covering, and the reported lower bound is the minimum over
all accepted parts.

Arithmetic contract. Each binary64 addition, subtraction,
multiplication and division is correctly rounded; nextafter then
rounds its interval endpoints outwards. Rational domain endpoints
and Bernstein weights are enclosed on conversion. There is no
libm, trigonometric, square-root or BLAS call in the inequality
evaluation. This is a deterministic computer-assisted proof under
the stated IEEE arithmetic contract, not a statistical or sampled
test of the inequality.

## 5. Proof of the physical sign and margin

Let a=H f be the first outgoing tangent's derivative in its sine
tilt. The input-coordinate derivatives from (u1,u2) to (x,m) are
A1 a and A2. Therefore section 2 and (G3.5) give

    W=d^4 (A1 a)^3 A2^3 h^2 R,
    L1=d A1 a(1+v), L2=d A2 K,
    W/(L1 L2)
      =d^2 A1^2 A2^2 a^2 h^2 R/[(1+v)K].            (G3.6)

The denominator has a uniform positive sign. The native flat-state
bound is |Q(T)|<17, hence |q|<17/50. Also |Q1|<10,
tau'<=1/n2<=10/13 and |T|<=1/2. Formula (G3.4) yields

    9/10<1+v<3/2,
    K=h[1+T^2-q T/(h+1)], 1/4<K<7/5.

For instance, K>=h[1-(17/50)(5/13)]>=339/1300>1/4.
The bound v>=-1/13 proves the lower inequality for 1+v; its upper
bound follows from 3/10+3/(50)(10/13)+1/13<1/2.

Since a,h>=3/10, d>=50 and R>1/100000, (G3.6) implies

    W/(L1 L2)>[9/100000] a0^4,
    |L1|,|L2|>=(25/2) a0.

It follows that

    S=[W/(L1 L2)](L1 L2)^2
       >[3515625/1600000]a0^8 >2 a0^8.

All wedge signs are allowed: their powers in S are even. If a
wedge is zero the coefficient expression itself is zero, without
using the quotients in (G3.6). Exchanging physical order exchanges
the labels in (G3.1) and negates S. This proves Theorem G3.1.

## 6. Explicit free-shape response separation

**Theorem G3.3.** Suppose the truth has native hardware and
|A1|,|A2|>=a0. Let G' be any opposite-order native response,
with arbitrary wedges, indices, distances, incidence and offsets.
Define

    B=204800, C=16384^3,
    mG(a0)=min(1,[a0^8/(24 B^5 C)]^2).              (G3.7)

Then their distance on the real torus, whenever both responses are
defined there, is strictly greater than mG(a0). In fact the same
conclusion holds for the sup distance on [-1/16,1/16]^2 in normalized
tilts, where every native response is defined. Thus this exclusion
does not require whole-torus branch guards on the competitor.

Proof. G2, section 2, proves |G|<400 on the complex bidisk of radius
1/8 uniformly for all native hardware and beam parameters. Cauchy's
inequality gives absolute coefficient bounds B for every coefficient
in (G3.1). If the real small-square response distance is epsilon<=1,
G2's Markov argument gives, for all these coefficients, difference
at most

    w3=epsilon[16(16+log_2(1/epsilon))^2]^3.

The polynomial S is the sum of the four degree-six monomials

    L1^3 L2^2 C12 - L1^2 L2^3 C21
      -C11 L1^3 L2 C02 +C11 L1 L2^3 C20.

Telescoping each product therefore gives
|S(G)-S(G')|<=24 B^5 w3. By G2, section 5,
w3<=C sqrt(epsilon). If epsilon<=mG(a0), this difference is at
most a0^8. But the truth and the opposite order have signs giving
|S(G)-S(G')|>=2a0^8. This contradiction proves the assertion,
including the endpoint. The case of zero response distance follows
by applying the same bound at epsilon=mG(a0). QED.

G2's normal-incidence margin is stronger on its smaller truth
stratum. Equation (G3.7) is a conservative universal sufficient
bound; it is not an estimate of the actual physical separation.
It does not establish a useful measurement allowance. To use it
after the existing reconstruction, one needs the justified pairwise
torus error 2 eps_G^rot<mG(a0), including rotor uncertainty.

## 7. What this resolves

The freely changed wrong-order separation required by G is now
explicit for arbitrary native beam incidence and offset, subject
to its rotor-labelled function input. This is stronger in scope
than G's same-shape margin and its compactness argument, and extends
G2's centered-normal truth result.

This note alone does not provide the general last-prism inverse or
full-prior finite-record rotor recovery. E4 and L--N now supply those
interfaces and the explicitly longer-record native 0.001 theorem.
O gives the finite-invariant description of resonant fibers and
short-record obstructions. The fixed-200 T5 criterion remains separate.
