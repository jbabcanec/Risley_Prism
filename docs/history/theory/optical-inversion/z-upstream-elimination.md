> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Z_upstream_elimination.md)

# Z. A scalar polynomial for the two upstream glasses and gap

2026-10-01. Exact algebra in the coupled-jet coordinates of
[Y](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Y_global_quartic_shape.md). This replaces the computation in Y's second
three-variable inverse by scalar polynomial equations. Global admissible
uniqueness still uses Y's proved uniform derivative inequality. It does not
replace the first last-prism inverse, provide the jets from a time record,
or improve the fixed input-error allowance.

## 1. Statement and inputs

**Theorem Z1 (scalar upstream elimination).** Assume the domain and exact
compatible coupled-jet data of Y. After Y has recovered the last context
`(F3,T,q,d)` and the observables `R1,R2,Wobs`, the remaining unknowns
`F1,F2,g` can be recovered as follows.

* If `T != 0`, solve one polynomial of degree exactly 20 in
  `v=1/(F2+1)`, with leading coefficient `729 T^22`, and restore the other
  unknowns rationally on its regular branch. Exceptional branches require
  at most two values of v, followed by quadratic equations in
  `u=1/(F1+1)`.
* If `T=0`, the gap and second glass are explicit, and the first glass is
  given by one positive square root.

Retain solutions in Y's original box and check the original three
equations. Exactly one retained solution exists for compatible input.
Every coefficient in the equations below is rational in the stated
context and observables. No fit to optical samples or optimization is
part of this reduction.

The polynomial degree describes exact algebraic complexity. It is not a
conditioning bound. In particular, its leading coefficient tends to zero
rapidly as T approaches zero. Y's contractions remain preferable for
stable evaluation near such a degeneration.

## 2. Eliminate the gap and one glass from the linear response

All symbols in this section denote known quantities except u,v,g. Put

    H = 1+T^2,  w=1/(F3+1),
    p3 = (w+T^2 w^3)/H,
    c = q-3Tw,
    h = R2-d-3p3,  ell = R1-d-3p3,
    R = R1,  W = Wobs.

The physical reciprocal-glass interval is

    I = [1000/1401,10/13].

Define polynomials in v:

    D = H+T^2 v,
    G = Hh+Tvc,
    E = H(c-2Th)-(cT^2+3TH)v-3T^3 v^2,
    A = T E,
    B = H ell D-2H G-3(v+T^2 v^3)D.                     (Z1)

**Lemma Z2.** On the physical domain, Y's two linear-response equations
are equivalent to

    g = G/D,                 A u+B=0.                 (Z2)

Moreover, `D>0` and the incoming reference position for prism 1 is
`Q1=E/D`.

**Proof.** Y gives

    h = g-Tv(c-gT)/H,
    ell = 2g+3(v+T^2v^3)/H-Tu(c-2gT-3Tv)/H.

Solve the first equation for g. Since H is positive and v is positive,
its denominator D is positive. Substitution into the second equation,
followed by multiplication by HD, gives (Z2). Expanding
`D(c-2gT-3Tv)` gives E. No equation was squared. QED.

## 3. The cubic observable has a quintic numerator of special form

Define two polynomials encoding the plate derivatives:

    alpha(v) = -3T v(1-v^2)(1+T^2v^2)+H^2 tau3'',
    beta(v) = -3H v(1-v^2)(1+T^2v^2)
              +15T^2 v(1-v^2)^2(1+T^2v^2)+H^3 tau3'''.

Here `tau3''` and `tau3'''` are known fixed-glass derivatives from Y,
evaluated at T. Thus alpha equals `H^2(tau2''+tau3'')`, and beta equals
`H^3(tau2'''+tau3''')`.

For u define

    N(u) = u+T^2(3+u-2u^2)-T^4(1-u)^2,
    J(u) = T^2u^4+Hu^2+T^2u+1-T^2,
    L(u,v) = RH N(u)+3T(3-u)(1-u)alpha(v)
              +(1-u)^2[beta(v)-RH^3 W].

Then L is quadratic in u. The final equation is

    Q(u,v) = D L(u,v)-2A u J(u) = 0.                  (Z3)

**Lemma Z3.** Subject to (Z2), (Z3) is equivalent to the cubic-observable
equation in Y throughout the physical domain.

**Proof.** Express Y's cancellation formula (Y15) in reciprocal glass u.
Its three optical factors become

    2e3/e1^3-1 = N(u)/[H^2(1-u)^2],
    2(ell3-ell1 e3/e1)/e1^3 = -2TuJ(u)/[H^3(1-u)^2],
    6e2/e1^2 = 3T(3-u)/[H(1-u)].

Use `Q1=E/D` and `A=TE`. Multiplying `W_forward-W` by the strictly
positive factor `RH^3(1-u)^2D` gives Q. R is positive by Y and u is less
than one on I. This proves equivalence. QED.

## 4. Degree 20, with all exceptional branches retained

For `T != 0`, A is a quadratic whose leading coefficient is `-3T^4`.
On the regular branch A is nonzero and `u=-B/A`. Define

    Nh = (3T^2-T^4)A^2-(1+T^2+2T^4)AB-(2T^2+T^4)B^2,
    Lh = RH Nh+3T(3A+B)(A+B)alpha
           +(A+B)^2(beta-RH^3 W),
    P(v) = D A^2 Lh
           +2B[T^2B^4+HB^2A^2-T^2BA^3+(1-T^2)A^4].   (Z4)

**Lemma Z4.** For A nonzero,

    P(v) = A^4 Q(-B/A,v).

The polynomial P has degree exactly 20 and leading coefficient
`729T^22`. At an exceptional value `A(v)=0`, compatibility requires
`B(v)=0` and `L(u,v)=0`; the latter is a nonzero quadratic or a lower
degree polynomial.

**Proof.** Substitute `u=-B/A` into (Z3) and clear four powers of A.
The fifth power in the quintic term cancels its prefactor A. This gives
(Z4). The degrees in v of D,A,B,alpha,beta are respectively 1,2,4,5,7.
Only `DA^2B^2 beta` and `2T^2B^5` contribute to degree 20. Their leading
coefficients sum to

    T^2(-3T^4)^2(-3T^4)^2(15T^4)
       +2T^2(-3T^4)^5 = 729T^22.

Thus P is not the zero polynomial for nonzero T. If A vanishes, (Z2)
requires B to vanish, and (Z3) reduces to DL=0. L is not the zero
polynomial in u because

    L(1,v)=RH(1+2T^2)>0.

There are at most two exceptional v values because A is a nonzero
quadratic. QED.

To recover the hardware, retain real roots of P in I for which A is
nonzero, compute u and g by (Z2), and impose `u in I`, `g in [2,15]` and
the original equations. Separately retain the exceptional branches just
described. Restore

    F1=1/u-1,  F2=1/v-1,
    n1=sqrt((u^(-2)+T^2)/H),
    n2=sqrt((v^(-2)+T^2)/H).

Y's inequality (Y14) makes its three-observable map globally injective on
the whole stated box. The equivalences in Lemmas Z2--Z4 preserve every
compatible point, so exactly one candidate survives for compatible data.
This last uniqueness argument inherits the computer-assisted inequality
of Y. It is not a new entirely hand-proved uniqueness certificate.

## 5. Normal incidence is explicit

When `T=0`, equations (Z1)--(Z2) give

    g=h,  v=(ell-2h)/3.

The cubic observable becomes

    W = (F1+1)/F1^2 + 3(v^3-v+w^3-w)/R.

Set

    b = W-3(v^3-v+w^3-w)/R.

Compatibility gives b positive, and the unique positive first glass
increment is

    F1 = [1+sqrt(1+4b)]/(2b).                         (Z5)

This follows by solving `bF1^2-F1-1=0`. Source offset q may be unknown
initially; it has cancelled from this normal-incidence equation. Equation
(Z5) is a specialization of the existing normal theory, included here to
make the elimination complete across T=0.

## 6. Verification and limits

Run

    python experiments/p2_theory_2026_09_28/Z_upstream_elimination.py

The script checks the rational identities against Y's independent optical
expressions, all denominator-clearings, the degree and leading coefficient,
and the normal specialization with exact SymPy arithmetic. It does not
generate optical observations, solve a physical test case, or estimate a
success rate. It writes no proof-result substitute for the derivations.

The reduction concerns the exact upstream jet problem after the last ray
state has been recovered. It does not prove recovery of rotor coordinates,
stability of polynomial coefficient estimation from rounded data, or native
parameter accuracy .001 from 200 samples with input allowance 1e-8.
