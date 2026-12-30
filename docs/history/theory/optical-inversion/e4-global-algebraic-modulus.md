> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/E4_global_algebraic_modulus.md)

# E4. A uniform global last-prism modulus at arbitrary incidence

2026-09-29. **Theorem with explicit but very weak constants.** This
proves a global inverse modulus for unknown wedge, index, distance,
incidence and offset, including zero offset and normal incidence.
The competitors range over the full physical box below. No initial
parameter estimate or lower wedge bound is imposed on competitors.

The constants are finite integer recurrences. Their size makes this
a theoretical modulus, not a useful instrumental-noise result.
N_native_accuracy.md now composes it into a full-prior finite-record
0.001 theorem at an explicitly sufficient longer record length. It
does not certify K=200. E3 gives a much smaller calculation on its
centered-axis truth stratum.

The exact 33-value uniqueness theorem is used as a structural input.
No unrestricted implicit-polynomial coefficients are estimated from
noisy data. The quantitative argument uses the physical forward
graph, integer coefficient bounds and a complete projection bound.

## 1. Physical domain and fixed finite data

Use coordinates theta=(A,n,d,sigma,Q), where sigma=sin(beta). Let

    |A|<=31/100, 13/10<=n<=9/5, 50<=d<=200,
    |sigma|<=423/1000, |Q|<=17.                       (E4.1)

This contains every native P=2 flat last-prism slice, with both wedge
signs. Fix an integer a>=4 and impose |A|>=1/a on the truth only.
There is no wedge floor on the competitor. Set

    u_j=j/128, j=0,...,32,
    V(theta)=(X_theta(u_j))_{j=0}^{32}.              (E4.2)

These are 33 distinct squared tilts in a uniformly guarded interval.
The argument of E3, section 2, gives an analytic response on |u|<=1/2,
with |X|<400, throughout (E4.1).

**Theorem E4.1.** The positive number eta_E(a,m) in section 4 is
explicit for every integer m>=1. For a truth satisfying (E4.1) and
|A|>=1/a and any competitor satisfying (E4.1),

    ||V(theta)-V(theta')||_infinity <= epsilon
       <eta_E(a,m)
       implies ||theta-theta'||_infinity<1/m.       (E4.3)

Section 5 gives a single global Holder modulus. Applying this
one-axis theorem to both axes gives the full seven-parameter
last-prism result, with shared A,n,d and arbitrary incidence and
offset on both axes. The input is the frozen-slice data (E4.2),
not the original moving time samples.

## 2. Exact uniqueness, including the wedge sign

The native envelope satisfies

    n^2>|sigma|+2 sigma^2, |Q|<d, n>1.

Sections 1--8 of LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md therefore
apply to the truth. Their resultant argument and physical readout
show that 33 matching values at distinct squared tilts force every
nonflat competitor to have the same A^2,n,d,sigma,Q. This includes
Q=0 on either side. A constant, flat competitor cannot agree: the
truth's primitive irreducible relation F(v,X), v=u^2, has degree
at most four in v, and F(v,c) is a nonzero polynomial for every
constant c. Otherwise the nonconstant branch would have the linear
factor X-c. Thus a constant can agree at at most four squared tilts.

For completeness the sign of A is determined too. The primitive
relation has degree four in X and degree at most four in v, so

    Res_X(F,F_X)

is a nonzero polynomial in v of degree at most 28. Irreducibility
in characteristic zero proves that it is nonzero. Among 33 matching
nodes, at least one consequently has F_X!=0 at the common value.
At that node the implicit-function theorem forces the two analytic
response germs to agree. Both responses are analytic on |u|<1/2,
so they agree at zero with all derivatives.

If the remaining alternative were A'=-A, the first coefficients
would instead be opposite nonzero numbers. Indeed, with
T=sigma/sqrt(1-sigma^2),

    c1=A[d(1+T^2)F+Q(tau-T)],
    F=sqrt(n^2+(n^2-1)T^2)-1, tau=T/(F+1),

and the bracket is at least 13/2 on (E4.1), as proved in E3.
This is impossible. Thus the entire signed physical specification
is uniquely determined by (E4.2), against every competitor in
(E4.1). No nonzero-offset or nonzero-incidence exception remains.

## 3. An elementary effective projection lemma

For an integer polynomial p let ||p||_1 be the sum of the absolute
values of all its integer coefficients. Suppose a Boolean formula
in N real variables uses at most S integer polynomials, each of
total degree at most D and norm at most H, where S,D,H>=1.

Define one projection step by

    d=S D,
    Snew=2^(S+1)(d+1)^3,
    Dnew=2 d^2,
    Hnew=(2d)! d^(2d) H^(2d S).                     (E4.4)

**Lemma E4.2.** After eliminating N-1 variables, the boundary
points of the resulting one-dimensional semialgebraic set are
zeros of integer polynomials whose degree and norm are bounded by
the iterated D and H in (E4.4). In particular, every positive finite
boundary point is at least 1/(H_final+1).

Here and below identically zero polynomials are discarded. The
bound is deliberately based on a full projection, including
nullification cases, rather than an assumption of well orientation.

Proof. At one stage form every nonempty subset product of the
current polynomials. There are fewer than 2^S products. Each has
degree <=d and norm <=H^S, by the product inequality for ||.||_1.
Regarding a product P as a polynomial in the last variable, retain
all its coefficient polynomials. For each truncation P_{<=k},
1<=k<=d, also retain every coefficient of every subresultant of
P_{<=k} and its derivative in that variable.

The coefficient count per product is at most 2(d+1)^3. A
subresultant coefficient is a determinant of size at most 2d,
whose entries have degree <=d and norm <=d H^S. Its degree is
therefore <=2d^2 and its norm is at most
(2d)!(d H^S)^(2d). This proves all three bounds in (E4.4).

To verify completeness of the projection, take a connected cell on
which the projected polynomials have constant signs. The set of
input polynomials nullified on that cell is fixed, because all
coefficients of each input polynomial were retained. Form the
product of the remaining input polynomials. This subset product
is among those considered above. Its actual degree k is fixed on
the cell; its k-th truncation is identical there to the product.
Its derivative has degree k-1. The subresultant coefficient signs
fix the degree of their gcd and a nonvanishing leading coefficient
of the appropriate subresultant. The monic gcd consequently has
continuous rational coefficient functions on the cell.

Divide the product by this gcd. The quotient has continuous
coefficients, fixed degree, nonvanishing leading coefficient and
only simple roots. Its ordered real roots are therefore continuous
functions on the cell, with constant root count. Each original
non-null polynomial vanishes on a fixed subset of these root
sections: locally this follows by separating the distinct roots
in disjoint disks and continuity of roots with multiplicity. The
membership is then constant on the connected cell. On every
section or intervening sector, each original polynomial thus has
constant sign. If every input polynomial was nullified, the
entire cylinder has constant zero signs instead.

This constructs a sign-invariant cylindrical decomposition one
variable at a time. The truncations handle degree drops, and the
subset products handle polynomials nullified on lower-dimensional
cells. A Boolean formula is constant on each final cell, and its
projection is a union of base cells. Its finite boundary points
are among the real roots of the final univariate polynomials.

Finally let a nonzero integer polynomial of norm at most H have
a positive root x. Remove any power of its variable dividing it.
The remaining constant coefficient has absolute value at least
one. If 0<x<1/(H+1), the absolute sum of all remaining terms is
less than one, which is a contradiction. This proves the final
assertion. QED.

## 4. Applying the lemma to the physical graph

For one parameter tuple add the global variable

    B^2=n^2-sigma^2, 1<=B<=2.

At each node u=u_j add w,R,X and use the polynomial abbreviations

    q=sigma w+B A u, b=q w-R A u,
    v=R w+q A u, Hface=B w-sigma A u.

The physical graph is exactly

    w^2+A^2 u^2=1, R^2+q^2=1,
    v Hface X-d b Hface-Q B R=0,                    (E4.5)

with the closed guards

    9/10<=w<=1, 1/2<=R<=1,
    v>=1/2, Hface>=1, -400<=X<=400.

The estimates of E3 imply all these guards for every tuple in
(E4.1). Conversely, the positive roots B,w,R and the nonzero
denominators select exactly the physical response. In particular,
(E4.5) introduces no extraneous squared-Snell branch.

Use two copies of this graph, impose a^2 A^2>=1 on the truth,
introduce 0<=epsilon<=800, and impose

    |X_j-X_j'|<=epsilon for all j,
    OR over i=1,...,5 of
        m(theta_i-theta_i')>=1 or
        m(theta_i'-theta_i)>=1.                    (E4.6)

There are 105 variables per graph: five parameters, B, and three
variables at each of 33 nodes. Thus this formula has 211 variables.
A direct upper count is 831 sign polynomials: 376 per graph, one
truth wedge-floor condition, 66 output comparisons, two epsilon
bounds and ten separation inequalities. Use S0=1024.

After clearing rational denominators, every polynomial has total
degree <=6 and integer coefficient norm bounded by

    H0=2^26(a+1)^2(m+1).                            (E4.7)

For example, q,b,v,Hface have coefficient norms below 2,3,2,2.
The transfer equation has norm below 16 before denominators are
cleared; a denominator 128^3 suffices. The other equations and
guards have smaller bounds. The two integer-dependent conditions
have norms a^2+1 and 2m+1. The symbolic script
E4_polynomial_bounds.py verifies the degree and norm bounds at all
33 formal nodes; it evaluates no optical parameter tuple.

Start (E4.4) at

    S0=1024, D0=6, H0 as in (E4.7),

and perform exactly 210 projection steps. Define

    eta_E(a,m)=1/[2(H210+1)].                       (E4.8)

This is a fully specified positive rational function of the two
declared positive integers, expressed by a finite integer recurrence.
It contains no unknown singular value, optimization minimum or
unquantified compactness constant.

To prove Theorem E4.1, the parameter/graph variables in (E4.6) form
a compact set. Its projected set of bad epsilon values is closed.
By section 2 it does not contain zero. If it is nonempty, its
smallest element epsilon_* is a positive boundary point. Lemma
E4.2 gives epsilon_*>=1/(H210+1)>eta_E(a,m). Thus (E4.6) is
impossible under (E4.3). If the bad set is empty the conclusion
already holds. This proves the theorem.

## 5. One explicit Holder formula

The polynomial counts and degrees in (E4.4) do not depend on m.
To write the bound as a modulus, set E0=1, K0=1 and, along the
same S_j,D_j recurrence, put d_j=S_j D_j and

    b_j=2 d_j S_j,
    E_{j+1}=b_j E_j,
    K_{j+1}=(2d_j)! d_j^(2d_j) K_j^(b_j).

Let

    E=E210,
    C_a=K210 [2^26(a+1)^2]^E.

Then H210=C_a(m+1)^E. For every epsilon>=0 the pairwise modulus

    ||theta-theta'||_infinity
        <= omega_a(epsilon)
         :=600(4 C_a epsilon)^(1/E)                (E4.9)

is valid, with omega_a(0)=0, whenever the sampled responses have
distance at most epsilon and the truth has |A|>=1/a.

For proof, put x=(4 C_a epsilon)^(-1/E). If x>=4, choose
m=floor(x)-1>=x/2. Then H210<=1/(4epsilon), and
epsilon<1/[2(H210+1)] because epsilon<1/4. Theorem E4.1 gives
error <1/m<=2/x. If x<4, the parameter-box diameter in the
maximum norm is 150, at most 600/x. This proves (E4.9).

For the seven unknowns on two axes, apply (E4.9) separately to
the two responses; the hardware coordinates are shared. Converting
A and sigma to degrees costs a factor below 67 on (E4.1). Thus

    max error in (ax,n,d,beta_x,beta_y,Q_x,Q_y)
        <=40200(4 C_a epsilon)^(1/E).              (E4.10)

All native units here are the model's original units. There is no
singular division by Q, sigma or a competing wedge in this bound.

## 6. Construction and limits

For rational recorded slice values and a rational hard allowance,
the joint two-axis physical compatibility graph is semialgebraic.
The complete projection/lifting construction of Lemma E4.2 selects
an algebraic point whenever it is nonempty, preserving the shared
A,n,d and all positive-branch guards. This gives a physical
representative. Two compatible responses have pairwise distance
at most twice the observation allowance; that factor of two must
be used in (E4.8)--(E4.10). No efficiency is asserted.

The general global E modulus requested by BRIEF is therefore
explicit, including arbitrary incidence on both axes and all
native physical competitors. Its constants are far too conservative
to establish the intended measurement tolerance at K=200. L and M
now provide full-prior finite-record rotor coverage; N combines these
results into a nonempty longer-record theorem. A useful physical
modulus at short records remains a separate task.

In particular, the positivity of (E4.8) is not evidence that the
tail and rotor-error bounds at K=200 fall below it. Those are
separate inequalities. N proves them for its declared longer record,
while O gives a short-record obstruction on that same truth regime.
