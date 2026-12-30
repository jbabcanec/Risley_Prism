> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/O_exceptional_fibers.md)

# O. Exact fibers on resonant strata: finite algebraic invariants

2026-09-29. Theorems. A speed collision is not by itself a physical
ambiguity. This note gives an exact finite invariant description and
a terminating classification procedure for the physical fiber on each
resonant stratum. It includes unknown common speed, both incidences,
both offsets, both signs of either wedge and either physical order.

The description is constructive algebraic, rather than a short list of
which individual hardware coordinates are always identifiable at every
point of a speed stratum. Such a point-independent list would not describe
the dependence on the measured response and the other degeneracies.
No full symbolic partition has been calculated, and no optical data
are evaluated here. The explicit special fibers of I are retained.

## 1. A polynomial differential realization of the physical model

Use scaled time tau=2pi t, so the phase-circle coordinates of rotor i
obey

    dot c_i=-N_i s_i, dot s_i=N_i c_i.               (O1)

The dot in this note always means d/dtau. Keep the following sixteen
constant real variables:

    A1,A2,n1,n2,d,g,N1,N2,p_x,p_y,
    sigma_x,sigma_y,kappa_x,kappa_y,T_x,T_y,

where sigma_a^2+kappa_a^2=1, kappa_a>0 and kappa_a T_a=sigma_a.
The native beam and wedge angle intervals are imposed by their
one-to-one sine charts, and the phase intervals by the initial circle
coordinates. Their endpoints are real algebraic numbers. The speed
coordinates N_i are retained directly in their native units.

For each axis and each prism introduce twelve variables

    u,w,B,q,R,b,v,H,z,l,h,P.

Here u is the face sine, z the internal ray tangent, l the geometric
factor, h the outgoing tangent, and P the position at the next reference
plane. If a is the incoming horizontal direction and Pold the entry
coordinate, their twelve defining equations are

    u=A_i c_i                 (x axis),
    u=A_i s_i                 (y axis),
    w^2+u^2=1, B^2+a^2=n_i^2, q=a w+B u,
    R^2+q^2=1, b=q w-R u, v=R w+q u,
    H=B w-a u, B z=a, v H l=B R,
    v h=b, P=l(Pold+3z)+D h.                       (O2)

Only one of the two displayed u equations is used on each axis.
At prism 1, a=sigma_a, Pold=p_a+6T_a and D=g. At prism 2,
a=b1, Pold=P1 and D=d. All positive-root and physical-branch signs
are retained. There are 48 optical variables for the two axes.
Every equation has total degree at most three.

Let Y collect them, C the four phase-circle variables, and G(Y,C,p)=0
the 48 equations, with p denoting the constant parameters. In their
physical evaluation order the Jacobian J=G_Y is triangular. Its
diagonal entries are, per prism,

    1, 2w, 2B, 1, 2R, 1, 1, 1, B, vH, v, 1.

Thus Delta=det(J) is nonzero at every strictly physical state. Add
one more variable zeta=1/Delta. Along the physical trace,

    dot Y=-zeta adj(J) G_C dot C,
    dot zeta=-zeta^2 (dot Delta).                  (O3)

In the last expression replace dot C and dot Y by their preceding
polynomial formulas. These equations, (O1), and dot p=0 define a
polynomial vector field on 69 variables. The auxiliary invariant
zeta Delta=1 is preserved, as are G=0 and the circle equations.

**Lemma O1.** The vector field degree is at most 196. Its solution
through a lifted strictly physical state agrees, while physical,
with the exact native scan.

Proof. Entries of J and G_C have degree <=2. Thus adj(J) has degree
<=94, Delta degree <=96, dot C degree <=2, and dot Y degree <=99.
Differentiating Delta along this field gives degree <=194; multiplying
by zeta^2 gives <=196. Equation (O3) is implicit differentiation of
G=0. Its nonzero triangular Jacobian gives the unique physical analytic
solution locally. Ordinary uniqueness continues it through every
connected physical time interval. QED.

## 2. An explicit finite jet order

Take two copies of (O1)--(O3), so there are n=138 variables and a
polynomial vector field V of degree at most D=196. Let f_x and f_y
be the differences of the two last position coordinates. These are
linear polynomials. Define

    f_{a,0}=f_a, f_{a,j+1}=sum_l V_l partial_l f_{a,j},
    I_j=(f_{x,0},f_{y,0},...,f_{x,j},f_{y,j}).       (O4)

The polynomials have integer coefficients and degree <=1+195j.
They are universal expressions in symbolic physical states; none
are obtained by numerical differentiation of an optical response.

The following integer is one explicit, very large upper bound for
the order needed. Define

    g(i)=[2(1+195(i+1))]^(2^140), i=0,1,... .        (O5)

Build a rooted tree whose depth-i nodes are lists a0,...,a_{i-1}
of vectors in the nonnegative integer orthant of dimension 138,
with |a_j|_1<=g(j), and with no a_j componentwise <= any later
a_k. A node's children append every allowable vector of norm <=g(i).
Define its height recursively to be zero if it has no children,
and one plus the maximum height of its children otherwise. Let

    Jstar=1+height(empty list).                     (O6)

This is a specified integer algorithm with finite branching. It
terminates: Dickson's lemma rules out an infinite such sequence,
and a finitely branching tree with unbounded height would have an
infinite path. This definition involves only integers, not an
unknown hardware-dependent analytic constant.

**Lemma O2.** I_Jstar is closed under differentiation by V.

Proof. If I_j=I_{j+1}, the derivatives of its displayed generators
belong to I_j. The product rule makes the whole ideal invariant,
and every later ideal is equal to it. Fix graded reverse lexicographic
order. Otherwise take a monomial in
the leading ideal of I_{j+1} not in that of I_j, from a reduced
Groebner basis of I_{j+1}. A standard effective Groebner degree
bound for n variables and input degree d is dominated by
(2d)^(2^(n+2)); this intentionally exceeds the usual Dubé bound
2(d^2/2+d)^(2^(n-1)). Reduction in the chosen graded order does not
increase this degree. Thus its exponent vector has norm <=g(j).
No earlier chosen vector divides a later one, since the leading
ideals are nested and each choice lies outside the preceding ideal.
If all successive inclusions were strict up to Jstar, these vectors
would form a path longer than the height in (O6), a contradiction.
An equality therefore occurs by that index, proving the lemma. QED.

The classical degree bound used here is Thomas W. Dube, *The Structure
of Polynomial Ideals and Groebner Bases*, SIAM Journal on Computing
19(4), 750--773 (1990), [doi:10.1137/0219053](https://doi.org/10.1137/0219053).
It applies over a field and to any admissible monomial ordering; the
larger bound (O5) also bounds the reduced basis in the chosen order.

For actual symbolic work a shorter order can be obtained by building
(O4) and stopping as soon as a Groebner basis proves
I_j=I_{j+1}. Lemma O2 proves termination even without that improvement.

**Theorem O3 (complete finite invariants of an analytic scan germ).**
Two strictly physical native specifications have the same scan on a
neighborhood of time zero if and only if their two position derivatives
in tau of orders 0,...,Jstar agree at zero.

Proof. The derivatives are the polynomials (O4) evaluated at the two
uniquely lifted physical initial states. If all vanish, Lemma O2
makes every higher Lie derivative vanish there too. The physical
solutions are real analytic, so their Taylor series give the same
germ. The converse is immediate. Equality then continues over the
connected common physical interval containing zero. If both systems
are physical for all real times, this is equality of their entire
traces. QED.

This theorem makes no nonresonance, nonzero-wedge or generic-rank
assumption and leaves both speeds unknown. It is exact uniqueness
information, not a stable derivative readout from a finite noisy scan.

## 3. Exact resonant fibers and what is determined

For coprime signed integers (p,q) with (p,q)!=(0,0), impose the
stratum equation

    q N1-p N2=0.                                   (O7)

Let Phi(theta) be the 2(Jstar+1) derivatives in Theorem O3, computed
by the polynomial recurrence (O4) on one lifted physical state.
For a prescribed value b=Phi(theta), define explicitly

    F_{p,q}(b)={theta' in the native prior:
        theta' is strictly physical at zero,
        q N1'-p N2'=0,
        Phi(theta')=b}.                            (O8)

Here every equality is a polynomial equality on the lifted graph
(O2),(O3); no infinite Fourier sums or analytic continuation tests
occur in (O8).

**Theorem O4 (fiber classification).** F_{p,q}(Phi(theta)) is exactly
the physical fiber of theta's scan germ within the stated resonant
stratum. The cases N1=N2 and N1=-N2 are (p,q)=(1,1) and (1,-1).
Every rational speed ratio is covered, with its common speed free.
Each physical coordinate is determined precisely when its projection
from (O8) is a singleton; all remaining freedoms are exactly (O8).

There is a finite exact procedure that produces these projections,
the dimensions of the fiber cells and a parametrization by algebraic
root sections and sectors. For algebraic b it also supplies an
alternative physical specification whenever one exists.

Proof. Theorem O3 proves both inclusions in (O8). A complete cylindrical
algebraic decomposition of its explicit polynomial graph gives its
cells and coordinate projections. Choose the desired physical
coordinate first in the elimination order. A singleton projection
fixes that coordinate, a projection with several points gives discrete
ambiguity, and a projection containing an interval gives continuous
freedom. For angles use their one-to-one sine/circle charts; these
preserve the singleton question. The speed coordinates are already
native. Cell dimensions and algebraic section/sector descriptions
give every fiber component. Selecting a different point of a
nonsingleton fiber gives the alternative. QED.

Removing (O7) gives the full-prior fiber, including competitors in a
different speed stratum. Adding (O7) only to the truth does not justify
adding it to competitors. This distinction is necessary if the
question is blind identification rather than identification within a
specified resonance class.

Thus I's grouped Fourier coefficients can be replaced by a finite
complete set of algebraic invariants of the physical model. This is
an effective classification, with a specified universal finite order.
It does not assert that all active colliding rotors are ambiguous,
or that all of them are unique. No closed-form enumeration of their
individual hardware fibers has been calculated by this argument.

## 4. Explicit special fibers and finite noisy data

I(7)--I(9) give direct parametrizations when one or both wedges vanish.
There is also a simple exact all-active obstruction when the first
rotor is stationary. Suppose N1=0, N2!=0 and A2!=0. For
each axis let b1 and P1 be the fixed first-prism outgoing sine and
entry-2 position. The whole scan depends on the upstream system only
through

    b1_a, Q2_a=P1_a+3b1_a/sqrt(n2^2-b1_a^2).       (O9)

Holding A2,n2,d,N2,ay2 fixed, the exact upstream fiber consists of
all native first-prism/beam/gap parameters preserving these four
numbers. Necessity follows from the primitive one-prism relation:
for Q!=0 its normalized constant part is
[(X-Q)^2-d^2 sigma^2/(1-sigma^2)]^2, whose cubic X coefficient is
-4Q. Equality of response germs gives the same primitive relation
and hence Q. For Q=0 the lower-degree primitive relation has zero
cubic coefficient; division into any competing relation likewise
forces Q'=0. These facts use |Q|<d (L gives |Q|<37.4) but do not
need the distinguished-factor condition (S), since A,n,d are fixed.
Then X(0)=Q+d sigma/sqrt(1-sigma^2) determines sigma uniquely.
The nonconstant second-rotor tilt supplies an open interval of
response values, and continuation through the transmitted interval
reaches its flat state. Thus the implication also runs backwards.

To parameterize the fiber, choose any allowed first hardware and
beam direction giving the prescribed b1_a; then solve the affine
entry-position equation for p_a:

    p_a=(P1_a-g t1_a)/ell1_a-6T_a-3tau1_a.         (O10)

Retain exactly the choices satisfying the native source bounds and
physical guards. Since ell1_a>0 this describes the entire upstream
fiber with the downstream system fixed. Both wedges may be nonzero.
If both speeds are zero, the exact fiber within that stationary
stratum is every native physical specification preserving the two
constant output positions.

For an actual finite noisy record use the sample graph of N3 in place
of derivatives, with (O7) if that relation is known. This produces the
exact compatibility fiber, including disconnected physical-time
domains. The two kinds of input must not be confused: Theorem O3
does not say that Jstar derivatives can be stably obtained from K=200
noisy values, and equality of a germ alone concerns its connected
physical interval.

The coordinate tolerance comparisons in EXACT_DECISION_ENGINE.md
also apply to this finite-record graph. They decide whether a
compatible representative has the requested uniform coordinate
accuracy, or return the corresponding exact obstruction. These are
complete theoretical procedures, not a claim that the saved bounded
backend has executed those decisions or can do so efficiently.

## 5. An explicit obstruction to a uniform short-record allowance

**Theorem O5.** For every finite K and every eta>0 there are two
whole-torus-physical native P=2 specifications with both wedges
nonzero and distinct nonzero, rationally independent speeds, whose
K-sample records differ by less than eta on each axis, but whose
workpiece distances differ by one. Thus no method can guarantee
native accuracy 1/1000 uniformly over that class at positive allowance.

Proof. This is an analytic parameter family, not a forward-model
experiment. Fix A1=A2=1/10, n1=n2=3/2, g=5, d=100,
both initial phases and beam angles zero, and both source positions
zero. Keep the same directions in the second specification, set
d'=101, and change its source positions to

    p_a'=-t2_a(0)/[ell1_a(0)ell2_a(0)], a=x,y.       (O11)

The affine position transfer gives the exact output difference

    Delta X_a(t)=t2_a(t)
      -ell1_a(t)ell2_a(t)t2_a(0)/[ell1_a(0)ell2_a(0)]. (O12)

It is zero at t=0. On the entire tilt square |s_i|<=.1, the first
tangential sine is <=.15, its outgoing sine <.25, and the second
tangential sine <.4. Direct positive-root bounds give

    R2>.91, v2>.86, Hface2>1.43,
    .8<ell1,ell2<1.3, |t2|<.6.

Consequently |p_a'|<.6/.64<1, so both sources remain native. The
rays are physical on the entire torus. The transfer derivative
bounds in L5 apply throughout this smaller guarded box:
|ell_s|<200, |ell_a|<250, |t_s|<40, |t_a|<64, |a1_s|<7.
Using |t2(0)/(ell1(0)ell2(0))|<1, differentiation of (O12) gives

    |partial_s1 Delta X|<64*7+1.3*200+1.3*250*7<3000,
    |partial_s2 Delta X|<40+1.3*200<=300.

Since |dot s_i|<=2pi |Ni|/10 in ordinary time, for
T=(K-1)/20 we have

    max_{0<=t<=T}|Delta X_a(t)|
        <=10000 T max(|N1|,|N2|).                  (O13)

Choose

    lambda=min(1/100,eta/[20000(T+1)]),
    N1=lambda, N2=sqrt(2)lambda.

Both speeds are native, nonzero, distinct and rationally independent.
Equation (O13) is strictly smaller than eta. The midpoint of the
two records fits both within eta/2; rational observations can be
chosen within the remaining slack. No proposed distance estimate
can be within 1/1000 of both 100 and 101. QED.

There is also a concrete limit for N2's original a=10, delta=10/L
regime: at K=200,
eta=10^(-5), a uniform 1/1000 theorem on that entire regime is false.
Use exactly the hardware pair (O11), but N's speed witness (N10).
M's construction has d_e<1 and tau(q2)<=d_e/6<1, hence q2>10^15,
Q=4q2^2>4*10^30 and max|Ni|<11/Q<3*10^(-30).
The pair lies in (N11) and (O13) bounds its record distance by
3*10^(-25). It therefore supplies indistinguishable compatible
hardware at allowance 10^(-5). This does not exclude a useful
K=200 theorem on a different regime with stronger speed conditions.
It explains why the long-record quantifier in N cannot simply be
replaced by 200 while keeping its stated truth class.
