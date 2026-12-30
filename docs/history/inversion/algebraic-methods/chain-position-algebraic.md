> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/CHAIN_POSITION_ALGEBRAIC_2026_09_22.md)

# Last-position identification by algebraic degree

September 22, 2026. Independent theory audit and extension. T5 remains
open. This note identifies the last rotor from exact single-rotor slices,
including a zero beam angle and a zero flat-state lateral coordinate.
It gives a conservative finite sample count for those slices. The actual
200 time samples are not these frozen-state measurements.

## 1. Setting and statement

Fix one axis, set all but one tilt to zero, and vary the remaining tilt
sine as `A u`, with `A != 0`. Let `m = A u/sqrt(1-A^2 u^2)` and `v=u^2`.
The exact response of the active rotor is

    X = B(m,t) + sum_j c_j t/sqrt(n_j^2+(n_j^2-1)t^2),
    B(m,t) = Q(1-m t)/(1-m tau) + D t,

where `t` is its outgoing slope and j ranges over distinct downstream
glass indices. A single plate has `c_j=3`; two equal-index plates combine
into one term with `c_j=6`. There are at most two terms. Write

    sigma=sin(theta_in), kappa=sqrt(n^2-sigma^2), tau=sigma/kappa.

The angular relation is

    Aang(m,t) = (t+m)^2-(sigma+kappa m)^2(1+t^2)=0.

Assume `n,n_j>1`, `|sigma|<1`, `D>0`, a guarded real slice containing
zero, and

    D > sum_j c_j/n_j,
    n^2 > |sigma|+2 sigma^2.                          (G)

For the original three-prism prior, (G) holds for every rotor at the flat
configuration of the other rotors. Indeed `D_i=d_W+(3-i)gap >= 50`, while
the plate bound is at most `6/1.3 < 5`. The incidence bound is
`|sigma|<=sin(25 degrees)` and `n^2>=1.69`, giving the second inequality
with a strict margin. No bound on Q is needed for this degree theorem.
For comparison, the original flat-state prior also gives

    |Q_i| <= 5+36 tan(25 degrees)
                +9 tan(arcsin(sin(25 degrees)/1.3)) < 25 < D_i.

Let F be the primitive minimal polynomial of X over `R(v)`. If s is the
number of distinct downstream glass indices, then

    deg_X F = 2^(s+2).

Thus the last rotor has degree 4; the middle rotor has degree 8; and the
first rotor has degree 16 when its two downstream indices differ, or
degree 8 when they coincide. In every case the last rotor is the unique
one with degree 4. Neither `sigma != 0` nor `Q != 0` is required.

This identifies the last position. After removing that prism, the same
argument identifies the last of the remaining two; see Section 6.

## 2. The angular field and the additional plate radicals

Put `F0=R(m)` and `E=F0(t)`, choosing the physical branch locally. The
angular discriminant has nonsquare factor

    g(m)=1+m^2-(sigma+kappa m)^2,

whose discriminant is `4(n^2-1)>0`; it is nonconstant linear if its
quadratic coefficient vanishes. Therefore `[E:F0]=2`.

There is a useful alternative description:

    r=(t+m)/(sigma+kappa m),       r^2=1+t^2,
    m=(t-sigma r)/(kappa r-1).

These rational-function identities show

    E=R(t,r),                    r^2=1+t^2.

In particular, the same circle field describes the angular response for
every active index and incident angle; its dependence on those constants
is in the rational map to m.

For a downstream index n_j, set

    B_j(t)=n_j^2+(n_j^2-1)t^2.

Its two simple zeros are `t=+/- i n_j/sqrt(n_j^2-1)`. They differ from the
branch values `t=+/-i` of the circle field. Consequently each zero has
simple order at both points above it on the circle, and B_j cannot be a
square in E. Distinct indices have disjoint pairs of zeros, since
`n/sqrt(n^2-1)` is strictly decreasing on `n>1`.

No nonempty product of the distinct B_j can therefore be a square in E:
at a zero belonging to one chosen factor it has odd valuation. The
multiquadratic extension

    L=E(sqrt(B_1),...,sqrt(B_s))

has degree `2^s` over E and degree `2^(s+1)` over F0. This argument can
be made after complexifying the constants; nonsquareness there implies
nonsquareness over the real field as well.

## 3. The position generates the whole extension

We next show that X has `2^(s+1)` distinct conjugates over F0. There is
no cancellation of the new radicals in the position observable.

When `sigma != 0`, put `T=tan(theta_in)`. At m=0, the conjugate values
are

    Q +/- D T + sum_j epsilon_j c_j P_j(T),
    P_j(T)=T/sqrt(B_j(T)),         epsilon_j in {-1,1}.

The independent plate signs absorb the sign coming from the angular
conjugate. Since

    D |T| > sum_j c_j |P_j(T)|,

the two angular groups are disjoint. Within either group there are only
zero, one, or two independent plate signs. With two terms the coefficients
are both 3 and the indices are distinct, so `|P_1(T)| != |P_2(T)|`; the
four signed sums are distinct. With one term its coefficient is 3 or 6,
and its two signs are distinct. All conjugate values are therefore
different.

When `sigma=0`, all those values equal Q at zero, but their first
derivatives distinguish them. The two angular slopes at zero are
`n-1` and `-(n+1)`. The position slopes are

    (n-1)(D+sum_j epsilon_j c_j/n_j),
    -(n+1)(D+sum_j epsilon_j c_j/n_j).

Every bracket is positive by (G). Within each angular group they are
distinct for the same two-sign reason just given. The positive and
negative groups are disjoint. Hence the conjugate germs are distinct
also at normal incidence.

It follows that `F0(X)=L`, so the minimal degree in X over R(m) is
`2^(s+1)`.

## 4. Passing from signed tilt m to squared tilt v

Let J(m,X) be that irreducible polynomial over R(m). We show that J(m,X)
and J(-m,X) are not associates.

For nonzero sigma, use the field trace. The independent plate signs
cancel in the trace, so, up to the nonzero factor `2^s`, it is

    Tr(X)=2Q/N-2mR/(N C),
    N=1-m tau,  R=D N-mQ,  C=1-(sigma+kappa m)^2.

If Q is nonzero, this rational function has an unavoidable pole at
`m_N=kappa/sigma`. At that point its numerator, after putting the terms
over the common denominator, is

    2Q[C(m_N)+m_N^2]=2Q(1+m_N^2)(1-n^2),

which is nonzero. The reflected point `-m_N` is not a zero of N. For it
to equal an angular pole `m=(epsilon-sigma)/kappa`, one would need
`n^2=2sigma^2-epsilon sigma`, excluded by (G). Thus the pole set is not
invariant under reflection, and the trace is not even.

If Q is zero, the trace is simply `-2D m/C`. Its two genuine poles are
`(1-sigma)/kappa` and `(-1-sigma)/kappa`, which are not paired by
reflection when sigma is nonzero. The trace is again not even.

Association of J(m,X) and J(-m,X), after monic normalization in X,
would make their root sums, hence this trace, even. This is impossible.
This argument deliberately imposes no condition on |Q|/D; it also
applies to the short air gaps after stripping the last prism.

At zero sigma, reflection m to -m negates the slope set in Section 3.
The smallest positive slope of the original set is

    (n-1)(D-sum_j c_j/n_j),

while that of the reflected set is

    (n+1)(D-sum_j c_j/n_j).

They differ strictly. The sets cannot coincide, proving nonassociation.

The norm of J under the quadratic extension `R(m)/R(m^2)` is consequently
irreducible over the base field and has twice its degree in X. The
rational substitution `m^2=A^2v/(1-A^2v)` identifies `R(m^2)` with R(v).
This proves `deg_X F=2^(s+2)`.

The proof uses algebraic functions and distinct conjugates; it does not
infer degree from a floating-point matrix rank.

## 5. A conservative finite exact test: 193 squared tilts

The last-prism relation constructed in
`LAST_PRISM_IMPLICIT_INVERSE_2026_09_22.md` lies in the 25-monomial
rectangle

    v^i X^j,                 0<=i,j<=4.

It remains a nonzero relation when Q=0, though it then has polynomial
content and the primitive relation has smaller v-degree. Thus any exact
evaluation matrix on this rectangle has rank below 25 for the last
rotor.

For upstream rotors we need a degree bound to turn absence of an exact
functional relation into a guaranteed finite test. The following
elimination gives such bounds without requiring its coefficients to be
computed.

Set

    N=1-m tau,  R=D-m(D tau+Q),  S=NX-Q,  Y=S-Rt.

For one distinct downstream index, with coefficient `c=3` or `6`, the
position satisfies

    K1=Y^2 B_1(t)-c^2 N^2 t^2=0.

This has degrees at most 4 in t, 2 in m, and 2 in X. Eliminating t with
the angular quadratic Aang gives a nonzero polynomial with

    deg_m <= 4*2+2*2=12,           deg_X <= 2*2=4.

For two distinct downstream indices, both coefficients are 3, and

    K2=[Y^2 B_1 B_2-9N^2t^2(B_1+B_2)]^2
                       -324N^4t^4 B_1 B_2=0.

Its degrees are at most 12 in t, 4 in m, and 4 in X. The corresponding
angular resultant has

    deg_m <= 12*2+2*4=32,          deg_X <= 2*4=8.

These resultants are nonzero: the angular polynomial is irreducible over
R(m), and the leading X coefficient of K1 or K2 is respectively
`N^2 B_1` or `N^4 B_1^2 B_2^2`, a nonzero element of its quotient field.
Thus the angular polynomial cannot divide every X coefficient.

Multiply each resultant by its m-reflection, then substitute
`m^2=A^2v/(1-A^2v)` and clear denominators. The primitive F divides the
resulting polynomial. We obtain the conservative bounds

    one distinct plate:    deg_v F <= 12,  deg_X F = 8;
    two distinct plates:   deg_v F <= 32,  deg_X F = 16.

Let a nonzero polynomial J from the 25-monomial rectangle vanish at
observed upstream points. Because `deg_X J<=4<deg_X F`, J and F have no
common factor over R(v). Their resultant in X is nonzero and has degree
in v at most

    8*4+4*12=80                 for one distinct plate,
    16*4+4*32=192               for two distinct plates.

Every observed common root makes this resultant vanish, including at a
point where a leading X coefficient drops degree. Consequently no such
nonzero J can vanish at 193 points with distinct squared tilts v.

Therefore, for each of the three frozen single-rotor slices, form the
193-by-25 exact evaluation matrix on `v^i X^j`. The unique matrix with
rank below 25 belongs to the last rotor. The two upstream matrices have
rank 25. Normal incidence, Q=0, and repeated downstream glass indices
are included.

## 6. Recursive ordering and finite angular readout

After the last prism is inverted, layer stripping gives the complete ray
on its entry plane as a function of the two remaining tilt coordinates.
Take the position component of that ray and form its single-rotor flat
slices. The middle prism then has no downstream plate and free distance
`D=gap`; the first prism has one downstream flat plate and free distance
`D=2gap`. The incidence and glass bounds remain the original flat-state
bounds. Since `2gap>=4>3/1.3`, (G) holds for both slices, regardless of Q.
Their degrees in X are respectively 4 and 8. The one-plate resultant
bound in Section 5 shows that 81 distinct squared tilts suffice to
distinguish them by the same 25-column rank test. This orders the two
remaining rotors even when their glass indices coincide.

Once the incoming and outgoing direction for one prism are available,
its angular inverse also has a finite algebraic readout. Obtain the
incoming direction from the outgoing direction at zero tilt, and write
`sigma=sin(theta_in)`. At a nonzero tilt let

    p=sin(theta_out), z=cos(theta_out),
    Y=(p-sigma)^2/u^2.

The unsquared Snell identity is
`p-sigma=m(kappa-z)`. Using `m^2=a u^2/(1-a u^2)` and `p^2+z^2=1` gives

    Y=a(1+sigma^2-2sigma p)+c-2b z,
    a=A^2, b=a kappa, c=a kappa^2.

For nonzero sigma, three distinct outgoing directions at nonzero tilts
give a nonsingular three-by-three system for `(a,b,c)`. Its rows are
`(1+sigma^2-2sigma p,-2z,1)`; singularity would put three distinct points
of the unit circle on one line, which is impossible. Then
`kappa=b/a` and `n^2=kappa^2+sigma^2`.

For zero sigma, two observations with distinct z give b and `L=a+c`
from `Y=L-2b z`. The numbers a,c are the roots of

    q^2-Lq+b^2=0.

Since `c/a=kappa^2=n^2>1`, a is the smaller root. The sign of A comes
from the rotor/phase convention. The physical Snell guards retain the
transmitted branch. These are exact finite formulas, not numerical
differentiation at zero. Their noisy versions require deterministic
bounds on the displayed matrix inverses and denominators.

## 7. Limits and use

This resolves the normal-flat-configuration gap in identification of
chain positions: no third complex singularity or nonzero Q is needed
for the degree tests. It does not silently assume that a numerical rank test
can distinguish a very small singular value from zero. A finite-noise
version requires deterministic matrix enclosures and quantitative gaps.

The input is three independently sampled frozen-state slices, with
193 distinct squared tilts for each. It is not the original 200-sample
moving three-rotor trace. Obtaining useful certified information about
those slices from the actual scan, and accounting for uncertain rotor
coordinates, remain separate obligations. No full-prior finite-scan
confinement or T5 completion follows from this note alone.
