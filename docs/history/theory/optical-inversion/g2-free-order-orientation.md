> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/G2_free_order_orientation.md)

# G2. A signed coefficient test for physical order

2026-09-29. The linear and mixed cubic coefficients determine physical
order at normal incidence, even when both shapes, both indices, the gap
and the workpiece distance are free. A quantitative extension below
excludes arbitrary native-incidence competitors of a centered normal
truth. This is a frozen-torus result; it does not assert finite-record
rotor recovery or the native 0.001 guarantee.

## 1. An orientation invariant independent of beam position

On one axis write u_i=cos(gamma_i), and expand the torus response at
u_1=u_2=0. Set

    L1=[u_1]G, L2=[u_2]G,
    C21=[u_1^2 u_2]G, C12=[u_1 u_2^2]G,
    J=L1 C12-L2 C21.                                (G2.1)

**Theorem G2.1.** At normal beam incidence, throughout the native
two-prism hardware prior, J is positive for order 1 then 2 and negative
for order 2 then 1, provided both wedges are nonzero. The beam position
can be arbitrary in the native interval. For either sign of either
wedge and |A_i|>=a0,

    |J| >= (315/16) a0^4.                            (G2.2)

Proof. The coefficients in G, Proposition 5, do not contain the beam
position. For order 1 then 2 put

    x=A1(n1-1), y=A2(n2-1), n=n2,
    z=1+(g+3/n)/d.

Their exact substitution into (G2.1) gives

    J=x^2 y^2 d^2 P(n,z)/[2 n(n-1)],
    P(n,z)=-2 n z^2+(3n^2+3n-2)z-3(n^2-1),
    P(n,z)=(n+1)+(z-1)[(n-1)(3n+2)-2n(z-1)].         (G2.3)

The native intervals give 1<z<27/20. The bracket is at least
(3/10)(59/10)-2(9/5)(7/20)=51/100>0. Thus P>=n+1.
The function (n+1)/[2n(n-1)] decreases on [13/10,9/5], where its
minimum is 35/36. Finally |x|,|y|>=3a0/10 and d>=50 give
(3/10)^4*50^2*(35/36)=315/16. Swapping physical order exchanges
the labels 1 and 2 in the coefficient formulas and negates J. This
argument allows every hardware parameter to change in the competing
order; it compares signs, not the magnitudes of two fixed shapes.
If a wedge vanishes, J=0. QED.

In particular, G's second-order matching family cannot match both
mixed cubic coefficients and both linear coefficients. No polynomial
degree test or compactness argument is needed for this conclusion.

## 2. Uniform local analytic bounds for every native competitor

The following estimates concern a small complex bidisk in the tilt
variables, not a small parameter box. Every native hardware choice
has an analytic response on

    |u_1|,|u_2|<=r=1/8,

even if it fails a whole-torus branch guard. On this bidisk,

    |G|<400, |partial_T G|<6000, |partial_p G|<11,     (G2.4)

where T is the real beam tangent, |T|<=1/2, and |p|<=5.

Here is a uniform enclosure proof. At each prism set s=A_i u_i,
w=sqrt(1-s^2), B=sqrt(n_i^2-a^2), q=a w+B s,
R=sqrt(1-q^2), b=q w-R s, v=R w+q s and H=B w-a s.
The transfer is

    Pnext=ell(P+3 tau)+D t,
    ell=B R/(v H), tau=a/B, t=b/v.

Since |s|<0.04, |w|<1.001 and |w|>0.999. At the first entry
|a|<0.45. Direct triangle and reverse-triangle inequalities give,
successively,

    first:  |B|<1.9, |B|>1.2, |q|<0.53,
            0.84<|R|<1.14, |b|<0.58, |v|>0.8, |H|>1.1;
    second: 1.1<|B|<1.9, |q|<0.66,
            0.75<|R|<1.2, |b|<0.71, |v|>0.7, |H|>1.

At both stages |ell|<3.3; at the first it is <3. Since
|P0|=|p+6T|<=8, the first output has |P1|<40 and the second has
|G|<350. The weaker bound 400 is retained in (G2.4). All radicals
and denominators remain on the analytic continuation of their
positive flat-state branches.

For derivative bounds, the exact angular formulas give

    |b_a|<2, |t_a|<6, |tau_a|<5/2, |ell_a|<20.

For the last inequality differentiate ell logarithmically. The four
terms B_a/B, R_a/R, v_a/v and H_a/H have moduli below
1/2, 3/2, 3 and 3/5, respectively. Their sum times 3.3 is <20.
The formula |b_a|<=|v| |w-a s/B|/|R| and the displayed enclosures
give its bound; t_a=b_a/v^3 and tau_a=n^2/B^3 give the others.
Here |v|<1.23 and |w-a s/B|<1.1. The first transfer additionally
has |ell1|<3 and |t1_a|<4. Thus |partial_T P1|<320, using
|partial_T a0|<=1, |partial_T P0|=6 and
3(6)+20(10)+3(3)(5/2)+15(4)<320.
The second has

    |partial_T G|
      <3.3(320)+2[20(42)+3(3.3)(5/2)+200(6)]<6000.

Lastly partial_p G=ell1 ell2 has modulus <11. This proves (G2.4).

## 3. From torus response error to the required coefficients

Suppose two native torus responses have distance at most epsilon on
the real torus, on this axis. Their functions of (u1,u2) then have
that distance throughout [-1,1]^2. For 0<epsilon<=1 define

    qeps=16+log_2(1/epsilon), V=16 qeps^2,
    w1=2 epsilon V,
    w2=epsilon V^2,
    w3=epsilon V^3.                                 (G2.5)

Their linear, pure quadratic and mixed cubic coefficient differences
are at most w1,w2,w3, respectively. The constant difference is at
most epsilon.

To prove this, truncate the difference's Taylor series to degrees
0..l in each variable. Its complex bidisk norm is at most 800.
On [-1/16,1/16]^2 the omitted rectangular tail is at most
3200*2^(-l). Choose l=max(3,ceil(log_2(3200/epsilon))). The
polynomial norm is at most 2 epsilon. Applying the one-dimensional
Markov inequality repeatedly, one variable at a time, bounds its
coefficient of u^alpha by

    2 epsilon (16 l^2)^|alpha|/(alpha1! alpha2!).

Truncation has not changed the coefficients under consideration,
and l<=qeps. This proves (G2.5). The mixed cubic factorial is 2.

## 4. Arbitrary-incidence, freely changed wrong-order competitors

**Theorem G2.2.** Let the truth have native hardware, T=p=0 on one
axis and |A1|,|A2|>=a0>0. All competing native shapes and beam
parameters are allowed. If the response error epsilon obeys (G2.8)
below, the competitor cannot have the opposite physical order.

The input is the torus response with its rotor labels established.
It is enough that the compared responses obey the stated error on
the small real bidisk; the formulas use the error on the torus to
obtain that premise. Whole-torus guards on the competitor are not
needed for the algebraic exclusion itself.

Proof. Suppose that the competitor has the wrong order. Its last
label is one of the two truth labels. In that label's flat slice,
the true constant and quadratic coefficients vanish, and the true
linear coefficient has modulus at least 15 a0. The competitor's
slice is a last-prism response with |Q|<17. By the argument of
E3, section 3, provided w1<=15 a0/2, its last wedge has modulus
at least astar=3 a0/104 and its beam tangent obeys

    bT=4 w2/(147 astar^2)+2 epsilon/175.

At both tilts zero its response is
p'+(6+g'+d')T'+3 tau1'+3 tau2'. Since |tau_i'|<=|T'|/(13/10),

    |p'|<=bp=epsilon+226 bT.                         (G2.6)

Replace only the competitor's beam by T=p=0. Call the resulting
response Gbar. The complex derivative bounds (G2.4), integrated
along real beam-parameter segments inside the native box, imply

    ||G'-Gbar||_complex <= B=6000 bT+11 bp.

Cauchy's inequality and (G2.5) give coefficient errors between the
truth and Gbar of at most

    e1=w1+8 B, e3=w3+512 B.                          (G2.7)

Every normal native shape has |L_i|<55 and |C21|,|C12|<20. These
follow directly from G, Proposition 5, by taking absolute values
and the native interval endpoints. Therefore

    |J(truth)-J(Gbar)|<=40 e1+110 e3.

But Theorem G2.1 gives J(truth)>=(315/16)a0^4, whereas the normal
competitor of opposite order has J(Gbar)<=0. This is impossible if

    w1<=15 a0/2, 40 e1+110 e3<(315/16)a0^4.           (G2.8)

All changes in shapes, distances, offsets and incidence have been
included. The sign argument also permits a zero wedge in Gbar.
QED.

## 5. A closed positive separation constant

The elementary version below removes any appeal to an unspecified
small-enough allowance. Put

    C1=32768, C2=16384^2, C3=16384^3,
    BT=4 C2/(147 astar^2)+2/175,
    BN=8486 BT+11,
    U=40(C1+8 BN)+110(C3+512 BN),
    m(a0)=min(1, [15 a0/(2 C1)]^2,
                         [315 a0^4/(32 U)]^2).       (G2.9)

Then the torus distance from the truth to every wrong-order native
competitor is strictly greater than m(a0).

Indeed, for epsilon=2^(-t)<=1,
(t+16)^k<=32^k exp(kt/32)<=32^k 2^(t/2) for k<=6.
The first inequality follows from t+16<=32 exp(t/32); the second
uses 6/32<log(2)/2. Thus w_j<=Cj sqrt(epsilon), with the Cj in
(G2.9). Substitution into (G2.6),(G2.7) proves
40 e1+110 e3<=U sqrt(epsilon). At epsilon=m(a0) this is at most
half the strictly positive truth margin. The contradiction proves
the claimed separation, including its endpoint.

For a0=1/10, exact rational comparison gives m(a0)>10^(-49).
This number is a conservative sufficient lower bound, not an
estimate of the actual physical separation or an instrumental
noise threshold. Its size cannot support a claim of useful native
0.001 recovery. Formula (G2.8) is less conservative and may be
used directly.

## 6. Remaining scope

The arbitrary-incidence exclusion uses a centered normal truth on
at least one axis. The order invariant alone covers any normal
truth beam position. An unrestricted non-normal truth requires
another argument. Unknown or incorrectly reconstructed rotor
labels are also outside these theorems: a torus bound must be
justified before applying them to the moving finite record.

The result is an explicit free-shape order margin on the stated
truth stratum, with full native shape and beam competitor coverage.
It supersedes the compactness-only conclusion for that stratum.
