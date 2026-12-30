> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/P_full_wedge_range.md)

# P. The full signed wedge range, including the zero-wedge obstruction

2026-09-29. Theorems and proofs. The recovery theorem inherits only
G3's previously identified computer-assisted curvature inequality.
The extension, speed-separation estimate and obstructions below are
analytic or exact algebraic arguments. No optical records are generated.

The 5.74-degree lower bound was the choice a=10 in N, not a singularity
of its argument. Every nonzero wedge in [-18,18] degrees is covered by
the family below, subject to its stated finite speed-separation and
physical-sample hypotheses. Exactly zero is an intrinsic ambiguity
of the fourteen-coordinate problem. It cannot be assigned a unique
speed or phase even from the exact complete scan.

## 1. Replacing the fixed wedge floor by an explicit scale

Let a>=10 be an integer and let 0<t<=1 be a rational target accuracy
in each native coordinate. Set a0=1/a. M's constants become

    h=10^(-6), C_A=20000000,
    a_c=h^2/(8 C_A a),
    s0=h^4/(16 C_A a),
    mu0=h^6/(320 C_A a).                           (P1)

Let E,C_a be E4's explicitly defined integers and let
B_a=Omega_a(1) be N's formula (N2)--(N8). Define

    eps(a,t)=min(1/2,mG(1/a)/2,[t/(2B_a)]^(4E)).   (P2)

Use M section 5 with this eps and rotor accuracy t/2 to choose
q0,q1,b,d_e,q2. These choices precede the speed-separation choice.
For any declared rational 0<delta<=10, put

    r=delta/(32q2^2), L_q=(2q+1)^2, M=8000,
    eta0=(1/2)min(d_e/9,eps/[192sqrt(L_q0)]),
    K0=ceil max(2,40/delta,60 L_q2 M/(r d_e)).      (P3)

Every quantity is finite and positive. A sufficient degree for any
tail target z is max(q_min,ceil((40000000/z)^2)). No data-driven
parameter search or limiting experiment defines these constants.

**Theorem P1 (all active wedge scales).** For every a,t,delta above,
every K>=K0 and 0<=eta<=eta0, suppose a native two-prism truth has

    |sin(ax_i)|>=1/a, i=1,2,
    dist(v.N,20Z)>=delta for 0<|v|_1<=8q2^2,       (P4)

and physical samples at k/20. If the observations agree with that
truth within eta per axis, every native physical specification fitting
those observations within eta has the same physical rotor order and
differs from the truth in each of the fourteen coordinates by <=t/2.
For rational observations and allowance, N3 constructs a compatible
representative in (P4). Every native compatible specification lies
within t/2 of it; rounding each coordinate within t/2 gives radius t.
Competitors are not required to satisfy (P4).

Proof. E4 allows every integer a>=4. L's native extension and tail
bounds use only the upper wedge bound |sin(ax)|<.31. M uses a0>0,
without a numerical lower cutoff. Substitution gives (P1), so its
matching and torus bounds apply at each scale. G3's order margin is
mG(a0)>0 at every a0>0. N1's shape proof is already stated for
arbitrary a and gives Omega_a(eps)<=B_a eps^(1/(4E))<=t/2.
Together with M's rotor target this confines every coordinate.
N3's algebraic selection adds a^2 A_i^2>=1 and, with one-step clocks
z_i=exp(2pi i N_i/20), the finitely many polynomial inequalities

    Re(z1^v1 z2^v2)<=cos(pi*delta/10).

Their endpoints are algebraic because delta is rational. This proves
the same constructive conclusion at every scale and accuracy. QED.

**Corollary P1a (no positive angular cutoff).** For any two native
nonzero wedges, choose

    a=max(10,ceil(1/min_i |sin(ax_i)|)).            (P5)

Then their wedge coordinates satisfy (P4), irrespective of their
signs, including either endpoint -18 or +18 degrees. Equivalently,

    union_{a>=10} {ax in [-18,18]: |sin(ax)|>=1/a}
        =[-18,0) union (0,18].                    (P6)

Proof. The native interval lies where |sin(ax)| is strictly increasing
with |ax|. Its only zero is ax=0, and (P5) gives 1/a no larger than
either nonzero sine magnitude. M already matches wedge signs, and
all floor-dependent bounds above use their absolute values. QED.

This is a family of uniform theorems on declared regimes. It is not a
single K0 and positive eta0 uniform as a tends to infinity. The finite
speed test also changes with q2(a,t). In particular, membership in the
old a=10 speed regime alone does not imply membership at every smaller
wedge scale. If 20,N1,N2 are linearly independent over the rationals,
the finite minimum in (P4) is positive at every scale, so a positive
rational delta can always be declared. A failed finite test by itself
does not imply physical nonidentifiability.

## 2. Fixed rotation speeds valid at every wedge scale

**Lemma P2 (an explicit algebraic separation).** Fix

    N1=sqrt(2), N2=sqrt(3).

For every integer Q>=1 and every integer vector 0<|v|_1<=2Q,

    dist(v1 sqrt(2)+v2 sqrt(3),20Z)>1/(18Q)^3.     (P7)

Consequently P1 admits these same speeds at every a,t by taking

    Q=4q2^2, delta=1/[2(18Q)^3].                  (P8)

For each fixed a,t an open neighborhood of this speed pair also
satisfies (P4). No speed is driven to zero in this construction.

Proof. Choose the nearest alias 20l and write
x=v1 sqrt(2)+v2 sqrt(3)-20l. Every conjugate of x in
Q(sqrt(2),sqrt(3)) is nonzero: an equation
u sqrt(2)+v sqrt(3)=20l forces uv=0 on squaring, and then
irrationality forces u=v=l=0, which is excluded.
The product of its four conjugates is a nonzero integer. With
c=20l, u=v1, v=v2, that integer is

    (c^2+2u^2-3v^2)^2-8c^2u^2.                  (P9)

Its absolute value is at least one. Since |x|<=10 and
|v1 sqrt(2)+v2 sqrt(3)|<4Q, we have
20|l|<4Q+10<=14Q. Each of the three other conjugates has
absolute value <18Q. Taking the product proves (P7).
The pair lies strictly inside the native speed box. The finitely
many inequalities have strict slack at the rational choice (P8),
so continuity proves the open-neighborhood assertion. QED.

**Lemma P3 (physical systems at every angle in the full range).**
For any fixed ax1,ax2 in [-18,18], including zero and the endpoints,
all phase configurations are physical if

    1.3<n1,n2<1.4, |sin(beta_x)|,|sin(beta_y)|<.001,

with native distances and source positions. In particular one can
take d=100, g=5, p_x=p_y=0. Thus the nonzero angle coverage in P1
is nonvacuous at every angle pair, using the same speeds of P2.

Proof. On either axis write s for a tilt sine and w=sqrt(1-s^2).
The exact identity sin(18 degrees)=(sqrt(5)-1)/4 gives |s|<.31
and w>.95. Let a_in denote an incoming horizontal ray component,
B=sqrt(n^2-a_in^2), q=a_in w+B s, R=sqrt(1-q^2).
For prism 1, |a_in|<.001, B>1.29, |q|<.435 and R>.9.
Moreover 0<Bw-R<.5, and the outgoing horizontal component is

    b=q w-R s=a_in w^2+s(Bw-R).

Hence |b|<.001+.31*.5=.156<.16. At prism 2,
B>1.29, |q|<.16+1.4*.31=.594<.6 and R>.8.
Both prisms have strictly positive vertical and face factors:

    v1=R1 w1+q1 s1>.9*.95-.435*.31>.72,
    v2=R2 w2+q2 s2>.8*.95-.6*.31>.57,
    H1=B1 w1-a_in s1>1.29*.95-.001*.31>1.22,
    H2=B2 w2-b s2>1.29*.95-.16*.31>1.17.

The remaining face factor is 1-(s/w)(b_out/v)=R/(wv)>0,
and R1>.9, R2>.8 exclude critical transmission. These bounds
hold on the entire tilt square and on both axes, independently of
the phases, distances and source offsets. They establish the native
branch guards throughout the torus. QED.

## 3. Exactly zero is an exact obstruction to fourteen-coordinate recovery

**Theorem P4 (zero cannot have a full native-coordinate guarantee).**
If Ai=0, the whole scan is independent of Ni and ay_i. The exact
compatibility fiber therefore contains the full native phase interval
[-18,18] for that prism. No output vector can lie within a native
coordinate error t<18 of every member of this fiber, even with zero
noise and arbitrarily much data. In particular t=1/1000 is impossible.

Proof. Both tilt components Ai cos(gamma_i), Ai sin(gamma_i) vanish
identically for every speed and phase. All transfer factors consequently
remain unchanged as these two parameters vary. The two allowed phases
-18 and +18 are 36 degrees apart; the triangle inequality proves the
claimed obstruction. Changing a phase changes no physical guard. QED.

There are hardware ambiguities as well. I section 5 proves exactly:

- If A1=0, changing n1,g while replacing each source position by
  p_a+(g-g')tan(beta_a)+3(tau_1a-tau_1a') preserves the scan whenever
  the source bounds are retained. Here
  tau_1a=sin(beta_a)/sqrt(n1^2-sin(beta_a)^2).
- If A2=0, replacing (g,d) by (g+h,d-h) preserves the scan within
  the native box, while keeping all other coordinates fixed.
- If both vanish, the scan consists of the two constants
  p_a+(6+g+d)tan(beta_a)+3tau_1a+3tau_2a.

These explicit freedoms suffice to rule out a unique fourteen-coordinate
answer on the zero strata. They are not asserted to exhaust competitors
on other strata; O supplies their general algebraic fiber description.

## 4. Why the noise allowance must depend on the wedge scale

**Theorem P5 (no positive uniform noise allowance near zero).** For
every eta>0 there are two native systems with both wedges nonzero,
fixed speeds sqrt(2),sqrt(3), and scans differing by less than eta
per axis for every real time, although their first phases differ
by two degrees. Thus no record length, even an infinite record,
can give a uniform t<1 guarantee on this entire punctured wedge
range at a common positive allowance eta.

Proof. Set

    A1=lambda=min(1/2000,eta/4000000), A2=1/10,
    n1=n2=27/20, d=100, g=5, beta_x=beta_y=p_x=p_y=0,
    ay2=0, and ay1=-1 or +1 degree.

Both systems are physical on the whole torus by P3, and lambda>0.
For |s1|<=.001, L5's analytic transfer differentiation bounds each
axis's position derivative in s1 by 1000000, uniformly in s2 and
the other native parameters. At any time the two s1 values differ
by at most 2lambda, while s2 is identical. The mean-value theorem
therefore gives, for each axis and every time,

    |X_+(time)-X_-(time)|<=2000000 lambda<=eta/2.   (P10)

Their midpoint observations fit both within eta/4, yet no phase
estimate is within t<1 degree of both -1 and +1. Every finite
sample record has the same obstruction. If rational observations
are required, choose rational values within eta/4 of these midpoints
at the finitely many timestamps; both specifications remain compatible.
P2 proves these fixed speeds have positive explicit separation at
every finite cutoff. This obstruction is therefore caused by the
vanishing wedge, without a simultaneous slow-speed limit. QED.

P5 does not contradict P1: P1 reduces eta0 as the declared wedge
floor decreases. It proves that some such dependence is necessary,
even when the requested accuracy is only a fixed positive epsilon.

## 5. Scope and verification

The angular restriction at 5.74 degrees has been removed. The positive
recovery statement covers the full signed nonzero range with explicit
scale-dependent constants and the finite speed test. At exactly zero,
P4 supplies a proved obstruction under the brief's alternative of
recovery or explicit ambiguity. This does not assert unique recovery
for all resonant speeds, nor a single positive noise threshold over
the whole closed angle interval.

P_wedge_scale_symbolic.py verifies the norm identity, the exact
substitution in (P1), and the rational continuum bounds in P3.
It uses symbolic expressions and rational arithmetic only. The
nonzero lower-wedge limit and its failure at zero follow from the
proofs above, not from tests at a list of chosen wedge angles.
