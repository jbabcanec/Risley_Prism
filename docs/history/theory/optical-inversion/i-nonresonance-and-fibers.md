> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/I_nonresonance_and_fibers.md)

# I. Finite nonresonance, nonempty speed classes, and exact fibers

2026-09-29. The finite nonresonance results below are proved. This note
does not give a complete physical classification at colliding speeds.
The later O_exceptional_fibers.md gives finite complete algebraic
invariants and an effective fiber-classification theorem, including an
unknown common speed. A short closed-form catalog is not supplied.
Spectral nonresonance and physical fiber classification are distinct.

## 1. Exact finite test

Put q=Kmax, V=7/2, f_s=20, and Lambda={m in Z^2:|m|_1<=q}. Define

    delta_q(N)=min_{0<|d|_1<=2q} dist(d.N,20 Z).             (I1)

This equals the minimum circular separation of the lines in Lambda.
Indeed every difference of two members has norm at most 2q; conversely
split any signed integer path of length at most 2q into two paths of
length at most q to express its endpoint as such a difference.

Only integers l with |20l|<=V|d|_1+delta need be tested to decide
delta_q(N)>=delta. Thus this is a finite exact system of scalar
inequalities, not a rational-independence oracle. The equality boundary
is retained. The strict large-sieve condition is delta_q(N)>20/K.

### Proposition I1 (perturbation)

    delta_q(N') >= delta_q(N)-2q ||N'-N||_infinity.         (I2)

Proof. Circular distance to 20 Z is 1-Lipschitz. Apply it to each d in
(I1), bound |d.(N'-N)|, and take the minimum. QED.

## 2. A proved nonempty class, with sampling independence

### Theorem I2

For every integer q>=3 let M=2q+1, L=2qM+1=4q^2+2q+1. The explicit speeds

    N1=20/L+sqrt(2)/(100qL),
    N2=20M/L+sqrt(3)/(100qL)                              (I3)

are in the native speed box, are rationally independent together with
20, and satisfy

    delta_q(N) > 499/(25L).                              (I4)

Consequently B's strict condition holds whenever K>500L/499; K=2L is
a simpler sufficient integer choice. Open neighborhoods of (I3) retain
any strictly smaller separation by (I2).

Proof. First omit the square-root perturbations. If d1+M d2=0 and
0<|d1|+|d2|<=2q, then |d1|+|d2|>=M+1=2q+2, a contradiction. Also
|d1+M d2|<=2qM=L-1, so it is not a nonzero multiple of L. The distance
of 20(d1+M d2)/L to 20 Z is therefore at least 20/L. Equality is
attained by d=(1,0).

The perturbation has infinity norm less than 2/(100qL). Equation (I2)
loses less than 1/(25L), proving (I4). Also N2<10/q+2/(100qL)<7/2
and N1<N2, so the speeds are native. A rational relation among N1,N2,20,
after clearing denominators, is a rational relation among 1,sqrt(2),
sqrt(3). Their independence forces both speed coefficients to vanish,
and then the coefficient of 20 vanishes. QED.

For q=6, L=157 and K=200 already satisfies the sufficient inequality.
This is an existence statement about spectral separation only. It
does not show that C's tail at q=6 or A's leakage inequalities are
small enough for physical reconstruction. Counting alone allows q<=9
at K=200. The separate exact witness already recorded in AUDIT_B.md,
N=(21/10,11/100), attains delta_9=11/100>1/10 and therefore establishes
nonemptiness even at q=9. Its finite residue calculation is reproduced
exactly in EF_symbolic_2026_09_29.py. The witness does not supply a tail
or inverse bound, and its rational speeds are not sampling-independent.

## 3. A deterministic measure bound for the excluded speed set

Let D_q contain one representative of each pair {d,-d} with
0<|d|_1<=2q. For 0<delta<=10 set

    h_d=max(|d1|,|d2|),
    J_d=2 floor((V|d|_1+delta)/20)+1.

### Proposition I3

The planar Lebesgue measure of
{N in [-V,V]^2:delta_q(N)<delta} is at most

    min(4V^2, 4V delta sum_{d in D_q} J_d/h_d).           (I5)

Proof. For fixed d,l the strip |d.N-20l|<delta has length at most
2delta/h_d on each line parallel to the coordinate of largest
coefficient, and the other coordinate ranges over length 2V. Its area
is at most 4Vdelta/h_d. At most J_d translates intersect the square.
Sum the areas, allowing overlaps, and cap by the square area. QED.

This is a deterministic geometric bound. It is not a probability model
for the hardware, an exact union area, or a solver success rate.

### Theorem I4 (exact excluded area)

There is also an exact finite formula, rather than just the upper
bound (I5). For every d in D_q include all aliases

    |l|<=floor((V|d|_1+10)/20),

and let A_q be the resulting finite set of pairs (d,l). For a nonempty
subset S of A_q define the convex polygon

    P_S(delta)=[-V,V]^2 intersect
       all {N:20l-delta<=d.N<=20l+delta}, (d,l) in S.

Let Area(empty)=0 and use the ordinary shoelace area for a polygon.
Then for every 0<=delta<=10 the exact excluded planar measure is

    sum_{empty!=S subset A_q} (-1)^(|S|+1) Area(P_S(delta)). (I5a)

For rational delta this is a computable rational number. As a function
of delta it is piecewise quadratic, with an explicitly computable
finite rational breakpoint set. It is Lebesgue area, not a statistical
distribution of hardware.

Proof. The aliases listed contain every strip meeting the square
anywhere in the specified delta range. The excluded set is their
union; replacing strict strip edges by closed edges changes no area.
Finite inclusion-exclusion gives (I5a). To calculate each polygon,
intersect every pair of nonparallel boundary lines, retain precisely
the intersections satisfying all half-plane inequalities, and arrange
the resulting distinct vertices in boundary order. Each candidate
vertex is affine in delta with rational coefficients. Every feasibility
comparison is affine in delta, so its changes occur at finitely many
rational values. Between those values the active vertices and their
cyclic boundary order are fixed. The shoelace formula is therefore a
quadratic polynomial with rational coefficients. Empty and degenerate
polygons have zero area. Combining the finite breakpoint sets proves
all assertions. QED.

This exact formula can be expensive; (I5) is the simpler sufficient
bound. Neither requires generating scan records or sampling speeds.

## 4. What a speed relation does to observable coefficients

Write c_m=zeta_m exp(i m.ay), with sum_m |c_m|<infinity. If
N=(p nu,q nu) for coprime signed integers p,q, then the continuous trace is

    z(t)=sum_{r in Z} C_r exp(2 pi i r nu t),
    C_r=sum_{p m1+q m2=r} c_m.                            (I6)

The sums converge absolutely, so grouping is legitimate. The infinite
continuous trace determines these grouped coefficients by its Fourier
means. For discrete samples at rate 20, group further by r nu modulo
20. More generally two lattice vectors are indistinguishable in the
sampled expansion exactly when (m-m').N is in 20 Z.

Thus N1=N2 groups by m1+m2; N1=-N2 groups by m1-m2. This proves which
linear Fourier combinations survive a resonance. It does **not** prove
that two distinct physical parameter vectors realize identical grouped
coefficients. A failed coefficient separation argument is not a
physical nonidentifiability theorem. Finite records require additional
bounds even for the grouped coefficients.

## 5. Exact zero-wedge obstructions for P=2

The following formulas exhibit full exact fibers in the indicated
coordinates, while holding the other listed hardware fixed. They hold
for every time and therefore for every finite record.

First prism flat, A1=0. Its speed and phase are invisible. Write
T_a=tan(beta_a), tau_ia=sin(beta_a)/sqrt(n_i^2-sin(beta_a)^2). The last
prism sees

    Q_a=p_a+(6+g)T_a+3tau_1a+3tau_2a.

Changing n1,g to any allowed n1',g' and setting

    p_a'=p_a+(g-g')T_a+3(tau_1a-tau_1a')                 (I7)

leaves both complete responses unchanged, whenever the source bounds
are retained. This gives two hardware freedoms plus the two invisible
rotor coordinates at an interior point. Direction and downstream
branch conditions are unchanged. At beta=0 the index n1 and gap g
are individually invisible without even moving the source.

Last prism flat, A2=0. Its speed and phase are invisible. If t1(u) is
the outgoing tangent of prism 1, the workpiece response on an axis is

    Q1 ell1(u)+(g+d_W)t1(u)
       +3t1(u)/sqrt(n2^2+(n2^2-1)t1(u)^2).              (I8)

Therefore (g,d_W)->(g+h,d_W-h) is an exact ambiguity within the priors.
This is in addition to the two invisible rotor coordinates. It does
not say n2 is invisible: the last term depends on its index.

Both flat. The two outputs are the constants

    p_a+(6+g+d_W)T_a+3tau_1a+3tau_2a.                  (I9)

All four rotor coordinates are invisible, and any hardware change
preserving these two constants is exactly indistinguishable.

Proof of (I7)--(I9). A plate preserves the ray direction and adds
3sin(beta)/sqrt(n^2-sin(beta)^2) to the base-plane coordinate. Insert
this at the appropriate position in (C1), then collect free air
propagation distances. QED.

These formulas do not classify possible competitors on other strata,
such as a stationary tilted first prism. Nor do they give a full
physical classification for all-active commensurate rotors. The later
O_exceptional_fibers.md provides the stationary-first-prism fiber,
finite complete invariants for arbitrary active/resonant systems,
and a terminating algebraic description of their physical fibers.
