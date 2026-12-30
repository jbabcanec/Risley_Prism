> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/P2_THEORY_2026_09_28/Z_cubic_cancellation.md)

# Z. Explicit three-prism ambiguity at fixed input precision

2026-10-01. Exact symbolic cancellation and a computer-assisted bound on a
complete interval. No optical trajectory or inverse solver is evaluated.
This is a negative theorem for the full18 target at the fixed allowance
eta=1e-8. It holds throughout the continuous observation interval, and
therefore also at all 200 prescribed timestamps.

## 1. Statement and exact physical specifications

Let n_* be the unique root greater than 1 of

    2125 n^3 - 4250 n^2 + 2125 n - 468 = 0.                 (Z1)

Set, in physical order,

    n1=n2=13/10, n3=n_*,
    A1=A2=1/10, A3=-3/[50(n_*-1)],                        (Z2)

where Ai is the signed wedge sine. Put both source angles, both source
positions and all three initial rotor phases equal to zero, and g=5.
The two systems differ only in workpiece distance:

    d=100,                   d'=100.003.                  (Z3)

The root and final wedge satisfy

    1.397043823592 < n_* < 1.397043823593,
    -.2 < A3 < -.1.

In particular both systems belong to R5, and every wedge sine has
magnitude at least .1. They satisfy the same whole-torus physical branch
margins as R5. Decimal root endpoints here are exact terminating
rationals. The approximate final wedge sine is -.1511168199449, but this
decimal is not used as its definition.

**Theorem Z1 (explicit fixed-precision obstruction).** There are common,
rationally independent rotor speeds arbitrarily close to (1,1,1) Hz,
passing W's finite speed guard, for which the two systems (Z2)--(Z3)
satisfy

    sup_{0<=t<=199/20} |F_axis(t)-F'_axis(t)|
        < 1.500002e-9                                     (Z4)

on each axis. Their midpoint trace, rounded coordinatewise to the nearest
1e-8, gives 200 observations fitting both specifications with per-axis
error below 5.750001e-9, hence below the fixed allowance eta=1e-8.
Every estimator, analytical or numerical, incurs error at least .0015
in workpiece distance for at least one of these two explanations.

The speed assertion means an open subset of the explicit cube in section
4 contains such triples. It does not mean that every arbitrarily small
neighborhood of (1,1,1) passes the fixed guard, whose positive separation
excludes exact collisions. Both systems use the same chosen triple.

Thus the target of uniform native accuracy .001 is false over R5 with
only the existing nonzero-wedge and W nonresonance conditions. The
rounded supplied observations use eight digits after the decimal point;
the obstruction does not require extreme precision in the input.

## 2. Exact cancellation of the first two odd terms

For one axis, let a denote the incoming horizontal direction component,
s the face tilt sine and n the glass index. On the physical transmitted
branch the exact outgoing component is

    w=sqrt(1-s^2), B=sqrt(n^2-a^2),
    q=a w+B s, R=sqrt(1-q^2),
    b=q w-R s.                                          (Z5)

Suppose a(u)=L u+C u^3+O(u^5) and s=A u. Expansion of this exact identity
at zero gives

    L_new=L+(n-1)A,
    C_new=C+(n-1)A(L+nA)^2/(2n).                         (Z6)

The script verifies the cubic identity symbolically. The model itself
is never replaced by this expansion.

Starting with a=0, the first two prisms in (Z2) give

    L2=3/50,                    C2=51/104000.

The last wedge makes L3=0. Its remaining cubic coefficient is exactly

    C3 = 3[2125 n3^3-4250 n3^2+2125 n3-468]
                          /[13000000 n3(n3-1)^2] = 0.     (Z7)

This explains the cubic used to choose the third glass. It suppresses
the outgoing direction over a common rotation without making any wedge
zero or freezing any rotor.

## 3. Bound on the complete coherent rotation

For a coherent common tilt variable u in [-1,1], write the direction
after prism i as

    a_i(u)=u r_i(z),                       z=u^2.

The initial function is r0=0. Factoring u out of (Z5) yields the exact
recursion

    w_i=sqrt(1-A_i^2 z),
    B_i=sqrt(n_i^2-z r_{i-1}^2),
    q_i=r_{i-1}w_i+A_i B_i,
    R_i=sqrt(1-z q_i^2),
    r_i=q_i w_i-A_i R_i.                                 (Z8)

There is no division by u at zero. The root arguments are strictly
positive on the intervals used below. Equations (Z6)--(Z7) prove

    r3(0)=r3'(0)=0.                                      (Z9)

**Lemma Z2 (computer-assisted full-interval inequality).** On 0<=z<=1,

    |r3''(z)| < 1/1000000.                               (Z10)

The certificate divides [0,1] into the 64 intervals
[k/64,(k+1)/64], k=0,...,63. On every interval it evaluates (Z8) with
second-order interval differentiation. Its largest second-derivative
bound is below 6.727056e-7. All operations use integer outward rounding
at scale 2^70 and integer square roots, inherited from T. The root n_*
is enclosed by the exact isolating interval in section 1; the signs of
the cubic at its endpoints and strict monotonicity for n>1 prove this
enclosure. This is a bound over a complete partition, not measurements
at 64 states.

For clarity, the second-order arithmetic carries (v,v',v''). Multiplication
uses (fg)''=f''g+2f'g'+fg''. A positive square root h=sqrt(f) uses

    h'=f'/(2h),         h''=(f''-2(h')^2)/(2h).

The source and report give every rational upper bound. No floating-point
output enters a proof comparison. This is a computer-assisted proof,
not a Lean formalization.

Twice integrating (Z10) and using (Z9) gives

    |r3(z)| < z^2/2000000,
    |a3(u)| < |u|^5/2000000 <= 1/2000000.

The outgoing tangent therefore obeys

    |t_exit(u)| = |a3|/sqrt(1-a3^2) < 1/1999999.           (Z11)

The final rational inequality is checked by squaring positive sides.
For equal speeds and zero phases, x uses u=cos(2 pi t) and y uses
u=sin(2 pi t), so the same bound applies for every time on both axes.
It would also apply to any common rotor speed.

## 4. Distinct fast speeds and finite precision

Use W's existing explicit relation order and guard

    Q=3003436130752, delta=1/(10000 Q^3),
    dist(v.N,20 Z)>=delta for 0<|v|_1<=Q.                 (Z12)

Let the speed cube be centered at (1,1,1) Hz with radius

    b=1/(100 Q).

X's exact slab-volume bound says that the guard rejects at most the
fraction

    26 delta Q^2/b=13/50 < 1

of this cube. Removing the finitely many boundary planes still leaves
a nonempty open admissible subset. Rationally independent triples are
dense there, because the complement is a countable union of rational
planes. Every selected triple has fast, nonzero, distinct speeds.

X also proves throughout R5 that the sum of the three intrinsic phase
derivative bounds for the outgoing tangent is less than 2. Let L denote
the exact rational sum saved by its direction_bounds() function. Over
0<=t<=199/20 the actual and coherent phases differ coordinatewise by
at most 2 pi b t. Hence

    |t_exit_actual(t)| <= 1/1999999 + 2 pi b (199/20) L.  (Z13)

The straight segment in phase space is physical by R5's whole-torus
branch bounds, so this follows directly by the mean-value theorem.

Workpiece distance affects only the final propagation, not the outgoing
ray. Thus the exact position difference between the two systems is

    F'_axis(t)-F_axis(t) = .003 t_exit_actual,axis(t).     (Z14)

Insert (Z13), use pi<22/7 and the exact rational L. Half the resulting
position discrepancy is below

    7.500009e-10.                                        (Z15)

Rounding the midpoint to the nearest 1e-8 adds at most 5e-9. Thus each
rounded point is within 5.750001e-9 of each model, proving the data
claim. The two distance values differ by .003. The triangle inequality
therefore forces error at least .0015 for one of them, proving Z1.

## 5. Scope and reproduction

This explicit pair strengthens X to the current fixed precision target.
It is independent of sampling density on the stated observation window,
and uses no statistical assumption. It disproves a uniform guarantee
over the stated class; it says nothing adverse about recovery of a
particular well-excited record. A positive short-record theorem must add
a quantitative condition that excludes these nearly coherent,
direction-cancelling systems, or must change the information supplied.

The exact symbolic and continuum checks are reproduced by

    python experiments/p2_theory_2026_09_28/Z_cubic_cancellation.py

Report:
`experiments/results/p3_broad_2026_10_01/cubic_cancellation.json`.
The report contains all 64 derivative enclosures and the exact noise
budget. The production optical model, solver and formal sources are
unchanged.
