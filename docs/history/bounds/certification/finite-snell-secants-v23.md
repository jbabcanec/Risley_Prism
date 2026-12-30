> Historical note · [Topic index](README.md) · [Original file](https://github.com/jbabcanec/Risley_Prism/blob/a8340d0ff9351d5ed908748cf687562cf108a768/paper/FINITE_SNELL_SECANTS_V23_2026_09_27.md)

# Exact two-row Snell and position secants with shared hardware

This v23 result uses free identities, scalar prior envelopes and unrelated
generic affine-transfer controls. No optical or rotor state, expression,
derivative, record or observation is evaluated. Frozen v1–v22 are unchanged.

The useful result is an exact, cancellation-preserving difference recurrence
between **actual rows of the same candidate system**. The incoming direction
and position may differ between rows. Every glass, beam, gap, distance and
source remains unknown and shared. All original branch and prior constraints
remain obligations. There is no assumed frozen-upstream observation, no
intermediate optical state, and no division by a row increment or wedge.

The angular secant has positive coefficients for arbitrary half-margin
fifteen-degree endpoint pairs. The position secant need not have positive
coefficients. Its exact dependence on the shared hardware is retained rather
than replaced by three independent response intervals. An explicit formal
first-jet test below shows why these coefficients are not invariant under
the six-dimensional baseline-preserving nuisance transformation of v22.
That test does not assert that finite scan data determine a Taylor jet.

## 1. Prior work and precise scope

`RAY_TRANSFER_ELIMINATION.md` already gives the exact affine transfer and
the fourteen-plus-four decomposition. September17 source cancellation,
the later source-normalized response, and cofactor/minorant constructions
already eliminate common sources and affine hardware. Neither affine
elimination nor a new global inverse theorem is claimed here.

`CUBIC_CONSTRUCTIVE_INVERSE_2026_09_22.md` and the structured last-prism
inverse already exhibit glass and gap information in normal-incidence
linear/cubic response and paired frozen slices. Their required slices or
jets are not automatically observations in a moving scan. The new work is
the finite two-row factorization, its positive angular coefficients without
a path premise, and a full-native-beam quantitative discriminator along the
specific v22 baseline fiber. All-row confinement and useful numerical
sharpness remain open.

Fix a transverse axis, two sample indices, and one native candidate with
physical wedges at most15 degrees. Assume both rows have all three normalized
exit-root squares at least1/2. These premises can be supplied by the existing
original-output qualification theorem; they are not inferred from a source
prefix merely being present. The same index is used at both endpoints of
each physical prism. At a local stage write

    B=sqrt(n²−a²), c=sqrt(1−s²), q=a*c+B*s,
    T=B*c−a*s=sqrt(n²−q²), R=sqrt(1−q²),
    b=q*c−R*s, v=q*s+R*c, Delta=T−R,
    M=B*R/(v*T), P'=M*(P+3*a/B)+ell*b/v.              (1)

Here a is the incoming air direction sine, s the effective face sine,
b the outgoing direction sine, and ell is the **same** gap at stages1,2
and the same workpiece distance d at stage3. Directions do not depend on P.
Native glass includes its stored-binary endpoints; outward inequalities
13/10<=n<29/16 are used below, not an inward decimal upper bound.

The original positive branch has B,c,T,R,v>0. The frozen v22 proof establishes
on the two half-qualified rows

    |a|<1/sqrt(2), |q|<=1/sqrt(2)<71/100, R,v>70/99,
    B,T>109/100, c>24/25, |s|<13/50,
    |a|/B<13/20, 3/10<=Delta<1.                       (2)

The initial beam is the same at both rows. The half-margin convex-direction
identity propagates its strict incoming bound through each row separately.
No rectangular or straight-segment admissibility between the rows is used.

## 2. Root sums and a positive angular secant

For any endpoint variable x use bar(x)=(x_plus+x_minus)/2 and
delta(x)=x_plus−x_minus. Set

    alpha=bar(a)/bar(B), sigma=bar(s)/bar(c),
    Tstar=bar(B)*bar(c)−bar(a)*bar(s),
    vstar=bar(R)*bar(c)+bar(q)*bar(s).

Shared material and the positive root choices give the exact identities

    delta(B)=−alpha*delta(a),
    delta(c)=−sigma*delta(s),
    delta(R)=−bar(q)*delta(q)/bar(R),
    delta(T)=−bar(q)*delta(q)/bar(T),
    delta(v)=−bar(b)*delta(b)/bar(v).                  (3)

All denominators are positive endpoint sums. These formulas also hold at
zero increments. They never subtract two close positive roots numerically.
The symmetric product identity then gives

    delta(q)=Qa*delta(a)+Qs*delta(s),
    Qa=Tstar/bar(B), Qs=Tstar/bar(c),
    delta(b)=U*delta(a)+V*delta(s),
    U=vstar*Tstar/(bar(R)*bar(B)),
    V=vstar*(Tstar−bar(R))/(bar(R)*bar(c)).             (4)

These coefficients are functions of the same two original states, not
independently chosen secant parameters. In particular Qa*bar(B)=Qs*bar(c).

For a quantitative positivity proof note that

    Tstar−bar(R)=bar(Delta)
                    +(1−alpha*sigma)*delta(a)*delta(s)/4.

The absolute correction is less than

    (1+(13/20)*(13/48))*(71/100)*(13/50)
      =1042067/4800000 <11/50.

Thus 2/25<Tstar−bar(R)<61/50. Also

    vstar>(24/25)*(70/99)−(71/100)*(13/50)>49/100,
    vstar<=1.

The latter follows from Cauchy–Schwarz: each mean of two unit vectors is
in the unit disk. Using (2) proves the convenient bounds

    29/100 < U < 5/3,        3/80 < V < 9/5.           (5)

For example the upper V bound is (61/50)*(165/112)=2013/1120<9/5;
the lower U bound is (49/100)*(16/29)*(27/25)>29/100.
The quantities U,V tend to the original partial derivatives b_a,b_s when
the endpoints coalesce. Equation(5) is an endpoint-only statement, not an
application of a mean-value theorem along an unproved admissible segment.

Across all three prisms, with equal initial beam directions, (4) implies

    delta(b3)=V1*U2*U3*delta(s1)
                    +V2*U3*delta(s2)+V3*delta(s3).    (6)

This is a global positive angular secant cone for arbitrary mixed endpoint
increments. It is **not** an output-position inverse: outgoing direction is
not supplied as an extra observation. Zero wedges and collided speeds are
retained, since no formula divides by them.

## 3. Exact gain, contact and position differences

The same inverse rotation gives

    B=v+c*Delta, b−a=s*Delta,
    v*T−B*R=q*(b−a),
    (1−M)*v*T=q*(b−a).                               (7)

This ties source gain to the actual material deflection. A positive gain
interval alone does not impose (7). It is an algebraic consequence of the
original local equations, not a new physical assumption.

Let Dbar=bar(v*T), where the bar applies to the **endpoint product**;
Dbar is not bar(v)*bar(T). Likewise Mbar is the mean of the actual gains.
Write ebar=bar(b−a), and define

    gamma_q=ebar+(1−Mbar)*bar(v)*bar(q)/bar(T),
    gamma_b=bar(q)+(1−Mbar)*bar(T)*bar(b)/bar(v),
    ma=[bar(q)−gamma_q*Qa−gamma_b*U]/Dbar,
    ms=−[gamma_q*Qs+gamma_b*V]/Dbar.                  (8)

Then delta(M)=ma*delta(a)+ms*delta(s) exactly. To prove this, apply the
symmetric quotient identity to 1−M=q*(b−a)/(v*T), and use (3),(4):

    Dbar*delta(M)=bar(q)*delta(a)
                       −gamma_q*delta(q)−gamma_b*delta(b).

This is also the rationalized difference of B*R/(v*T); it does not estimate
either gain separately and subtract them. No sign of ma or ms is assumed.

The glass and air slope secants are

    H=(bar(B)²+bar(a)²)/(bar(B)*B_plus*B_minus),
    L=(bar(v)²+bar(b)²)/(bar(v)*v_plus*v_minus),
    delta(a/B)=H*delta(a), delta(b/v)=L*delta(b).       (9)

Both H and L are positive. With Qbar=bar(P+3*a/B), set

    Ea=3*Mbar*H+Qbar*ma+ell*L*U,
    Es=Qbar*ms+ell*L*V.

The full position and direction differences obey the triangular recurrence

    delta(P')=Mbar*delta(P)+Ea*delta(a)+Es*delta(s),
    delta(b)=U*delta(a)+V*delta(s).                    (10)

All contacts and the repeated gap are retained. In particular Qbar cannot
be chosen independently for each row or discarded because its coefficient
can have either sign. Start Z3=1,E3=0 and propagate backwards:

    Z_(i−1)=Z_i*Mbar_i,
    E_(i−1)=Z_i*Ea_i+E_i*U_i,
    h_i=Z_i*Es_i+E_i*V_i.

Since delta(P0)=delta(a0)=0 in a same-system row comparison,

                         delta(F)=sum_i h_i*delta(s_i).     (11)

This is the promised all-three exact position secant. Unlike (6), (11)
does not claim h_i positive. Replacing these shared functions by independent
interval gains throws away precisely the information this representation
is intended to preserve.

## 4. Differences of the four original affine columns

The recurrence can be compiled without adding internal position unknowns.
For one row let x_i be the five-vector of constant coefficient and the
coefficients of (d,g,p_x,p_y). Initially x_0=(6*t0,0,0,1,0) on X,
or (6*t0,0,0,0,1) on Y. Let e0 select the constant, and e_ell select
the gap column at stages1,2 or the distance column at stage3.
With h=3*a/B and t=b/v,

    x_i=M_i*(x_(i−1)+h_i*e0)+t_i*e_ell.

Use distinct h notation here for the local glass shift, not the response
coefficient in (11). Exact paired propagation is

    bar(x_i)=Mbar_i*(bar(x_(i−1))+bar(h_i)*e0)
             +delta(M_i)*(delta(x_(i−1))+delta(h_i)*e0)/4
             +bar(t_i)*e_ell,
    delta(x_i)=Mbar_i*(delta(x_(i−1))+delta(h_i)*e0)
             +delta(M_i)*(bar(x_(i−1))+bar(h_i)*e0)
             +delta(t_i)*e_ell,                       (12)

where delta(h)=3*H*delta(a) and delta(t)=L*delta(b). Initially delta(x0)=0.
The quadratic mean correction in (12) is essential. Omitting it silently
replaces an exact paired product by a midpoint linearization.

Every final column difference therefore vanishes algebraically when all
three effective-face increments vanish. Close roots and complete outputs
need not be subtracted. The original nonlinear coordinates remain shared
across pairs and axes. This can supply exact row-difference columns to the
existing affine Gram/cofactor gates; it is not a stronger algebraic feasible
set than the full original graph, nor does it replace that graph's domains.
A source-authenticated compiler and useful whole-cell enclosures are still
required. No such numerical source compiler is executed in this work.

For formal data with original per-axis RMS bounds eta_x,eta_y and original
sample count N, combine row differences before charging error. If lambda_e
weights oriented edges, let w be their signed incidence sum on the original
rows. The exact mismatch in (11) has the deterministic support

    sqrt(N)*(eta_x*||w_x||_2+eta_y*||w_y||_2).          (13)

Independent per-edge error budgets are not substituted for (13). This is
the existing shared-noise rule applied to the new exact coefficients.

## 5. A quantitative hardware discriminator, not invented slice data

One can verify algebraically that the exact coefficients do not factor
through the v22 universal-gain quotient. Work with a **formal derivative**
at all three effective faces zero, while the native beam, sources, indices,
gap and distance remain free symbols. No output is evaluated or treated as
a measured frozen slice. Put a=sin(beam angle), v=sqrt(1−a²),
B_j=sqrt(n_j²−a²), and retain the exact baseline

    B0=p+(6+2*g+d)*a/v+3*a*sum_j 1/B_j.

Holding B0 fixed by changing p is exactly the source compensation in the
v22 nuisance fiber. Define

    L_j=d+(3−j)*g,
    Q_j=B0−L_j*a/v−3*a*sum_(r>j)1/B_r,
    A_j=L_j/v³+sum_(r>j)3*n_r²/B_r³.

Differentiation of the exact transfer at the formal origin gives

    J_j=F_sj(0)=(B_j−v)*[A_j−a*Q_j/(v*B_j)].         (14)

At fixed B0,a,d and other indices, Q_j does not depend on n_j. Therefore

    partial_(n_j) J_j=(n_j/B_j)*[A_j−a*Q_j/B_j²],
    partial_g J_j=(3−j)*(B_j−v)
                                  *[1/v³+a²/(v²*B_j)].  (15)

The second quantity is strictly positive for j=1,2, and zero for j=3.
The first is uniformly positive on the whole native flat-state prior.
Indeed |a|<7/16, |a/v|<15/32, B_j>6/5 and

    |Q_j| <=5+36*(15/32)+9*(7/16)*(5/6)=805/32,
    A_j>=d, d>=50, n_j/B_j>=1.

Consequently

    partial_(n_j) J_j
      >d*[1−(7/16)*(161/320)*(25/36)]
      =(156145/184320)*d > (4/5)*d.                  (16)

This uses signed source bounds; the source term 5 has not been omitted.
The derivative is along a baseline-preserving coordinate path, only for
as long as its compensated source remains native. Interior points admit
such local paths. It is not a global claim about paths crossing source bounds.

At a=0, (14) reduces to the old normal-incidence lever
(n_j−1)[d+(3−j)g+sum_(r>j)3/n_r]. That predecessor is explicitly credited.
The new uniform (16) explains why retaining the exact paired coefficients
can distinguish material changes that every v22 baseline-only cone leaves
invariant, even with unknown nonnormal beam incidence. It does not prove
that three measured response slopes exist, that their joint Jacobian has
full rank, that beam compensation cannot create another ambiguity, or that
the native finite record gives a useful separation gap.

## 6. Implementation boundary and controls

The matching script checks free root/product/quotient identities, the full
three-stage triangular recurrence, all native scalar rounding margins,
the baseline-compensated derivatives, and exact unrelated rational affine
transfer pairs. Those generic transfers are not assigned optical parameter
values. Controls include the missing quadratic mean-correction trap and a
generic shared-row error example. There is no actual optical coefficient
enclosure, physical fit, full18 recovery, runtime claim or T5 closure.
